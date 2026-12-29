"""The four-casino bandit task, and loaders for the people and the language model who did it.

The design is experiment 1 of Lefebvre et al. (2017): four pairs of slot machines, each
pair met 24 times in mixed order, each machine paying 0.5 or 0 points. The human choices
come from the Psych-101 dataset. To download and tidy them (about 95 MB, once):

    uv run python projects/02-bandit-humans-vs-llm/support/bandit_task.py
"""

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT.parents[1] / "data" / "psych-101"
LLM_RUN_DIR = PROJECT / "llm_runs"

# Chance of a win for the (first-listed, second-listed) machine in casinos 1 to 4.
# The four pairs are stated in the paper. That casino 1 is the 25/25 pair, and so on,
# is read off the pay-outs people received (see `observed_odds`).
CASINO_ODDS = ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75))
VISITS = 24
WIN_POINTS = 0.5


# --------------------------------------------------------------------------------------
# One participant's data, in the form the models use
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Session:
    """Everything one participant (or one language-model run) saw and did, in order.

    Three equally long lists with one entry per trial:
        casinos   which casino was visited, 0 to 3
        choices   0 = the machine listed first, 1 = the machine listed second
        wins      1 = the machine paid out, 0 = it did not
    `odds` holds the true chance of a win for each casino's two machines.
    """

    casinos: list
    choices: list
    wins: list
    odds: tuple = CASINO_ODDS

    def __len__(self):
        return len(self.casinos)


def casino_order(rng):
    """24 visits to each casino, shuffled together."""
    return rng.permutation(np.repeat(np.arange(4), VISITS)).tolist()


def sessions_from_table(table):
    """Turn a tidy table into {participant: Session}.

    Machines are numbered by the order they had on the first visit to their casino. In one
    language-model condition the order changes from visit to visit; the numbers do not.
    """
    sessions = {}
    for participant, rows in table.sort_values("trial").groupby("participant"):
        first_visits = rows.drop_duplicates("casino").sort_values("casino")
        second_machine = rows["casino"].map(first_visits.set_index("casino")["option_b"])
        odds = CASINO_ODDS
        if "odds_a" in rows:  # language-model runs shuffle which casino has which odds
            odds = tuple(zip(first_visits["odds_a"].tolist(), first_visits["odds_b"].tolist()))
        sessions[participant] = Session(
            casinos=(rows["casino"] - 1).tolist(),
            choices=(rows["choice"] == second_machine).astype(int).tolist(),
            wins=(rows["reward"] > 0).astype(int).tolist(),
            odds=odds,
        )
    return sessions


# --------------------------------------------------------------------------------------
# Human data
# --------------------------------------------------------------------------------------

EXPERIMENT = "lefebvre2017behavioural/exp1.csv"
PARQUET_URL = (
    "https://huggingface.co/datasets/marcelbinz/Psych-101/resolve/"
    "refs%2Fconvert%2Fparquet/default/train/0000.parquet"
)  # the first of the dataset's two files; it holds all 44 participants
TRIAL_LINE = re.compile(
    r"^You go to casino (\d)\. You can choose between machines ([A-Z]) and ([A-Z])\. "
    r"You press <<([A-Z])>> and receive (-?\d+\.\d+) points\.$",
    re.MULTILINE,
)


def parse_transcript(text, participant):
    """Turn one participant's transcript into rows of the tidy table."""
    rows = [
        (participant, trial, int(casino), option_a, option_b, choice, float(reward))
        for trial, (casino, option_a, option_b, choice, reward) in enumerate(
            TRIAL_LINE.findall(text), start=1
        )
    ]
    columns = ["participant", "trial", "casino", "option_a", "option_b", "choice", "reward"]
    return pd.DataFrame(rows, columns=columns)


def download(url, path):
    """Fetch `url` to `path`, going through a temporary file so a failure leaves no debris."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    urllib.request.urlretrieve(url, partial)
    partial.rename(path)


def human_table_path():
    return DATA_DIR / "lefebvre2017_exp1.csv"


def load_human_table():
    """The 44 participants as a tidy table. Downloads and extracts on first use only."""
    path = human_table_path()
    if path.exists():
        return pd.read_csv(path)
    parquet = DATA_DIR / "0000.parquet"
    if not parquet.exists():
        print("Downloading Psych-101, part 1 (95 MB) ...")
        download(PARQUET_URL, parquet)
    raw = pd.read_parquet(parquet, filters=[("experiment", "==", EXPERIMENT)])
    table = pd.concat(
        [parse_transcript(row.text, int(row.participant)) for row in raw.itertuples()],
        ignore_index=True,
    )
    trials = table.groupby("participant").size()
    if len(trials) != 44 or (trials != 4 * VISITS).any():
        raise ValueError("expected 44 participants with 96 trials each; has the dataset changed?")
    table.to_csv(path, index=False)
    return table


def observed_odds(table):
    """How often each casino's first- and second-listed machine paid out."""
    wins = table["reward"] > 0
    position = np.where(table["choice"] == table["option_a"], "first-listed", "second-listed")
    return wins.groupby([table["casino"], position]).mean().unstack()


# --------------------------------------------------------------------------------------
# Language-model runs (written by bandit_llm.py)
# --------------------------------------------------------------------------------------


def load_llm_table(name="completion_full"):
    return pd.read_csv(LLM_RUN_DIR / f"{name}.csv")


# --------------------------------------------------------------------------------------
# Behaviour described without a model
# --------------------------------------------------------------------------------------


def visit_table(session):
    """One row per trial, with what happened on the previous visit to the same casino."""
    table = pd.DataFrame(
        {"casino": session.casinos, "choice": session.choices, "win": session.wins}
    )
    by_casino = table.groupby("casino")
    table["visit"] = by_casino.cumcount() + 1
    table["previous_choice"] = by_casino["choice"].shift()
    table["previous_win"] = by_casino["win"].shift()
    odds = np.array(session.odds)[table["casino"]]
    table["has_better"] = odds[:, 0] != odds[:, 1]
    table["better_chosen"] = table["choice"] == odds.argmax(axis=1)
    return table


def describe(session):
    """Accuracy and switching rates for one session. 'Switch' always means within a casino."""
    table = visit_table(session)
    returns = table.dropna(subset="previous_choice")
    switched = returns["choice"] != returns["previous_choice"]
    after_win = returns["previous_win"] == 1
    return {
        "accuracy": table.loc[table["has_better"], "better_chosen"].mean(),
        "switch": switched.mean(),
        "switch_after_win": switched[after_win].mean(),
        "switch_after_loss": switched[~after_win].mean(),
    }


def learning_curve(session):
    """Share of better-machine choices on visits 1 to 24, over the casinos that have one."""
    table = visit_table(session)
    return table[table["has_better"]].groupby("visit")["better_chosen"].mean().to_numpy()


def unequal_casinos(session):
    """The same session with only the casinos where one machine is better."""
    keep = [i for i, casino in enumerate(session.casinos) if len(set(session.odds[casino])) > 1]
    lists = (session.casinos, session.choices, session.wins)
    return Session(*([some[i] for i in keep] for some in lists), odds=session.odds)


def chose_second_listed(table):
    """For each trial of a tidy table: was the chosen machine the one listed second?"""
    return table["choice"] == table["option_b"]


def repeat_rate_by_position(table):
    """How often the last machine is chosen again when it is now listed (first, second).

    Someone who follows the machine scores the same on both. Someone who follows a place in
    the list does not.
    """
    table = table.sort_values(["participant", "trial"])
    previous = table.groupby(["participant", "casino"])["choice"].shift()
    returns = previous.notna()
    repeated = (table["choice"] == previous)[returns]
    now_second = (previous == table["option_b"])[returns]
    return repeated[~now_second].mean(), repeated[now_second].mean()


def main():
    table = load_human_table()
    print(f"{table['participant'].nunique()} participants, {len(table)} choices")
    print(f"Tidy table: {human_table_path()}")
    print("\nShare of plays that paid out:")
    print(observed_odds(table).round(3).to_string())


if __name__ == "__main__":
    main()
