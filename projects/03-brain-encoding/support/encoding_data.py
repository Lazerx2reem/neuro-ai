"""Load the two public datasets of this project from `data/`. Nothing here copies them.

    sentences()   Tuckute et al. (2024): 1,000 sentences, five participants, language network
    reasoning()   Xiao et al. (2026): 70 reasoning problems, ten participants, three region sets
"""

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

PROJECT = Path(__file__).resolve().parents[1]
BRAIN_DIR = PROJECT.parents[1] / "data" / "brain"
SENTENCE_FILE = BRAIN_DIR / "tuckute2024-data/data/brain-lang-data_participant_20230728.csv"
REASONING_DIR = BRAIN_DIR / "xiao2026"
ACTIVATION_DIR = BRAIN_DIR / "activations"
TABLE_DIR = PROJECT / "tables"

SENTENCE_HELP = f"""The sentence data is not there: {SENTENCE_FILE}
Open https://osf.io/ru38b in a browser, download the folder called `data` (about 28 MB), and
unzip it so that the file above exists. No licence is stated, so keep it out of the repository."""

REASONING_HELP = f"""The reasoning data is not there: {REASONING_DIR}
Get it (47 MB, MIT licence) from the repository root with
    git clone --depth 1 https://github.com/pkuxmq/Brain-guided_LLM data/brain/xiao2026"""

ACTIVATION_HELP = """Activations missing: {path}
Extract them (downloads the model on first use; see README.md) with
    uv run python projects/03-brain-encoding/support/extract_activations.py"""


def require(path, message):
    if not Path(path).exists():
        raise FileNotFoundError(message.format(path=path))
    return path


def load_activations(name):
    """Cached activations as (layers, stimuli, features)."""
    return np.load(require(ACTIVATION_DIR / f"{name}.npy", ACTIVATION_HELP))


# --------------------------------------------------------------------------------------
# Part A: sentences
# --------------------------------------------------------------------------------------

TRAIN_PARTICIPANTS = (848, 853, 865, 875, 876)  # the five the paper fitted its model to


@dataclass(frozen=True)
class SentenceData:
    text: list
    response: np.ndarray  # mean over the five participants, (sentences, 1)
    by_participant: np.ndarray  # (sentences, participants)
    descriptors: pd.DataFrame  # one row per sentence: words, characters, surprisal


def sentences():
    """The 1,000 baseline sentences and the language-network response to each."""
    table = pd.read_csv(require(SENTENCE_FILE, SENTENCE_HELP), low_memory=False)
    table = table[
        (table["cond"] == "B")
        & (table["roi"] == "lang_LH_netw")
        & table["target_UID"].isin(TRAIN_PARTICIPANTS)
    ]
    by_participant = table.pivot(
        index="item_id", columns="target_UID", values="response_target"
    )
    items = table.drop_duplicates("item_id").set_index("item_id").loc[by_participant.index]
    descriptors = pd.DataFrame(
        {
            "words": items["sentence"].str.split().str.len(),
            "characters": items["sentence"].str.len(),
            "surprisal": -items["log-prob-gpt2-xl_mean"],
        }
    )
    return SentenceData(
        text=items["sentence"].tolist(),
        response=by_participant.mean(axis=1).to_numpy()[:, None],
        by_participant=by_participant.to_numpy(),
        descriptors=descriptors,
    )


# --------------------------------------------------------------------------------------
# Part B: reasoning problems
# --------------------------------------------------------------------------------------

REGIONS = {"deduction": "deductive_reasoning", "language": "language", "demand": "md"}
RUNS = (
    "task-Syllogisms_run-01",
    "task-Syllogisms_run-02",
    "task-Transitive_run-01",
    "task-Transitive_run-02",
)
# The published code leaves these out for missing or abnormal behaviour, or failed processing.
EXCLUDED = {f"sub-{n}" for n in (1010, 1016, 1021, 1026, 1031, 1032, 1035)}
# Two problems whose premises contradict each other, also left out by the published code.
CONTRADICTORY = ((2, 7), (2, 13))  # (position in RUNS, row in the run)


@dataclass(frozen=True)
class ReasoningData:
    problems: pd.DataFrame  # one row per problem: run, task, position and simple descriptors
    participants: list
    accuracy: np.ndarray  # (participants, problems)
    response_time: np.ndarray  # (participants, problems), gaps filled with the run mean
    responses: dict  # region -> list with one (problems, voxels) array per participant


class _TablesOnly(pickle.Unpickler):
    """Unpickling can run any code a file names, so accept only what pandas tables need."""

    def find_class(self, module, name):
        if module.split(".")[0] in ("pandas", "numpy") or (module, name) == ("builtins", "slice"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"unexpected {module}.{name} in a downloaded file")


def _load_pickle(name):
    with open(require(REASONING_DIR, REASONING_HELP) / "neuroimaging_info" / name, "rb") as f:
        return _TablesOnly(f).load()


def problem_text():
    """Premises and conclusions, one table per run, in the order shown in the scanner."""
    items = _load_pickle("task_items.pkl")
    return {run: items[run].reset_index(drop=True) for run in RUNS}


def kept_rows():
    """Which of the 72 rows survive once the two contradictory problems are dropped."""
    dropped = [run * 18 + row for run, row in CONTRADICTORY]
    return np.setdiff1d(np.arange(72), dropped)


def _describe_problems():
    rows = []
    for run_number, (run, items) in enumerate(problem_text().items()):
        for position, item in items.iterrows():
            needed, truth, form = item["trial_type"].split("_")
            statements = [item[k] for k in ("premise1", "premise2", "premise3", "conclusion")]
            rows.append(
                {
                    "run": run_number,
                    "task": "syllogism" if "Syllogisms" in run else "transitive",
                    "position": position,
                    "subtype": item["trial_type"],
                    "needs_three": int(needed == "3"),
                    "is_true": int(truth == "true"),
                    "is_negated": int(form == "negate"),
                    "words": sum(len(s.split()) for s in statements),
                    "conclusion_words": len(statements[3].split()),
                }
            )
    return pd.DataFrame(rows)


def _behaviour(events, participants, column):
    values = []
    for participant in participants:
        for run in RUNS:
            one_run = events[participant][run][column].astype(float).to_numpy()
            values.append(np.where(np.isnan(one_run), np.nanmean(one_run), one_run))
    return np.reshape(values, (len(participants), 72))


def reasoning():
    """The 70 problems the paper analyses, with each participant's responses and behaviour."""
    events = _load_pickle("events.pkl")
    participants = sorted(set(events) - EXCLUDED)
    kept = kept_rows()
    folder = REASONING_DIR / "fmri_data/preprocessed_data_glmsinglesep_newdrroi_topksep/top-10%"
    responses = {}
    for region, name in REGIONS.items():
        files = [folder / f"all_extracted_beta_{name}" / p / f"{p}.mat" for p in participants]
        stacked = np.stack([scipy.io.loadmat(file)["all_voxels"] for file in files])
        stacked = stacked[:, kept].astype(float)
        usable = ~np.isnan(stacked).any(axis=(0, 1))  # as published: a gap in anyone drops it
        responses[region] = list(stacked[:, :, usable])
    return ReasoningData(
        problems=_describe_problems().iloc[kept].reset_index(drop=True),
        participants=participants,
        accuracy=_behaviour(events, participants, "accuracy")[:, kept],
        response_time=_behaviour(events, participants, "response_time")[:, kept],
        responses=responses,
    )
