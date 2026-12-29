"""Does a short spell with an AI assistant change what people then do alone?

A reanalysis of three public randomised experiments (Liu et al., arXiv 2604.04721).
Part 1 estimates the effect person by person. Part 2 looks at who gets left out.
Part 3 runs every analysis on a fixed list and shows them all. Part 4 describes how
people used the assistant.

This is the version for you to finish. Six short functions in Part 1 are marked TODO;
everything else already works. Do them in order and run the tests after each one:

    NEURO_IMPL=starter uv run pytest projects/04-ai-and-learning -q -x

When all six are done, print the numbers and write your figures from the repository root:

    uv run python projects/04-ai-and-learning/starter/persistence_analysis.py

The dataset is not part of this repository. If it is missing, the command says how to
get it.
"""

import argparse
import json
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURE_DIR = PROJECT / "figures" / "starter"
DEFAULT_DATA_DIR = PROJECT.parents[1] / "data" / "persistence-trials" / "repo"
DATA_URL = "https://github.com/graliuce/ai_assistance_experiments"

SEED = 0
EXPERIMENTS = {1: "Exp 1: fractions", 2: "Exp 2: fractions", 3: "Exp 3: reading"}
HAS_PRETEST = (2, 3)
BLOCKS = ("pretest", "initial", "final")  # only "initial" has the assistant
OUTCOMES = {"solved": "Solve rate", "skipped": "Skip rate"}

# What the paper reports for the final block (arXiv 2604.04721, version 6, sections
# 2.2, 3.2 and 4.2), after its exclusions: Cohen's d with its 95% interval.
PAPER_D = {
    (1, "solved"): (-0.45, -0.69, -0.22),
    (2, "solved"): (-0.20, -0.36, -0.03),
    (3, "solved"): (-0.42, -0.73, -0.11),
    (1, "skipped"): (0.27, 0.04, 0.51),
    (2, "skipped"): (0.10, -0.07, 0.26),
    (3, "skipped"): (0.42, 0.11, 0.72),
}


# --------------------------------------------------------------------------------------
# Loading: one row per puzzle per person
# --------------------------------------------------------------------------------------


def missing_data_message(data_dir):
    return (
        f"Dataset not found in {data_dir}\n"
        "Clone it from the repository root with:\n\n"
        f"    git clone {DATA_URL} data/persistence-trials/repo\n\n"
        "It has no stated licence, so keep it in data/, which git ignores."
    )


def load_trials(data_dir=DEFAULT_DATA_DIR):
    """Read all three experiments into one table with one row per puzzle per person.

    Columns: experiment, participant, ai (1 = AI condition), block, solved, skipped, and
    messages (how many the person sent on that puzzle). The chat text itself is dropped.
    """
    tables = []
    for experiment in EXPERIMENTS:
        path = Path(data_dir) / "data" / f"exp{experiment}" / "experiment_data.json"
        if not path.exists():
            raise FileNotFoundError(missing_data_message(data_dir))
        records = json.loads(path.read_text(encoding="utf-8"))
        tables.append(
            pd.DataFrame(
                {
                    "experiment": experiment,
                    "participant": [f"{experiment}-{r['participant_id']}" for r in records],
                    "ai": [int(r["condition"] == "AI") for r in records],
                    "block": [r["puzzle_type"] for r in records],
                    "solved": [int(r["solved"]) for r in records],
                    "skipped": [int(r["skipped"]) for r in records],
                    "messages": [
                        sum(message["sender"] == "user" for message in r["chatlog"])
                        for r in records
                    ],
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


# --------------------------------------------------------------------------------------
# Part 1: one number per person, then compare the groups
# --------------------------------------------------------------------------------------


def participant_rates(trials, block, outcome):
    """Average one outcome over one block, separately for each person.

    `outcome` is "solved" or "skipped". Returns a DataFrame with one row per person and
    the columns experiment, participant, ai and rate.

    Example: someone who solved 2 of 3 final puzzles gets a rate of 0.667.
    """
    # ---------------------------------------------------------------------------------
    # TODO 1: return one row per person, holding their average on this outcome.
    #
    # Hint: keep only the rows whose "block" column equals `block`. Then group by the three
    # columns that identify a person and take the mean. `groupby(..., as_index=False)` keeps
    # them as ordinary columns, and `.rename(columns=...)` names the new one "rate".
    # ---------------------------------------------------------------------------------
    raise NotImplementedError(
        "TODO 1: write participant_rates() in starter/persistence_analysis.py"
    )


def mean_difference(treated, control):
    """Average of the AI group minus average of the control group.

    Example: mean_difference([0, 1], [1, 1]) is -0.5.
    """
    # ---------------------------------------------------------------------------------
    # TODO 2: return the raw effect.
    #
    # Hint: one line. The order matters: a negative number must mean the AI group is lower.
    # ---------------------------------------------------------------------------------
    raise NotImplementedError("TODO 2: write mean_difference() in starter/persistence_analysis.py")


def cohens_d(treated, control):
    """Difference in means divided by the pooled standard deviation.

    If nobody varies and the groups agree (for example, nobody skipped anything), the
    effect is 0 rather than 0 / 0.

    Example: cohens_d([2, 4], [1, 3]) is 1 / sqrt(2), about 0.71.
    """
    # ---------------------------------------------------------------------------------
    # TODO 3: return the difference in means in units of the typical spread.
    #
    # Hint: the pooled variance is a weighted average of the two sample variances, where each
    # group counts for its size minus one:
    #
    #     ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    #
    # Use np.var(..., ddof=1). The pooled SD is its square root. Return 0.0 early if the
    # means are equal.
    # ---------------------------------------------------------------------------------
    raise NotImplementedError("TODO 3: write cohens_d() in starter/persistence_analysis.py")


def bootstrap_interval(treated, control, statistic, n_resamples, rng, level=0.95):
    """Percentile bootstrap interval for `statistic(treated, control)`.

    Each resample draws people with replacement, separately within each group, keeping
    both group sizes fixed. Returns (low, high).
    """
    # ---------------------------------------------------------------------------------
    # TODO 4: return the middle `level` share of the resampled statistics.
    #
    # Hint: repeat n_resamples times: draw a new AI group and a new control group with
    # `rng.choice(group, size=len(group))`, which samples with replacement, and store
    # `statistic(new_treated, new_control)`. For a 95% interval, np.quantile at 0.025 and
    # 0.975 gives the two ends.
    # ---------------------------------------------------------------------------------
    raise NotImplementedError(
        "TODO 4: write bootstrap_interval() in starter/persistence_analysis.py"
    )


def permutation_differences(treated, control, n_permutations, rng):
    """Differences in means after shuffling who is labelled "AI", one per shuffle."""
    # ---------------------------------------------------------------------------------
    # TODO 5: return an array of n_permutations differences.
    #
    # Hint: if the assistant did nothing, the labels are arbitrary. Put everyone in one array
    # with np.concatenate. Each time, shuffle it with `rng.permutation`, call the first
    # len(treated) people "AI" and the rest "control", and take the mean_difference.
    # ---------------------------------------------------------------------------------
    raise NotImplementedError(
        "TODO 5: write permutation_differences() in starter/persistence_analysis.py"
    )


def permutation_p_value(observed, shuffled_differences):
    """Two-sided p-value: how often a shuffle gives a difference at least this large.

    The observed labelling counts as one of the possible shuffles, so the p-value is
    never exactly zero.

    Example: observed 0.5 and shuffles [0.5, -0.5, 0.1] give (1 + 2) / (1 + 3) = 0.75.
    """
    # ---------------------------------------------------------------------------------
    # TODO 6: return the share of labellings at least as extreme as the real one.
    #
    # Hint: compare absolute values, because a difference in either direction counts. Add 1 to
    # the count and 1 to the number of shuffles. Rates are thirds, so exact ties are common
    # and rounding can break them: use `>= abs(observed) - 1e-12`, not `>= abs(observed)`.
    # ---------------------------------------------------------------------------------
    raise NotImplementedError(
        "TODO 6: write permutation_p_value() in starter/persistence_analysis.py"
    )


# --------------------------------------------------------------------------------------
# Part 1: putting the pieces together
# --------------------------------------------------------------------------------------


def participant_table(trials):
    """One row per person: final-block rates, plus what is known about them earlier.

    pretest is missing (NaN) in experiment 1, which had no pretest. initial_solved is
    the number of initial-block puzzles solved, and share_helped the share of them on
    which the person sent the assistant at least one message.
    """
    table = participant_rates(trials, "final", "solved").rename(columns={"rate": "solved"})
    for name, block, outcome in (
        ("skipped", "final", "skipped"),
        ("pretest", "pretest", "solved"),
    ):
        rates = participant_rates(trials, block, outcome).set_index("participant")["rate"]
        table[name] = table["participant"].map(rates)
    initial = trials[trials["block"] == "initial"].groupby("participant")
    table["initial_solved"] = table["participant"].map(initial["solved"].sum())
    helped = initial["messages"].agg(lambda messages: (messages > 0).mean())
    table["share_helped"] = table["participant"].map(helped)
    return table


def split_groups(table, outcome):
    """Return (AI group, control group) as two arrays of one value per person."""
    return (
        table.loc[table["ai"] == 1, outcome].to_numpy(),
        table.loc[table["ai"] == 0, outcome].to_numpy(),
    )


def fresh_rng(*key):
    """A generator seeded by what it is for, so results do not depend on running order."""
    return np.random.default_rng([SEED, zlib.crc32(repr(key).encode())])


def summarise_effect(table, outcome, n_resamples, key=()):
    """Group means, raw difference, Cohen's d, both intervals and the permutation p."""
    treated, control = split_groups(table, outcome)
    difference = mean_difference(treated, control)
    rng = fresh_rng(outcome, *key)
    shuffled = permutation_differences(treated, control, n_resamples, rng)
    return {
        "n_ai": len(treated),
        "n_control": len(control),
        "mean_ai": np.mean(treated),
        "mean_control": np.mean(control),
        "difference": difference,
        "difference_interval": bootstrap_interval(
            treated, control, mean_difference, n_resamples, rng
        ),
        "d": cohens_d(treated, control),
        "d_interval": bootstrap_interval(treated, control, cohens_d, n_resamples, rng),
        "p": permutation_p_value(difference, shuffled),
    }


# --------------------------------------------------------------------------------------
# Part 2: who gets left out
# --------------------------------------------------------------------------------------


def passes_paper_rule(table):
    """The paper's performance-based exclusion rule for each experiment.

    Experiment 1 keeps people who solved at least 3 of the 12 *initial* puzzles, which the
    AI group did with help. Experiments 2 and 3 keep people who solved at least one
    *pretest* puzzle, before anyone had help. The paper also drops people who failed an
    attention check, but that check is not in the public data.
    """
    return np.where(table["experiment"] == 1, table["initial_solved"] >= 3, table["pretest"] > 0)


# --------------------------------------------------------------------------------------
# Part 3: a fixed list of analyses
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Analysis:
    label: str
    trial_level: bool = False
    pretest: bool = False
    paper_rule: bool = False


# Every analysis is run on every scope that can support it, for both outcomes, and every
# result is plotted. The main analysis is "people": everyone randomised, one value each.
# The list was drawn up after reading the paper, so it is not a preregistration.
ANALYSES = (
    Analysis("people"),
    Analysis("people, pretest-adjusted", pretest=True),
    Analysis("puzzles, clustered", trial_level=True),
    Analysis("puzzles, clustered, pretest-adjusted", trial_level=True, pretest=True),
    Analysis("people, paper's exclusions", paper_rule=True),
)
SCOPES = {
    "Exp 1": (1,),
    "Exp 2": (2,),
    "Exp 3": (3,),
    "Exps 2 + 3 pooled": (2, 3),
    "All three pooled": (1, 2, 3),
}


def design_matrix(data, pretest=False):
    """Columns: constant, ai, one offset per extra experiment and, if asked, pretest.

    The pretest is centred, and gets its own slope in each experiment, because three
    fraction problems and one reading question are not the same measurement.
    """
    columns = {"const": np.ones(len(data)), "ai": data["ai"].astype(float)}
    experiments = sorted(data["experiment"].unique())
    for experiment in experiments:
        here = (data["experiment"] == experiment).astype(float)
        if experiment != experiments[0]:
            columns[f"exp{experiment}"] = here
        if pretest:
            centred = data["pretest"] - data.loc[here == 1, "pretest"].mean()
            columns[f"pretest{experiment}"] = here * centred
    return pd.DataFrame(columns, index=data.index)


def people_effect(table, outcome, pretest=False):
    """Difference in rates from a regression with one row per person.

    Returns (estimate, low, high). With no pretest and one experiment this is exactly
    the difference in means. HC2 errors allow the groups to have unequal spread.
    """
    model = sm.OLS(table[outcome], design_matrix(table, pretest)).fit(cov_type="HC2")
    low, high = model.conf_int().loc["ai"]
    return model.params["ai"], low, high


def puzzle_effect(final_trials, outcome, pretest=False, clustered=True):
    """Difference in rates from a logistic regression with one row per puzzle.

    clustered=True computes standard errors that treat each *person* as the independent
    unit. clustered=False pretends every puzzle is independent, which is wrong here and
    is included only to show the damage. The coefficient is converted from log-odds to a
    difference in probability, averaged over everyone. Returns (estimate, low, high).
    """
    options = {}
    if clustered:
        people = pd.factorize(final_trials["participant"])[0]
        options = {"cov_type": "cluster", "cov_kwds": {"groups": people}}
    design = design_matrix(final_trials, pretest)
    model = sm.Logit(final_trials[outcome], design).fit(disp=0, **options)
    # dummy=True asks for P(outcome | AI) - P(outcome | control), not a slope.
    effect = model.get_margeff(dummy=True)
    low, high = effect.conf_int()[0]
    return effect.margeff[0], low, high


def final_block_trials(trials, table):
    """Final-block puzzles, with each person's pretest score attached."""
    final = trials[trials["block"] == "final"].copy()
    final["pretest"] = final["participant"].map(table.set_index("participant")["pretest"])
    return final


def run_variants(trials):
    """Run every analysis on every scope for both outcomes. One row per result."""
    table = participant_table(trials)
    final = final_block_trials(trials, table)
    rows = []
    for outcome in OUTCOMES:
        for scope, experiments in SCOPES.items():
            for analysis in ANALYSES:
                if analysis.pretest and not set(experiments) <= set(HAS_PRETEST):
                    continue
                data = final if analysis.trial_level else table
                data = data[data["experiment"].isin(experiments)]
                if analysis.paper_rule:
                    data = data[passes_paper_rule(data)]
                estimator = puzzle_effect if analysis.trial_level else people_effect
                estimate, low, high = estimator(data, outcome, analysis.pretest)
                rows.append(
                    {
                        "outcome": outcome,
                        "scope": scope,
                        "analysis": analysis.label,
                        "people": data["participant"].nunique(),
                        "estimate": estimate,
                        "low": low,
                        "high": high,
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Part 4: how people used the assistant
# --------------------------------------------------------------------------------------


USE_GROUPS = ("none", "some", "every one")


def use_group(share_helped):
    """Sort people by the share of initial puzzles on which they messaged the assistant."""
    return np.select([share_helped == 0, share_helped < 1], USE_GROUPS[:2], USE_GROUPS[2])


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
CONDITIONS = ((1, "AI", BLUE), (0, "control", ORANGE))

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 10.5,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
    }
)


def save_figure(fig, path):
    fig.savefig(path, dpi=130)
    plt.close(fig)


def mean_and_margin(values):
    """Mean of one value per person, and the half-width of its 95% interval."""
    values = np.asarray(values)
    return values.mean(), 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def plot_blocks(trials, path):
    """Solve and skip rates in each block, for each condition and experiment."""
    fig, axes = plt.subplots(
        2, 3, figsize=(9, 5.6), sharex=True, sharey="row", layout="constrained"
    )
    for row, (outcome, outcome_label) in enumerate(OUTCOMES.items()):
        for ax, (experiment, title) in zip(axes[row], EXPERIMENTS.items()):
            here = trials[trials["experiment"] == experiment]
            ax.axvspan(0.6, 1.4, color=GRID, alpha=0.5, lw=0, zorder=0)
            for ai, label, color in CONDITIONS:
                blocks = [b for b in BLOCKS if (here["block"] == b).any()]
                points = []
                for block in blocks:
                    rates = participant_rates(here, block, outcome)
                    points.append(mean_and_margin(rates.loc[rates["ai"] == ai, "rate"]))
                means, margins = np.transpose(points)
                x = np.array([BLOCKS.index(b) for b in blocks]) + (0.05 if ai else -0.05)
                ax.errorbar(x, means, margins, color=color, marker="o", ms=5, lw=2, label=label)
            if row == 0:
                ax.set_title(title)
            ax.set_xticks(
                range(3), ["pretest\n(alone)", "initial\n(AI group\nhas help)", "final\n(alone)"]
            )
            ax.set_xlim(-0.4, 2.4)
        axes[row, 0].set_ylabel(outcome_label)
        axes[row, 0].set_ylim(0, 1 if outcome == "solved" else 0.3)
    axes[0, 0].text(0, 0.08, "no pretest", color=MUTED, ha="center", fontsize=9)
    axes[0, 0].legend(loc="lower right", fontsize=9)
    save_figure(fig, path)


def plot_permutation(table, n_permutations, path):
    """What chance alone produces, against the observed difference in solve rate."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharex=True, layout="constrained")
    for ax, (experiment, title) in zip(axes, EXPERIMENTS.items()):
        treated, control = split_groups(table[table["experiment"] == experiment], "solved")
        observed = mean_difference(treated, control)
        # Same seed and first use as in summarise_effect, so the p-values agree.
        rng = fresh_rng("solved", experiment, "everyone")
        shuffled = permutation_differences(treated, control, n_permutations, rng)
        p_value = permutation_p_value(observed, shuffled)
        # Swapping two people moves the difference in fixed steps. Bars that are a whole
        # number of steps wide avoid a ragged outline that would mean nothing.
        step = 100 * (1 / len(treated) + 1 / len(control)) / 3
        width = step * max(1, round(1 / step))
        edges = 100 * observed + width * (np.arange(-60, 61) + 0.5)
        ax.hist(100 * shuffled, bins=edges, color="#c8c8c8", edgecolor="white")
        ax.set_xlim(-20, 20)
        ax.axvline(100 * observed, color=BLUE, lw=2)
        ax.set_title(f"{title}\nobserved {100 * observed:+.1f} points, p = {p_value:.3f}")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[1].set_xlabel("Difference in final solve rate, AI minus control (percentage points)")
    save_figure(fig, path)


def plot_against_paper(effects, path):
    """Cohen's d: everyone, the paper's exclusion rule, and what the paper reports."""
    series = (("everyone", BLUE, "o"), ("paper's rule", ORANGE, "s"), ("paper reports", INK, "D"))
    labels = (
        "ours, everyone in the public data",
        "ours, paper's exclusion rule",
        "reported in the paper",
    )
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, (outcome, outcome_label) in zip(axes, OUTCOMES.items()):
        ax.axvline(0, color=MUTED, lw=1, ls=":", zorder=0)
        for offset, (name, color, marker), label in zip((-0.22, 0, 0.22), series, labels):
            for experiment in EXPERIMENTS:
                if name == "paper reports":
                    d, low, high = PAPER_D[experiment, outcome]
                else:
                    effect = effects[experiment, outcome, name]
                    d, (low, high) = effect["d"], effect["d_interval"]
                y = experiment + offset
                ax.plot([low, high], [y, y], color=color, lw=2)
                ax.plot(d, y, marker, color=color, ms=7, label=label if experiment == 1 else None)
        worse = (
            "left of zero: AI group worse"
            if outcome == "solved"
            else "right of zero: AI group skips more"
        )
        ax.set_title(f"Final {outcome_label.lower()} ({worse})")
        ax.set_xlabel("Cohen's d, AI minus control, with 95% interval")
    axes[0].set_yticks(list(EXPERIMENTS), EXPERIMENTS.values())
    axes[0].set_ylim(3.6, 0.4)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9
    )
    save_figure(fig, path)


def plot_exclusions(table, n_resamples, path):
    """How an exclusion rule applied during the AI block changes the answer."""
    first = table[table["experiment"] == 1]
    second = table[table["experiment"] == 2]
    thresholds = range(7)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    for ai, label, color in CONDITIONS:
        solved = first.loc[first["ai"] == ai, "initial_solved"]
        dropped = [100 * (solved < k).mean() for k in thresholds]
        left.plot(thresholds, dropped, "o-", color=color, lw=2, label=label)
    left.axvline(3, color=MUTED, lw=1, ls=":", zorder=0)
    left.text(3.1, 47, "paper's rule", color=MUTED, fontsize=9)
    left.set_title("Exp 1: who a rule on the AI block removes")
    left.set_xlabel("Initial puzzles a person must solve to be kept")
    left.set_ylabel("People removed (%)")
    left.set_ylim(-2, 50)
    left.legend(loc="upper left", fontsize=9)

    # (vertical position, label, people kept, colour by what the rule looks at)
    rows = [(0, "Exp 1: everyone", first, BLUE)]
    for k in thresholds[1:]:
        label = f"Exp 1: solved {k}+ initial" + (" (paper)" if k == 3 else "")
        rows.append((k, label, first[first["initial_solved"] >= k], ORANGE))
    rows += [
        (8, "Exp 2: everyone", second, BLUE),
        (9, "Exp 2: solved 1+ pretest (paper)", second[second["pretest"] > 0], AQUA),
        (10, "Exp 2: solved 3+ initial", second[second["initial_solved"] >= 3], ORANGE),
    ]
    right.axvline(0, color=MUTED, lw=1, ls=":", zorder=0)
    for y, label, kept, color in rows:
        groups = split_groups(kept, "solved")
        rng = fresh_rng("exclusion", label)
        low, high = bootstrap_interval(*groups, cohens_d, n_resamples, rng)
        right.plot([low, high], [y, y], color=color, lw=2)
        right.plot(cohens_d(*groups), y, "o", color=color, ms=7)
    right.set_yticks([y for y, *_ in rows], [label for _, label, *_ in rows])
    right.invert_yaxis()
    right.set_title("The effect each rule produces")
    right.set_xlabel("Final solve rate, Cohen's d with 95% interval")
    save_figure(fig, path)


def plot_variants(variants, path):
    """Every analysis on the list, for both outcomes."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 7), sharey=True, layout="constrained")
    colors = {
        a.label: ORANGE if a.paper_rule else AQUA if a.trial_level else BLUE for a in ANALYSES
    }
    for ax, (outcome, outcome_label) in zip(axes, OUTCOMES.items()):
        rows = variants[variants["outcome"] == outcome].reset_index(drop=True)
        gaps = (rows["scope"] != rows["scope"].shift()).cumsum()
        y = rows.index + 1.3 * gaps
        ax.axvline(0, color=MUTED, lw=1, ls=":", zorder=0)
        for position, row in zip(y, rows.itertuples()):
            color = colors[row.analysis]
            ax.plot([100 * row.low, 100 * row.high], [position] * 2, color=color, lw=2)
            ax.plot(100 * row.estimate, position, "o", color=color, ms=6)
        ax.set_title(f"Final {outcome_label.lower()}")
    fig.supxlabel("AI minus control (percentage points), 95% interval", color=MUTED, fontsize=10)
    first_rows = rows.groupby("scope", sort=False).head(1)
    for index, row in first_rows.iterrows():
        axes[0].text(
            -0.02,
            y[index] - 0.95,
            f"{row['scope']}",
            transform=axes[0].get_yaxis_transform(),
            ha="right",
            va="center",
            fontweight="bold",
            fontsize=9.5,
        )
    axes[0].set_yticks(y, [f"{r.analysis} (n = {r.people})" for r in rows.itertuples()], fontsize=9)
    axes[0].set_ylim(y.max() + 0.8, y.min() - 1.6)
    save_figure(fig, path)


def plot_assistant_use(table, path):
    """Within the AI group only: how much people used it, and how each group then did."""
    fig, axes = plt.subplots(2, 3, figsize=(9, 5.6), sharey="row", layout="constrained")
    for column, (experiment, title) in enumerate(EXPERIMENTS.items()):
        here = table[table["experiment"] == experiment]
        ai_group = here[here["ai"] == 1]
        top, bottom = axes[:, column]
        counts, edges = np.histogram(ai_group["share_helped"], bins=np.linspace(0, 1, 7))
        top.bar(100 * edges[:-1], 100 * counts / len(ai_group), width=15, align="edge", color=BLUE)
        top.set_title(title)
        top.set_xlabel("Initial puzzles with a message (%)")

        groups = use_group(ai_group["share_helped"])
        measures = [("solved", "final", BLUE, "o", 0.08)]
        if experiment in HAS_PRETEST:
            measures.append(("pretest", "pretest", MUTED, "s", -0.08))
        for measure, label, color, marker, offset in measures:
            for x, group in enumerate(USE_GROUPS):
                mean, margin = mean_and_margin(ai_group.loc[groups == group, measure])
                bottom.errorbar(
                    x + offset,
                    mean,
                    margin,
                    color=color,
                    marker=marker,
                    ms=6,
                    lw=1.8,
                    label=label if x == 0 else None,
                )
        control_mean = here.loc[here["ai"] == 0, "solved"].mean()
        bottom.axhline(
            control_mean, color=ORANGE, lw=1.5, ls="--", zorder=0, label="control, final"
        )
        sizes = [(groups == group).sum() for group in USE_GROUPS]
        bottom.set_xticks(range(3), [f"{g}\n(n = {n})" for g, n in zip(USE_GROUPS, sizes)])
        bottom.set_xlim(-0.5, 2.5)
        bottom.set_xlabel("Initial puzzles with a message")
    axes[0, 0].set_ylabel("Share of the AI group (%)")
    axes[1, 0].set_ylabel("Solve rate, working alone")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 1].legend(loc="lower left", fontsize=8.5)
    save_figure(fig, path)


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def all_effects(table, n_resamples):
    """Effects for each experiment and outcome, with and without the paper's rule."""
    effects = {}
    for name, people in (("everyone", table), ("paper's rule", table[passes_paper_rule(table)])):
        for experiment in EXPERIMENTS:
            here = people[people["experiment"] == experiment]
            for outcome in OUTCOMES:
                effects[experiment, outcome, name] = summarise_effect(
                    here, outcome, n_resamples, key=(experiment, name)
                )
    return effects


def print_effects(effects):
    print("Final block, AI minus control (difference in points; 95% bootstrap intervals)")
    for (experiment, outcome, name), e in effects.items():
        low, high = (100 * bound for bound in e["difference_interval"])
        d_low, d_high = e["d_interval"]
        print(
            f"  exp {experiment} {outcome:7s} {name:12s} n {e['n_ai']}/{e['n_control']}"
            f"  {100 * e['mean_ai']:5.1f}% vs {100 * e['mean_control']:5.1f}%"
            f"  diff {100 * e['difference']:+5.1f} [{low:+.1f}, {high:+.1f}]"
            f"  d {e['d']:+.2f} [{d_low:+.2f}, {d_high:+.2f}]  p {e['p']:.4f}"
        )


def print_clustering(trials, table):
    print("Interval width at puzzle level: treating puzzles as independent vs clustering by person")
    final = final_block_trials(trials, table)
    for experiment in EXPERIMENTS:
        here = final[final["experiment"] == experiment]
        for outcome in OUTCOMES:
            naive, clustered = (
                100 * (high - low)
                for _, low, high in (
                    puzzle_effect(here, outcome, clustered=c) for c in (False, True)
                )
            )
            print(
                f"  exp {experiment} {outcome:7s} {naive:4.1f} vs {clustered:4.1f} points"
                f"  (x{clustered / naive:.2f})"
            )


def print_variants(variants):
    print("Every analysis on the list (percentage points)")
    for row in variants.itertuples():
        print(
            f"  {row.outcome:7s} {row.scope:17s} {row.analysis:37s} n {row.people:4d}"
            f"  {100 * row.estimate:+5.1f} [{100 * row.low:+5.1f}, {100 * row.high:+5.1f}]"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reanalyse the trials and write the figures.")
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGURE_DIR, help="figure folder")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR, help="cloned dataset")
    parser.add_argument("--resamples", type=int, default=5000, help="shuffles and resamples")
    args = parser.parse_args(argv)

    try:
        trials = load_trials(args.data)
    except FileNotFoundError as error:
        sys.exit(str(error))
    table = participant_table(trials)
    effects = all_effects(table, args.resamples)
    variants = run_variants(trials)
    print_effects(effects)
    print_clustering(trials, table)
    print_variants(variants)

    args.out.mkdir(parents=True, exist_ok=True)
    plot_blocks(trials, args.out / "01_solve_and_skip_by_block.png")
    plot_permutation(table, args.resamples, args.out / "02_permutation_test.png")
    plot_against_paper(effects, args.out / "03_effects_vs_paper.png")
    plot_exclusions(table, args.resamples, args.out / "04_exclusion_rules.png")
    plot_variants(variants, args.out / "05_all_analyses.png")
    plot_assistant_use(table, args.out / "06_assistant_use.png")
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
