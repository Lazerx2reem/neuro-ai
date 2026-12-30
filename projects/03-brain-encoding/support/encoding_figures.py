"""Draw every figure of the project from the saved tables, and print the numbers behind them.

    uv run python projects/03-brain-encoding/support/encoding_figures.py

Takes under a minute: no language model and no brain data. Figure 1 runs *your* functions on
made-up data, and figure 7 uses your `choose_layer_from_others`. The rest are drawn from
`tables/`. With NEURO_IMPL=starter the figures go to `figures/starter/`.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = os.environ.get("NEURO_IMPL", "solution")
sys.path.insert(0, str(PROJECT / IMPLEMENTATION))

import brain_encoding as be

FIGURE_DIR = PROJECT / "figures" / ("starter" if IMPLEMENTATION == "starter" else "")
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"

UNITS = "trained, localised units"
UNTRAINED = [f"untrained {s}, localised units" for s in range(3)]
REGION_NAMES = {"deduction": "Deduction", "language": "Language", "demand": "Multiple demand"}
REGION_COLOURS = {"deduction": BLUE, "language": ORANGE, "demand": AQUA}

# Published values for Qwen2-1.5B: the paper's source data for Figure 2 (median, MAD).
PUBLISHED = {
    ("deduction", "published"): (0.209, 0.039),
    ("deduction", "syllogism, published"): (0.077, 0.071),
    ("deduction", "transitive, published"): (0.068, 0.027),
    ("language", "published"): (0.159, 0.027),
    ("language", "syllogism, published"): (0.047, 0.027),
    ("language", "transitive, published"): (0.088, 0.039),
    ("demand", "published"): (0.192, 0.049),
    ("demand", "syllogism, published"): (0.043, 0.021),
    ("demand", "transitive, published"): (0.043, 0.024),
}
SENTENCE_CEILING = 0.56  # published, for the language network averaged over five people
SENTENCE_PUBLISHED = 0.38  # published cross-validated score, layer 22


# --------------------------------------------------------------------------------------
# Tables and small statistics
# --------------------------------------------------------------------------------------


class Tables:
    """The saved scores, with short ways to look them up."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.scores = self.read("part_b_scores")
        self.layers = self.read("part_b_layers")
        self.null = self.read("part_b_null")

    def read(self, name):
        path = self.folder / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Create it with support/run_analyses.py.")
        return pd.read_csv(path)

    def people(self, region, analysis, features):
        """One score per participant. A list of features is averaged first."""
        features = [features] if isinstance(features, str) else features
        chosen = self.scores.query(
            "region == @region and analysis == @analysis and features in @features"
        )
        return chosen.groupby("participant")["score"].mean().to_numpy()

    def by_layer(self, region, analysis, features):
        """(participants, layers)."""
        chosen = self.layers.query(
            "region == @region and analysis == @analysis and features == @features"
        ).sort_values("layer")
        return chosen.filter(like="sub-").to_numpy().T

    def shuffles(self, region, analysis, shuffle="within runs"):
        """(real scores, shuffled scores), each with columns `localised` and `best_layer`."""
        chosen = self.null.query(
            "region == @region and analysis == @analysis and shuffle == @shuffle"
        )
        return chosen[chosen["draw"] == 0].iloc[0], chosen[chosen["draw"] > 0]


def median_interval(values, seed=0):
    """Median, and a 95% bootstrap interval from resampling participants."""
    draws = np.random.default_rng(seed).choice(values, size=(5000, len(values)))
    low, high = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
    return np.median(values), low, high


def describe(values):
    middle, low, high = median_interval(values)
    positive = int(np.sum(values > 0))
    return f"{middle:+.3f} [{low:+.3f}, {high:+.3f}], {positive}/{len(values)} above 0"


def signed_rank_p(values):
    return wilcoxon(values).pvalue if np.any(values != 0) else 1.0


# --------------------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------------------


def use_house_style():
    plt.rcParams.update(
        {
            "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID, "axes.titlesize": 10.5, "axes.titlelocation": "left",
            "axes.spines.top": False, "axes.spines.right": False,
            "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
        }
    )


def save_figure(figure, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / name, dpi=130)
    plt.close(figure)
    print(f"wrote {folder / name}")


def draw_people(ax, rows, colours):
    """One row per entry of `rows` (label -> participants' scores): dots and a median bar."""
    jitter = np.random.default_rng(0).uniform(-0.16, 0.16, 100)
    for y, (values, colour) in enumerate(zip(rows.values(), colours)):
        ax.scatter(values, y + jitter[: len(values)], s=20, color=colour, alpha=0.55, lw=0)
        ax.plot([np.median(values)] * 2, [y - 0.32, y + 0.32], color=INK, lw=2)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------------------
# Figure 1: the method on made-up data
# --------------------------------------------------------------------------------------


def demo_signal(rng):
    """Forty voxels that follow the features to different degrees, and forty that do not."""
    sources = rng.normal(size=(100, 5))
    features = sources @ rng.normal(size=(5, 300)) + rng.normal(size=(100, 300))
    signal = sources @ rng.normal(size=(5, 40)) / np.sqrt(5)
    folds = be.shuffled_folds(np.zeros(100))
    linked = be.cross_validated_scores(features, signal + rng.normal(size=(100, 40)), folds)
    return linked, be.cross_validated_scores(features, rng.normal(size=(100, 40)), folds)


def demo_leakage(rng):
    """Ten sessions with their own offsets and nothing general to learn."""
    session = np.repeat(np.arange(10), 10)
    features = rng.normal(size=(10, 50))[session] + 0.3 * rng.normal(size=(100, 50))
    responses = rng.normal(size=(10, 40))[session] + rng.normal(size=(100, 40))
    shuffled = be.shuffled_folds(np.zeros(100))
    whole = be.leave_one_group_out(session)
    return [be.cross_validated_scores(features, responses, folds) for folds in (shuffled, whole)]


def demo_best_layer(rng, n_layers=40, n_shuffles=60):
    """Forty layers of pure noise: every layer's score, and the best score after shuffling."""
    layers, responses = rng.normal(size=(n_layers, 60, 30)), rng.normal(size=(60, 15))
    folds = be.shuffled_folds(np.zeros(60))

    def scores(order):
        return [
            np.median(be.cross_validated_scores(x, responses[order], folds, (10.0, 1000.0)))
            for x in layers
        ]

    real = scores(np.arange(60))
    return real, [max(scores(be.shuffle_within(np.zeros(60), rng))) for _ in range(n_shuffles)]


def figure_method(folder):
    rng = np.random.default_rng(4)
    linked, unlinked = demo_signal(rng)
    shuffled, whole = demo_leakage(rng)
    real, best_shuffled = demo_best_layer(rng)
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), layout="constrained")
    draw_people(axes[0], {"Follow the\nfeatures": linked, "Unrelated": unlinked}, [BLUE, ORANGE])
    axes[0].set_title("Scoring finds a planted signal")
    axes[0].set_xlabel("held-out r, one dot per voxel")
    draw_people(
        axes[1],
        {"Shuffled\nfolds": shuffled, "Whole sessions\nheld out": whole},
        [BLUE, ORANGE],
    )
    axes[1].set_title("Shuffled folds reward noise")
    axes[1].set_xlabel("held-out r, one dot per voxel")
    draw_people(
        axes[2],
        {
            "All 40 layers\nof noise": np.array(real),
            "Best layer,\nshuffled": np.array(best_shuffled),
        },
        [BLUE, ORANGE],
    )
    axes[2].plot(max(real), 0, "o", ms=9, mfc="none", mec=INK, mew=1.5)
    axes[2].annotate("the best one", (max(real), 0), (0, 12), textcoords="offset points",
                     ha="center", fontsize=9, color=INK)
    axes[2].set_title("Best of 40 noise layers")
    axes[2].set_xlabel("median held-out r")
    save_figure(figure, folder, "01_method_on_made_up_data.png")
    print(f"  planted {np.median(linked):.2f}, unrelated {np.median(unlinked):.2f}; shuffled folds"
          f" {np.median(shuffled):.2f}, whole sessions {np.median(whole):.2f}; best noise layer"
          f" {max(real):.3f}, p = {be.permutation_p_value(max(real), best_shuffled):.2f}")


# --------------------------------------------------------------------------------------
# Figure 2: sentences and the language network
# --------------------------------------------------------------------------------------


def figure_sentences(tables, folder):
    layers = tables.read("part_a_layers")
    baselines = tables.read("part_a_baselines").set_index("features")["score"]
    null = tables.read("part_a_null")
    trained = layers[layers["model"] == "gpt2-xl"].set_index("layer")
    untrained = layers[layers["model"] == "gpt2-xl_untrained"].set_index("layer")

    figure, (left, right) = plt.subplots(
        1, 2, figsize=(10.5, 3.9), layout="constrained", width_ratios=[1.25, 1]
    )
    for table, colour, name in ((trained, BLUE, "Trained"), (untrained, ORANGE, "Untrained")):
        left.plot(table.index, table["score"], color=colour, lw=2, label=name)
    left.axhline(SENTENCE_CEILING, color=INK, lw=1, ls="--")
    left.text(48, SENTENCE_CEILING + 0.01, "noise ceiling (published)", ha="right", fontsize=9)
    left.plot(22, SENTENCE_PUBLISHED, "D", ms=8, mfc="white", mec=INK, mew=1.4,
              label="Published score")
    left.axhline(baselines["all three descriptors"], color=AQUA, lw=2, label="Three descriptors")
    left.set(ylim=(-0.05, 0.62), xlabel="GPT2-XL layer (0 is the embedding)", ylabel="held-out r")
    left.set_title("Score by layer")
    left.grid(axis="y", color=GRID, lw=0.7)
    left.legend(loc="lower center", ncols=2, fontsize=9)

    best, best_untrained = trained["score"].idxmax(), untrained["score"].idxmax()
    bars = {
        "Words": baselines["words"],
        "Characters": baselines["characters"],
        "Surprisal": baselines["surprisal"],
        "All three": baselines["all three descriptors"],
        f"Untrained, layer {best_untrained}": untrained["score"].max(),
        f"Trained, layer {best}": trained["score"].max(),
        "Trained, plus all three": trained["with_descriptors"].max(),
    }
    colours = [AQUA] * 4 + [ORANGE, BLUE, BLUE]
    right.barh(list(bars), list(bars.values()), color=colours, height=0.62)
    for y, value in enumerate(bars.values()):
        right.text(max(value, 0) + 0.008, y, f"{value:.2f}", va="center", fontsize=9)
    right.axvline(0, color=MUTED, lw=0.8)
    right.invert_yaxis()
    right.tick_params(axis="y", length=0, labelcolor=INK)
    right.set(xlim=(-0.06, 0.47), xlabel="held-out r")
    right.set_title("Do we need the model?")
    save_figure(figure, folder, "02_sentences.png")

    print(baselines.round(3).to_string())
    print(f"  best trained layer {best}: {trained['score'].max():.3f}; beyond descriptors "
          f"{trained['added'].max():.3f}; layer 22 {trained['score'][22]:.3f}, beyond descriptors "
          f"{trained['added'][22]:.3f}, with them {trained['with_descriptors'][22]:.3f}")
    print(f"  untrained best {untrained['score'].max():.3f} (layer {best_untrained}), beyond "
          f"descriptors at most {untrained['added'].max():.3f}")
    print(f"  shuffled sentences: layer 22 95th percentile {null['layer_22'].quantile(0.95):.3f}, "
          f"best layer {null['best_of_all_layers'].quantile(0.95):.3f}")


# --------------------------------------------------------------------------------------
# Figure 3: the published reasoning pipeline
# --------------------------------------------------------------------------------------

QUESTION_SETS = {
    "published": "All 70 problems",
    "syllogism, published": "Syllogisms only (36)",
    "transitive, published": "Transitive only (34)",
}


def figure_reproduction(tables, folder):
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True, layout="constrained")
    for ax, (analysis, title) in zip(axes, QUESTION_SETS.items()):
        trained = np.median(tables.by_layer("deduction", analysis, "trained"), axis=0)
        seeds = [np.median(tables.by_layer("deduction", analysis, f"untrained {s}"), axis=0)
                 for s in range(3)]
        for start in (0, 28):  # attention outputs, then block outputs
            part = slice(start, start + 28)
            x = np.arange(56)[part]
            ax.plot(x, trained[part], color=BLUE, lw=2, label="Trained" if start == 0 else None)
            for i, seed in enumerate(seeds):
                label = "Untrained (3 seeds)" if start == i == 0 else None
                ax.plot(x, seed[part], color=ORANGE, lw=1, alpha=0.8, label=label)
        published, spread = PUBLISHED["deduction", analysis]
        ours = np.median(tables.people("deduction", analysis, UNITS))
        ax.errorbar(61, published, yerr=spread, fmt="D", ms=8, mfc="white", mec=INK, ecolor=MUTED,
                    label="Published, localised units")
        ax.plot(61, ours, "o", ms=4, color=BLUE, zorder=5, label="Ours, localised units")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(
            [14, 42, 61], ["attention\nlayers 1–28", "block\nlayers 1–28", "localised"]
        )
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_title(title)
        print(f"  {title}: ours {ours:.3f}, published {published:.3f}; best layer "
              f"{trained.argmax()} at {trained.max():.3f}")
    axes[0].set_ylabel("held-out r, median participant")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=9)
    save_figure(figure, folder, "03_published_pipeline.png")


# --------------------------------------------------------------------------------------
# Figure 4: do we need the language model?
# --------------------------------------------------------------------------------------

FEATURE_ROWS = {
    "Trained model": (UNITS, BLUE),
    "Untrained model": (UNTRAINED, ORANGE),
    "Random numbers": ("random features", MUTED),
    "Neighbours in time": ("neighbours in time", AQUA),
    "Task type (1 bit)": ("task type", AQUA),
    "Problem subtype": ("problem subtype", AQUA),
    "Number of words": ("number of words", AQUA),
    "“Not” in conclusion": ("conclusion contains a negation", AQUA),
    "All descriptors": ("all descriptors", AQUA),
    "Own accuracy and speed": ("own accuracy and response time", AQUA),
    "Other people's brains": ("other participants' brains", INK),
}


def figure_baselines(tables, folder):
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 4.3), sharey=True, layout="constrained")
    columns = {"pooled": "All problems", "syllogism, 5 folds": "Syllogisms only",
               "transitive, 5 folds": "Transitive only"}
    for ax, (analysis, title) in zip(axes, columns.items()):
        rows = {n: tables.people("deduction", analysis, f) for n, (f, _) in FEATURE_ROWS.items()}
        draw_people(ax, rows, [c for _, c in FEATURE_ROWS.values()])
        ax.set_title(title)
        ax.set_xlabel("held-out r, one dot per participant")
        print(f"  {title}")
        for name, values in rows.items():
            gap = rows["Trained model"] - values
            print(f"    {name:24s} {describe(values)}; trained minus this {describe(gap)}, "
                  f"p = {signed_rank_p(gap):.3f}")
    save_figure(figure, folder, "04_do_we_need_the_model.png")


# --------------------------------------------------------------------------------------
# Figure 5: splits
# --------------------------------------------------------------------------------------

WITHIN_ONE_TASK = {
    "5 shuffled folds": "5 folds",
    "2 shuffled folds": "2 folds",
    "Whole run held out": "leave one run out",
    "5 folds, beyond wording": "beyond wording",
    "5 folds, beyond descriptors": "beyond descriptors",
    "Whole run, beyond descriptors": "leave one run out, beyond descriptors",
}
SPLIT_PANELS = {
    "All problems": {
        "5 shuffled folds": "pooled",
        "Task mean removed": "pooled, within type",
        "Beyond task type": "pooled, beyond task type",
        "Beyond wording": "pooled, beyond wording",
        "Beyond descriptors": "pooled, beyond descriptors",
        "Whole run held out": "leave one run out",
        "Other task held out": "train on one task, test on the other",
    },
    "Syllogisms only": {n: f"syllogism, {a}" for n, a in WITHIN_ONE_TASK.items()},
    "Transitive only": {n: f"transitive, {a}" for n, a in WITHIN_ONE_TASK.items()},
}


def figure_splits(tables, folder):
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True, layout="constrained")
    for ax, (title, analyses) in zip(axes, SPLIT_PANELS.items()):
        rows = {n: tables.people("deduction", a, UNITS) for n, a in analyses.items()}
        draw_people(ax, rows, [BLUE] * len(rows))
        ax.set_title(title)
        ax.set_xlabel("held-out r")
        print(f"  {title}")
        for name, values in rows.items():
            untrained = tables.people("deduction", analyses[name], UNTRAINED)
            print(f"    {name:32s} {describe(values)}, p = {signed_rank_p(values):.3f}; "
                  f"untrained {np.median(untrained):+.3f}")
    save_figure(figure, folder, "05_splits.png")


# --------------------------------------------------------------------------------------
# Figure 6: time in the scanner
# --------------------------------------------------------------------------------------


def figure_time(tables, folder):
    lags = tables.read("part_b_lags").query("region == 'deduction'")
    dropped = tables.read("part_b_neighbours").query("region == 'deduction' and features == @UNITS")
    runs = tables.read("part_b_runs").query("region == 'deduction'")
    figure, (left, right, last) = plt.subplots(1, 3, figsize=(12, 3.3), layout="constrained")
    for _, one in lags.groupby("participant"):
        left.plot(one["lag"], one["r"], color=BLUE, lw=0.8, alpha=0.35)
    middle = lags.groupby("lag")["r"].median()
    left.plot(middle.index, middle, color=BLUE, lw=2.5)
    left.axhline(0, color=MUTED, lw=0.8)
    left.axhline(-1 / 16.5, color=MUTED, lw=1, ls="--")
    left.text(10, -1 / 16.5 - 0.012, "unrelated trials", ha="right", va="top", fontsize=9)
    left.set(xlabel="trials apart in the same run", ylabel="r between response patterns",
             ylim=(-0.3, 0.3))
    left.set_title("Are neighbouring trials alike?")
    left.grid(axis="y", color=GRID, lw=0.7)

    rows = {}
    for reading, name in (("plain", "All problems"), ("within", "Task mean removed")):
        for version in ("neighbours dropped", "random trials dropped"):
            chosen = dropped.query("reading == @reading and version == @version")
            rows[f"{name},\n{version}"] = chosen["score"].to_numpy()
    draw_people(right, rows, [BLUE, ORANGE] * 2)
    right.set_xlabel("held-out r, one dot per participant")
    right.set_title("Does dropping them from training hurt?")

    pairs = {
        name: runs[runs["same_task"] == same].groupby("participant")["score"].mean().to_numpy()
        for name, same in (("Two runs,\nsame task", True), ("Two runs,\ndifferent tasks", False))
    }
    draw_people(last, pairs, [AQUA, BLUE])
    last.set_xlabel("held-out r, one dot per participant")
    last.set_title("Can responses tell two runs apart?")
    save_figure(figure, folder, "06_time_in_the_scanner.png")
    print("  r by lag:", middle.round(3).to_dict())
    for name, values in (rows | pairs).items():
        print(f"  {name!r}: {describe(values)}")


# --------------------------------------------------------------------------------------
# Figure 7: choosing a layer, and what chance looks like
# --------------------------------------------------------------------------------------

NULL_ROWS = {
    "All problems": "published",
    "All, beyond task type": "pooled, beyond task type",
    "All, run held out": "leave one run out",
    "Syllogisms": "syllogism, published",
    "Syllogisms, run held out": "syllogism, leave one run out",
    "Syllogisms, beyond wording": "syllogism, beyond wording",
    "Syllogisms, beyond descriptors": "syllogism, beyond descriptors",
    "Transitive": "transitive, published",
    "Transitive, run held out": "transitive, leave one run out",
    "Transitive, beyond wording": "transitive, beyond wording",
    "Transitive, beyond descriptors": "transitive, beyond descriptors",
}


def layer_rules(tables, region, analysis):
    """Participants' scores under four ways to pick one of the 56 layers."""
    scores = tables.by_layer(region, analysis, "trained")
    people = np.arange(len(scores))
    return {
        "Each person's best": scores.max(axis=1),
        "Best for the group": scores[:, np.median(scores, axis=0).argmax()],
        "Best for the others": scores[people, be.choose_layer_from_others(scores)],
        "Chosen in training folds": tables.people(
            region, analysis, "trained, layer chosen inside training folds"),
        "Localised units": tables.people(region, analysis, UNITS),
    }


def figure_layers_and_chance(tables, folder):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    print("  layer choice")
    rows = layer_rules(tables, "deduction", "syllogism, published")
    for analysis, title in QUESTION_SETS.items():
        for name, values in layer_rules(tables, "deduction", analysis).items():
            print(f"    {title:24s} {name:26s} {describe(values)}")
    draw_people(axes[0], rows, [RED, RED, BLUE, BLUE, BLUE])
    axes[0].set_title("Syllogisms: five ways to choose")
    axes[0].set_xlabel("held-out r, one dot per participant")

    print("  shuffled within runs")
    for ax, column, title in (
        (axes[1], "best_layer", "Best of 56 layers against chance"),
        (axes[2], "localised", "Localised units against chance"),
    ):
        for y, (name, analysis) in enumerate(NULL_ROWS.items()):
            real, null = tables.shuffles("deduction", analysis)
            low, middle, high = null[column].quantile([0.025, 0.5, 0.975])
            p = be.permutation_p_value(real[column], null[column])
            ax.plot([low, high], [y, y], color="#c9c9c9", lw=7, solid_capstyle="butt",
                    label="95% of shuffles" if y == 0 else None)
            ax.plot(middle, y, "|", color=MUTED, ms=9, mew=1.5)
            ax.plot(real[column], y, "o", ms=8, color=BLUE,
                    label="Real pairing" if y == 0 else None)
            print(f"    {column:10s} {name:28s} real {real[column]:+.3f}, shuffled median "
                  f"{middle:+.3f} [{low:+.3f}, {high:+.3f}], p = {p:.3f}")
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(NULL_ROWS)), NULL_ROWS if column == "best_layer" else [])
        ax.set_ylim(len(NULL_ROWS) - 0.4, -0.6)
        ax.set_xlim(-0.12, 0.28)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_xlabel("held-out r, median participant")
        ax.set_title(title)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    handles, labels = axes[2].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower right", ncols=2, fontsize=9)
    save_figure(figure, folder, "07_layer_choice_and_chance.png")
    real, null = tables.shuffles("deduction", "published", "across everything")
    for column in ("best_layer", "localised"):
        p = be.permutation_p_value(real[column], null[column])
        print(f"    shuffled across everything, {column}: median {null[column].median():+.3f}, "
              f"95th percentile {null[column].quantile(0.95):+.3f}, p = {p:.3f}")


# --------------------------------------------------------------------------------------
# Figure 8: is it specific to deduction regions?
# --------------------------------------------------------------------------------------

REGION_ROWS = {
    "All problems": "pooled",
    "All, beyond task type": "pooled, beyond task type",
    "Syllogisms": "syllogism, 5 folds",
    "Syllogisms, run held out": "syllogism, leave one run out",
    "Syllogisms, beyond wording": "syllogism, beyond wording",
    "Syllogisms, beyond descriptors": "syllogism, beyond descriptors",
    "Transitive": "transitive, 5 folds",
    "Transitive, run held out": "transitive, leave one run out",
    "Transitive, beyond wording": "transitive, beyond wording",
    "Transitive, beyond descriptors": "transitive, beyond descriptors",
}


def figure_regions(tables, folder):
    figure, ax = plt.subplots(figsize=(8.2, 5), layout="constrained")
    for y, (name, analysis) in enumerate(REGION_ROWS.items()):
        deduction = tables.people("deduction", analysis, UNITS)
        for offset, (region, colour) in zip((-0.24, 0, 0.24), REGION_COLOURS.items()):
            values = tables.people(region, analysis, UNITS)
            middle, low, high = median_interval(values)
            ax.plot([low, high], [y + offset] * 2, color=colour, lw=2, alpha=0.6)
            ax.plot(middle, y + offset, "o", ms=8, color=colour,
                    label=REGION_NAMES[region] if y == 0 else None)
            if region != "deduction":
                gap = deduction - values
                print(f"    {name:26s} deduction minus {region:8s} {describe(gap)}, "
                      f"p = {signed_rank_p(gap):.3f}")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(REGION_ROWS)), REGION_ROWS)
    ax.set_ylim(len(REGION_ROWS) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlabel("held-out r: median participant, 95% interval over participants")
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=9)
    save_figure(figure, folder, "08_regions.png")
    for region in REGION_COLOURS:
        for name, analysis in REGION_ROWS.items():
            if analysis in set(tables.null["analysis"]):
                real, null = tables.shuffles(region, analysis)
                p = be.permutation_p_value(real["localised"], null["localised"])
                summary = describe(tables.people(region, analysis, UNITS))
                print(f"    {region:10s}{name:26s} {summary}, shuffle p = {p:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=FIGURE_DIR, help="folder for the figures")
    parser.add_argument("--tables", type=Path, default=PROJECT / "tables", help="folder of tables")
    options = parser.parse_args()
    use_house_style()
    figure_method(options.out)
    tables = Tables(options.tables)
    figure_sentences(tables, options.out)
    figure_reproduction(tables, options.out)
    figure_baselines(tables, options.out)
    figure_splits(tables, options.out)
    figure_time(tables, options.out)
    figure_layers_and_chance(tables, options.out)
    figure_regions(tables, options.out)


if __name__ == "__main__":
    main()
