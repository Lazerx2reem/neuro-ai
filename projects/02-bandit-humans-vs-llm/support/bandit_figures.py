"""Run the whole analysis and write the seven figures.

    uv run python projects/02-bandit-humans-vs-llm/support/bandit_figures.py

This uses the reference models. To use your own:

    NEURO_IMPL=starter uv run python projects/02-bandit-humans-vs-llm/support/bandit_figures.py

It takes about a minute on eight cores. The first run also downloads the human data (95 MB).
No language model is needed: its choices are saved in llm_runs/.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

PROJECT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = os.environ.get("NEURO_IMPL", "solution")
if IMPLEMENTATION not in ("solution", "starter"):
    sys.exit(f"NEURO_IMPL must be 'solution' or 'starter', not {IMPLEMENTATION!r}")
sys.path.insert(0, str(PROJECT / IMPLEMENTATION))

import bandit_models as bm  # noqa: E402
import bandit_task as task  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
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

# The groups that get compared with people: four ways of asking the same language model.
LLM_GROUPS = {
    "LLM, plain text": "completion_full",
    "LLM, chat": "chat_full",
    "LLM, chat, cut-offs": "chat_cutoff",
    "LLM, chat, shuffled": "chat_full_shuffled",
}
GROUP_COLOURS = {
    "Humans": INK,
    "LLM, plain text": BLUE,
    "LLM, chat": ORANGE,
    "LLM, chat, cut-offs": RED,
    "LLM, chat, shuffled": AQUA,
}
VISITS_PER_BLOCK = 4
PARAMETER_LABELS = {
    "lr": "learning rate",
    "lr_positive": "learning rate, good",
    "lr_negative": "learning rate, bad",
    "beta": "inverse temperature",
    "stickiness": "stickiness",
}
RECOVERY_LIMITS = {"beta": (0, 30), "stickiness": (-2.5, 5.5)}  # learning rates: 0 to 1
SHORT_LABELS = {
    "bias": "side\nbias",
    "wsls": "win-stay\nlose-shift",
    "q": "Q",
    "sticky": "Q +\nstickiness",
    "two_rates": "Q, two\nrates",
}


# --------------------------------------------------------------------------------------
# The analysis. Fits run in parallel, one process per core.
# --------------------------------------------------------------------------------------


def fit_sessions(sessions, pool):
    """Fit all five models to every session. Returns a list of {model name: Fit}."""
    return list(pool.map(bm.fit_all_models, sessions, chunksize=4))


def recover_parameters(name, n_agents):
    """Parameter recovery, looked up by model name so it can be sent to another process."""
    return bm.parameter_recovery(bm.MODELS[name], n_agents)


def simulate_typical(n_agents, seed=1):
    """Agents of every model, parameters drawn from wide ranges. Returns (names, sessions)."""
    rng = np.random.default_rng(seed)
    names = [name for name in bm.MODELS for _ in range(n_agents)]
    sessions = [
        bm.simulate(bm.MODELS[name], bm.typical_parameters(bm.MODELS[name], rng), rng)
        for name in names
    ]
    return names, sessions


def simulate_like(sessions, fits, name, rng, copies=1):
    """Agents of one model that copy each participant's fitted parameters and casino order."""
    return [
        bm.simulate(
            bm.MODELS[name],
            list(fit[name].parameters.values()),
            rng,
            casinos=session.casinos,
            odds=session.odds,
        )
        for session, fit in zip(sessions, fits)
        for _ in range(copies)
    ]


def simulate_winners(sessions, fits, seed=2, copies=10):
    """Agents that copy each participant's best model. They should behave like the group."""
    rng = np.random.default_rng(seed)
    return [
        agent
        for session, fit in zip(sessions, fits)
        for agent in simulate_like([session], [fit], bm.winner(fit), rng, copies)
    ]


def parameter_values(fits, model, parameter):
    return np.array([fit[model].parameters[parameter] for fit in fits])


def rate_gap(fits):
    """Learning rate for good surprises minus the one for bad surprises."""
    return parameter_values(fits, "two_rates", "lr_positive") - parameter_values(
        fits, "two_rates", "lr_negative"
    )


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def save_figure(fig, path):
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(path)


def draw_strips(ax, groups, colours, limit=None):
    """One row of dots per group, one dot per participant, with a bar at the median.

    Values beyond `limit` are drawn at the edge, so a few extreme fits don't squash the rest.
    """
    rng = np.random.default_rng(0)  # only spreads the dots vertically
    for row, (label, values) in enumerate(groups.items()):
        values = np.asarray(values, dtype=float)
        shown = values if limit is None else np.clip(values, *limit)
        height = row + rng.uniform(-0.22, 0.22, len(values))
        ax.scatter(shown, height, s=13, color=colours[label], alpha=0.4, linewidths=0)
        ax.plot([np.nanmedian(values)] * 2, [row - 0.36, row + 0.36], color=colours[label], lw=3)
    ax.set_yticks(range(len(groups)), groups)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)


def draw_matrix(ax, matrix, text, title, colour_top=1.0):
    ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=colour_top, aspect="auto")
    for (row, column), value in np.ndenumerate(matrix):
        dark = value > 0.55 * colour_top
        ax.text(
            column, row, text(row, column), ha="center", va="center",
            color="white" if dark else INK,
        )  # fmt: skip
    ax.set_title(title)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def plot_parameter_recovery(tables, path):
    """True against fitted values. Dots on the diagonal are perfect answers."""
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.6), layout="constrained")
    for row, name in zip(axes, ("sticky", "two_rates")):
        correlations = bm.recovery_correlations(tables[name])
        for ax, parameter in zip(row, bm.MODELS[name].parameters):
            true, fitted = tables[name][f"true_{parameter}"], tables[name][f"fitted_{parameter}"]
            bottom, top = RECOVERY_LIMITS.get(parameter, (0, 1))
            edge = 0.03 * (top - bottom)
            ax.plot([true.min(), true.max()], [true.min(), true.max()], color=MUTED, lw=1)
            ax.scatter(true, fitted.clip(bottom, top), s=14, color=BLUE, alpha=0.55, linewidths=0)
            ax.set_ylim(bottom - edge, top + edge)
            ax.set_title(f"{PARAMETER_LABELS[parameter]}  (r = {correlations[parameter]:.2f})")
            ax.set_xlabel("true")
            ax.grid(color=GRID)
            ax.set_axisbelow(True)
        row[0].set_ylabel(f"{bm.MODELS[name].label}\n\nfitted")
    save_figure(fig, path)


def plot_model_recovery(matrices, path):
    """Which model wins (columns) when we know which one made the choices (rows)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained", sharey=True)
    for ax, (title, matrix) in zip(axes, matrices.items()):
        shares = matrix.to_numpy()
        draw_matrix(ax, shares, lambda r, c, shares=shares: f"{100 * shares[r, c]:.0f}", title)
        ax.set_xticks(range(5), SHORT_LABELS.values())
        ax.set_xlabel("model that wins on BIC (% of simulated sessions)")
    axes[0].set_yticks(range(5), [model.label for model in bm.MODELS.values()])
    axes[0].set_ylabel("model that made the choices")
    save_figure(fig, path)


def plot_behaviour(groups, simulated, path):
    """Learning curves and switching, with the fitted models' imitation as dashed lines."""
    fig = plt.figure(figsize=(11, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, len(groups), height_ratios=(1.15, 1))
    blocks = np.arange(24 // VISITS_PER_BLOCK) * VISITS_PER_BLOCK + (VISITS_PER_BLOCK + 1) / 2
    for column, (label, sessions) in enumerate(groups.items()):
        ax = fig.add_subplot(grid[0, column])
        curves, imitation = (
            np.array([task.learning_curve(s) for s in some]).reshape(
                len(some), -1, VISITS_PER_BLOCK
            ).mean(axis=2)
            for some in (sessions, simulated[label])
        )  # fmt: skip
        colour = GROUP_COLOURS[label]
        ax.fill_between(
            blocks, *np.percentile(curves, (25, 75), axis=0), color=colour, alpha=0.15, lw=0
        )
        ax.plot(blocks, curves.mean(axis=0), color=colour, lw=2, label="mean")
        ax.plot(
            blocks, imitation.mean(axis=0), color=MUTED, lw=1.3, ls="--", label="fitted models"
        )
        ax.axhline(0.5, color=GRID, zorder=0)
        ax.set(title=label, ylim=(0, 1.03), xticks=(4, 12, 20), xlabel="visit to the casino")
        if column:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("chose the better machine")
            ax.legend(loc="lower right")
    half = grid[1, :].subgridspec(1, 2)
    summaries = {
        label: pd.DataFrame([task.describe(s) for s in sessions])
        for label, sessions in groups.items()
    }
    for column, outcome in enumerate(("win", "loss")):
        ax = fig.add_subplot(half[0, column])
        values = {label: table[f"switch_after_{outcome}"] for label, table in summaries.items()}
        draw_strips(ax, values, GROUP_COLOURS)
        ax.set(title=f"Switched machine after a {outcome}", xlim=(-0.03, 1.03))
        ax.set_xlabel("share of next visits to that casino")
        if column:
            ax.set_yticklabels([])
    save_figure(fig, path)


def plot_model_comparison(fits, path):
    """How many sessions each model wins, and how far behind the others are on average."""
    winners = np.array(
        [[sum(bm.winner(f) == name for f in some) for name in bm.MODELS] for some in fits.values()]
    )
    mean_bic = np.array(
        [[np.mean([f[name].bic for f in some]) for name in bm.MODELS] for some in fits.values()]
    )
    behind = mean_bic - mean_bic.min(axis=1, keepdims=True)
    shares = winners / winners.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained", sharey=True)
    draw_matrix(axes[0], shares, lambda r, c: f"{winners[r, c]}", "Sessions won on BIC")
    draw_matrix(
        axes[1],
        np.exp(-behind / 8),  # only sets the shading: darker is closer to the best model
        lambda r, c: f"{behind[r, c]:.1f}",
        "Mean BIC behind the best model (0 = best)",
    )
    for ax in axes:
        ax.set_xticks(range(5), SHORT_LABELS.values())
    axes[0].set_yticks(
        range(len(fits)), [f"{label}  (n = {len(some)})" for label, some in fits.items()]
    )
    save_figure(fig, path)


def plot_fitted_parameters(fits, path):
    """Fitted values for people and for language-model runs."""
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.4), layout="constrained", sharey=True)
    panels = [
        ("Learning rate", lambda f: parameter_values(f, "sticky", "lr"), None),
        ("Inverse temperature", lambda f: parameter_values(f, "sticky", "beta"), None),
        ("Stickiness", lambda f: parameter_values(f, "sticky", "stickiness"), None),
        ("Learning-rate gap (good minus bad surprises)", rate_gap, None),
    ]
    for ax, (title, values, limit) in zip(axes.flat, panels):
        shown = {label: values(some) for label, some in fits.items()}
        draw_strips(ax, shown, GROUP_COLOURS, limit)
        ax.set_title(title)
    for ax in axes[1]:
        ax.axvline(0, color=MUTED, lw=1, zorder=0)
    axes[1, 1].set_xticks((-1, -0.5, 0, 0.5, 1))
    save_figure(fig, path)


def plot_mimicry(fits, path):
    """What each biased model reports about agents that have only the other bias."""
    colours = dict(zip(fits, (INK, MUTED, ORANGE, BLUE)))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained", sharey=True)
    draw_strips(axes[0], {label: rate_gap(some) for label, some in fits.items()}, colours)
    axes[0].set_title("Learning-rate gap, from the two-rate model")
    stickiness = {
        label: parameter_values(some, "sticky", "stickiness") for label, some in fits.items()
    }
    draw_strips(axes[1], stickiness, colours, limit=(-3, 5))
    axes[1].set_title("Stickiness, from the sticky model")
    axes[0].set_xticks((-1, -0.5, 0, 0.5, 1))
    for ax in axes:
        ax.axvline(0, color=MUTED, lw=1, zorder=0)
    save_figure(fig, path)


def plot_listing_order(second_listed, repeated, path):
    """Does a player come back to the same machine, or to the same place in the list?"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained", sharey=True)
    draw_strips(axes[0], second_listed, GROUP_COLOURS)
    axes[0].set_title("Chose the machine listed second")
    draw_strips(axes[1], repeated, GROUP_COLOURS)
    axes[1].set_title("Chose the same machine as on the last visit")
    for ax in axes:
        ax.axvline(0.5, color=MUTED, lw=1, zorder=0)
        ax.set(xlim=(-0.03, 1.03), xlabel="share of trials")
    save_figure(fig, path)


# --------------------------------------------------------------------------------------
# The numbers behind the figures
# --------------------------------------------------------------------------------------


def middle_half(values):
    """Median and interquartile range, as text."""
    low, middle, high = np.nanpercentile(values, (25, 50, 75))
    return f"{middle:.2f} [{low:.2f}, {high:.2f}]"


def print_group(label, sessions, fits):
    print(f"\n{label}: {len(sessions)} sessions. Median [middle half]:")
    summary = pd.DataFrame([task.describe(session) for session in sessions])
    for name in summary:
        print(f"  {name:<28}{middle_half(summary[name])}")
    for model in ("q", "sticky", "two_rates"):
        for parameter in bm.MODELS[model].parameters:
            values = parameter_values(fits, model, parameter)
            print(f"  {model + ' ' + parameter:<28}{middle_half(values)}")
    at_bound = np.mean(parameter_values(fits, "sticky", "beta") > 29.9)
    print(f"  {'sticky beta at its bound':<28}{at_bound:.0%} of sessions")
    print(f"  {'rate gap':<28}{middle_half(rate_gap(fits))}")
    mean_bic = {name: np.mean([fit[name].bic for fit in fits]) for name in bm.MODELS}
    print("  mean BIC  ", {name: round(float(value), 1) for name, value in mean_bic.items()})
    print("  winners   ", {n: sum(bm.winner(f) == n for f in fits) for n in bm.MODELS})


def print_checks(tables, groups):
    """Side checks quoted in RESULTS.md that need no fitting."""
    print("\nListing order: median share [middle half], then how often the last machine was")
    print("repeated when it was now listed first / second:")
    for label, table in tables.items():
        chose_second = task.chose_second_listed(table).groupby(table["participant"]).mean()
        first, second = task.repeat_rate_by_position(table)
        print(f"  {label:<28}{middle_half(chose_second)}   {first:.2f} / {second:.2f}")

    print("\nOnly the two casinos with a better machine, medians:")
    for label, sessions in groups.items():
        some = pd.DataFrame([task.describe(task.unequal_casinos(s)) for s in sessions]).median()
        print(f"  {label:<28}" + "   ".join(f"{k} {v:.2f}" for k, v in some.items()))

    print("\nInvalid replies:")
    for label, table in tables.items():
        if "valid" in table:
            print(f"  {label:<28}{1 - table['valid'].mean():.1%} of {len(table)}")


# --------------------------------------------------------------------------------------


def main(argv=None):
    default_out = PROJECT / "figures" / ("starter" if IMPLEMENTATION == "starter" else "")
    parser = argparse.ArgumentParser(description="Run the analysis and write the figures.")
    parser.add_argument("--out", type=Path, default=default_out, help="folder for the figures")
    parser.add_argument("--agents", type=int, default=100, help="simulated agents per model")
    parser.add_argument("--people", type=int, help="use only the first few of each group")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    tables = {"Humans": task.load_human_table()}
    tables |= {label: task.load_llm_table(name) for label, name in LLM_GROUPS.items()}
    groups = {
        label: list(task.sessions_from_table(table).values())[: args.people]
        for label, table in tables.items()
    }

    with ProcessPoolExecutor() as pool:
        # Can the method find answers we already know?
        names = ("q", "sticky", "two_rates")
        sizes = [args.agents] * len(names)
        recovered = dict(zip(names, pool.map(recover_parameters, names, sizes)))
        for name, table in recovered.items():
            found = {k: round(float(r), 2) for k, r in bm.recovery_correlations(table).items()}
            print(f"Parameter recovery, {name}: rank correlations {found}")
        plot_parameter_recovery(recovered, args.out / "01_parameter_recovery.png")

        simulated_by, sessions = simulate_typical(args.agents)
        typical_winners = [bm.winner(f) for f in fit_sessions(sessions, pool)]

        # Real sessions, from people and from the language model.
        fits = {label: fit_sessions(sessions, pool) for label, sessions in groups.items()}

        # Agents that copy the people, so that we know what made their choices.
        rng = np.random.default_rng(3)
        copies = {
            name: fit_sessions(
                simulate_like(groups["Humans"], fits["Humans"], name, rng, copies=2), pool
            )
            for name in bm.MODELS
        }

    matrices = {
        "Parameters drawn from wide ranges": bm.confusion_matrix(simulated_by, typical_winners),
        "Parameters copied from the people": bm.confusion_matrix(
            [name for name, some in copies.items() for _ in some],
            [bm.winner(fit) for some in copies.values() for fit in some],
        ),
    }
    plot_model_recovery(matrices, args.out / "02_model_recovery.png")
    for title, matrix in matrices.items():
        print(f"\n{title}: % of sessions won\n{(100 * matrix).round().astype(int).to_string()}")

    imitations = {label: simulate_winners(groups[label], fits[label]) for label in groups}
    plot_behaviour(groups, imitations, args.out / "03_behaviour.png")
    plot_model_comparison(fits, args.out / "04_model_comparison.png")
    plot_fitted_parameters(fits, args.out / "05_fitted_parameters.png")

    suspects = {
        "Humans": fits["Humans"],
        "Simulated: neither bias": copies["q"],
        "Simulated: only stickiness": copies["sticky"],
        "Simulated: only two rates": copies["two_rates"],
    }
    plot_mimicry(suspects, args.out / "06_mimicry.png")

    second_listed, repeated = {}, {}
    for label, table in tables.items():
        second_listed[label] = task.chose_second_listed(table).groupby(table["participant"]).mean()
        repeated[label] = [1 - task.describe(session)["switch"] for session in groups[label]]
    plot_listing_order(second_listed, repeated, args.out / "07_listing_order.png")

    for label in groups:
        print_group(label, groups[label], fits[label])
    print("\nWhat the biased models report, median [middle half]:")
    for label, some in suspects.items():
        stickiness = parameter_values(some, "sticky", "stickiness")
        print(
            f"  {label:<28}rate gap {middle_half(rate_gap(some))} "
            f"(above 0 in {np.mean(rate_gap(some) > 0):.0%})   "
            f"stickiness {middle_half(stickiness)} (above 0 in {np.mean(stickiness > 0):.0%})"
        )

    print_checks(tables, groups)


if __name__ == "__main__":
    main()
