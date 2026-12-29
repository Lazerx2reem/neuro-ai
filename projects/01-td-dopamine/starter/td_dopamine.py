"""Dopamine as a prediction error: a small temporal-difference (TD) model.

Part 1 simulates a cue followed, a fixed delay later, by a reward, and tracks how
the TD prediction error moves from the reward to the cue as the model learns.

Part 2 gives a population of value units different learning rates for good and bad
surprises, so that together they learn about the whole reward distribution instead
of only its average.

This is the version for you to finish. Three functions are marked TODO; everything else
already works. Do them in order and run the tests after each one:

    NEURO_IMPL=starter uv run pytest projects/01-td-dopamine -q -x

When all three are done, write your figures from the repository root:

    uv run python projects/01-td-dopamine/starter/td_dopamine.py
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

DEFAULT_FIGURE_DIR = Path(__file__).resolve().parents[1] / "figures" / "starter"


# --------------------------------------------------------------------------------------
# Part 1: the set-up
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """One cue-reward experiment. Times are steps within a trial, counted from 0."""

    n_steps: int = 25
    cue_step: int = 5
    reward_step: int = 15
    reward_size: float = 1.0
    n_trials: int = 300
    learning_rate: float = 0.1
    gamma: float = 1.0  # 1.0 = no discounting, so the cue is worth the full reward


def reward_sequence(task, rewarded=True):
    """Return the reward delivered at each step of one trial."""
    rewards = np.zeros(task.n_steps)
    if rewarded:
        rewards[task.reward_step] = task.reward_size
    return rewards


def cue_features(task):
    """Tapped delay line: one feature per time step since the cue came on.

    Returns an array of shape (n_steps, n_delays). Row t describes the state at step t:
    a single 1 in the column "t - cue_step steps since the cue", 0 everywhere else.

    Rows before the cue are all zeros, so the model's value there is always 0. This
    stands in for the fact that the animal cannot tell when the next trial will start.
    Without it the prediction would creep back past the cue to the start of the trial.
    """
    n_delays = task.n_steps - task.cue_step
    features = np.zeros((task.n_steps, n_delays))
    for delay in range(n_delays):
        features[task.cue_step + delay, delay] = 1.0
    return features


# --------------------------------------------------------------------------------------
# Part 1: the learning rule
# --------------------------------------------------------------------------------------


def td_error(reward, value_now, value_before, gamma):
    """Prediction error felt on arriving at the current time step.

    One step ago the model predicted `value_before`: all the reward still to come.
    Now it can compare that with what it has since learned, which is the reward just
    received plus the (discounted) reward it still expects from here.

    All four arguments are plain numbers, and so is the result.

    Example: value_before=1.0 (a reward was expected), reward=0.0, value_now=0.0
    (nothing came and nothing more is expected) should give -1.0.
    """
    # ---------------------------------------------------------------------------------
    # TODO 1: return the TD prediction error.
    #
    # Hint: error = (what you now know) - (what you predicted one step ago).
    # Hint: `gamma` multiplies only one of the two values. Which one lies in the future?
    # See "The update, symbol by symbol" in PRIMER.md.
    # ---------------------------------------------------------------------------------
    raise NotImplementedError("TODO 1: write td_error() in starter/td_dopamine.py")


def update_weights(weights, features_before, error, learning_rate):
    """Return new weights after nudging the previous prediction to shrink the error.

    `features_before` is one-hot (or all zeros before the cue), so only the weight
    that made the previous prediction changes. The input array is not modified.

    Example: weights [0, 0.5, 0], features_before [0, 1, 0], error 2.0 and learning
    rate 0.1 should give [0, 0.7, 0].
    """
    # ---------------------------------------------------------------------------------
    # TODO 2: return the updated weights as a new array.
    #
    # Hint: this is one gradient-style step for a linear model: step size * error * input.
    # Hint: `weights + ...` makes a new array, while `weights += ...` would overwrite the
    #       caller's copy.
    # ---------------------------------------------------------------------------------
    raise NotImplementedError("TODO 2: write update_weights() in starter/td_dopamine.py")


def run_trial(weights, features, rewards, learning_rate, gamma):
    """Run one trial. Return (updated weights, prediction error at each step).

    The value of a state is the weighted sum of its features, V(t) = weights . x(t).
    Pass learning_rate=0 to probe a trained model without changing it.
    """
    errors = np.zeros(len(rewards))  # step 0 has no earlier prediction to be wrong
    for t in range(1, len(rewards)):
        value_now = features[t] @ weights
        value_before = features[t - 1] @ weights
        errors[t] = td_error(rewards[t], value_now, value_before, gamma)
        weights = update_weights(weights, features[t - 1], errors[t], learning_rate)
    return weights, errors


def train(task):
    """Train on `task.n_trials` rewarded trials.

    Returns the final weights and an (n_trials, n_steps) array of prediction errors.
    """
    features = cue_features(task)
    rewards = reward_sequence(task)
    weights = np.zeros(features.shape[1])
    errors = np.zeros((task.n_trials, task.n_steps))
    for trial in range(task.n_trials):
        weights, errors[trial] = run_trial(
            weights, features, rewards, task.learning_rate, task.gamma
        )
    return weights, errors


def probe_errors(weights, task, rewarded=True):
    """Prediction errors on one test trial with learning switched off."""
    _, errors = run_trial(
        weights,
        cue_features(task),
        reward_sequence(task, rewarded),
        learning_rate=0.0,
        gamma=task.gamma,
    )
    return errors


# --------------------------------------------------------------------------------------
# Part 2: a population of optimistic and pessimistic value units
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PopulationTask:
    """One-step prediction of a reward whose size varies from trial to trial."""

    # The seven water volumes (microlitres) of the task analysed by Dabney et al. 2020.
    reward_sizes: tuple = (0.1, 0.3, 1.2, 2.5, 5.0, 10.0, 20.0)
    # Optimism of each unit: lr_positive / (lr_positive + lr_negative).
    optimism: tuple = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    total_learning_rate: float = 0.02  # lr_positive + lr_negative, same for every unit
    n_trials: int = 20_000
    seed: int = 0


def learning_rates(task):
    """Split the total learning rate into (positive, negative) rates for each unit."""
    optimism = np.asarray(task.optimism)
    return task.total_learning_rate * optimism, task.total_learning_rate * (1 - optimism)


def asymmetric_update(values, reward, lr_positive, lr_negative):
    """Return every unit's new value after all units see the same reward.

    Each unit has its own prediction, hence its own error, `reward - value`. It learns
    with `lr_positive` when the reward beat its prediction and `lr_negative` otherwise.
    All arguments except `reward` are arrays with one entry per unit.

    Example: values [1, 5], reward 3, lr_positive [0.5, 0.5], lr_negative [0.1, 0.1]
    should give [2.0, 4.8].
    """
    # ---------------------------------------------------------------------------------
    # TODO 3: return the updated values as a new array.
    #
    # Step 1: compute each unit's error.
    # Step 2: choose each unit's learning rate from the sign of its own error.
    #         Hint: np.where(condition, a, b) picks element by element.
    # Step 3: move each value by rate * error.
    # ---------------------------------------------------------------------------------
    raise NotImplementedError("TODO 3: write asymmetric_update() in starter/td_dopamine.py")


def train_population(task):
    """Return an (n_trials, n_units) array of values, recorded after each trial."""
    rng = np.random.default_rng(task.seed)
    rewards = rng.choice(task.reward_sizes, size=task.n_trials)
    lr_positive, lr_negative = learning_rates(task)
    values = np.zeros(len(task.optimism))
    history = np.zeros((task.n_trials, len(values)))
    for trial, reward in enumerate(rewards):
        values = asymmetric_update(values, reward, lr_positive, lr_negative)
        history[trial] = values
    return history


def settled_values(history):
    """Average each unit's value over the second half of training.

    With a constant learning rate the values never stop jittering, because rewards keep
    varying. Averaging gives the level each unit jitters around.
    """
    return history[len(history) // 2 :].mean(axis=0)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------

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


def save_figure(fig, path):
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_three_trials(before, after, omitted, task, path):
    """Error against time: before learning, after learning, and on an omission trial."""
    panels = [
        ("1. Before learning: the error is at the reward", before, "reward"),
        ("2. After learning: the error is at the cue", after, "reward"),
        ("3. After learning, reward left out: the error dips below zero", omitted, "no reward"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(7, 6.4), sharex=True, sharey=True, layout="constrained")
    limit = 1.25 * task.reward_size
    for ax, (title, errors, reward_label) in zip(axes, panels):
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        for step, label in ((task.cue_step, "cue"), (task.reward_step, reward_label)):
            ax.axvline(step, color=MUTED, lw=1, ls=":", zorder=0)
            ax.text(step + 0.25, -0.95 * limit, label, color=MUTED, fontsize=9)
        ax.plot(errors, color=BLUE, lw=2, marker="o", ms=4)
        ax.set_title(title)
        ax.set_ylim(-limit, limit)
    axes[1].set_ylabel("Prediction error (reward units)")
    axes[-1].set_xlabel("Time step within the trial")
    save_figure(fig, path)


def plot_error_heatmap(errors, task, path, n_shown=200):
    """Error on every trial: trials run down the page, time runs across."""
    shown = errors[:n_shown]
    fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
    # The error is spread thinly while it is on the move. A square-root colour scale
    # keeps those small values visible next to the full-size error on trial 1.
    image = ax.imshow(
        shown,
        aspect="auto",
        cmap=BLUES,
        norm=PowerNorm(0.5, vmin=0, vmax=task.reward_size),
        extent=(-0.5, task.n_steps - 0.5, len(shown) + 0.5, 0.5),
        interpolation="nearest",
    )
    for step, label in ((task.cue_step, "cue"), (task.reward_step, "reward")):
        ax.annotate(
            label,
            xy=(step, 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            color=MUTED,
        )
    ax.set_title("The error moves back from the reward to the cue", pad=20)
    ax.set_xlabel("Time step within the trial")
    ax.set_ylabel("Trial")
    colorbar = fig.colorbar(image, ax=ax, ticks=[0, 0.05, 0.2, 0.5, 1.0])
    colorbar.set_label("Prediction error (square-root colour scale)")
    colorbar.outline.set_visible(False)
    save_figure(fig, path)


def plot_population_learning(history, task, path, n_shown=2000):
    """Left: three units learning. Right: where every unit settles."""
    settled = settled_values(history)
    mean_reward = np.mean(task.reward_sizes)
    middle = len(settled) // 2
    examples = (
        (len(settled) - 1, "optimistic", ORANGE),
        (middle, "balanced", BLUE),
        (0, "pessimistic", AQUA),
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9, 4), sharey=True, layout="constrained"
    )
    for unit, name, color in examples:
        label = f"{name} ({task.optimism[unit]:g})"
        left.plot(history[:n_shown, unit], color=color, lw=1.5, label=label)
        right.plot(task.optimism[unit], settled[unit], "o", color=color, ms=9, zorder=3)
    left.set_title("Three units learning from the same rewards")
    left.set_xlabel("Trial")
    left.set_ylabel("Predicted reward (µL)")
    left.set_ylim(0, 1.3 * settled.max())
    left.legend(loc="upper left", ncols=3, fontsize=8.5, columnspacing=1, handlelength=1.2)

    right.plot(task.optimism, settled, "o-", color=MUTED, lw=1, ms=5)
    right.axhline(mean_reward, color=MUTED, lw=1.2, ls="--", zorder=0)
    right.text(0.08, mean_reward + 0.25, f"mean reward, {mean_reward:.1f} µL", color=MUTED, fontsize=9)
    right.set_title("Where all nine units settle")
    right.set_xlabel("Optimism: positive rate / (positive + negative rate)")
    save_figure(fig, path)


def plot_reversal_points(settled, task, path):
    """Sign of each unit's error for each reward size, with the settled value marked."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
    rows = np.arange(len(settled))
    sizes, units = np.meshgrid(task.reward_sizes, rows)
    positive = sizes > settled[:, None]
    ax.hlines(rows, min(task.reward_sizes), max(task.reward_sizes), color=GRID, lw=1, zorder=0)
    ax.plot(sizes[~positive], units[~positive], "v", color=RED, ms=8, label="error below zero")
    ax.plot(sizes[positive], units[positive], "^", color=BLUE, ms=8, label="error above zero")
    ax.plot(settled, rows, "|", color=INK, ms=17, mew=2.5, label="settled value (error = 0)")
    ax.set_xscale("log")
    ax.set_xticks(task.reward_sizes, [f"{size:g}" for size in task.reward_sizes])
    ax.minorticks_off()
    ax.set_yticks(rows, [f"{optimism:g}" for optimism in task.optimism])
    ax.set_xlabel("Reward delivered (µL, log scale)")
    ax.set_ylabel("Unit (optimism)")
    ax.set_title("The same reward is good news to some units and bad news to others", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.99), ncols=3, fontsize=9)
    save_figure(fig, path)


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def run_part_1(figure_dir):
    task = Task()
    weights, errors = train(task)
    # Before learning every weight is 0, so an untrained model is a vector of zeros.
    before = probe_errors(np.zeros_like(weights), task)
    after = probe_errors(weights, task)
    omitted = probe_errors(weights, task, rewarded=False)
    plot_three_trials(before, after, omitted, task, figure_dir / "01_three_trials.png")
    plot_error_heatmap(errors, task, figure_dir / "02_error_heatmap.png")

    print("Part 1: prediction error at the cue and at the reward step")
    for name, trace in (("before", before), ("after", after), ("omitted", omitted)):
        print(f"  {name:8s} cue {trace[task.cue_step]:+.3f}   reward {trace[task.reward_step]:+.3f}")


def run_part_2(figure_dir):
    task = PopulationTask()
    history = train_population(task)
    settled = settled_values(history)
    plot_population_learning(history, task, figure_dir / "03_population_learning.png")
    plot_reversal_points(settled, task, figure_dir / "04_reversal_points.png")

    print(f"Part 2: settled value of each unit (mean reward {np.mean(task.reward_sizes):.2f})")
    for optimism, value in zip(task.optimism, settled):
        print(f"  optimism {optimism:.1f}   value {value:5.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Simulate TD learning and write the figures.")
    parser.add_argument("--out", type=Path, default=DEFAULT_FIGURE_DIR, help="figure folder")
    figure_dir = parser.parse_args(argv).out
    figure_dir.mkdir(parents=True, exist_ok=True)
    run_part_1(figure_dir)
    run_part_2(figure_dir)
    print(f"Figures written to {figure_dir}")


if __name__ == "__main__":
    main()
