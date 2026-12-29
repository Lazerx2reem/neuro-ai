"""Checks on the TD model's behaviour, ordered so the first failure is the one to fix.

1. Set-up that is already written for you.
2. Each learning rule on numbers small enough to check by hand.
3. The scientific results those rules should produce.
"""

import numpy as np
import pytest
import td_dopamine as td

TASK = td.Task()
POPULATION = td.PopulationTask()


# --- 1. Set-up (passes on the untouched starter) ----------------------------------------


def test_features_mark_the_time_since_the_cue():
    features = td.cue_features(TASK)
    assert not features[: TASK.cue_step].any(), "there should be no features before the cue"
    assert features[TASK.cue_step, 0] == 1, "the first feature should switch on with the cue"
    assert (features[TASK.cue_step :].sum(axis=1) == 1).all(), "one active feature per step"


# --- 2. The learning rules, by hand -----------------------------------------------------


@pytest.mark.parametrize(
    "reward, value_now, value_before, gamma, expected",
    [
        (1.0, 0.0, 0.0, 1.0, 1.0),  # reward out of the blue
        (1.0, 0.0, 1.0, 1.0, 0.0),  # reward fully expected
        (0.0, 0.0, 1.0, 1.0, -1.0),  # expected reward missing
        (0.0, 1.0, 0.0, 1.0, 1.0),  # no reward yet, but a cue that promises one
        (0.0, 1.0, 0.0, 0.9, 0.9),  # the same promise, discounted
    ],
)
def test_td_error_by_hand(reward, value_now, value_before, gamma, expected):
    assert td.td_error(reward, value_now, value_before, gamma) == pytest.approx(expected)


def test_weight_update_by_hand():
    weights = np.array([0.0, 0.5, 0.0])
    active = np.array([0.0, 1.0, 0.0])
    updated = td.update_weights(weights, active, error=2.0, learning_rate=0.1)
    np.testing.assert_allclose(
        updated, [0.0, 0.7, 0.0], err_msg="only the active weight should move, by 0.1 * 2.0"
    )
    np.testing.assert_array_equal(
        weights, [0.0, 0.5, 0.0], err_msg="return a new array; do not change `weights` in place"
    )


def test_asymmetric_update_by_hand():
    updated = td.asymmetric_update(
        values=np.array([1.0, 5.0]),
        reward=3.0,
        lr_positive=np.array([0.5, 0.5]),
        lr_negative=np.array([0.1, 0.1]),
    )
    # Unit 1 predicted 1 and got 3: error +2, positive rate 0.5, so it rises by 1.0.
    # Unit 2 predicted 5 and got 3: error -2, negative rate 0.1, so it falls by 0.2.
    np.testing.assert_allclose(updated, [2.0, 4.8])


# --- 3a. Part 1: the three dopamine-like patterns ---------------------------------------


def test_before_learning_the_error_is_at_the_reward():
    _, errors = td.train(TASK)
    first_trial = errors[0]
    assert first_trial[TASK.reward_step] == pytest.approx(TASK.reward_size)
    others = np.delete(first_trial, TASK.reward_step)
    np.testing.assert_allclose(others, 0, err_msg="nothing else is surprising on trial 1")


def test_after_learning_the_error_is_at_the_cue():
    weights, _ = td.train(TASK)
    errors = td.probe_errors(weights, TASK)
    assert errors[TASK.cue_step] == pytest.approx(TASK.reward_size, abs=0.02), (
        "the cue should now carry an error about the size of the reward"
    )
    assert errors[TASK.reward_step] == pytest.approx(0, abs=0.02), (
        "a fully predicted reward should cause almost no error"
    )
    others = np.delete(errors, [TASK.cue_step, TASK.reward_step])
    np.testing.assert_allclose(others, 0, atol=0.02)


def test_omitted_reward_gives_a_dip_at_the_expected_time():
    weights, _ = td.train(TASK)
    errors = td.probe_errors(weights, TASK, rewarded=False)
    assert errors[TASK.reward_step] < -0.9 * TASK.reward_size, (
        "leaving out an expected reward should push the error clearly below zero"
    )
    assert np.argmin(errors) == TASK.reward_step, "the dip should be at the expected time"


def test_the_error_moves_backwards_gradually():
    _, errors = td.train(TASK)
    steps = np.arange(TASK.n_steps)
    centre = (errors * steps).sum(axis=1) / errors.sum(axis=1)  # average time of the error
    assert centre[0] == pytest.approx(TASK.reward_step)
    assert centre[-1] == pytest.approx(TASK.cue_step, abs=0.1)
    assert (np.diff(centre) < 1e-9).all(), "the error should never move back towards the reward"
    halfway = (TASK.cue_step + TASK.reward_step) / 2
    assert np.abs(centre - halfway).min() < 0.2, "the error should pass through the delay"


def test_discounting_shrinks_the_cue_response():
    task = td.Task(gamma=0.9)
    weights, _ = td.train(task)
    delay = task.reward_step - task.cue_step
    expected = 0.9**delay * task.reward_size
    assert td.probe_errors(weights, task)[task.cue_step] == pytest.approx(expected, abs=0.02)


# --- 3b. Part 2: the population ---------------------------------------------------------


def expectile(sizes, optimism):
    """The value where upward and downward pulls balance, found by bisection.

    Balance means: optimism * mean(shortfall above) = (1 - optimism) * mean(excess below).
    """
    sizes = np.asarray(sizes)
    low, high = sizes.min(), sizes.max()
    for _ in range(60):
        middle = (low + high) / 2
        pull_up = optimism * np.clip(sizes - middle, 0, None).mean()
        pull_down = (1 - optimism) * np.clip(middle - sizes, 0, None).mean()
        low, high = (middle, high) if pull_up > pull_down else (low, middle)
    return middle


def test_settled_values_are_ordered_by_optimism():
    settled = td.settled_values(td.train_population(POPULATION))
    assert np.all(np.diff(POPULATION.optimism) > 0)
    assert (np.diff(settled) > 0).all(), (
        "units with a larger positive learning rate should settle on higher values"
    )


def test_settled_values_match_theory():
    settled = td.settled_values(td.train_population(POPULATION))
    theory = [expectile(POPULATION.reward_sizes, optimism) for optimism in POPULATION.optimism]
    np.testing.assert_allclose(settled, theory, rtol=0.06)


def test_balanced_unit_learns_the_mean():
    settled = td.settled_values(td.train_population(POPULATION))
    balanced = POPULATION.optimism.index(0.5)
    assert settled[balanced] == pytest.approx(np.mean(POPULATION.reward_sizes), rel=0.05)


def test_one_reward_is_good_news_and_bad_news_at_once():
    settled = td.settled_values(td.train_population(POPULATION))
    errors = 5.0 - settled  # every unit receives the same 5 microlitre reward
    assert errors[0] > 0, "the most pessimistic unit should be pleasantly surprised"
    assert errors[-1] < 0, "the most optimistic unit should be disappointed"


def test_equal_learning_rates_remove_the_spread():
    task = td.PopulationTask(optimism=(0.5, 0.5, 0.5))
    settled = td.settled_values(td.train_population(task))
    assert np.ptp(settled) == pytest.approx(0), "the spread must come from the asymmetry"


# --- The figure command -----------------------------------------------------------------


def test_the_command_writes_four_small_figures(tmp_path):
    td.main(["--out", str(tmp_path)])
    figures = sorted(tmp_path.glob("*.png"))
    assert len(figures) == 4
    assert all(figure.stat().st_size < 150_000 for figure in figures)
