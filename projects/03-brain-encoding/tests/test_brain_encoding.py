"""Checks on small made-up data where the right answer is known. No model, no network.

They run from simple to scientific: each function on numbers you can check by hand, then
whether the method finds a planted signal, and whether it is fooled by things that should
not fool it. One test uses the real data and skips itself if you have not downloaded it.
"""

import numpy as np
import pytest

import brain_encoding as be
import encoding_data as data
import fast_ridge


def noise(*shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape)


def planted(n_stimuli=100, n_features=300, n_voxels=20, strength=1.0, seed=0):
    """Features, and responses that are a linear function of a few of them plus noise."""
    rng = np.random.default_rng(seed)
    sources = rng.normal(size=(n_stimuli, 5))
    features = sources @ rng.normal(size=(5, n_features)) + rng.normal(size=(n_stimuli, n_features))
    signal = sources @ rng.normal(size=(5, n_voxels)) / np.sqrt(5)
    return features, strength * signal + rng.normal(size=(n_stimuli, n_voxels))


# --- 1. Correlation per voxel ----------------------------------------------------------


def test_correlation_matches_numpy_column_by_column():
    actual, predicted = noise(12, 4), noise(12, 4, seed=1)
    expected = [np.corrcoef(actual[:, v], predicted[:, v])[0, 1] for v in range(4)]
    assert be.column_correlations(actual, predicted) == pytest.approx(expected)


def test_a_constant_prediction_scores_zero():
    actual = noise(10, 2)
    predicted = np.column_stack([np.full(10, 3.0), actual[:, 1]])
    assert be.column_correlations(actual, predicted) == pytest.approx([0, 1])


# --- 2. Cross-validated ridge ----------------------------------------------------------


def test_scoring_recovers_a_planted_relationship():
    features, responses = planted()
    scores = be.cross_validated_scores(features, responses, be.shuffled_folds(np.zeros(100)))
    assert scores.shape == (20,)
    assert np.median(scores) > 0.5


def test_scoring_gives_about_zero_on_noise():
    scores = be.cross_validated_scores(
        noise(100, 300), noise(100, 200, seed=1), be.shuffled_folds(np.zeros(100))
    )
    assert abs(scores.mean()) < 0.05


def test_test_rows_never_influence_the_fit():
    # One feature repeats the response exactly, but only in the held-out rows. A model
    # fitted on training rows cannot know that; one fitted on all rows would use it.
    responses = noise(60, 1)
    features = noise(60, 1, seed=1)
    held_out = np.arange(40, 60)
    features[held_out] = 5 * responses[held_out]
    train = np.arange(40)
    slope = np.polyfit(features[train, 0], responses[train, 0], 1)[0]
    score = be.cross_validated_scores(features, responses, [(train, held_out)])
    assert score == pytest.approx([np.sign(slope)])


def test_a_single_voxel_works():
    features, responses = planted(n_voxels=1)
    score = be.cross_validated_scores(features, responses, be.shuffled_folds(np.zeros(100)))
    assert score.shape == (1,)


# --- 3. Splits -------------------------------------------------------------------------


def test_grouped_split_never_shares_a_group():
    groups = np.array(["b", "a", "c", "a", "b", "c", "c"])
    folds = be.leave_one_group_out(groups)
    assert len(folds) == 3
    for train, test in folds:
        assert set(groups[train]).isdisjoint(groups[test])
        assert sorted([*train, *test]) == list(range(7))


def test_shuffled_folds_leak_when_groups_share_noise_and_grouped_folds_do_not():
    # Ten sessions, each with its own offset in every voxel and in the features.
    # Nothing links one session to another, so there is nothing general to learn.
    rng = np.random.default_rng(0)
    session = np.repeat(np.arange(10), 10)
    features = rng.normal(size=(10, 50))[session] + 0.3 * rng.normal(size=(100, 50))
    responses = rng.normal(size=(10, 80))[session] + rng.normal(size=(100, 80))
    shuffled = be.cross_validated_scores(features, responses, be.shuffled_folds(np.zeros(100)))
    grouped = be.cross_validated_scores(features, responses, be.leave_one_group_out(session))
    assert shuffled.mean() > 0.4
    assert abs(grouped.mean()) < 0.1


# --- 4. The permutation null -----------------------------------------------------------


def test_shuffle_stays_inside_groups_and_uses_every_row_once():
    groups = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    order = be.shuffle_within(groups, np.random.default_rng(3))
    assert sorted(order) == list(range(8))
    assert (groups[order] == groups).all()


def test_shuffle_is_random_but_repeatable():
    groups = np.zeros(50, int)
    first, again = (be.shuffle_within(groups, np.random.default_rng(3)) for _ in range(2))
    assert (first == again).all()
    assert (first != np.arange(50)).any()


def test_best_of_many_noise_layers_looks_good_and_the_null_knows_it():
    # Forty "layers" of pure noise. The best one scores above zero, every time.
    layers, voxels = noise(40, 60, 30), noise(60, 15, seed=1)
    folds = be.shuffled_folds(np.zeros(60))

    def best_score(responses):
        return max(
            np.median(be.cross_validated_scores(layer, responses, folds, alphas=(10.0, 1000.0)))
            for layer in layers
        )

    observed = best_score(voxels)
    rng = np.random.default_rng(2)
    null = [best_score(voxels[be.shuffle_within(np.zeros(60), rng)]) for _ in range(19)]
    assert observed > 0.03
    assert np.mean(null) > 0.03
    assert be.permutation_p_value(observed, null) > 0.05


def test_p_value_counts_the_real_score():
    assert be.permutation_p_value(5.0, [1.0, 2.0, 3.0]) == 0.25
    assert be.permutation_p_value(2.0, [1.0, 2.0, 3.0]) == 0.75


# --- 5. Choosing a layer ---------------------------------------------------------------


def test_layer_choice_ignores_the_participant_being_scored():
    scores = np.zeros((5, 4))
    scores[:, 2] = 1  # everyone's best layer is 2 ...
    scores[0] = [9, 0, 0, 0]  # ... except the first participant's
    assert be.choose_layer_from_others(scores).tolist() == [2, 2, 2, 2, 2]


def test_choosing_from_others_removes_the_bonus_of_picking_the_maximum():
    scores = noise(200, 30)  # no layer is really better than another
    chosen = be.choose_layer_from_others(scores)
    assert scores.max(axis=1).mean() > 1.5
    assert abs(scores[np.arange(200), chosen].mean()) < 0.25


# --- 6. The fast version used for the big analyses -------------------------------------


@pytest.mark.parametrize("n_features", [3, 400])
def test_fast_ridge_agrees_with_scikit_learn(n_features):
    features, _ = planted(n_stimuli=70, n_features=n_features)
    responses = [planted(70, 5, n_voxels=v, seed=s)[1] for s, v in enumerate((4, 9))]
    folds = be.shuffled_folds(np.zeros(70))
    slow = [np.median(be.cross_validated_scores(features, r, folds)) for r in responses]
    fast = fast_ridge.score_kernel(
        fast_ridge.similarity(features), fast_ridge.Voxels.stack(responses), folds
    )
    assert fast["plain"] == pytest.approx(slow, abs=1e-6)


def test_added_score_ignores_what_the_nuisance_column_explains():
    # Responses depend on the task and nothing else, and the features encode the task.
    rng = np.random.default_rng(0)
    task = np.repeat([0.0, 1.0], 50)
    features = task[:, None] * rng.normal(size=200) + rng.normal(size=(100, 200))
    voxels = fast_ridge.Voxels.stack([2 * task[:, None] + rng.normal(size=(100, 60))])
    scores = fast_ridge.score_kernel(
        fast_ridge.similarity(features), voxels, be.shuffled_folds(task),
        nuisance=task[:, None], tasks=task,
    )
    assert scores["plain"][0] > 0.5
    assert abs(scores["added"][0]) < 0.12
    assert abs(scores["within"][0]) < 0.12


# --- 7. The real data, if it is there --------------------------------------------------


@pytest.mark.skipif(not data.REASONING_DIR.exists(), reason="reasoning data not downloaded")
def test_reasoning_data_has_the_published_shape():
    brain = data.reasoning()
    assert len(brain.problems) == 70
    assert len(brain.participants) == 10
    assert {len(r) for r in brain.responses["deduction"]} == {70}
    assert np.isfinite(brain.response_time).all()
