"""Encoding models: predict brain responses from features, and find out if the score means anything.

This is the version for you to finish. Five functions are marked TODO; everything else
already works. Do them in order and run the tests after each one:

    NEURO_IMPL=starter uv run pytest projects/03-brain-encoding -q -x

The five, which carry the whole project:

    column_correlations       how well predictions match, one voxel at a time
    cross_validated_scores    fit ridge regression on some stimuli, score it on others
    leave_one_group_out       splits that never put one group on both sides
    shuffle_within            the shuffle behind a permutation null
    choose_layer_from_others  pick a layer without looking at the data being scored

Shapes, everywhere:
    features   (stimuli, features)   for example one layer's activations
    responses  (stimuli, voxels)     one estimated brain response per stimulus and voxel
    folds      a list of (train, test) pairs of row numbers
"""

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold

ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)


def column_correlations(actual, predicted):
    """Pearson correlation between matching columns of two (stimuli, voxels) arrays.

    Returns one number per column. A column that does not vary has no correlation; report
    0 for it, because a constant prediction has predicted nothing.

    >>> column_correlations(np.array([[1., 1.], [2., 2.], [3., 3.]]),
    ...                     np.array([[2., 5.], [4., 5.], [6., 5.]])).round(6).tolist()
    [1.0, 0.0]
    """
    # ----------------------------------------------------------------------------------
    # TODO 1: return one correlation per column.
    #
    #   Step 1: subtract its own mean from every column of both arrays.
    #   Step 2: multiply the two arrays and add up over stimuli (axis 0).
    #   Step 3: divide by the square root of (sum of squares of one) x (sum of squares of
    #           the other).
    #   Step 4: where that divisor is zero (or below about 1e-12), report 0, not nan.
    #
    # Hint: np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 1e-12) does
    # steps 3 and 4 together.
    # ----------------------------------------------------------------------------------
    raise NotImplementedError("TODO 1: write column_correlations")


def cross_validated_scores(features, responses, folds, alphas=ALPHAS):
    """Held-out correlation for every voxel, averaged over folds.

    In each fold, fit on the training rows only, predict the test rows, and correlate the
    predictions with what was measured. `RidgeCV` chooses the penalty from `alphas` by
    leave-one-out error inside the training rows, so the test rows never influence it.
    """
    # ----------------------------------------------------------------------------------
    # TODO 2: return one score per voxel.
    #
    #   For each (train, test) pair:
    #   Step 1: fit RidgeCV(alphas=alphas) on the training rows of features and responses.
    #   Step 2: predict the test rows from their features.
    #   Step 3: compare prediction and measurement with column_correlations.
    #   Then average over folds, keeping one number per voxel.
    #
    # Hint: with a single voxel, predict() may return a flat array. Use
    # .reshape(len(test), -1) so that it always has a column per voxel.
    # ----------------------------------------------------------------------------------
    raise NotImplementedError("TODO 2: write cross_validated_scores")


def shuffled_folds(strata, n_folds=5, seed=1):
    """Random folds with the same mix of `strata` in each. This one is written for you."""
    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros((len(strata), 1)), strata))


def leave_one_group_out(groups):
    """One (train, test) pair per distinct group, with that whole group held out.

    >>> [(train.tolist(), test.tolist()) for train, test in leave_one_group_out(["a", "a", "b"])]
    [([2], [0, 1]), ([0, 1], [2])]
    """
    # ----------------------------------------------------------------------------------
    # TODO 3: return a list with one (train, test) pair of row numbers per group.
    #
    #   Step 1: turn groups into an array, so that == works element by element.
    #   Step 2: for each distinct value (np.unique), test = rows equal to it, train = rows
    #           that are not.
    #
    # Hint: np.flatnonzero(condition) gives the row numbers where a condition holds.
    # ----------------------------------------------------------------------------------
    raise NotImplementedError("TODO 3: write leave_one_group_out")


def shuffle_within(groups, rng):
    """Row numbers in a random order that only ever swaps rows of the same group.

    Use it as `features[shuffle_within(runs, rng)]`: each brain response is then paired with
    the features of some other stimulus from the same run. Whatever score remains cannot be
    about individual stimuli.
    """
    # ----------------------------------------------------------------------------------
    # TODO 4: return the row numbers 0 .. n-1 in an order shuffled inside each group.
    #
    #   Step 1: start from order = np.arange(n), which shuffles nothing.
    #   Step 2: for each group, find its rows and write a shuffled copy of them back into
    #           those same places.
    #
    # Hint: rng.permutation(members) returns a shuffled copy. Always use the `rng` you are
    # given: a fixed seed must give the same shuffle every time.
    # ----------------------------------------------------------------------------------
    raise NotImplementedError("TODO 4: write shuffle_within")


def choose_layer_from_others(scores):
    """For each participant, the layer that scores best for everyone *else*.

    `scores` is (participants, layers). Take the median over the other participants, then
    the layer with the highest median. Returns one layer number per participant.

    >>> choose_layer_from_others(np.array([[9., 0., 0.], [0., 1., 0.], [0., 1., 0.]])).tolist()
    [1, 0, 0]
    """
    # ----------------------------------------------------------------------------------
    # TODO 5: return one layer number per participant.
    #
    #   For each participant:
    #   Step 1: keep the rows of `scores` that belong to everyone else.
    #   Step 2: take the median over those rows, which leaves one number per layer.
    #   Step 3: the answer is the position of the largest one (argmax).
    #
    # Hint: scores[np.arange(len(scores)) != one] drops the row of participant `one`.
    # ----------------------------------------------------------------------------------
    raise NotImplementedError("TODO 5: write choose_layer_from_others")


def permutation_p_value(observed, null_scores):
    """Share of shuffled scores at least as high as the real one, counting the real one."""
    null_scores = np.asarray(null_scores)
    return (1 + np.sum(null_scores >= observed)) / (1 + len(null_scores))
