"""Encoding models: predict brain responses from features, and find out if the score means anything.

This is the reference version. Five short functions carry the whole project:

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
    actual = actual - actual.mean(axis=0)
    predicted = predicted - predicted.mean(axis=0)
    shared = (actual * predicted).sum(axis=0)
    scale = np.sqrt((actual**2).sum(axis=0) * (predicted**2).sum(axis=0))
    return np.divide(shared, scale, out=np.zeros_like(shared), where=scale > 1e-12)


def cross_validated_scores(features, responses, folds, alphas=ALPHAS):
    """Held-out correlation for every voxel, averaged over folds.

    In each fold, fit on the training rows only, predict the test rows, and correlate the
    predictions with what was measured. `RidgeCV` chooses the penalty from `alphas` by
    leave-one-out error inside the training rows, so the test rows never influence it.
    """
    fold_scores = []
    for train, test in folds:
        model = RidgeCV(alphas=alphas).fit(features[train], responses[train])
        predicted = model.predict(features[test]).reshape(len(test), -1)
        fold_scores.append(column_correlations(responses[test], predicted))
    return np.mean(fold_scores, axis=0)


def shuffled_folds(strata, n_folds=5, seed=1):
    """Random folds with the same mix of `strata` in each. This one is written for you."""
    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros((len(strata), 1)), strata))


def leave_one_group_out(groups):
    """One (train, test) pair per distinct group, with that whole group held out.

    >>> [(train.tolist(), test.tolist()) for train, test in leave_one_group_out(["a", "a", "b"])]
    [([2], [0, 1]), ([0, 1], [2])]
    """
    groups = np.asarray(groups)
    return [
        (np.flatnonzero(groups != group), np.flatnonzero(groups == group))
        for group in np.unique(groups)
    ]


def shuffle_within(groups, rng):
    """Row numbers in a random order that only ever swaps rows of the same group.

    Use it as `features[shuffle_within(runs, rng)]`: each brain response is then paired with
    the features of some other stimulus from the same run. Whatever score remains cannot be
    about individual stimuli.
    """
    groups = np.asarray(groups)
    order = np.arange(len(groups))
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        order[members] = rng.permutation(members)
    return order


def choose_layer_from_others(scores):
    """For each participant, the layer that scores best for everyone *else*.

    `scores` is (participants, layers). Take the median over the other participants, then
    the layer with the highest median. Returns one layer number per participant.

    >>> choose_layer_from_others(np.array([[9., 0., 0.], [0., 1., 0.], [0., 1., 0.]])).tolist()
    [1, 0, 0]
    """
    participants = np.arange(len(scores))
    return np.array(
        [np.median(scores[participants != one], axis=0).argmax() for one in participants]
    )


def permutation_p_value(observed, null_scores):
    """Share of shuffled scores at least as high as the real one, counting the real one."""
    null_scores = np.asarray(null_scores)
    return (1 + np.sum(null_scores >= observed)) / (1 + len(null_scores))
