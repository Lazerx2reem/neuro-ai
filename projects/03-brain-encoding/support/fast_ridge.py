"""The same ridge regression as `brain_encoding.cross_validated_scores`, thousands of times faster.

A permutation test refits every layer, fold and participant a thousand times. Four facts
make that cheap when features and voxels far outnumber stimuli:

1. Ridge only needs the similarity between stimuli, K = X @ X.T. That is 70 x 70 however
   many features there are.
2. Shuffling the stimuli only reorders the rows and columns of K.
3. One eigendecomposition of K gives the leave-one-out error for every penalty at once.
4. A participant's total error over voxels depends only on Y @ Y.T, so a compact stand-in with
   at most 70 columns is enough to choose the penalty.

`nuisance` columns are fitted without a penalty, next to the features. The intercept is always
one of them. Adding more (such as the type of task) asks what the features predict beyond those.
The tests check the results against scikit-learn.
"""

from dataclasses import dataclass

import numpy as np

from brain_encoding import ALPHAS, column_correlations


def similarity(features):
    """K = X @ X.T for (stimuli, features), or one K per layer for (layers, stimuli, features)."""
    features = np.asarray(features, dtype=float)
    return features @ np.swapaxes(features, -1, -2)


def _compact(response):
    """A narrower array with the same Y @ Y.T, if there are more voxels than stimuli."""
    if response.shape[1] <= response.shape[0]:
        return response
    left, sizes, _ = np.linalg.svd(response, full_matrices=False)
    return left * sizes


def _owners(responses):
    return np.repeat(np.arange(len(responses)), [r.shape[1] for r in responses])


@dataclass(frozen=True)
class Voxels:
    """Everyone's voxels side by side, and whose each one is."""

    values: np.ndarray  # (stimuli, voxels of all participants)
    owners: np.ndarray  # participant number of each column
    compact: np.ndarray  # stand-in used to choose the penalty
    compact_owners: np.ndarray

    @classmethod
    def stack(cls, responses):
        compact = [_compact(r) for r in responses]
        return cls(np.hstack(responses), _owners(responses), np.hstack(compact), _owners(compact))


def fold_predictions(kernel, voxels, train, test, nuisance=None, alphas=ALPHAS):
    """Predict the test rows. Returns (from the nuisance columns, added by the features).

    The penalty is shared by all voxels of a participant, as in scikit-learn's RidgeCV.
    """
    design = np.ones((len(kernel), 1))
    if nuisance is not None:
        design = np.column_stack([design, nuisance])
    solve = np.linalg.pinv(design[train])
    hat = design[train] @ solve
    clean_train = np.eye(len(train)) - hat
    from_nuisance = design[test] @ (solve @ voxels.values[train])

    # Similarities after the nuisance columns are regressed out, using training rows only.
    k_train = kernel[np.ix_(train, train)]
    k_test = kernel[np.ix_(test, train)] - design[test] @ solve @ k_train
    k_train, k_test = clean_train @ k_train @ clean_train, k_test @ clean_train

    # Lift the nuisance directions far above the rest so they can be recognised and skipped.
    lift = 10 * np.trace(k_train) + 1
    eigenvalues, vectors = np.linalg.eigh((k_train + k_train.T) / 2 + lift * hat)
    free = eigenvalues > lift / 2
    eigenvalues, vectors = np.clip(eigenvalues[~free], 0, None), vectors[:, ~free]

    projected = vectors.T @ clean_train @ voxels.compact[train]
    errors = []
    for alpha in alphas:
        shrink = 1 / (eigenvalues + alpha)
        leave_one_out = vectors @ (shrink[:, None] * projected) / ((vectors**2) @ shrink)[:, None]
        errors.append(np.bincount(voxels.compact_owners, (leave_one_out**2).sum(axis=0)))
    chosen = np.argmin(errors, axis=0)[voxels.owners]  # position in alphas, per voxel

    from_features = np.zeros_like(from_nuisance)
    for i in np.unique(chosen):
        weights = (k_test @ vectors) / (eigenvalues + alphas[i]) @ vectors.T @ clean_train
        columns = chosen == i
        from_features[:, columns] = weights @ voxels.values[np.ix_(train, columns)]
    return from_nuisance, from_features


def centre_within(values, groups):
    """Subtract each group's own mean, column by column."""
    values = np.array(values, dtype=float)
    for group in np.unique(groups):
        values[groups == group] -= values[groups == group].mean(axis=0)
    return values


def participant_medians(voxel_scores, voxels):
    """The paper's summary: the median voxel of each participant."""
    people = range(voxels.owners[-1] + 1)
    return np.array([np.median(voxel_scores[voxels.owners == p]) for p in people])


def score_kernel(kernel, voxels, folds, nuisance=None, tasks=None):
    """Median-voxel scores per participant for one feature space, under several readings.

    Returns a dict of (participants,) arrays:
        plain    correlation of the full prediction with the response, as published
        within   the same predictions, after removing each task's mean from both sides
                 (only if `tasks` is given)
        added    what the features predict of whatever the nuisance columns leave over
                 (only if `nuisance` is given)
    """
    totals = {}
    for train, test in folds:
        base, extra = fold_predictions(kernel, voxels, train, test, nuisance)
        actual = voxels.values[test]
        readings = {"plain": column_correlations(actual, base + extra)}
        if tasks is not None:
            readings["within"] = column_correlations(
                centre_within(actual, tasks[test]), centre_within(base + extra, tasks[test])
            )
        if nuisance is not None:
            readings["added"] = column_correlations(actual - base, extra)
        for name, scores in readings.items():
            totals[name] = totals.get(name, 0) + scores / len(folds)
    return {name: participant_medians(scores, voxels) for name, scores in totals.items()}


def score_layers(kernels, voxels, folds, reading="plain", **options):
    """(participants, layers) array of scores for one reading."""
    return np.column_stack(
        [score_kernel(k, voxels, folds, **options)[reading] for k in kernels]
    )
