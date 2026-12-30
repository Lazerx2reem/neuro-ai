"""Score every model, layer, participant and split, and save the small tables the figures use.

    uv run python projects/03-brain-encoding/support/run_analyses.py          # both parts
    uv run python projects/03-brain-encoding/support/run_analyses.py a        # sentences only
    uv run python projects/03-brain-encoding/support/run_analyses.py b        # reasoning only
    uv run python projects/03-brain-encoding/support/run_analyses.py null     # its shuffles only

Needs the datasets and the cached activations (see README.md). The tables hold scores only: no
brain responses and no stimulus text. With NEURO_IMPL=starter they go to `figures/starter/tables/`.
"""

import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

PROJECT = Path(__file__).resolve().parents[1]
IMPLEMENTATION = os.environ.get("NEURO_IMPL", "solution")
sys.path.insert(0, str(PROJECT / IMPLEMENTATION))

import encoding_data as data
from brain_encoding import column_correlations, leave_one_group_out, shuffle_within, shuffled_folds
from fast_ridge import (
    Voxels,
    fold_predictions,
    score_kernel,
    score_layers,
    similarity,
)

STARTER_TABLES = PROJECT / "figures" / "starter" / "tables"
TABLE_DIR = STARTER_TABLES if IMPLEMENTATION == "starter" else data.TABLE_DIR
WORKERS = max(1, (os.cpu_count() or 2) - 2)
SEEDS = range(1, 11)  # fold seeds; the published code uses seed 1 only
PERMUTATIONS = 500  # for the deduction regions; a fifth of that for the other two
NULL_SEEDS = 3  # fold seeds averaged per shuffle, to keep the permutation test affordable


def save(name, rows):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_DIR / f"{name}.csv", index=False, float_format="%.4f")
    print(f"wrote {name}.csv: {len(table)} rows", flush=True)
    return table


def parallel(jobs):
    return Parallel(n_jobs=WORKERS)(jobs)


def standardise(columns):
    columns = np.asarray(columns, dtype=float)
    spread = columns.std(axis=0)
    return (columns - columns.mean(axis=0)) / np.where(spread > 0, spread, 1)


# --------------------------------------------------------------------------------------
# Part A: sentences
# --------------------------------------------------------------------------------------

SENTENCE_ALPHAS = tuple(10.0**k for k in range(-5, 16))
SENTENCE_PERMUTATIONS = 1000


def sentence_scores(kernel, voxels, folds, nuisance=None):
    """Mean held-out correlation per column of `voxels`: (full prediction, added by features)."""
    full, added = [], []
    for train, test in folds:
        base, extra = fold_predictions(kernel, voxels, train, test, nuisance, SENTENCE_ALPHAS)
        actual = voxels.values[test]
        full.append(column_correlations(actual, base + extra))
        added.append(column_correlations(actual - base, extra))
    return np.mean(full, axis=0), np.mean(added, axis=0)


def nested_layer_score(kernels, voxels, folds):
    """Choose the layer by cross-validation inside each training set, then score the test set."""
    scores, chosen = [], []
    for train, test in folds:
        inner = [(train[a], train[b]) for a, b in shuffled_folds(np.zeros(len(train)), 5, seed=0)]
        layer_scores = [sentence_scores(k, voxels, inner)[0][0] for k in kernels]
        best = int(np.argmax(layer_scores))
        base, extra = fold_predictions(kernels[best], voxels, train, test, None, SENTENCE_ALPHAS)
        scores.append(column_correlations(voxels.values[test], base + extra)[0])
        chosen.append(best)
    return np.mean(scores), chosen


def part_a():
    sentences = data.sentences()
    n = len(sentences.text)
    voxels = Voxels.stack([sentences.response])
    folds_by_seed = [shuffled_folds(np.zeros(n), seed=s) for s in range(10)]
    descriptors = standardise(sentences.descriptors)
    rng = np.random.default_rng(0)
    shuffled = Voxels.stack(
        [sentences.response[rng.permutation(n)] for _ in range(SENTENCE_PERMUTATIONS)]
    )

    layer_rows, null_by_model, summary = [], {}, []
    for model in ("gpt2-xl", "gpt2-xl_untrained"):
        kernels = similarity(data.load_activations(model))
        plain = parallel(
            delayed(sentence_scores)(k, voxels, folds, descriptors)
            for k in kernels
            for folds in folds_by_seed
        )
        alone = parallel(
            delayed(sentence_scores)(k, voxels, folds) for k in kernels for folds in folds_by_seed
        )
        with_descriptors = np.reshape([p[0][0] for p in plain], (len(kernels), -1))
        added = np.reshape([p[1][0] for p in plain], (len(kernels), -1))
        scores = np.reshape([p[0][0] for p in alone], (len(kernels), -1))
        for layer in range(len(kernels)):
            layer_rows.append(
                {
                    "model": model,
                    "layer": layer,
                    "score": scores[layer].mean(),
                    "seed_sd": scores[layer].std(),
                    "with_descriptors": with_descriptors[layer].mean(),
                    "added": added[layer].mean(),
                }
            )
        if model == "gpt2-xl":
            published = KFold(5, shuffle=True, random_state=0).split(np.zeros((n, 1)))
            score = sentence_scores(kernels[22], voxels, list(published))[0][0]
            summary.append({"features": "published recipe, layer 22", "score": score, "seed_sd": 0})
        null = parallel(
            delayed(sentence_scores)(k, shuffled, folds_by_seed[0]) for k in kernels
        )
        null_by_model[model] = np.array([x[0] for x in null])  # (layers, permutations)
        nested = parallel(
            delayed(nested_layer_score)(kernels, voxels, folds) for folds in folds_by_seed
        )
        summary.append(
            {"features": f"{model}, layer chosen inside training folds",
             "score": np.mean([s for s, _ in nested]), "seed_sd": np.std([s for s, _ in nested])}
        )
        print(model, "layers chosen inside:", sorted({c for _, cs in nested for c in cs}))
    save("part_a_layers", layer_rows)

    columns = {
        "words": [0], "characters": [1], "surprisal": [2], "all three descriptors": [0, 1, 2],
    }
    for name, chosen in columns.items():
        kernel = similarity(descriptors[:, chosen])
        scores = [sentence_scores(kernel, voxels, folds)[0][0] for folds in folds_by_seed]
        summary.append({"features": name, "score": np.mean(scores), "seed_sd": np.std(scores)})
    save("part_a_baselines", summary)

    save(
        "part_a_null",
        {
            "best_of_all_layers": null_by_model["gpt2-xl"].max(axis=0),
            "layer_22": null_by_model["gpt2-xl"][22],
        },
    )


# --------------------------------------------------------------------------------------
# Part B: feature spaces
# --------------------------------------------------------------------------------------


def localised_units(task, control):
    """The published selection of model units, as many as one layer is wide.

    Welch t-test per unit on |activation|: solving problems against only reading premises.
    Brain responses play no part in it.
    """
    from scipy.stats import ttest_ind

    layers, problems, width = task.shape
    t = ttest_ind(np.abs(task), np.abs(control), axis=1, equal_var=False).statistic
    ranks = np.unique(-t, return_inverse=True)[1].reshape(t.shape)
    return task.transpose(1, 0, 2)[:, ranks < width]


def shared_descriptors(problems):
    """Facts about a problem that need no language model, as numeric columns."""
    is_syllogism = (problems["task"] == "syllogism").to_numpy(float)[:, None]
    labels = problems[["needs_three", "is_true", "is_negated"]].to_numpy(float)
    words = problems[["words", "conclusion_words"]].to_numpy(float)
    negated = problems[["is_negated"]].to_numpy(float)
    return {
        "task type": is_syllogism,
        "conclusion contains a negation": negated,
        "wording": np.hstack([is_syllogism, negated, words]),
        "problem subtype": pd.get_dummies(problems["subtype"]).to_numpy(float),
        "number of words": words,
        "all descriptors": np.hstack([is_syllogism, labels, words]),
        "neighbours in time": neighbours_in_time(problems),
    }


def neighbours_in_time(problems, width=1.5):
    """Features that know only which problems were shown close together in the same run.

    One smooth bump per position and run: neighbours look alike, runs have nothing in common.
    The idea is the "OASM" baseline of Hadidi et al. (2026).
    """
    position, run = problems["position"].to_numpy(), problems["run"].to_numpy()
    distance = position[:, None] - np.arange(18)
    bumps = np.exp(-0.5 * (distance / width) ** 2)
    return np.hstack([bumps * (run == r)[:, None] for r in np.unique(run)])


def reasoning_kernels(brain):
    """One similarity matrix (or one per layer) for each set of features."""
    single, layered = {}, {}
    models = {"trained": "qwen2-1.5b"} | {
        f"untrained {s}": f"qwen2-1.5b_untrained{s}" for s in range(3)
    }
    for label, name in models.items():
        task = data.load_activations(name).astype(float)
        control = data.load_activations(f"{name}_control").astype(float)
        single[f"{label}, localised units"] = similarity(localised_units(task, control))
        layered[label] = similarity(task)
    rng = np.random.default_rng(0)
    # The published control: uniform random numbers in the same shape as the model's layers.
    layered["random"] = similarity(rng.random((56, 70, 1536)))
    single["random features"] = layered["random"][0]
    for name, columns in shared_descriptors(brain.problems).items():
        scaled = columns if name == "neighbours in time" else standardise(columns)
        single[name] = similarity(scaled)
    return single, layered


# --------------------------------------------------------------------------------------
# Part B: analyses
# --------------------------------------------------------------------------------------


def inside(rows, folds):
    """Folds over a subset, translated back to row numbers of the full data."""
    return [(rows[train], rows[test]) for train, test in folds]


def analyses(problems):
    """Name -> (one list of folds per seed, options for `score_kernel`, which reading to use)."""
    task, run = problems["task"].to_numpy(), problems["run"].to_numpy()
    shared = shared_descriptors(problems)
    rows = {t: np.flatnonzero(task == t) for t in ("syllogism", "transitive")}
    pooled = [shuffled_folds(task, seed=s) for s in SEEDS]
    table = {
        "published": (pooled[:1], {}, "plain"),
        "pooled": (pooled, {}, "plain"),
        "pooled, within type": (pooled, {"tasks": task}, "within"),
        "pooled, beyond task type": (pooled, {"nuisance": shared["task type"]}, "added"),
        "pooled, beyond descriptors": (
            pooled, {"nuisance": standardise(shared["all descriptors"])}, "added"),
        "pooled, beyond wording": (
            pooled, {"nuisance": standardise(shared["wording"])}, "added"),
        "leave one run out": ([leave_one_group_out(run)], {}, "plain"),
        "train on one task, test on the other": ([leave_one_group_out(task)], {}, "plain"),
    }
    for name, members in rows.items():
        def folds(k):
            return [inside(members, shuffled_folds(task[members], k, s)) for s in SEEDS]

        by_run = [inside(members, leave_one_group_out(run[members]))]
        # Task type is constant here, so it is left out.
        nuisance = {"nuisance": standardise(shared["all descriptors"][:, 1:])}
        wording = {"nuisance": standardise(shared["wording"][:, 1:])}
        table |= {
            f"{name}, published": (folds(5)[:1], {}, "plain"),
            f"{name}, 5 folds": (folds(5), {}, "plain"),
            f"{name}, 2 folds": (folds(2), {}, "plain"),
            f"{name}, leave one run out": (by_run, {}, "plain"),
            f"{name}, beyond wording": (folds(5), wording, "added"),
            f"{name}, beyond descriptors": (folds(5), nuisance, "added"),
            f"{name}, leave one run out, beyond descriptors": (by_run, nuisance, "added"),
        }
    return table


def averaged(function, folds_by_seed):
    return np.mean([function(folds) for folds in folds_by_seed], axis=0)


def score_single(kernel, voxels, analysis):
    folds_by_seed, options, reading = analysis
    return averaged(lambda f: score_kernel(kernel, voxels, f, **options)[reading], folds_by_seed)


def score_layered(kernels, voxels, analysis):
    folds_by_seed, options, reading = analysis
    return averaged(
        lambda f: score_layers(kernels, voxels, f, reading=reading, **options), folds_by_seed
    )


def score_layer_chosen_inside(kernels, voxels, analysis):
    """Each participant's layer comes from cross-validation inside the training rows."""
    folds_by_seed, options, reading = analysis
    per_seed = []
    for folds in folds_by_seed[:3]:
        per_fold = []
        for train, test in folds:
            inner = inside(train, shuffled_folds(np.zeros(len(train)), 5, seed=0))
            best = score_layers(kernels, voxels, inner, reading, **options).argmax(axis=1)
            outer = score_layers(kernels, voxels, [(train, test)], reading, **options)
            per_fold.append(outer[np.arange(len(best)), best])
        per_seed.append(np.mean(per_fold, axis=0))
    return np.mean(per_seed, axis=0)


def null_scores(kernels, voxels, analysis, strata, seed):
    """Group scores per layer after re-pairing problems and responses: one draw.

    Every participant gets the same shuffle, because they all saw the same problems.
    """
    order = shuffle_within(strata, np.random.default_rng(seed))
    return np.median(score_layered(kernels[:, order][:, :, order], voxels, analysis), axis=0)


NULL_ANALYSES = (
    "published", "pooled, beyond task type", "leave one run out",
    "syllogism, published", "transitive, published",
    "syllogism, leave one run out", "transitive, leave one run out",
    "syllogism, beyond descriptors", "transitive, beyond descriptors",
    "syllogism, beyond wording", "transitive, beyond wording",
)


def part_b_scores(brain, single, layered):
    """Every feature space, split, region and participant."""
    table = analyses(brain.problems)
    long, by_layer = [], []

    def add(region, analysis, features, scores):
        long.extend(
            {"region": region, "analysis": analysis, "features": features,
             "participant": p, "score": s}
            for p, s in zip(brain.participants, scores)
        )

    for region, responses in brain.responses.items():
        voxels = Voxels.stack(responses)
        jobs = [(a, f) for a in table for f in single]
        results = parallel(delayed(score_single)(single[f], voxels, table[a]) for a, f in jobs)
        for (analysis, features), scores in zip(jobs, results):
            add(region, analysis, features, scores)

        jobs = [(a, m) for a in table for m in layered]
        results = parallel(delayed(score_layered)(layered[m], voxels, table[a]) for a, m in jobs)
        for (analysis, model), scores in zip(jobs, results):
            for layer, values in enumerate(scores.T):
                by_layer.append(
                    {"region": region, "analysis": analysis, "features": model, "layer": layer}
                    | dict(zip(brain.participants, values))
                )

        jobs = [a for a in table if a in NULL_ANALYSES]
        results = parallel(
            delayed(score_layer_chosen_inside)(layered["trained"], voxels, table[a]) for a in jobs
        )
        for analysis, scores in zip(jobs, results):
            add(region, analysis, "trained, layer chosen inside training folds", scores)
        print(region, "done", flush=True)
    add_participant_features(brain, table, add)
    save("part_b_scores", long)
    save("part_b_layers", by_layer)


def add_participant_features(brain, table, add):
    """Features that differ between people: their own behaviour, and other people's brains."""
    for region, responses in brain.responses.items():
        for features in ("own accuracy and response time", "other participants' brains"):
            kernels = []
            for i in range(len(responses)):
                if features.startswith("own"):
                    columns = np.column_stack([brain.accuracy[i], brain.response_time[i]])
                else:
                    columns = np.hstack([r for j, r in enumerate(responses) if j != i])
                kernels.append(similarity(standardise(columns)))
            for analysis in table:
                scores = [
                    score_single(k, Voxels.stack([r]), table[analysis])[0]
                    for k, r in zip(kernels, responses)
                ]
                add(region, analysis, features, scores)


def null_plan(problems):
    """(analysis, name of the shuffle, groups inside which problems trade places).

    Every run holds one task only. Trading places inside runs therefore keeps everything a task
    or a run has in common, and breaks only the link between one problem and its response.
    Shuffling across everything breaks the link to the task as well.
    """
    return [("published", "across everything", np.zeros(len(problems)))] + [
        (analysis, "within runs", problems["run"].to_numpy()) for analysis in NULL_ANALYSES
    ]


def part_b_null(brain, single, layered):
    """What the group score looks like when problems are re-paired at random."""
    table = analyses(brain.problems)
    kernels = np.concatenate([layered["trained"], single["trained, localised units"][None]])
    rows = []
    for region, responses in brain.responses.items():
        voxels = Voxels.stack(responses)
        draws = PERMUTATIONS if region == "deduction" else PERMUTATIONS // 5
        for analysis, shuffle, strata in null_plan(brain.problems):
            folds_by_seed, options, reading = table[analysis]
            plan = folds_by_seed[:NULL_SEEDS], options, reading
            observed = np.median(score_layered(kernels, voxels, plan), axis=0)
            null = parallel(
                delayed(null_scores)(kernels, voxels, plan, strata, seed) for seed in range(draws)
            )
            for draw, scores in enumerate([observed, *null]):
                rows.append(
                    {"region": region, "analysis": analysis, "shuffle": shuffle,
                     "draw": draw,  # draw 0 is the real pairing
                     "localised": scores[-1], "best_layer": scores[:-1].max(),
                     "layer": int(scores[:-1].argmax())}
                )
            print(region, analysis, shuffle, "null done", flush=True)
    save("part_b_null", rows)


# --------------------------------------------------------------------------------------
# Part B: does it matter that neighbouring trials are close in time?
# --------------------------------------------------------------------------------------


def similarity_by_lag(brain):
    """Correlation between the response patterns of two trials, by distance within a run."""
    run, position = brain.problems["run"].to_numpy(), brain.problems["position"].to_numpy()
    rows = []
    for region, responses in brain.responses.items():
        for participant, response in zip(brain.participants, responses):
            pairs = []
            for r in np.unique(run):
                members = np.flatnonzero(run == r)
                patterns = response[members] - response[members].mean(axis=0)
                correlation = np.corrcoef(patterns)
                a, b = np.tril_indices(len(members), -1)
                lags = np.abs(position[members][a] - position[members][b])
                pairs.append(pd.DataFrame({"lag": lags, "r": correlation[a, b]}))
            means = pd.concat(pairs).groupby("lag")["r"].mean()
            rows += [{"region": region, "participant": participant, "lag": int(k), "r": v}
                     for k, v in means.items() if k <= 10]
    return rows


def without_neighbours(folds, run, position, rng):
    """Two versions of each fold with equally small training sets.

    First, drop training trials right before or after a test trial. Second, drop as many
    training trials of the same tasks at random.
    """
    buffered, matched = [], []
    for train, test in folds:
        near = np.array(
            [np.any((run[test] == run[i]) & (np.abs(position[test] - position[i]) == 1))
             for i in train]
        )
        buffered.append((train[~near], test))
        dropped = np.zeros(len(train), bool)
        for r in np.unique(run):
            members = np.flatnonzero(run[train] == r)
            dropped[rng.choice(members, near[members].sum(), replace=False)] = True
        matched.append((train[~dropped], test))
    return buffered, matched


def separability_of_runs(brain):
    """For each pair of runs, how well "which of the two runs" predicts a trial's response.

    Runs 0 and 1 hold syllogisms, runs 2 and 3 transitive problems. If scanner drift between
    runs drove the task difference, two runs of one task would be just as easy to tell apart.
    """
    run = brain.problems["run"].to_numpy()
    rows = []
    for region, responses in brain.responses.items():
        for a, b in itertools.combinations(np.unique(run), 2):
            members = np.flatnonzero((run == a) | (run == b))
            label = run[members] == b
            plan = [inside(members, shuffled_folds(label, seed=s)) for s in SEEDS]
            kernel = similarity(standardise((run == b).astype(float)[:, None]))
            scores = score_single(kernel, Voxels.stack(responses), (plan, {}, "plain"))
            rows += [{"region": region, "run_a": a, "run_b": b, "same_task": a // 2 == b // 2,
                      "participant": p, "score": s} for p, s in zip(brain.participants, scores)]
    return rows


def part_b_neighbours(brain, single):
    save("part_b_lags", similarity_by_lag(brain))
    save("part_b_runs", separability_of_runs(brain))
    task = brain.problems["task"].to_numpy()
    run, position = brain.problems["run"].to_numpy(), brain.problems["position"].to_numpy()
    rng = np.random.default_rng(0)
    pairs = [without_neighbours(shuffled_folds(task, seed=s), run, position, rng)
             for s in range(1, 41)]
    rows = []
    for region, responses in brain.responses.items():
        voxels = Voxels.stack(responses)
        for name in ("trained, localised units", "task type"):
            for version, folds_by_seed in zip(("neighbours dropped", "random trials dropped"),
                                              zip(*pairs)):
                for reading in ("plain", "within"):
                    plan = folds_by_seed, {"tasks": task}, reading
                    scores = score_single(single[name], voxels, plan)
                    rows += [{"region": region, "features": name, "version": version,
                              "reading": reading, "participant": p, "score": s}
                             for p, s in zip(brain.participants, scores)]
    save("part_b_neighbours", rows)


def part_b(only_null=False):
    brain = data.reasoning()
    single, layered = reasoning_kernels(brain)
    if not only_null:
        part_b_neighbours(brain, single)
        part_b_scores(brain, single, layered)
    part_b_null(brain, single, layered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("part", nargs="?", choices=("a", "b", "null", "both"), default="both")
    part = parser.parse_args().part
    if part in ("a", "both"):
        part_a()
    if part in ("b", "null", "both"):
        part_b(only_null=part == "null")
