"""Checks on the analysis, ordered so the first failure is the one to fix.

1. Set-up that is already written for you.
2. Each function you write, on numbers small enough to check by hand.
3. The statistical behaviour those functions should have, on invented data.
4. Why the analysis respects people and avoids some exclusion rules.
5. The whole pipeline, on invented data and then on the real data if you have it.

Everything except the last three tests runs on data generated here.
"""

import json

import numpy as np
import persistence_analysis as pa
import pytest

HAVE_DATA = (pa.DEFAULT_DATA_DIR / "data" / "exp1" / "experiment_data.json").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="the real dataset has not been cloned")

# Puzzles per block, as in the real experiments.
DESIGN = {
    1: {"initial": 12, "final": 3},
    2: {"pretest": 3, "initial": 11, "final": 3},
    3: {"pretest": 1, "initial": 5, "final": 3},
}


def solve_probability(ability):
    return 1 / (1 + np.exp(-ability))


def fake_records(experiment, n_per_group, effect, seed):
    """Invented records in the layout of the real files.

    People differ in ability, which carries through every block. The assistant lifts the
    initial block for everyone in the AI group. `effect` shifts the AI group's ability in
    the final block only, so effect=0 means the assistant changes nothing afterwards.
    """
    rng = np.random.default_rng(seed)
    records = []
    for person in range(2 * n_per_group):
        ai = person % 2 == 0
        ability = rng.normal(0.5, 1.5)
        habit = rng.choice([0, 0.6, 1])  # how often this person messages the assistant
        for block, n_puzzles in DESIGN[experiment].items():
            helped = ai and block == "initial"
            shift = effect if ai and block == "final" else 0
            p = 0.9 if helped else solve_probability(ability + shift)
            for _ in range(n_puzzles):
                solved = bool(rng.random() < p)
                chat = [
                    {"sender": "user", "message": "PRIVATE", "timestamp": 0},
                    {"sender": "assistant", "message": "PRIVATE", "timestamp": 1},
                ]
                records.append(
                    {
                        "participant_id": f"p{person}",
                        "condition": "AI" if ai else "control",
                        "puzzle_type": block,
                        "solved": solved,
                        "skipped": bool(not solved and rng.random() < 0.3),
                        "chatlog": chat if helped and rng.random() < habit else [],
                    }
                )
    return records


def write_dataset(folder, n_per_group=40, effect=0.0, seed=0):
    for experiment in DESIGN:
        path = folder / "data" / f"exp{experiment}" / "experiment_data.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(fake_records(experiment, n_per_group, effect, seed)))
    return folder


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("fake"))


@pytest.fixture(scope="module")
def null_trials(tmp_path_factory):
    """Many people, and no effect of the assistant on the final block."""
    folder = tmp_path_factory.mktemp("null")
    return pa.load_trials(write_dataset(folder, n_per_group=1500, effect=0.0, seed=1))


def group_scores(rng, n_treated, n_control, shift=0.0):
    """Final-block rates (0, 1/3, 2/3 or 1), with the AI group shifted by `shift`."""
    return (
        rng.binomial(3, 0.6 + shift, n_treated) / 3,
        rng.binomial(3, 0.6, n_control) / 3,
    )


# --- 1. Set-up (passes on the untouched starter) ----------------------------------------


def test_loader_counts_messages_and_drops_the_text(dataset):
    trials = pa.load_trials(dataset)
    assert len(trials) == 80 * (15 + 17 + 9)
    assert trials["participant"].nunique() == 3 * 80, "the same ID in two files is two people"
    assert set(trials["messages"]) == {0, 1}, "only the person's own messages count"
    assert (trials.loc[trials["block"] != "initial", "messages"] == 0).all()
    assert not trials.astype(str).isin(["PRIVATE"]).any().any(), "chat text must not be kept"


def test_missing_data_says_how_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="git clone https://github.com/graliuce"):
        pa.load_trials(tmp_path)
    with pytest.raises(SystemExit, match="git clone"):
        pa.main(["--data", str(tmp_path), "--out", str(tmp_path / "figures")])


# --- 2. Your functions, by hand ---------------------------------------------------------


def test_participant_rates_by_hand():
    rows = [
        ("a", 1, "final", 1, 0),
        ("a", 1, "final", 1, 0),
        ("a", 1, "final", 0, 1),
        ("a", 1, "initial", 0, 0),  # a different block, so it must be ignored
        ("b", 0, "final", 0, 0),
        ("b", 0, "final", 1, 0),
        ("b", 0, "final", 0, 0),
    ]
    columns = ["participant", "ai", "block", "solved", "skipped"]
    trials = pa.pd.DataFrame(rows, columns=columns).assign(experiment=1)
    solved = pa.participant_rates(trials, "final", "solved").set_index("participant")
    assert len(solved) == 2, "there should be one row per person"
    assert solved.loc["a", "rate"] == pytest.approx(2 / 3)
    assert solved.loc["b", "rate"] == pytest.approx(1 / 3)
    assert solved.loc["a", "ai"] == 1 and solved.loc["b", "ai"] == 0
    skipped = pa.participant_rates(trials, "final", "skipped").set_index("participant")
    assert skipped.loc["a", "rate"] == pytest.approx(1 / 3)


def test_mean_difference_by_hand():
    assert pa.mean_difference([0, 1], [1, 1]) == pytest.approx(-0.5), "AI minus control"


@pytest.mark.parametrize(
    "treated, control, expected",
    [
        ([2, 4], [1, 3], 1 / np.sqrt(2)),  # both variances are 2
        ([1, 3], [2, 4], -1 / np.sqrt(2)),  # swapping the groups flips the sign
        ([1, 2, 3], [0, 4], 0.0),  # equal means
        ([0, 0, 0], [0, 0], 0.0),  # nobody varies and the groups agree
        ([3, 5, 7, 9], [1, 3], 4 / np.sqrt((3 * 20 / 3 + 1 * 2) / 4)),  # unequal sizes
    ],
)
def test_cohens_d_by_hand(treated, control, expected):
    assert pa.cohens_d(treated, control) == pytest.approx(expected)


def test_bootstrap_interval_with_no_variation_has_no_width():
    rng = np.random.default_rng(0)
    low, high = pa.bootstrap_interval([1, 1, 1], [0, 0], pa.mean_difference, 50, rng)
    assert (low, high) == (1, 1), "the groups must be resampled separately, not mixed"


def test_permutation_differences_only_move_labels():
    rng = np.random.default_rng(0)
    # One solver among four people: the AI group of 1 either has them (+1) or not (-1/3).
    differences = pa.permutation_differences(np.array([1.0]), np.zeros(3), 2000, rng)
    assert len(differences) == 2000
    assert set(np.round(differences, 6)) == {1.0, -0.333333}
    assert np.mean(differences > 0) == pytest.approx(0.25, abs=0.04)


def test_permutation_p_value_by_hand():
    shuffled = np.array([0.5, -0.5, 0.1])
    assert pa.permutation_p_value(0.5, shuffled) == pytest.approx(3 / 4)
    assert pa.permutation_p_value(-0.5, shuffled) == pytest.approx(3 / 4), "use both tails"
    assert pa.permutation_p_value(2.0, shuffled) == pytest.approx(1 / 4), "never zero"
    tie = np.array([0.1 + 0.2])  # equals 0.3 except for rounding
    assert pa.permutation_p_value(-0.3, -tie) == pa.permutation_p_value(0.3, tie) == 1
    assert pa.permutation_p_value(0.1 + 0.2, np.array([0.3])) == 1, "rounding broke a tie"


# --- 3. Statistical behaviour -----------------------------------------------------------


def test_bootstrap_interval_is_reproducible_and_brackets_the_estimate():
    treated, control = group_scores(np.random.default_rng(3), 60, 40)
    first, second = (
        pa.bootstrap_interval(treated, control, pa.cohens_d, 500, np.random.default_rng(9))
        for _ in range(2)
    )
    assert first == second
    assert first[0] < pa.cohens_d(treated, control) < first[1]


def test_bootstrap_interval_covers_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(4)
    true_difference, n_studies = -0.15, 300
    covered = 0
    for _ in range(n_studies):
        treated, control = group_scores(rng, 70, 50, shift=true_difference)
        low, high = pa.bootstrap_interval(treated, control, pa.mean_difference, 300, rng)
        covered += low <= true_difference <= high
    assert 0.89 <= covered / n_studies <= 0.985


def test_permutation_p_is_small_when_there_is_a_real_difference():
    rng = np.random.default_rng(5)
    treated, control = group_scores(rng, 150, 150, shift=-0.2)
    observed = pa.mean_difference(treated, control)
    shuffled = pa.permutation_differences(treated, control, 1000, rng)
    assert pa.permutation_p_value(observed, shuffled) < 0.01


def test_permutation_p_is_roughly_uniform_when_there_is_none():
    rng = np.random.default_rng(6)
    p_values = []
    for _ in range(300):
        treated, control = group_scores(rng, 60, 50)
        shuffled = pa.permutation_differences(treated, control, 200, rng)
        observed = pa.mean_difference(treated, control)
        p_values.append(pa.permutation_p_value(observed, shuffled))
    p_values = np.array(p_values)
    assert np.mean(p_values < 0.05) < 0.09, "false alarms should be about 5%"
    assert 0.15 < np.mean(p_values < 0.25) < 0.34
    assert 0.36 < np.mean(p_values < 0.5) < 0.60


# --- 4. People, not puzzles; and who gets left out --------------------------------------


def null_study(rng, n_people=100, n_puzzles=3):
    """Final-block puzzles from people who differ in ability, with no true effect."""
    ability = np.repeat(rng.normal(0, 2, n_people), n_puzzles)
    return pa.pd.DataFrame(
        {
            "experiment": 1,
            "participant": np.repeat(np.arange(n_people), n_puzzles),
            "ai": np.repeat(np.arange(n_people) % 2, n_puzzles),
            "solved": (rng.random(len(ability)) < solve_probability(ability)).astype(int),
        }
    )


def test_ignoring_people_gives_false_alarms_and_clustering_fixes_it():
    rng = np.random.default_rng(7)
    false_alarms = {True: 0, False: 0}
    n_studies = 300
    for _ in range(n_studies):
        trials = null_study(rng)
        for clustered in false_alarms:
            _, low, high = pa.puzzle_effect(trials, "solved", clustered=clustered)
            false_alarms[clustered] += not low <= 0 <= high
    assert false_alarms[False] / n_studies > 0.10, "treating puzzles as independent"
    assert false_alarms[True] / n_studies < 0.09, "clustering by person"


def test_puzzle_and_people_analyses_agree_on_the_size_of_the_effect(dataset):
    trials = pa.load_trials(dataset)
    table = pa.participant_table(trials)
    second = table[table["experiment"] == 2]
    final = pa.final_block_trials(trials, table)
    by_puzzle = pa.puzzle_effect(final[final["experiment"] == 2], "solved")
    by_person = pa.people_effect(second, "solved")
    raw = pa.mean_difference(*pa.split_groups(second, "solved"))
    assert by_person[0] == pytest.approx(raw)
    assert by_puzzle == pytest.approx(by_person, abs=0.01)


def test_excluding_on_the_assisted_block_invents_an_effect(null_trials):
    """The assistant does nothing to the final block here, by construction."""
    table = pa.participant_table(null_trials)

    def change_from_excluding(experiment):
        everyone = table[table["experiment"] == experiment]
        kept = everyone[pa.passes_paper_rule(everyone)]
        before, after = (pa.cohens_d(*pa.split_groups(t, "solved")) for t in (everyone, kept))
        return after - before

    assert change_from_excluding(1) < -0.1, "a rule on the initial block makes AI look harmful"
    assert abs(change_from_excluding(2)) < 0.05, "a rule on the pretest does not"


# --- 5. The whole pipeline --------------------------------------------------------------


def test_every_planned_analysis_is_reported(dataset):
    variants = pa.run_variants(pa.load_trials(dataset))
    assert not variants.duplicated(["outcome", "scope", "analysis"]).any()
    assert set(variants["outcome"]) == {"solved", "skipped"}
    # Five analyses on the three scopes with a pretest, three on the two without.
    assert (variants.groupby("outcome").size() == 5 * 3 + 3 * 2).all()
    assert variants[["estimate", "low", "high"]].notna().all().all()
    assert (variants["low"] < variants["estimate"]).all()
    assert (variants["estimate"] < variants["high"]).all()


def check_figures(folder):
    figures = sorted(folder.glob("*.png"))
    assert len(figures) == 6
    assert all(figure.stat().st_size < 150_000 for figure in figures)


def test_figure_command_on_invented_data(dataset, tmp_path):
    pa.main(["--data", str(dataset), "--out", str(tmp_path), "--resamples", "50"])
    check_figures(tmp_path)


@needs_data
def test_real_data_has_the_expected_people():
    table = pa.participant_table(pa.load_trials())
    sizes = table.groupby(["experiment", "ai"]).size()
    assert sizes.to_dict() == {
        (1, 0): 161, (1, 1): 191,
        (2, 0): 318, (2, 1): 348,
        (3, 0): 97, (3, 1): 104,
    }  # fmt: skip


@needs_data
@pytest.mark.parametrize(
    "experiment, everyone, paper_rule", [(1, -0.05, -0.39), (2, -0.17, -0.19), (3, -0.34, -0.41)]
)
def test_real_effect_sizes(experiment, everyone, paper_rule):
    table = pa.participant_table(pa.load_trials())
    table = table[table["experiment"] == experiment]
    kept = table[pa.passes_paper_rule(table)]
    assert pa.cohens_d(*pa.split_groups(table, "solved")) == pytest.approx(everyone, abs=0.006)
    assert pa.cohens_d(*pa.split_groups(kept, "solved")) == pytest.approx(paper_rule, abs=0.006)


@needs_data
def test_figure_command_on_the_real_data(tmp_path):
    pa.main(["--out", str(tmp_path), "--resamples", "50"])
    check_figures(tmp_path)
