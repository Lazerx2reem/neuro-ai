"""Checks on the bandit models. Most need a second or less; none needs the network.

They run from simple to scientific: the task, then each piece on numbers you can check by
hand, then whether the method finds answers that are known in advance.
"""

import math

import numpy as np
import pandas as pd
import pytest

import bandit_figures
import bandit_llm
import bandit_models as bm
import bandit_task as task

needs_human_data = pytest.mark.skipif(
    not task.human_table_path().exists(),
    reason="human data not downloaded; run support/bandit_task.py once",
)

# Three visits to one casino, small enough to work through on paper:
# first machine wins, first machine loses, second machine wins.
SHORT = task.Session(casinos=[0, 0, 0], choices=[0, 0, 1], wins=[1, 0, 1])


def logistic(x):
    return 1 / (1 + math.exp(-x))


# --- 1. The task ------------------------------------------------------------------------


def test_transcript_lines_become_rows():
    text = (
        "Some instructions.\n\n"
        "You go to casino 4. You can choose between machines M and Y. "
        "You press <<Y>> and receive 0.0 points.\n"
        "You go to casino 1. You can choose between machines Q and B. "
        "You press <<Q>> and receive 0.5 points.\n"
    )
    table = task.parse_transcript(text, participant=7)
    assert table["casino"].tolist() == [4, 1]
    assert table["trial"].tolist() == [1, 2]
    session = task.sessions_from_table(table)[7]
    assert (session.casinos, session.choices, session.wins) == ([3, 0], [1, 0], [0, 1])


def test_every_casino_is_visited_24_times():
    order = task.casino_order(np.random.default_rng(0))
    assert [order.count(casino) for casino in range(4)] == [24] * 4


def test_switching_is_counted_within_a_casino():
    # Casino 0: first, first, second. Casino 1 in between must not count as a switch.
    session = task.Session(casinos=[0, 1, 0, 0], choices=[0, 1, 0, 1], wins=[1, 1, 0, 0])
    summary = task.describe(session)
    assert summary["switch"] == 0.5
    assert summary["switch_after_win"] == 0
    assert summary["switch_after_loss"] == 1


def test_machines_keep_their_number_when_the_listing_order_changes():
    # The person picks Q twice. The second time it is listed second instead of first.
    text = "".join(
        f"You go to casino 1. You can choose between machines {pair}. "
        "You press <<Q>> and receive 0.5 points.\n"
        for pair in ("Q and B", "B and Q")
    )
    session = task.sessions_from_table(task.parse_transcript(text, participant=0))[0]
    assert session.choices == [0, 0]


def test_repeat_rate_tells_a_place_in_the_list_from_a_machine():
    rows = [(0, t, 1, *pair) for t, pair in enumerate(["QB", "BQ", "QB", "BQ"], start=1)]
    table = pd.DataFrame(rows, columns=["participant", "trial", "casino", "option_a", "option_b"])
    follows_machine = table.assign(choice="Q")
    assert task.repeat_rate_by_position(follows_machine) == (1, 1)
    follows_place = table.assign(choice=table["option_b"])
    assert task.repeat_rate_by_position(follows_place)[0] == 0


# --- 2. The choice rule and the learning rule, by hand ----------------------------------


def test_softmax_matches_the_formula():
    assert bm.softmax_first((0.5, 0.5), 5) == pytest.approx(0.5)
    assert bm.softmax_first((1, 0), 2) == pytest.approx(0.8808, abs=1e-4)
    assert bm.softmax_first((0, 0), 5, bonuses=(1, 0)) == pytest.approx(0.7311, abs=1e-4)


def test_softmax_treats_both_machines_alike():
    first = bm.softmax_first((0.8, 0.3), 4, bonuses=(0.0, 0.5))
    second = bm.softmax_first((0.3, 0.8), 4, bonuses=(0.5, 0.0))
    assert first + second == pytest.approx(1)


def test_inverse_temperature_goes_from_guessing_to_always_the_best():
    assert bm.softmax_first((1, 0), 0) == pytest.approx(0.5)
    assert bm.softmax_first((1, 0), 1000) == pytest.approx(1), "huge scores must not overflow"
    assert bm.softmax_first((0, 1), 1000) == pytest.approx(0), "huge scores must not overflow"


def test_learning_changes_only_the_chosen_machine():
    agent = bm.QLearner(lr_positive=0.4, lr_negative=0.2, inverse_temperature=5)
    agent.learn(casino=2, choice=0, win=1)
    assert agent.values[2] == pytest.approx([0.7, 0.5])
    agent.learn(casino=2, choice=1, win=0)
    assert agent.values[2] == pytest.approx([0.7, 0.4])
    assert agent.values[0] == [0.5, 0.5], "other casinos must keep their values"


def test_stickiness_follows_the_last_choice_in_the_same_casino():
    agent = bm.QLearner(0.0, 0.0, inverse_temperature=5, stickiness=2)
    agent.learn(casino=1, choice=0, win=0)
    assert agent.probability_of_first(1) == pytest.approx(logistic(2))
    agent.learn(casino=1, choice=1, win=0)
    assert agent.probability_of_first(1) == pytest.approx(logistic(-2))
    assert agent.probability_of_first(3) == pytest.approx(0.5)


def test_win_stay_lose_shift():
    agent = bm.WinStayLoseShift(noise=0.2)
    assert agent.probability_of_first(0) == 0.5
    agent.learn(0, choice=0, win=1)
    assert agent.probability_of_first(0) == pytest.approx(0.9)
    agent.learn(0, choice=0, win=0)
    assert agent.probability_of_first(0) == pytest.approx(0.1)


# --- 3. The likelihood, by hand ---------------------------------------------------------


def test_likelihood_of_a_coin_flipper():
    session = bm.simulate(bm.MODELS["q"], (0.3, 5), np.random.default_rng(0))
    nll = bm.negative_log_likelihood(bm.SideBias(0.5), session)
    assert nll == pytest.approx(96 * math.log(2))


def test_likelihood_of_three_choices_by_hand():
    # Values of the two machines before each choice, with learning rate 0.5:
    # (0.5, 0.5), then a win on the first: (0.75, 0.5), then a loss on it: (0.375, 0.5).
    expected = -(
        math.log(0.5) + math.log(logistic(4 * 0.25)) + math.log(1 - logistic(4 * -0.125))
    )
    nll = bm.negative_log_likelihood(bm.QLearner(0.5, 0.5, 4), SHORT)
    assert nll == pytest.approx(expected)


def test_impossible_choices_cost_a_lot_but_not_infinity():
    stubborn = bm.QLearner(1, 1, inverse_temperature=0, stickiness=1000)
    nll = bm.negative_log_likelihood(stubborn, SHORT)
    assert 20 < nll < math.inf


def test_richer_models_contain_plain_q_learning():
    session = bm.simulate(bm.MODELS["q"], (0.3, 5), np.random.default_rng(1))
    plain, sticky, two_rates = (
        bm.negative_log_likelihood(bm.MODELS[name].build(*parameters), session)
        for name, parameters in [
            ("q", (0.3, 5)),
            ("sticky", (0.3, 5, 0)),
            ("two_rates", (0.3, 0.3, 5)),
        ]
    )
    assert plain == pytest.approx(sticky)
    assert plain == pytest.approx(two_rates)


def test_bic_charges_for_parameters():
    assert bm.bic(nll=40, n_parameters=2, n_trials=96) == pytest.approx(89.13, abs=0.01)
    assert bm.bic(40, 3, 96) - bm.bic(40, 2, 96) == pytest.approx(math.log(96))


# --- 4. Does the method find answers that are known in advance? -------------------------


def test_fitted_parameters_beat_the_true_ones():
    model, true = bm.MODELS["two_rates"], (0.4, 0.1, 6)
    session = bm.simulate(model, true, np.random.default_rng(2))
    fit = bm.fit_model(model, session)
    # The fit is the best possible explanation of these choices, so even the parameters
    # that generated them cannot do better.
    assert fit.nll <= bm.negative_log_likelihood(model.build(*true), session) + 1e-6


def test_a_learner_is_recognised_as_a_learner():
    rng = np.random.default_rng(3)
    for _ in range(5):
        session = bm.simulate(bm.MODELS["q"], (0.3, 8), rng)
        fits = bm.fit_all_models(session)
        assert fits["q"].bic < fits["bias"].bic - 10


def test_coin_flips_are_not_mistaken_for_learning():
    rng = np.random.default_rng(4)
    winners = [
        bm.winner(bm.fit_all_models(bm.simulate(bm.MODELS["bias"], (0.5,), rng)))
        for _ in range(10)
    ]
    assert winners.count("bias") + winners.count("wsls") >= 9


def test_long_sessions_recover_parameters_closely():
    # 25 times the usual number of trials, so little noise is left.
    rng = np.random.default_rng(5)
    casinos = np.tile(np.arange(4), 600).tolist()
    model, true = bm.MODELS["two_rates"], (0.3, 0.1, 5)
    session = bm.simulate(model, true, rng, casinos=casinos)
    fitted = list(bm.fit_model(model, session, n_starts=3).parameters.values())
    assert fitted[:2] == pytest.approx(true[:2], abs=0.05)
    assert fitted[2] == pytest.approx(true[2], abs=1)


def test_parameter_recovery_at_the_real_session_length():
    table = bm.parameter_recovery(bm.MODELS["sticky"], n_agents=30)
    assert len(table) == 30
    assert list(table)[:3] == ["true_lr", "true_beta", "true_stickiness"]
    correlations = bm.recovery_correlations(table)
    assert correlations["lr"] > 0.6
    assert correlations["beta"] > 0.4, "noisier than the others, but not hopeless"
    assert correlations["stickiness"] > 0.85


def test_pure_stickiness_can_pass_for_unequal_learning_rates():
    rng = np.random.default_rng(6)
    gaps = []
    for _ in range(12):
        session = bm.simulate(bm.MODELS["sticky"], (0.2, 5, 1.5), rng)
        fitted = bm.fit_model(bm.MODELS["two_rates"], session).parameters
        gaps.append(fitted["lr_positive"] - fitted["lr_negative"])
    assert np.median(gaps) > 0.05, "the agents had one learning rate, yet the fit shows two"


# --- 5. Real data -----------------------------------------------------------------------


@needs_human_data
def test_human_data_have_the_expected_shape():
    table = task.load_human_table()
    sessions = task.sessions_from_table(table)
    assert len(sessions) == 44
    assert all(len(session) == 96 for session in sessions.values())
    odds = task.observed_odds(table).to_numpy()
    np.testing.assert_allclose(odds, task.CASINO_ODDS, atol=0.06)


@needs_human_data
def test_most_people_learn():
    sessions = list(task.sessions_from_table(task.load_human_table()).values())[:10]
    fits = [bm.fit_all_models(session) for session in sessions]
    learners = [min(f["q"].bic, f["two_rates"].bic) < f["bias"].bic for f in fits]
    assert np.mean(learners) >= 0.7


@pytest.mark.parametrize("path", sorted(task.LLM_RUN_DIR.glob("*.csv")), ids=lambda p: p.stem)
def test_saved_language_model_runs_are_complete(path):
    table = task.load_llm_table(path.stem)
    offered = (table["choice"] == table["option_a"]) | (table["choice"] == table["option_b"])
    assert offered.all()
    assert (table.groupby(["participant", "casino"]).size() == 24).all()
    assert (table["option_a"] != table["option_b"]).all()


# --- 6. The language-model runner, without a language model -----------------------------


def fake_reply(answer, logprobs):
    top = [{"token": token, "logprob": value} for token, value in logprobs.items()]
    return {"response": answer, "logprobs": [{"top_logprobs": top}]}


def test_a_valid_reply_is_taken_as_it_is():
    reply = fake_reply("K", {"K": math.log(0.2), "B": math.log(0.6)})
    choice, valid, p_first = bandit_llm.choose(reply, "B", "K", np.random.default_rng(0))
    assert (choice, valid) == ("K", True)
    assert p_first == pytest.approx(0.75), "0.6 / (0.6 + 0.2)"


def test_an_invalid_reply_is_replaced_by_a_draw_from_the_models_own_odds():
    reply = fake_reply("casino", {"casino": -0.1, "K": math.log(0.01), "B": math.log(0.03)})
    rng = np.random.default_rng(0)
    replies = [bandit_llm.choose(reply, "B", "K", rng) for _ in range(400)]
    assert not any(valid for _, valid, _ in replies)
    assert np.mean([choice == "B" for choice, _, _ in replies]) == pytest.approx(0.75, abs=0.06)


# --- 7. The figure command --------------------------------------------------------------


@needs_human_data
def test_the_command_writes_seven_small_figures(tmp_path):
    bandit_figures.main(["--out", str(tmp_path), "--agents", "3", "--people", "4"])
    figures = sorted(tmp_path.glob("*.png"))
    assert len(figures) == 7
    assert all(figure.stat().st_size < 150_000 for figure in figures)
