"""Five small models of choice in a bandit task: simulate them, fit them, compare them.

Each model is an agent with two methods:

    probability_of_first(casino)       how likely it is to pick the machine listed first
    learn(casino, choice, win)         what it takes away from the outcome

That is all a cognitive model needs. Simulation asks for a probability and flips a coin.
Fitting asks for the same probability and scores it against what a participant chose.

This is the version for you to finish. Four pieces are marked TODO; everything else already
works. Do them in order and run the tests after each one:

    NEURO_IMPL=starter uv run pytest projects/02-bandit-humans-vs-llm -q -x

When all four are done, write your figures from the repository root:

    NEURO_IMPL=starter uv run python projects/02-bandit-humans-vs-llm/support/bandit_figures.py
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from bandit_task import CASINO_ODDS, Session, casino_order  # noqa: E402

# A probability of exactly 0 would make the log-likelihood infinite.
SMALLEST_PROBABILITY = 1e-12


# --------------------------------------------------------------------------------------
# The choice rule and the learning rule
# --------------------------------------------------------------------------------------


def softmax_first(values, inverse_temperature, bonuses=(0.0, 0.0)):
    """Probability of choosing the first of two options.

    Each option gets a score, inverse_temperature * value + bonus, and is chosen with
    probability proportional to exp(score). With two options, only the difference between
    the scores matters.

    Example: values (1, 0) with inverse temperature 2 should give 0.881, and equal values
    with bonuses (1, 0) should give 0.731.
    """
    # ----------------------------------------------------------------------------------
    # TODO 1: return the probability of choosing the first option.
    #
    # Step 1: find the first option's advantage, which is its score minus the other's.
    # Step 2: turn that into a probability: 1 / (1 + exp(-advantage)).
    #         Hint: this is the logistic function, the output layer of logistic regression.
    # Step 3: call softmax_first((1, 0), 1000), then softmax_first((0, 1), 1000). One of them
    #         overflows. For a negative advantage, use the equal form
    #         exp(advantage) / (1 + exp(advantage)).
    # Use math.exp here, not np.exp: this runs millions of times and math is far faster on
    # single numbers.
    # ----------------------------------------------------------------------------------
    raise NotImplementedError("TODO 1: write softmax_first() in starter/bandit_models.py")


def updated_value(value, win, lr_positive, lr_negative):
    """The value of a machine after seeing whether it paid out (win = 1 or 0).

    This is `asymmetric_update` from project 1, for one machine at a time.
    """
    error = win - value
    rate = lr_positive if error > 0 else lr_negative
    return value + rate * error


# --------------------------------------------------------------------------------------
# The agents
# --------------------------------------------------------------------------------------


class SideBias:
    """Never learns. Picks the first-listed machine with a fixed probability."""

    def __init__(self, p_first):
        self.p_first = p_first

    def probability_of_first(self, casino):
        return self.p_first

    def learn(self, casino, choice, win):
        pass


class WinStayLoseShift:
    """Repeats the last choice in this casino after a win and switches after a loss.

    With probability `noise` it ignores that rule and picks either machine at random.
    """

    def __init__(self, noise):
        self.noise = noise
        self.planned = [None] * 4

    def probability_of_first(self, casino):
        if self.planned[casino] is None:
            return 0.5
        return self.noise / 2 + (1 - self.noise) * (self.planned[casino] == 0)

    def learn(self, casino, choice, win):
        self.planned[casino] = choice if win else 1 - choice


class QLearner:
    """Learns a value for every machine from prediction errors. Covers three of the models.

    lr_positive, lr_negative   learning rates for good and bad surprises (equal in plain
                               Q-learning)
    inverse_temperature        how strongly choices follow the values
    stickiness                 bonus for the machine chosen last time in this casino

    Values are on a 0-to-1 scale (the chance of a win) and start at 0.5, as in the paper.
    """

    def __init__(self, lr_positive, lr_negative, inverse_temperature, stickiness=0.0):
        self.lr_positive = lr_positive
        self.lr_negative = lr_negative
        self.inverse_temperature = inverse_temperature
        self.stickiness = stickiness
        self.values = [[0.5, 0.5] for _ in range(4)]
        self.bonuses = [[0.0, 0.0] for _ in range(4)]

    def probability_of_first(self, casino):
        return softmax_first(self.values[casino], self.inverse_temperature, self.bonuses[casino])

    def learn(self, casino, choice, win):
        """Update the chosen machine's value and move the bonus to it.

        Example: with learning rates 0.4 and 0.2, a first win on machine 0 moves its value
        from 0.5 to 0.7; a first loss moves it to 0.4.
        """
        # ------------------------------------------------------------------------------
        # TODO 2: update what the agent knows after one outcome. Return nothing.
        #
        # Step 1: replace the value of the chosen machine, self.values[casino][choice], using
        #         updated_value() from above. The other machine keeps its value.
        # Step 2: set self.bonuses[casino] so that the machine just chosen has the bonus
        #         self.stickiness and the other one has 0.
        # Hint: only this casino changes. The other three keep their values and bonuses.
        # ------------------------------------------------------------------------------
        raise NotImplementedError("TODO 2: write QLearner.learn() in starter/bandit_models.py")


# --------------------------------------------------------------------------------------
# The five models
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    """A way to build an agent from a list of parameters, plus what fitting needs to know."""

    label: str
    build: callable
    parameters: tuple
    bounds: tuple  # the values that fitting may consider
    typical: tuple  # the range that simulated agents are drawn from


LEARNING_RATE, TYPICAL_LEARNING_RATE = (0.0, 1.0), (0.05, 0.95)
TEMPERATURE, TYPICAL_TEMPERATURE = (0.0, 30.0), (1.0, 12.0)

MODELS = {
    "bias": Model("Side bias", SideBias, ("p_first",), ((0.01, 0.99),), ((0.2, 0.8),)),
    "wsls": Model(
        "Win-stay/lose-shift", WinStayLoseShift, ("noise",), ((0.01, 1.0),), ((0.1, 0.7),)
    ),
    "q": Model(
        "Q-learning",
        lambda lr, beta: QLearner(lr, lr, beta),
        ("lr", "beta"),
        (LEARNING_RATE, TEMPERATURE),
        (TYPICAL_LEARNING_RATE, TYPICAL_TEMPERATURE),
    ),
    "sticky": Model(
        "Q + stickiness",
        lambda lr, beta, stickiness: QLearner(lr, lr, beta, stickiness),
        ("lr", "beta", "stickiness"),
        (LEARNING_RATE, TEMPERATURE, (-10.0, 10.0)),
        (TYPICAL_LEARNING_RATE, TYPICAL_TEMPERATURE, (-1.0, 3.0)),
    ),
    "two_rates": Model(
        "Q, two learning rates",
        QLearner,
        ("lr_positive", "lr_negative", "beta"),
        (LEARNING_RATE, LEARNING_RATE, TEMPERATURE),
        (TYPICAL_LEARNING_RATE, TYPICAL_LEARNING_RATE, TYPICAL_TEMPERATURE),
    ),
}


# --------------------------------------------------------------------------------------
# Simulate
# --------------------------------------------------------------------------------------


def simulate(model, parameters, rng, casinos=None, odds=CASINO_ODDS):
    """Let an agent with known parameters play the task. Returns a Session."""
    agent = model.build(*parameters)
    casinos = casino_order(rng) if casinos is None else casinos
    choices, wins = [], []
    for casino in casinos:
        choice = int(rng.random() >= agent.probability_of_first(casino))
        win = int(rng.random() < odds[casino][choice])
        agent.learn(casino, choice, win)
        choices.append(choice)
        wins.append(win)
    return Session(casinos, choices, wins, odds)


def typical_parameters(model, rng):
    """Draw one agent's parameters from the model's typical range."""
    return [rng.uniform(low, high) for low, high in model.typical]


# --------------------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fit:
    """The best parameters found for one model on one session."""

    parameters: dict
    nll: float  # negative log-likelihood; lower is better
    bic: float  # the same, plus a penalty for each parameter; lower is better


def negative_log_likelihood(agent, session):
    """How badly the agent predicts the choices in a session. Lower is better.

    Trial by trial: ask the agent for its probability of the choice that was really made,
    add minus the log of it, then let the agent learn from the real choice and outcome.

    Example: an agent that always says 0.5 scores log(2) = 0.693 per trial, whatever the
    participant did.
    """
    # ----------------------------------------------------------------------------------
    # TODO 3: return the negative log-likelihood of the whole session, a single number.
    #
    # Loop over the trials with zip(session.casinos, session.choices, session.wins):
    # Step 1: ask agent.probability_of_first(casino).
    # Step 2: turn it into the probability of the choice that was made (0 = first machine).
    # Step 3: add -math.log(probability) to the total. Use at least SMALLEST_PROBABILITY,
    #         because log(0) is an error.
    # Step 4: call agent.learn(casino, choice, win).
    # Hint: the order matters. If the agent learns before you ask, it has seen the answer.
    # ----------------------------------------------------------------------------------
    raise NotImplementedError(
        "TODO 3: write negative_log_likelihood() in starter/bandit_models.py"
    )


def bic(nll, n_parameters, n_trials):
    """Bayesian information criterion: misfit plus log(n_trials) per free parameter."""
    return 2 * nll + n_parameters * math.log(n_trials)


def fit_model(model, session, n_starts=8, seed=0):
    """Maximum-likelihood fit within the model's bounds, from several random starts.

    A search that walks downhill can stop in a dip that is not the lowest one. Starting it
    from several places and keeping the best result makes that much less likely.
    """
    rng = np.random.default_rng(seed)
    lows, highs = np.transpose(model.bounds)

    def loss(parameters):
        return negative_log_likelihood(model.build(*parameters), session)

    best = min(
        (
            minimize(loss, rng.uniform(lows, highs), bounds=model.bounds, method="L-BFGS-B")
            for _ in range(n_starts)
        ),
        key=lambda result: result.fun,
    )
    return Fit(
        parameters=dict(zip(model.parameters, best.x.tolist())),
        nll=float(best.fun),
        bic=bic(float(best.fun), len(model.parameters), len(session)),
    )


def fit_all_models(session):
    """Fit all five models to one session. Returns {model name: Fit}."""
    return {name: fit_model(model, session) for name, model in MODELS.items()}


def winner(fits):
    """Name of the model with the lowest BIC."""
    return min(fits, key=lambda name: fits[name].bic)


# --------------------------------------------------------------------------------------
# Check the method on agents whose answers are known
# --------------------------------------------------------------------------------------


def parameter_recovery(model, n_agents, seed=0):
    """Simulate agents with known parameters, fit them, and set the two side by side.

    Returns a table with one row per agent and, for each parameter, the columns
    "true_<name>" and "fitted_<name>".
    """
    # ----------------------------------------------------------------------------------
    # TODO 4: return the table described above.
    #
    # Make one generator, rng = np.random.default_rng(seed). Then, for each agent:
    # Step 1: draw its parameters with typical_parameters(model, rng).
    # Step 2: let it play the task with simulate(model, true_parameters, rng).
    # Step 3: fit the same model to that session with fit_model(model, session).
    # Step 4: keep one row holding the true and the fitted value of every parameter.
    # Hint: model.parameters has the names, in the same order as the drawn values.
    # Hint: pd.DataFrame(a_list_of_dictionaries) makes the table.
    # ----------------------------------------------------------------------------------
    raise NotImplementedError("TODO 4: write parameter_recovery() in starter/bandit_models.py")


def recovery_correlations(table):
    """Spearman (rank) correlation between true and fitted values, for each parameter."""
    names = [column.removeprefix("true_") for column in table if column.startswith("true_")]
    return {
        name: table[f"true_{name}"].corr(table[f"fitted_{name}"], method="spearman")
        for name in names
    }


def confusion_matrix(simulated, chosen):
    """Share of sessions simulated by each model (row) that each model (column) won."""
    simulated, chosen = pd.Series(simulated, name="simulated"), pd.Series(chosen, name="winner")
    counts = pd.crosstab(simulated, chosen, normalize="index")
    return counts.reindex(index=list(MODELS), columns=list(MODELS), fill_value=0.0)
