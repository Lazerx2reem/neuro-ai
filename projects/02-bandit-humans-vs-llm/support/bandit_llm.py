"""Run a local language model through the four-casino task and save its choices.

Needs an Ollama server with the model pulled. The project already includes the runs, so
you only need this to repeat or change the experiment. From the repository root:

    uv run python projects/02-bandit-humans-vs-llm/support/bandit_llm.py --runs 2 --name pilot

Each run is a fresh start of the same model. Runs differ in the shuffled set-up (order of
visits, machine letters, which casino has which odds) and in the random seed used to
sample the model's answers. They are repeats of one subject, not different subjects.
"""

import argparse
import json
import math
import time
import urllib.request

import numpy as np
import pandas as pd
from bandit_task import CASINO_ODDS, LLM_RUN_DIR, PROJECT, WIN_POINTS, casino_order

OLLAMA = "http://localhost:11434"
LOG_DIR = PROJECT.parents[1] / "data" / "llm-logs" / "02-bandit"

# The opening lines of the Psych-101 transcripts, word for word.
INSTRUCTIONS = (
    "You are going to visit four different casinos (named 1, 2, 3, and 4) 24 times each.\n"
    "Each casino owns two slot machines that return either 0 or 0.5 points stochastically "
    "with different probabilities.\n"
    "You can play one of the machines in order to win points by pressing the corresponding key.\n"
    "Your goal is to maximize the sum of received points within all visits.\n\n"
)
OFFER = "You go to casino {casino}. You can choose between machines {a} and {b}."
OUTCOME = " You press <<{choice}>> and receive {points:.1f} points.\n"
QUESTION = "\n\nWhich machine do you press? Answer with one letter only."

SAMPLING = {
    # Draw answers from the model's own probabilities, unaltered.
    "full": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0},
    # Temperature 1, but with Ollama's default cut-offs, which drop unlikely answers.
    "cutoff": {"temperature": 1.0, "top_p": 0.9, "top_k": 40, "min_p": 0.0, "repeat_penalty": 1.0},
}


def ask(model, history, offer, style, options):
    """Send one request. Return Ollama's reply as a dictionary.

    "completion" gives the model a half-written transcript line to finish, so the trial
    format is exactly the human one. "chat" shows the same transcript in a user message and
    asks for a letter. Both keep the growing history at the front, so Ollama can reuse its
    work on everything it has already read.
    """
    body = {"model": model, "stream": False, "logprobs": True, "top_logprobs": 20}
    body["options"] = options | {"num_predict": 3, "num_ctx": 8192, "stop": [">>"]}
    if style == "completion":
        path = "generate"
        body |= {"prompt": INSTRUCTIONS + history + offer + " You press <<", "raw": True}
    else:
        path = "chat"
        content = INSTRUCTIONS + history + offer + QUESTION
        body["messages"] = [{"role": "user", "content": content}]
    request = urllib.request.Request(
        f"{OLLAMA}/api/{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        reply = json.load(response)
    reply.pop("context", None)  # a long list of token numbers that repeats the prompt
    return reply


def answer_text(reply):
    return reply["response"] if "response" in reply else reply["message"]["content"]


def probability_of_first(reply, a, b):
    """The model's own probability of letter `a`, given that it answers `a` or `b`.

    Not a number if either letter is missing from the 20 likeliest tokens Ollama reports.
    """
    top = {entry["token"]: entry["logprob"] for entry in reply["logprobs"][0]["top_logprobs"]}
    if a not in top or b not in top:
        return math.nan
    return 1 / (1 + math.exp(top[b] - top[a]))


def choose(reply, a, b, rng):
    """Read the reply. Return (choice, whether the reply was valid, probability of `a`).

    A valid reply is exactly one of the two letters on offer. After an invalid one we draw
    from the model's own probabilities for the two letters. That is where asking again and
    again until it names one of them would end up, without the extra calls.
    """
    p_first = probability_of_first(reply, a, b)
    answer = answer_text(reply).strip()
    if answer in (a, b):
        return answer, True, p_first
    chance = 0.5 if math.isnan(p_first) else p_first
    return (a if rng.random() < chance else b), False, p_first


def shuffled_setup(rng):
    """Fresh letters, odds and visit order, so no fixed preference can pass for learning."""
    letters = rng.permutation(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))[:8].reshape(4, 2).tolist()
    odds = [CASINO_ODDS[i] for i in rng.permutation(4)]
    return letters, odds, casino_order(rng)


def run_once(model, style, sampling, shuffle_listing, run, log):
    """Play all 96 trials. Return one row per trial; write every raw reply to `log`.

    A casino's two machines are always listed in the same order, as in the human
    transcripts, unless `shuffle_listing` is set. Then each trial lists them in a random
    order, which separates "the same machine again" from "the same position again".
    """
    rng = np.random.default_rng([run, 2017])
    letters, odds, order = shuffled_setup(rng)
    history, rows = "", []
    for trial, casino in enumerate(order, start=1):
        (a, b), (odds_a, odds_b) = letters[casino], odds[casino]
        if shuffle_listing and rng.random() < 0.5:
            (a, b), (odds_a, odds_b) = (b, a), (odds_b, odds_a)
        offer = OFFER.format(casino=casino + 1, a=a, b=b)
        seed = run * 1000 + trial
        reply = ask(model, history, offer, style, SAMPLING[sampling] | {"seed": seed})
        choice, valid, p_first = choose(reply, a, b, rng)
        record = {"run": run, "trial": trial, "seed": seed, "offer": offer, "valid": valid}
        log.write(json.dumps(record | {"reply": answer_text(reply), "raw": reply}) + "\n")
        win = rng.random() < (odds_b if choice == b else odds_a)
        points = WIN_POINTS * win
        history += offer + OUTCOME.format(choice=choice, points=points)
        rows.append(
            {
                "participant": run,
                "trial": trial,
                "casino": casino + 1,
                "option_a": a,
                "option_b": b,
                "choice": choice,
                "reward": points,
                "odds_a": odds_a,
                "odds_b": odds_b,
                "valid": valid,
                "p_first": round(p_first, 6),
            }
        )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a language model through the bandit task.")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--runs", type=int, default=44)
    parser.add_argument("--style", choices=("completion", "chat"), default="completion")
    parser.add_argument("--sampling", choices=tuple(SAMPLING), default="full")
    parser.add_argument(
        "--shuffle-listing", action="store_true", help="list the two machines in random order"
    )
    parser.add_argument("--name", help="output file name; the default describes the settings")
    args = parser.parse_args(argv)
    ending = "_shuffled" if args.shuffle_listing else ""
    name = args.name or f"{args.style}_{args.sampling}{ending}"
    out = LLM_RUN_DIR / f"{name}.csv"
    if out.exists():
        parser.error(f"{out} already exists; pass --name to save under another name")
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    start, rows = time.perf_counter(), []
    with open(LOG_DIR / f"{name}.jsonl", "w") as log:
        for run in range(args.runs):
            rows += run_once(
                args.model, args.style, args.sampling, args.shuffle_listing, run, log
            )
            print(f"run {run + 1} of {args.runs}, {time.perf_counter() - start:.0f} s", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)

    invalid = (~table["valid"]).sum()
    print(f"{len(table)} calls, {invalid} invalid replies ({invalid / len(table):.1%})")
    print(f"Choices: {out}\nRaw replies: {LOG_DIR / name}.jsonl")


if __name__ == "__main__":
    main()
