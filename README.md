# neuro-ai

A hands-on path into neuroscience + AI, focused on **decisions and reasoning**: how they work in brains, in AI models, and in people who use AI. The path runs through four small replication projects, then one original research project.

## Using this to learn

Anyone can follow the same path. Each project is self-contained: read its primer, fill in the starter exercises, run the tests, then compare with the reference solution. No neuroscience background is assumed. Start with [project 1](projects/01-td-dopamine/), which needs no data.

**What this is, and is not.** These are learning replications by a student, not peer-reviewed research. Where a write-up re-examines a published study, it uses the data and code the authors generously made public, covers only part of their work, and may contain mistakes. If you find one, please open an issue.

## Why decision-making is the spine

The same small tasks (bandits, the two-step task) and the same method (fit a cognitive model to choices, and check the fit can recover known answers) show up across the field. Learn that toolkit once, then point it at simulated agents, human data, a language model, and brain recordings in turn.

## Roadmap

| Stage | What | Status |
|---|---|---|
| On-ramp | Core concepts: [`notes/`](notes/) and the [study guide](notes/00-study-guide.md) | In progress |
| Project 1 | [Dopamine as a prediction error](projects/01-td-dopamine/) (simulation) | Ready to work through |
| Project 2 | [Bandit task: humans vs a local LLM](projects/02-bandit-humans-vs-llm/) | Ready to work through |
| Project 3 | [Predicting brain activity from model layers](projects/03-brain-encoding/) | Ready to work through |
| Project 4 | [Does AI help hurt later unassisted performance?](projects/04-ai-and-learning/) | Ready to work through |
| Original project | Chosen after the four above; shortlist below | Not started |

Each project folder follows one pattern:

- `PRIMER.md`: the concepts needed, in plain language, with two or three readings
- `starter/`: data loading, plotting and tests are done; the core scientific piece is left as a guided exercise
- `solution/`: a complete reference implementation
- `RESULTS.md`: what was reproduced, set against the published result, and what did not match

## Shortlist for the original project

The four mini-projects each tested one candidate a little. This is where each stands now. The order is by how strong the case looks today, not a decision.

1. **Are a language model's decision "parameters" properties of the model or of the prompt?** Extends project 2.
   - *What the mini-project showed:* in chat format a local 7B model picked the second-listed option on 97% of trials and scored at chance. A standard model fit reads that as extreme "stickiness". Shuffling the listing order changed the picture, and a preprint using a different format reports the same model learning.
   - *What a project would do:* vary wording, labels, listing order and cover story across several models and tasks, then split the variance in fitted parameters into model, prompt and run.
   - *Cost and risk:* runs on the laptop with local models; we generate all the data ourselves. Lowest risk.
2. **Does a language model predict brain activity during reasoning beyond the wording of the problems?** Extends project 3.
   - *What the mini-project showed:* the published scores reproduce to three decimals. The worry we started with, shuffled data splits, did not turn out to inflate them. The real issue is different: for the one small model we ran, knowing the problem type or counting words predicts the brain responses as well as the model does, and nothing reliable is left once wording is removed.
   - *What a project would do:* repeat this for all ten of the paper's models, fix the analysis plan in advance, and look for a dataset or new problems where wording and logic are not tied together.
   - *Cost and risk:* needs cloud compute for the larger models, and ideally the raw scans. With ten people and 70 problems the answer may stay inconclusive. Contact the authors before publishing anything.
3. **Do evidence-accumulation models explain both a language model's choices and how long it reasons?** Extends project 2. Not tested yet; needs more modelling skill than the others.
4. **Which ways of using AI predict later unassisted performance, across studies?** Extends project 4.
   - *What the mini-project showed:* the public data of the trial we reanalysed holds message counts but not how people used the AI (asking for answers or for hints), so the planned classification is not possible there. This candidate needs different datasets before it is workable.

Before committing to any of these, repeat the search for prior work: this field moves monthly.

## Setup

```sh
brew install uv          # once
uv sync                  # creates .venv with Python 3.12 and all dependencies
uv run pytest            # runs every project's tests against the reference solutions
NEURO_IMPL=starter uv run pytest projects/01-td-dopamine   # checks your own work on one project
```

Datasets are not stored in this repository. [`data/README.md`](data/README.md) records where each one comes from, its licence, and how to download it.

## Licence

Everything in this repository is under the [MIT licence](LICENSE). The datasets are not part of it: each belongs to its authors and has its own terms, listed in [`data/README.md`](data/README.md).

## Progress log

- **2026-12-30** Repository created. Field survey done across four directions; roadmap and shortlist written.
- **2026-12-30** Project 1 built: primer, starter with three pieces to implement, reference solution, 19 tests, four figures.
- **2026-12-30** Project 4 built: reanalysis of three public trials of AI assistance. Two of three reproduce; the first depends on its exclusion rule.
- **2026-12-30** Project 2 built: five choice models fitted to 44 people and to 132 runs of a local language model. The human result reproduces; the model did not learn the task in this format and showed a strong list-position habit.
- **2026-12-30** Project 3 built: sentence encoding with GPT2-XL (reproduces the published 0.38) and a reanalysis of a 2026 reasoning study with Qwen2-1.5B. The published scores reproduce exactly; word counts predict the brain responses as well as the model does.
