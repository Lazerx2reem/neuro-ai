# neuro-ai

A hands-on path into neuroscience + AI, focused on **decisions and reasoning**: how they work in brains, in AI models, and in people who use AI. The path runs through four small replication projects, then one original research project.

## Why decision-making is the spine

The same small tasks (bandits, the two-step task) and the same method (fit a cognitive model to choices, and check the fit can recover known answers) show up across the field. Learn that toolkit once, then point it at simulated agents, human data, a language model, and brain recordings in turn.

## Roadmap

| Stage | What | Status |
|---|---|---|
| On-ramp | Core concepts: [`notes/`](notes/) and the [study guide](notes/00-study-guide.md) | In progress |
| Project 1 | [Dopamine as a prediction error](projects/01-td-dopamine/) (simulation) | Ready to work through |
| Project 2 | [Bandit task: humans vs a local LLM](projects/02-bandit-humans-vs-llm/) | Ready to work through |
| Project 3 | [Predicting brain activity from model layers](projects/03-brain-encoding/) | Not started |
| Project 4 | [Does AI help hurt later unassisted performance?](projects/04-ai-and-learning/) | Ready to work through |
| Original project | Chosen after the four above; shortlist below | Not started |

Each project folder follows one pattern:

- `PRIMER.md`: the concepts needed, in plain language, with two or three readings
- `starter/`: data loading, plotting and tests are done; the core scientific piece is left as a guided exercise
- `solution/`: a complete reference implementation
- `RESULTS.md`: what was reproduced, set against the published result, and what did not match

## Shortlist for the original project

1. **Does the brain–model match for reasoning survive strict controls?** A 2026 paper reports that language-model layers predict fMRI activity in deduction regions. Test it with leave-run-out splits, simple-feature baselines, an untrained model, and a check that the effect is specific to deduction regions. Extends project 3.
2. **Are a language model's decision "parameters" properties of the model or of the prompt?** Vary wording, labels and cover story in learning tasks, then split the variance into model, prompt and run. Extends project 2.
3. **Which ways of using AI predict later unassisted performance, across studies?** Classify answer-seeking vs hint-seeking in public trial datasets and test one pre-specified model on all of them. Extends project 4.
4. **Do evidence-accumulation models explain both a language model's choices and how long it reasons?** Extends project 2.

## Setup

```sh
brew install uv          # once
uv sync                  # creates .venv with Python 3.12 and all dependencies
uv run pytest            # runs every project's tests against the reference solutions
NEURO_IMPL=starter uv run pytest projects/01-td-dopamine   # checks your own work on one project
```

Datasets are not stored in this repository. [`data/README.md`](data/README.md) records where each one comes from, its licence, and how to download it.

## Progress log

- **2026-12-30** Repository created. Field survey done across four directions; roadmap and shortlist written.
- **2026-12-30** Project 1 built: primer, starter with three pieces to implement, reference solution, 19 tests, four figures.
- **2026-12-30** Project 4 built: reanalysis of three public trials of AI assistance. Two of three reproduce; the first depends on its exclusion rule.
- **2026-12-30** Project 2 built: five choice models fitted to 44 people and to 132 runs of a local language model. The human result reproduces; the model did not learn the task in this format and showed a strong list-position habit.
