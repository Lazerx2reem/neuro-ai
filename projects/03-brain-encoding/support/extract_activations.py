"""Run the two language models once and cache their activations in `data/brain/activations/`.

    uv run python projects/03-brain-encoding/support/extract_activations.py

The first run downloads GPT2-XL (6.4 GB) and Qwen2-1.5B-Instruct (3.1 GB) to `data/hf-cache/`.
Existing outputs are skipped. Everything after this step works without a language model.

Files written, each (layers, stimuli, features) in 32-bit floats:
    gpt2-xl, gpt2-xl_untrained            49 layers (embedding + 48 blocks), last token
    qwen2-1.5b, qwen2-1.5b_untrained0..2  56 layers (28 attention outputs, then 28 block outputs)
    ..._control                           the same for the premises-only control prompt
"""

import argparse
import os

import numpy as np

from encoding_data import ACTIVATION_DIR, BRAIN_DIR, RUNS, kept_rows, problem_text, sentences

os.environ.setdefault("HF_HOME", str(BRAIN_DIR.parent / "hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

GPT2 = "openai-community/gpt2-xl"
QWEN = "Qwen/Qwen2-1.5B-Instruct"
UNTRAINED_SEEDS = (0, 1, 2)

# The prompts of the published pipeline (get_activations_localized.py in the paper's code).
SETTING = {
    "Syllogisms": "a series of relationships among monosyllabic pseudowords and adjectives",
    "Transitive": "relationships among imaginary characters with comparative adjectives",
}
TASK_PROMPT = (
    "You are an expert in performing logical reasoning. I will present three premises and one "
    "conclusion each round. The premises describe {setting}. Assume all premises are True. You "
    "should use deductive reasoning to determine if the conclusion can be drawn from the premises "
    "logically. Answer 'True' if the conclusion can be drawn logically; otherwise you should "
    "answer 'False'. Only answer 'True' or 'False' at the beginning of the response."
)
TASK_REPLY = (
    "Understood. I will do my best to determine if the conclusion can be logically drawn from the "
    "given premises, and only answer 'True' or 'False' at the beginning of the response."
)
CONTROL_PROMPT = (
    "I will present three premises that describe {setting}. You should just read the descriptions "
    "and do nothing. Only respond 'I have read the premises' after my messages."
)


def load_model(name, seed=None):
    """The trained model, or with a seed, the same architecture with random weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if seed is None:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    else:
        torch.manual_seed(seed)
        config = AutoConfig.from_pretrained(name)
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    return model.to(device).eval()


def sentence_activations(model, tokenizer, texts):
    """State of the last token after every block of GPT-2: (layers, sentences, features)."""
    import torch

    rows = []
    with torch.inference_mode():
        for text in texts:
            tokens = tokenizer(text, return_tensors="pt").to(model.device)
            states = model.transformer(**tokens, output_hidden_states=True).hidden_states
            rows.append(torch.stack([s[0, -1] for s in states]).cpu().numpy())
    return np.stack(rows, axis=1)


def conversation(item, run, control):
    setting = SETTING["Syllogisms" if "Syllogisms" in run else "Transitive"]
    premises = "Premises:\n1. {}.\n2. {}.\n3. {}.".format(
        *(item[k].strip() for k in ("premise1", "premise2", "premise3"))
    )
    if control:
        opening, reply, question = CONTROL_PROMPT, "Understood.", premises
    else:
        question = f"{premises}\nConclusion:\n{item['conclusion'].strip()}."
        opening, reply = TASK_PROMPT, TASK_REPLY
    return [
        {"role": "user", "content": opening.format(setting=setting)},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": question},
    ]


def problem_activations(model, tokenizer, control):
    """Last-token output of each attention module and each block, for the 70 problems."""
    import torch

    captured = {}

    def keep(name):
        def hook(module, inputs, output):
            state = output[0] if isinstance(output, tuple) else output
            captured[name] = state[0, -1].float().cpu().numpy()

        return hook

    layers = model.model.layers
    hooks = []
    for i, layer in enumerate(layers):
        hooks.append(layer.self_attn.register_forward_hook(keep(i)))
        hooks.append(layer.register_forward_hook(keep(len(layers) + i)))

    rows, answers = [], []
    with torch.inference_mode():
        for run in RUNS:
            for _, item in problem_text()[run].iterrows():
                prompt = tokenizer.apply_chat_template(
                    conversation(item, run, control), tokenize=False, add_generation_prompt=True
                )
                tokens = tokenizer(prompt, return_tensors="pt").to(model.device)
                logits = model(**tokens).logits[0, -1]
                answers.append(tokenizer.decode(logits.argmax()))
                rows.append(np.stack([captured[i] for i in range(2 * len(layers))]))
    for hook in hooks:
        hook.remove()
    kept = kept_rows()
    return np.stack(rows, axis=1)[:, kept], [answers[i] for i in kept]


def save(name, activations):
    ACTIVATION_DIR.mkdir(parents=True, exist_ok=True)
    np.save(ACTIVATION_DIR / f"{name}.npy", activations.astype(np.float32))
    print(f"wrote {name}: {activations.shape}", flush=True)


def extract_sentences():
    from transformers import AutoTokenizer

    todo = {"gpt2-xl": None, "gpt2-xl_untrained": 0}
    for name, seed in todo.items():
        if (ACTIVATION_DIR / f"{name}.npy").exists():
            continue
        model = load_model(GPT2, seed)
        tokenizer = AutoTokenizer.from_pretrained(GPT2)
        save(name, sentence_activations(model, tokenizer, sentences().text))
        del model


def extract_problems():
    from transformers import AutoTokenizer

    todo = {"qwen2-1.5b": None} | {f"qwen2-1.5b_untrained{s}": s for s in UNTRAINED_SEEDS}
    for name, seed in todo.items():
        if (ACTIVATION_DIR / f"{name}_control.npy").exists():
            continue
        model, tokenizer = load_model(QWEN, seed), AutoTokenizer.from_pretrained(QWEN)
        task, answers = problem_activations(model, tokenizer, control=False)
        if seed is None:
            print("first token of the answers:", {a: answers.count(a) for a in set(answers)})
            (ACTIVATION_DIR).mkdir(parents=True, exist_ok=True)
            (ACTIVATION_DIR / "qwen2-1.5b_answers.txt").write_text("\n".join(answers))
        save(name, task)
        save(f"{name}_control", problem_activations(model, tokenizer, control=True)[0])
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("part", nargs="?", choices=("a", "b", "both"), default="both")
    part = parser.parse_args().part
    if part in ("b", "both"):
        extract_problems()
    if part in ("a", "both"):
        extract_sentences()
