"""Eval harness — the differentiator. Reports accuracy, mean response length,
and format-adherence for base / SFT / GRPO checkpoints.

Usage:
    python -m src.eval --model Qwen/Qwen2.5-0.5B-Instruct --split test --limit 200
    python -m src.eval --model <base> --adapter runs/grpo/adapters --split test
"""

import argparse
import json
import statistics

from .data import load_records
from .rewards import extract_answer, format_reward, parse_number

DEFAULT_SYSTEM = (
    "Respond in the following format:\n<think>\n...reasoning...\n</think>\n"
    "<answer>\n...final answer only...\n</answer>"
)


def generate_batch(model_path, adapter, prompts, max_tokens=512, temp=0.0):
    """Generate completions with mlx-lm. Returns list[str]."""
    from mlx_lm import load, generate

    model, tokenizer = load(model_path, adapter_path=adapter)
    outs = []

    for messages in prompts:
        text = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )

        outs.append(
            generate(
                model,
                tokenizer,
                prompt=text,
                max_tokens=max_tokens,
                verbose=False,
            )
        )

    return outs


def is_correct(completion, gold) -> bool:
    pred = extract_answer(completion)

    if pred is None:
        return False

    pn = parse_number(pred)
    gn = parse_number(gold if isinstance(gold, str) else gold.get("target"))

    if pn is None or gn is None:
        return str(pred).strip() == str(gold).strip()

    return abs(pn - gn) < 1e-4


def token_len(tokenizer, text) -> int:
    return len(tokenizer.encode(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default=None)

    args = ap.parse_args()

    from mlx_lm import load

    _, tokenizer = load(args.model, adapter_path=args.adapter)

    records = load_records(
        args.task,
        args.split,
        DEFAULT_SYSTEM,
        limit=args.limit,
    )

    prompts = [r["prompt_messages"] for r in records]

    completions = generate_batch(
        args.model,
        args.adapter,
        prompts,
        args.max_tokens,
    )

    correct = 0
    fmt = 0
    lengths = []

    for comp, rec in zip(completions, records):

        print("=" * 80)
        print("PROMPT:")
        print(rec["prompt_messages"])

        print("=" * 80)
        print("GOLD:")
        print(rec["gold"])

        print("=" * 80)
        print("MODEL OUTPUT:")
        print(comp)

        print("=" * 80)

        correct += int(is_correct(comp, rec["gold"]))
        fmt += int(format_reward(comp) == 1.0)
        lengths.append(token_len(tokenizer, comp))

    n = len(records)

    results = {
        "model": args.model,
        "adapter": args.adapter,
        "n": n,
        "accuracy": round(correct / n, 4),
        "format_adherence": round(fmt / n, 4),
        "mean_resp_len_tokens": round(statistics.mean(lengths), 1),
        "median_resp_len_tokens": statistics.median(lengths),
    }

    print(json.dumps(results, indent=2))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()