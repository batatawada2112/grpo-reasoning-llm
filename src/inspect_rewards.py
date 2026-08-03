"""Day 2 checkpoint: eyeball reward scores on real base-model generations.

Not part of the training/eval pipeline itself — a one-off sanity tool to catch
a broken or hackable reward function before it ever touches GRPO.
"""
import argparse
import yaml

from .data import load_records
from .eval import generate_batch, DEFAULT_SYSTEM
from .rewards import total_reward, format_reward, int_answer_reward, correctness_reward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    weights = yaml.safe_load(open("config.yaml"))["reward"]
    records = load_records("gsm8k", "test", DEFAULT_SYSTEM, limit=args.limit)
    prompts = [r["prompt_messages"] for r in records]
    completions = generate_batch(args.model, None, prompts, args.max_tokens)

    for i, (comp, rec) in enumerate(zip(completions, records)):
        gold = rec["gold"]
        fr = format_reward(comp)
        ir = int_answer_reward(comp)
        cr = correctness_reward(comp, gold)
        tr = total_reward(comp, gold, weights)
        print(f"\n{'='*70}\n[{i}] gold={gold}  chars={len(comp)}  format={fr}  int_answer={ir}  correct={cr}  TOTAL={tr}")
        print(f"--- tail (last 350 chars) ---\n...{comp[-350:]}")


if __name__ == "__main__":
    main()
