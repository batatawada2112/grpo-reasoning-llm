"""Day 4: Build GRPO training data in mlx-lm-lora's flat prompt/answer format.

Bridges our load_records() shape to what mlx-lm-lora's GRPO trainer expects.
"""
import argparse
import json
import os
import yaml

from .data import load_records


def build_split(cfg, hf_split, out_path, limit):
    records = load_records(cfg["task"], hf_split, cfg["system_prompt"], limit=limit)
    with open(out_path, "w") as f:
        for r in records:
            system = r["prompt_messages"][0]["content"]
            user = r["prompt_messages"][1]["content"]
            f.write(json.dumps({"prompt": user, "answer": r["gold"], "system": system}) + "\n")
    return len(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tiny", action="store_true", help="5-prompt overfit set instead of full train split")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    out_dir = os.path.join(cfg["logging"]["out_dir"], "grpo_data")
    os.makedirs(out_dir, exist_ok=True)

    train_limit = 5 if args.tiny else cfg["data"]["train_limit"]
    valid_limit = 5 if args.tiny else min(100, cfg["data"]["eval_limit"])
    n_train = build_split(cfg, "train", os.path.join(out_dir, "train.jsonl"), train_limit)
    n_valid = build_split(cfg, "test", os.path.join(out_dir, "valid.jsonl"), valid_limit)
    print(f"Wrote {n_train} train / {n_valid} valid GRPO records to {out_dir}")


if __name__ == "__main__":
    main()
