"""LoRA SFT baseline — the guaranteed-to-work comparison point.

Writes GSM8K chat-format data (using the dataset's own worked-solution text as
the <think> content) to runs/sft_data/{train,valid}.jsonl, plus an mlx-lm YAML
training config, then prints the exact command to kick off training.

    python -m src.sft --config config.yaml
    # then run the mlx_lm.lora command it prints
"""
import argparse
import json
import os
import yaml

from datasets import load_dataset
from .data import _gsm8k_gold


def build_split(cfg, hf_split, out_path, limit):
    ds = load_dataset("openai/gsm8k", "main", split=hf_split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    with open(out_path, "w") as f:
        for row in ds:
            raw = row["answer"]
            gold = _gsm8k_gold(raw)
            reasoning = raw.split("####")[0].strip()
            assistant = f"<think>\n{reasoning}\n</think>\n<answer>\n{gold}\n</answer>"
            msgs = [
                {"role": "system", "content": cfg["system_prompt"]},
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": assistant},
            ]
            f.write(json.dumps({"messages": msgs}) + "\n")
    return len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    data_dir = os.path.join(cfg["logging"]["out_dir"], "sft_data")
    os.makedirs(data_dir, exist_ok=True)
    n_train = build_split(cfg, "train", os.path.join(data_dir, "train.jsonl"), cfg["data"]["train_limit"])
    n_valid = build_split(cfg, "test", os.path.join(data_dir, "valid.jsonl"), min(100, cfg["data"]["eval_limit"]))

    adapter_dir = os.path.join(cfg["logging"]["out_dir"], "sft", "adapters")
    os.makedirs(adapter_dir, exist_ok=True)

    mlx_cfg_path = os.path.join(cfg["logging"]["out_dir"], "sft_lora_config.yaml")
    mlx_cfg = {
        "model": cfg["model"],
        "train": True,
        "fine_tune_type": "lora",
        "data": data_dir,
        "adapter_path": adapter_dir,
        "num_layers": 8,
        "batch_size": 2,
        "iters": 300,
        "learning_rate": 1e-5,
        "lora_parameters": {
            "rank": cfg["lora"]["rank"],
            "scale": 20.0,   # mlx-lm's own documented default for this param
            "dropout": cfg["lora"]["dropout"],
        },
    }
    with open(mlx_cfg_path, "w") as f:
        yaml.safe_dump(mlx_cfg, f, sort_keys=False)

    print(f"Wrote {n_train} train / {n_valid} valid SFT records to {data_dir}")
    print(f"Wrote mlx-lm training config to {mlx_cfg_path}\n")
    print("Now train with mlx-lm:\n")
    print(f"  mlx_lm.lora --config {mlx_cfg_path}")


if __name__ == "__main__":
    main()
