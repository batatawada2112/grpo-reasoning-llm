"""Assemble an mlx-lm-lora YAML config for GRPO training and print the command.

    python -m src.grpo --config config.yaml --tiny   # 5-prompt overfit sanity check
    python -m src.grpo --config config.yaml          # full run
"""
import argparse
import os
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    g = cfg["grpo"]

    data_dir = os.path.join(cfg["logging"]["out_dir"], "grpo_data")
    run_name = "grpo_tiny" if args.tiny else "grpo"
    adapter_dir = os.path.join(cfg["logging"]["out_dir"], run_name, "adapters")
    os.makedirs(adapter_dir, exist_ok=True)

    mlx_cfg = {
        "model": cfg["model"],
        "train": True,
        "train_type": "lora",
        "train_mode": "grpo",
        "data": data_dir,
        "adapter_path": adapter_dir,
        "num_layers": 8,
        "batch_size": 1,
        "iters": 20 if args.tiny else g["steps"],
        "learning_rate": g["learning_rate"],
        "group_size": g["group_size"],
        "max_completion_length": g["max_gen_tokens"],
        "temperature": g["temperature"],
        "epsilon": 1e-4,
        "grpo_loss_type": "grpo",
        "reward_functions": "correctness_reward_fn,format_reward_fn,int_answer_reward_fn",
        "reward_functions_file": "src/grpo_rewards.py",
        "reward_weights": [cfg["reward"]["correct"], cfg["reward"]["format"], cfg["reward"]["int_answer"]],
        "lora_parameters": {
            "rank": cfg["lora"]["rank"],
            "scale": 20.0,
            "dropout": cfg["lora"]["dropout"],
        },
        "steps_per_report": 1 if args.tiny else 10,
        "save_every": 20 if args.tiny else 100,
    }
    if not args.tiny:
        mlx_cfg["wandb"] = cfg["logging"]["wandb_project"]

    out_path = os.path.join(cfg["logging"]["out_dir"], f"{run_name}_config.yaml")
    with open(out_path, "w") as f:
        yaml.safe_dump(mlx_cfg, f, sort_keys=False)

    print(f"Wrote {out_path}\n")
    print("Now run:\n")
    print(f"  mlx_lm_lora.train --config {out_path}")


if __name__ == "__main__":
    main()
