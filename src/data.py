"""Dataset loading + prompt formatting. Framework-agnostic.

Returns records shaped as:
    {"prompt_messages": [{"role": ...}, ...], "gold": "<final answer string>"}
so both the eval harness and the trainers can consume the same pipeline.
"""
import re


def _gsm8k_gold(answer_field: str) -> str:
    """GSM8K answers end with '#### <number>'."""
    m = re.search(r"####\s*(.+)", answer_field)
    return (m.group(1) if m else answer_field).strip()


def load_records(task: str, split: str, system_prompt: str, limit: int | None = None):
    from datasets import load_dataset

    if task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        records = []
        for row in ds:
            records.append({
                "prompt_messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": row["question"]},
                ],
                "gold": _gsm8k_gold(row["answer"]),
            })
        return records

    if task == "countdown":
        ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split=split)
        if limit:
            ds = ds.select(range(min(limit, len(ds))))
        records = []
        for row in ds:
            nums, target = row["nums"], row["target"]
            user = (f"Using the numbers {nums}, each at most once, and +,-,*,/, "
                    f"write an expression that equals {target}.")
            records.append({
                "prompt_messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user},
                ],
                "gold": {"nums": nums, "target": target},
            })
        return records

    raise ValueError(f"Unknown task: {task}")


if __name__ == "__main__":
    recs = load_records("gsm8k", "test", "SYS", limit=3)
    for r in recs:
        print(r["gold"], "|", r["prompt_messages"][1]["content"][:60])
