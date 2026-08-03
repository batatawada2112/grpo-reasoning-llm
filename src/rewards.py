"""Verifiable reward functions. Framework-agnostic: pure functions over strings.

These are the heart of the R1 recipe — the model is rewarded ONLY for producing
a correct, well-formatted final answer, never for the reasoning text itself.
"""

import re

THINK_ANSWER_RE = re.compile(
    r"<think>.*?</think>\s*<answer>(.*?)</answer>",
    re.DOTALL,
)
ANSWER_RE = re.compile(
    r"<answer>(.*?)</answer>",
    re.DOTALL,
)
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_answer(text: str) -> str | None:
    """Extract the model's final answer."""

    if text is None:
        return None

    # Preferred XML format
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].strip()

    # Handle \boxed{...}
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m.group(1).strip()

    # Fallback: last number in the response
    nums = NUM_RE.findall(text)
    if nums:
        return nums[-1]

    return None


def parse_number(s) -> float | None:
    """Extract the first numeric value from a string, or None if none present."""

    if s is None:
        return None

    m = NUM_RE.search(str(s).replace(",", "").replace("$", ""))

    if m is None:
        return None

    return float(m.group())


def format_reward(completion: str) -> float:
    """1.0 if the <think>...</think><answer>...</answer> structure is present."""

    return 1.0 if THINK_ANSWER_RE.search(completion) else 0.0


def int_answer_reward(completion: str) -> float:
    """1.0 if the extracted answer is a clean number."""

    ans = extract_answer(completion)

    if ans is None:
        return 0.0

    return (
        1.0
        if re.fullmatch(
            r"-?\d+(?:\.\d+)?",
            ans.replace(",", "").strip(),
        )
        else 0.0
    )


def correctness_reward(completion: str, gold) -> float:
    """1.0 if the extracted answer matches the gold answer."""

    pred = extract_answer(completion)

    if pred is None:
        return 0.0

    pn = parse_number(pred)
    gn = parse_number(gold)

    if pn is None or gn is None:
        return 1.0 if str(pred).strip() == str(gold).strip() else 0.0

    return 1.0 if abs(pn - gn) < 1e-4 else 0.0


def total_reward(completion: str, gold, weights: dict) -> float:
    """Weighted sum used as the GRPO scalar reward."""

    return (
        weights.get("correct", 2.0) * correctness_reward(completion, gold)
        + weights.get("format", 0.5) * format_reward(completion)
        + weights.get("int_answer", 0.5) * int_answer_reward(completion)
    )


if __name__ == "__main__":
    w = {"correct": 2.0, "format": 0.5, "int_answer": 0.5}

    good = "<think>3 apples + 2 = 5</think>\n<answer>5</answer>"
    no_fmt = "The answer is 5"
    wrong = "<think>...</think>\n<answer>7</answer>"

    assert format_reward(good) == 1.0
    assert format_reward(no_fmt) == 0.0

    assert int_answer_reward(good) == 1.0

    assert correctness_reward(good, "5") == 1.0
    assert correctness_reward(wrong, "5") == 0.0
    assert correctness_reward(good, "5.0") == 1.0

    assert abs(total_reward(good, "5", w) - 3.0) < 1e-9

    print("All reward self-tests passed.")