"""Reward functions registered with mlx-lm-lora's GRPO trainer."""

import re

from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function

THINK_ANSWER_RE = re.compile(
    r"<think>.*?</think>\s*<answer>(.*?)</answer>",
    re.DOTALL,
)

ANSWER_RE = re.compile(
    r"<answer>(.*?)</answer>",
    re.DOTALL,
)

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _extract_answer(text):
    if text is None:
        return None

    # Preferred XML format
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].strip()

    # \boxed{42}
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m.group(1).strip()

    # Last number in response
    nums = NUM_RE.findall(text)
    if nums:
        return nums[-1]

    return None


def _parse_number(s):
    if s is None:
        return None

    m = NUM_RE.search(str(s).replace(",", "").replace("$", ""))

    if m is None:
        return None

    return float(m.group())


def _correctness(completion, gold):
    pred = _extract_answer(completion)

    if pred is None:
        return 0.0

    pn = _parse_number(pred)
    gn = _parse_number(gold)

    if pn is None or gn is None:
        return 1.0 if str(pred).strip() == str(gold).strip() else 0.0

    return 1.0 if abs(pn - gn) < 1e-4 else 0.0


def _format(completion):
    return 1.0 if THINK_ANSWER_RE.search(completion) else 0.0


def _int_answer(completion):
    ans = _extract_answer(completion)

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


@register_reward_function()
def correctness_reward_fn(prompts, completions, answer, types=None):
    return [
        _correctness(c, a)
        for c, a in zip(completions, answer)
    ]


@register_reward_function()
def format_reward_fn(prompts, completions, answer, types=None):
    return [
        _format(c)
        for c in completions
    ]


@register_reward_function()
def int_answer_reward_fn(prompts, completions, answer, types=None):
    return [
        _int_answer(c)
        for c in completions
    ]