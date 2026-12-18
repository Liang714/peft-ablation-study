"""Task metrics: exact-match (EM) and token-F1, using the standard SQuAD-style
normalization (lowercase, strip punctuation/articles, collapse whitespace).
Appropriate here because Dolly closed_qa/information_extraction responses are
short, extractive-style answers, not open-ended generations."""

from __future__ import annotations

import re
import string
from collections import Counter


def normalize_answer(text: str) -> str:
    """Lowercase, remove punctuation, remove articles (a/an/the), collapse
    whitespace. Standard SQuAD normalization."""

    def remove_articles(s: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", s)

    def white_space_fix(s: str) -> str:
        return " ".join(s.split())

    def remove_punc(s: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in s if ch not in exclude)

    def lower(s: str) -> str:
        return s.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text))))


def exact_match_score(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        # F1 is 1 only if both are empty, else 0 — matches SQuAD convention.
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_recall(prediction: str, gold: str) -> float:
    """Share of the gold answer's tokens that appear in the prediction.

    EM and F1 punish a correct answer wrapped in a full sentence, so part of any F1 gain after
    fine-tuning is the model learning Dolly's terse answer *style*. Recall ignores extra words in
    the prediction, so a rise in recall is closer to a rise in *knowledge*. Reported next to F1,
    never instead of it.
    """
    pred = Counter(normalize_answer(prediction).split())
    gold_tokens = normalize_answer(gold).split()
    if not gold_tokens:
        return float(not pred)
    return sum((pred & Counter(gold_tokens)).values()) / len(gold_tokens)


def answer_contained(prediction: str, gold: str) -> float:
    """1 if the whole normalized gold answer appears inside the normalized prediction."""
    g = normalize_answer(gold)
    return float(bool(g) and f" {g} " in f" {normalize_answer(prediction)} ")


def compute_em_f1(predictions: list[str], golds: list[str]) -> dict[str, float]:
    """Mean EM and F1 across a list of (prediction, gold) pairs."""
    if len(predictions) != len(golds):
        raise ValueError(f"predictions ({len(predictions)}) and golds ({len(golds)}) must be the same length")
    if not predictions:
        raise ValueError("cannot compute metrics over an empty list")

    pairs = list(zip(predictions, golds, strict=True))
    n = len(pairs)
    return {
        "em": sum(exact_match_score(p, g) for p, g in pairs) / n,
        "f1": sum(f1_score(p, g) for p, g in pairs) / n,
        # Format-insensitive companions (see token_recall).
        "recall": sum(token_recall(p, g) for p, g in pairs) / n,
        "contains": sum(answer_contained(p, g) for p, g in pairs) / n,
        "n": n,
    }


def per_example_scores(examples: list[dict], predictions: list[str]) -> list[dict]:
    """One record per test example: an id, EM, F1 and the prediction itself.

    The id is the example's normalized (instruction, context) key, so records from two runs
    can be matched even if the test file is re-ordered.
    """
    import hashlib

    from src.data.schema import normalize_key

    out = []
    for ex, pred in zip(examples, predictions, strict=True):
        out.append({
            "id": hashlib.sha1(normalize_key(ex).encode("utf-8")).hexdigest()[:16],
            "em": exact_match_score(pred, ex["response"]),
            "f1": f1_score(pred, ex["response"]),
            "recall": token_recall(pred, ex["response"]),
            "contains": answer_contained(pred, ex["response"]),
            "prediction": pred,
        })
    return out
