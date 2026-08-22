"""Retrieval metrics: Recall@k, nDCG, MRR, AUPR, etc. (§9.2)."""

from typing import List, Set

import numpy as np


def recall_at_k(retrieved: Set[str], gold: Set[str], k: int) -> float:
    """Recall@k: |retrieved_k ∩ gold| / |gold|."""
    if not gold:
        return 0.0
    return len(retrieved & gold) / len(gold)


def precision_at_k(retrieved: Set[str], gold: Set[str], k: int) -> float:
    """Precision@k: |retrieved_k ∩ gold| / k."""
    if not retrieved:
        return 0.0
    return len(retrieved & gold) / k


def hit_rate_at_k(retrieved: Set[str], gold: Set[str], k: int) -> float:
    """Hit Rate@k: 1 if any gold in top-k, else 0."""
    return 1.0 if (retrieved & gold) else 0.0


def mrr_at_10(retrieved: List[str], gold: Set[str]) -> float:
    """MRR@10: reciprocal rank of first relevant item."""
    for i, item in enumerate(retrieved[:10], start=1):
        if item in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: List[str], gold: Set[str], k: int) -> float:
    """nDCG@k with binary gains (1=relevant, 0=not) and log2 discount."""
    if not gold:
        return 0.0

    # DCG: sum(gain_i / log2(i+1))
    dcg = 0.0
    for i, item in enumerate(retrieved[:k], start=1):
        gain = 1.0 if item in gold else 0.0
        dcg += gain / np.log2(i + 1)

    # IDCG: perfect ranking (all gold at top)
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, min(len(gold), k) + 1))

    return dcg / idcg if idcg > 0 else 0.0


def character_iou(retrieved_chars: Set[int], gold_chars: Set[int]) -> float:
    """Character-level IoU: |intersection| / |union|."""
    if not (retrieved_chars or gold_chars):
        return 1.0
    intersection = len(retrieved_chars & gold_chars)
    union = len(retrieved_chars | gold_chars)
    return intersection / union if union > 0 else 0.0


def token_f1(retrieved_tokens: List[str], gold_tokens: List[str]) -> float:
    """SQuAD-style token F1."""
    common = len(set(retrieved_tokens) & set(gold_tokens))
    if common == 0:
        return 0.0
    precision = common / len(retrieved_tokens) if retrieved_tokens else 0.0
    recall = common / len(gold_tokens) if gold_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def compute_pr_curve(
    scores: List[float], labels: List[int], n_points: int = 11
) -> tuple:
    """
    Compute precision-recall curve by sweeping score threshold.

    Returns: (precisions, recalls, thresholds)
    """
    precisions = []
    recalls = []
    thresholds = []

    sorted_indices = np.argsort(scores)[::-1]
    sorted_labels = np.array(labels)[sorted_indices]

    n_pos = sum(labels)

    for k in range(len(scores) + 1):
        tp = sum(sorted_labels[:k])
        fp = k - tp
        fn = n_pos - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)

    # Sort by recall
    sorted_order = np.argsort(recalls)
    precisions = [precisions[i] for i in sorted_order]
    recalls = [recalls[i] for i in sorted_order]

    return precisions, recalls


def precision_at_recall(precisions: List[float], recalls: List[float], target_recall: float) -> float:
    """Precision at a given recall level."""
    for prec, rec in zip(precisions, recalls):
        if rec >= target_recall:
            return prec
    return 0.0


# Context-level metrics (RAGAS-style)


def context_precision(retrieved_chunks: List[str], relevant_chunks: Set[str]) -> float:
    """Of retrieved chunks, what fraction are relevant?"""
    if not retrieved_chunks:
        return 0.0
    relevant_count = sum(1 for c in retrieved_chunks if c in relevant_chunks)
    return relevant_count / len(retrieved_chunks)


def context_recall(
    retrieved_chunk_ids: List[str], gold_chunk_ids: Set[str]
) -> float:
    """Of gold chunks, what fraction is retrieved?"""
    if not gold_chunk_ids:
        return 1.0
    return len(set(retrieved_chunk_ids) & gold_chunk_ids) / len(gold_chunk_ids)
