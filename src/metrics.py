# src/metrics.py
from __future__ import annotations

from typing import Dict, Iterable, Sequence, Union
import numpy as np


def recall_at_k(
    retrieved_classes: np.ndarray,
    ground_truth_classes: np.ndarray,
    k_values: Sequence[int] = (1, 5, 10),
) -> Dict[str, float]:
    """
    Вычислить Recall@K.

    Args:
        retrieved_classes: (num_queries, num_retrieved) массив class_id (int)
        ground_truth_classes: (num_queries,) массив class_id (int)
        k_values: список K (например: [1, 5, 10])

    Returns:
        dict вида {"recall@1": 0.12, "recall@5": 0.34, ...}
    """
    retrieved_classes = np.asarray(retrieved_classes)
    ground_truth_classes = np.asarray(ground_truth_classes).reshape(-1)

    if retrieved_classes.ndim != 2:
        raise ValueError(f"retrieved_classes должен быть 2D, получено shape={retrieved_classes.shape}")
    if ground_truth_classes.shape[0] != retrieved_classes.shape[0]:
        raise ValueError(
            f"num_queries не совпадает: gt={ground_truth_classes.shape[0]} vs retrieved={retrieved_classes.shape[0]}"
        )

    results: Dict[str, float] = {}
    num_retrieved = retrieved_classes.shape[1]

    for k in k_values:
        k = int(k)
        if k <= 0:
            raise ValueError(f"k должен быть > 0, получено {k}")

        k_eff = min(k, num_retrieved)
        top_k = retrieved_classes[:, :k_eff]

        correct = (top_k == ground_truth_classes[:, np.newaxis]).any(axis=1)
        results[f"recall@{k}"] = float(correct.mean())

    return results


def mean_average_precision(
    retrieved_classes: np.ndarray,
    ground_truth_classes: np.ndarray,
    k: int = 10,
) -> float:
    """
    Вычислить Mean Average Precision (MAP@k).

    Важно: в задаче "поиск товаров того же класса" релевантность бинарная:
    релевантен элемент, если его class_id == ground_truth_class

    Args:
        retrieved_classes: (num_queries, num_retrieved) массив class_id (int)
        ground_truth_classes: (num_queries,) массив class_id (int)
        k: top-k

    Returns:
        float: MAP@k
    """
    retrieved_classes = np.asarray(retrieved_classes)
    ground_truth_classes = np.asarray(ground_truth_classes).reshape(-1)

    if retrieved_classes.ndim != 2:
        raise ValueError(f"retrieved_classes должен быть 2D, получено shape={retrieved_classes.shape}")
    if ground_truth_classes.shape[0] != retrieved_classes.shape[0]:
        raise ValueError(
            f"num_queries не совпадает: gt={ground_truth_classes.shape[0]} vs retrieved={retrieved_classes.shape[0]}"
        )

    k = int(k)
    if k <= 0:
        raise ValueError(f"k должен быть > 0, получено {k}")

    k_eff = min(k, retrieved_classes.shape[1])
    top_k = retrieved_classes[:, :k_eff]

    ap_scores = []
    for i, gt_class in enumerate(ground_truth_classes):
        matches = (top_k[i] == gt_class).astype(np.int32)

        if matches.sum() == 0:
            ap_scores.append(0.0)
            continue

        precision_at = matches.cumsum() / np.arange(1, k_eff + 1)
        ap = float((precision_at * matches).sum() / matches.sum())
        ap_scores.append(ap)

    return float(np.mean(ap_scores))
