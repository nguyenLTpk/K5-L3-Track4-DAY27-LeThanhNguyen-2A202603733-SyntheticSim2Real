"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math
import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    if A_arr.shape[0] == 0 or B_arr.shape[0] == 0:
        return np.zeros((A_arr.shape[0], B_arr.shape[0]), dtype=float)

    norm_a = np.maximum(np.linalg.norm(A_arr, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(B_arr, axis=1, keepdims=True), 1e-12)
    return (A_arr / norm_a) @ (B_arr / norm_b).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup)."""
    E = np.asarray(embs, dtype=float)
    cmask = np.asarray(candidate_mask, dtype=bool).ravel()
    V = np.asarray(val_embs, dtype=float)

    n = len(E)
    final_keep = np.zeros(n, dtype=bool)
    cand_indices = np.flatnonzero(cmask)
    candidates_in = int(len(cand_indices))
    dropped_val_leak = 0
    dropped_duplicate = 0

    if candidates_in > 0:
        if len(V) > 0:
            val_sim = cosine_sim_matrix(E[cand_indices], V)
            max_val_sim = np.max(val_sim, axis=1)
        else:
            max_val_sim = np.full(candidates_in, -np.inf, dtype=float)

        cand_embs = E[cand_indices]
        norms = np.maximum(np.linalg.norm(cand_embs, axis=1, keepdims=True), 1e-12)
        cand_unit = cand_embs / norms
        kept_units: list[np.ndarray] = []

        for pos, idx in enumerate(cand_indices):
            if max_val_sim[pos] >= float(leak_thresh):
                dropped_val_leak += 1
                continue
            if kept_units:
                sims = np.dot(np.asarray(kept_units), cand_unit[pos])
                if float(np.max(sims)) >= float(dup_thresh):
                    dropped_duplicate += 1
                    continue
            final_keep[idx] = True
            kept_units.append(cand_unit[pos])

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(np.sum(final_keep)),
    }
    return final_keep, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm."""
    w = np.maximum(np.asarray(weights, dtype=float).ravel(), 0.0)
    if len(w) == 0:
        return 0.0
    s1 = float(np.sum(w))
    if s1 <= 0.0:
        return 0.0
    s2 = float(np.sum(w * w))
    return float((s1 * s1) / s2) if s2 > 0.0 else 0.0


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).
    """
    lbl = np.asarray(labels, dtype=int).ravel()
    probs = np.asarray(v1_probs, dtype=float).ravel()
    km = np.asarray(keep_mask, dtype=bool).ravel()

    n = len(lbl)
    selected = np.zeros(n, dtype=bool)
    cand_indices = np.flatnonzero(km)
    if len(cand_indices) <= int(budget_k):
        selected[cand_indices] = True
        return selected

    u = 1.0 - np.abs(2.0 * probs - 1.0)

    pos_indices = [int(i) for i in cand_indices if lbl[i] == 1]
    neg_indices = [int(i) for i in cand_indices if lbl[i] == 0]

    pos_indices.sort(key=lambda i: (-float(u[i]), i))
    neg_indices.sort(key=lambda i: (-float(u[i]), i))

    q = int(math.floor(int(budget_k) * float(min_class_ratio)))
    chosen_pos = pos_indices[:q]
    chosen_neg = neg_indices[:q]
    chosen_set = set(chosen_pos) | set(chosen_neg)

    remaining_budget = int(budget_k) - len(chosen_set)
    if remaining_budget > 0:
        leftover = [int(i) for i in cand_indices if int(i) not in chosen_set]
        leftover.sort(key=lambda i: (-float(u[i]), i))
        chosen_set.update(leftover[:remaining_budget])

    for i in chosen_set:
        selected[i] = True
    return selected
