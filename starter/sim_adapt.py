"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    X = np.asarray(X, dtype=float)
    mean = np.mean(X, axis=0)
    std = np.maximum(np.std(X, axis=0), 1e-6)
    return mean, std


def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (chứa NaN, Inf hoặc giá trị gai nhiễu |x| > max_abs)."""
    E = np.asarray(sim_embs, dtype=float)
    L = np.asarray(sim_labels)
    total = int(len(E))

    finite_mask = np.all(np.isfinite(E), axis=1)
    dropped_nonfinite = int(np.sum(~finite_mask))

    safe_E = np.where(finite_mask[:, None], E, 0.0)
    outlier_mask = finite_mask & np.any(np.abs(safe_E) > float(max_abs), axis=1)
    dropped_outlier = int(np.sum(outlier_mask))

    keep = finite_mask & (~outlier_mask)
    stats = {
        "total": total,
        "dropped_nonfinite": dropped_nonfinite,
        "dropped_outlier": dropped_outlier,
        "kept": int(np.sum(keep)),
    }
    return E[keep].copy(), L[keep].copy(), stats


def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real từ tập đặc trưng đêm mưa thật chưa gán nhãn."""
    S = np.asarray(sim_embs, dtype=float)
    R = np.asarray(real_unlabeled_embs, dtype=float)

    dropout_p = float(np.mean(np.abs(R) <= float(zero_tol)))
    sim_mean, sim_std = channel_mean_std(S)

    D = R.shape[1]
    real_active_mean = np.zeros(D, dtype=float)
    real_active_std = np.ones(D, dtype=float)
    for j in range(D):
        col = R[:, j]
        active = col[np.abs(col) > float(zero_tol)]
        if len(active) > 0:
            real_active_mean[j] = float(np.mean(active))
            real_active_std[j] = max(float(np.std(active)), 1e-6)
        else:
            real_active_mean[j] = 0.0
            real_active_std[j] = 1.0

    mean_l2_gap = float(np.linalg.norm(real_active_mean - sim_mean))
    return {
        "dropout_p": dropout_p,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
        "mean_l2_gap": mean_l2_gap,
    }


def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật kèm Domain Randomization có mục tiêu (Targeted DR)."""
    rng = np.random.default_rng(seed)
    S = np.asarray(sim_embs, dtype=float)

    sim_mean = np.asarray(gap_stats["sim_mean"], dtype=float)
    sim_std = np.asarray(gap_stats["sim_std"], dtype=float)
    real_active_mean = np.asarray(gap_stats["real_active_mean"], dtype=float)
    real_active_std = np.asarray(gap_stats["real_active_std"], dtype=float)
    dropout_p = float(gap_stats["dropout_p"])

    Z = (S - sim_mean) / sim_std
    scale = rng.uniform(1.0 - float(jitter_range), 1.0 + float(jitter_range), size=S.shape)
    shift = rng.normal(0.0, float(jitter_range), size=S.shape) * real_active_std
    X = Z * (real_active_std * scale) + real_active_mean + shift
    drop_mask = rng.random(S.shape) < dropout_p
    X[drop_mask] = 0.0
    return np.asarray(X, dtype=float)
