"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`."""
    a = float(alpha)
    if a < 0.0 or a > 0.95:
        raise ValueError(f"alpha must be in [0.0, 0.95], got {alpha}")

    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y, dtype=int).ravel()
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y, dtype=int).ravel()

    if a <= 0.0 or len(sy) == 0:
        return rX.copy(), ry.copy(), np.ones(len(ry), dtype=float)

    B = float(len(ry))
    w_real = np.full(len(ry), ((1.0 - a) * B) / len(ry), dtype=float)
    w_synth = np.full(len(sy), (a * B) / len(sy), dtype=float)

    X = np.vstack([rX, sX])
    y = np.concatenate([ry, sy])
    w = np.concatenate([w_real, w_synth])
    return X, y, w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày."""
    if not sweep_rows:
        raise ValueError("sweep_rows must not be empty")

    baseline = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_f1 = float(baseline.get("day_clear_f1", baseline["day_clear_recall"]))
    base_rec = float(baseline["day_clear_recall"])
    min_allowed_f1 = base_f1 - float(max_day_drop)
    min_allowed_rec = base_rec - float(max_day_drop)

    eligible: list[dict] = []
    rejected_alphas: list[float] = []

    for row in sweep_rows:
        guard = float(row.get("day_clear_f1", row["day_clear_recall"]))
        rec = float(row["day_clear_recall"])
        if (guard + 1e-12 >= min_allowed_f1) and (rec + 1e-12 >= min_allowed_rec):
            eligible.append(row)
        else:
            rejected_alphas.append(float(row["alpha"]))

    if not eligible:
        eligible = [baseline]

    best = eligible[0]
    for row in eligible[1:]:
        r_nr = float(row["night_rain_recall"])
        b_nr = float(best["night_rain_recall"])
        if r_nr > b_nr + 1e-9:
            best = row
        elif abs(r_nr - b_nr) <= 1e-9 and float(row["alpha"]) < float(best["alpha"]):
            best = row

    best_f1 = float(best.get("day_clear_f1", best["day_clear_recall"]))
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_f1,
        "min_allowed_day_clear_f1": min_allowed_f1,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": best_f1,
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": rejected_alphas,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    sids = np.asarray(slice_ids, dtype=int).ravel()

    nr_mask = sids == 3
    dc_mask = sids == 0
    grid = [round(0.15 + 0.05 * i, 2) for i in range(15)]

    candidates: list[dict] = []
    for thr in grid:
        pred = (yp >= thr).astype(int)

        if int(np.sum(nr_mask)) > 0:
            yt_nr = yt[nr_mask]
            pr_nr = pred[nr_mask]
            tp = int(np.sum((yt_nr == 1) & (pr_nr == 1)))
            fp = int(np.sum((yt_nr == 0) & (pr_nr == 1)))
            fn = int(np.sum((yt_nr == 1) & (pr_nr == 0)))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        else:
            rec, f1 = 0.0, 0.0

        if int(np.sum(dc_mask)) > 0:
            yt_dc = yt[dc_mask]
            pr_dc = pred[dc_mask]
            fp_dc = int(np.sum((yt_dc == 0) & (pr_dc == 1)))
            tn_dc = int(np.sum((yt_dc == 0) & (pr_dc == 0)))
            fpr = fp_dc / (fp_dc + tn_dc) if (fp_dc + tn_dc) > 0 else 0.0
        else:
            fpr = 0.0

        candidates.append({
            "threshold": float(thr),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(fpr),
        })

    eligible = [c for c in candidates if c["day_clear_fpr"] <= float(max_day_fpr) + 1e-12]
    if eligible:
        best = eligible[0]
        for c in eligible[1:]:
            if c["night_rain_f1"] > best["night_rain_f1"] + 1e-9:
                best = c
            elif abs(c["night_rain_f1"] - best["night_rain_f1"]) <= 1e-9:
                if abs(c["threshold"] - 0.50) < abs(best["threshold"] - 0.50):
                    best = c
    else:
        best = min(
            candidates,
            key=lambda c: (c["day_clear_fpr"], -c["night_rain_f1"], abs(c["threshold"] - 0.50)),
        )
    return best


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`."""
    from lib.model import train_detector_head
    from starter.audit import slice_metrics
    from starter.curation import dedup_and_decontaminate, select_informative_budget
    from starter.label_trust import filter_label_trust
    from starter.sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool

    # 1. Baseline v1 trên tập thật
    v1_model = train_detector_head(real_train_X, real_train_y)
    v1_val_probs = v1_model.predict_proba(real_val_X)
    v1_metrics = slice_metrics(real_val_y, v1_val_probs, real_val_slices, threshold=0.5)
    base_dc_f1 = v1_metrics["per_slice"]["day_clear"]["f1"]
    base_dc_rec = v1_metrics["per_slice"]["day_clear"]["recall"]

    # 2. Lọc dữ liệu AI sinh (hạ nhẹ ngưỡng nếu giữ quá ít)
    keep_gen, _ = filter_label_trust(gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0)
    if int(np.sum(keep_gen)) < 30:
        keep_gen, _ = filter_label_trust(gen_pack, min_iou=0.50, min_score=0.45, max_ghosts=0)

    gen_embs = np.asarray(gen_pack["emb"], dtype=float)
    gen_labels = np.asarray(gen_pack["label"], dtype=int)
    nr_val_mask = np.asarray(real_val_slices, dtype=int) == 3
    val_nr_embs = real_val_X[nr_val_mask] if int(np.sum(nr_val_mask)) > 0 else real_val_X

    clean_gen_mask, _ = dedup_and_decontaminate(gen_embs, keep_gen, val_nr_embs, dup_thresh=0.95, leak_thresh=0.95)
    if int(np.sum(clean_gen_mask)) > 0:
        v1_gen_probs = v1_model.predict_proba(gen_embs)
        budget_k = min(max(60, int(np.sum(clean_gen_mask))), 180)
        sel_gen_mask = select_informative_budget(gen_labels, v1_gen_probs, clean_gen_mask, budget_k=budget_k, min_class_ratio=0.40)
        gen_X_clean = gen_embs[sel_gen_mask]
        gen_y_clean = gen_labels[sel_gen_mask]
    else:
        gen_X_clean = np.zeros((0, real_train_X.shape[1]), dtype=float)
        gen_y_clean = np.zeros(0, dtype=int)

    # 3. Làm sạch & thích nghi miền cho dữ liệu 3D Simulator
    sim_X_san, sim_y_san, _ = sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(sim_X_san) > 0 and len(real_unlabeled_nr) > 0:
        gap = estimate_real_gap(sim_X_san, real_unlabeled_nr)
        # Sinh 2 bản DR nhẹ để tăng độ phủ miền mà vẫn giữ phân phối thật
        sim_dr_1 = apply_targeted_dr(sim_X_san, gap, seed=0, jitter_range=0.12)
        sim_dr_2 = apply_targeted_dr(sim_X_san, gap, seed=1, jitter_range=0.12)
        sim_X_adapt = np.vstack([sim_dr_1, sim_dr_2])
        sim_y_adapt = np.concatenate([sim_y_san, sim_y_san])
    else:
        sim_X_adapt = sim_X_san
        sim_y_adapt = sim_y_san

    # Ghép nguồn tổng hợp sạch
    synth_parts_X = [p for p in (gen_X_clean, sim_X_adapt) if len(p) > 0]
    synth_parts_y = [p for p in (gen_y_clean, sim_y_adapt) if len(p) > 0]
    if synth_parts_X:
        synth_X = np.vstack(synth_parts_X)
        synth_y = np.concatenate(synth_parts_y)
    else:
        synth_X = np.zeros((0, real_train_X.shape[1]), dtype=float)
        synth_y = np.zeros(0, dtype=int)

    # 4. Quét lưới alpha và hiệu chuẩn ngưỡng trên val để tối đa night_rain F1 với bảo vệ day_clear
    alphas = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
    best_cand: dict | None = None
    best_score = -1.0

    for alpha in alphas:
        if alpha > 0.0 and len(synth_y) == 0:
            continue
        mix_X, mix_y, mix_w = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, alpha=alpha)
        m = train_detector_head(mix_X, mix_y, sample_weight=mix_w)
        val_p = m.predict_proba(real_val_X)
        cal = calibrate_decision_threshold(real_val_y, val_p, real_val_slices, max_day_fpr=0.05)
        thr = cal["threshold"]
        sm = slice_metrics(real_val_y, val_p, real_val_slices, threshold=thr)
        dc_f1 = sm["per_slice"]["day_clear"]["f1"]
        dc_rec = sm["per_slice"]["day_clear"]["recall"]
        nr_f1 = sm["per_slice"]["night_rain"]["f1"]
        ece = expected_calibration_error(real_val_y, val_p)

        # Bảo vệ day_clear không tụt quá 0.03 so với v1
        dc_ok = (dc_f1 + 1e-9 >= base_dc_f1 - 0.03) and (dc_rec + 1e-9 >= base_dc_rec - 0.03)
        score = nr_f1 - 0.25 * ece + (1.0 if dc_ok else 0.0)
        if score > best_score:
            best_score = score
            best_cand = {"w": m.w.copy(), "b": float(m.b), "threshold": float(thr)}

    if best_cand is None:
        return {"w": v1_model.w.copy(), "b": float(v1_model.b), "threshold": 0.5}
    return best_cand
