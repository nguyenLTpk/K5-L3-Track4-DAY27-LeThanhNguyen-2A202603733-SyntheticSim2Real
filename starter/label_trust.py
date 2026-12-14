"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    if boxes.size == 0:
        return np.zeros(0, dtype=float)
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return w * h


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.
    """
    a = np.asarray(boxes_a, dtype=float)
    b = np.asarray(boxes_b, dtype=float)
    if len(a) == 0:
        return np.zeros(0, dtype=float)

    area_a = box_area(a)
    area_b = box_area(b)

    ix1 = np.maximum(a[:, 0], b[:, 0])
    iy1 = np.maximum(a[:, 1], b[:, 1])
    ix2 = np.minimum(a[:, 2], b[:, 2])
    iy2 = np.minimum(a[:, 3], b[:, 3])

    inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
    union = area_a + area_b - inter
    valid = (area_a > 0.0) & (area_b > 0.0) & (union > 0.0)

    iou = np.zeros(len(a), dtype=float)
    iou[valid] = inter[valid] / union[valid]
    return iou


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    v_scores = np.asarray(gen_pack["verifier_scores"], dtype=float)
    v_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    p_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
    ghosts = np.asarray(gen_pack["ghost_count"], dtype=int)

    missing = (v_scores < float(min_score)) | (box_area(v_boxes) <= 0.0)
    ious = box_iou(p_boxes, v_boxes)
    low_iou = (~missing) & (ious < float(min_iou))
    ghost = (~missing) & (~low_iou) & (ghosts > int(max_ghosts))

    keep_mask = ~(missing | low_iou | ghost)
    total = int(len(v_scores))
    kept = int(np.sum(keep_mask))
    report = {
        "total": total,
        "kept": kept,
        "retention_rate": float(kept / total) if total > 0 else 0.0,
        "dropped_missing": int(np.sum(missing)),
        "dropped_low_iou": int(np.sum(low_iou)),
        "dropped_ghost": int(np.sum(ghost)),
    }
    return keep_mask, report


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75)."""
    km = np.asarray(keep_mask, dtype=bool)
    am = np.asarray(audit_mask, dtype=bool)
    clean = np.asarray(audit_is_clean, dtype=int).ravel()

    kept_in_audit_mask = km[am]
    kept_in_audit = int(np.sum(kept_in_audit_mask))
    if kept_in_audit > 0:
        clean_precision_kept = float(np.mean(clean[kept_in_audit_mask] == 1))
        residual_noise_rate = float(1.0 - clean_precision_kept)
    else:
        clean_precision_kept = 0.0
        residual_noise_rate = 0.0

    dirty_mask = clean == 0
    if int(np.sum(dirty_mask)) > 0:
        dirty_rejection_recall = float(np.mean(~kept_in_audit_mask[dirty_mask]))
    else:
        dirty_rejection_recall = 1.0

    return {
        "kept_in_audit": kept_in_audit,
        "clean_precision_kept": clean_precision_kept,
        "dirty_rejection_recall": dirty_rejection_recall,
        "residual_noise_rate": residual_noise_rate,
    }
