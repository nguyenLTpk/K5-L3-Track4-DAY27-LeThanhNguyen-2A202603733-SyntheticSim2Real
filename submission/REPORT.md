# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603733
- **Họ và tên:** Lê Thành Nguyên
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall nhóm đêm mưa sẽ tăng giả tạo (thổi phồng) vì các khung hình liên tiếp trong cùng một cảnh xuất hiện ở cả tập train và val, khiến mô hình ghi nhớ bối cảnh thay vì tổng quát hoá. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Cả Recall đêm mưa lẫn F1/Recall ban ngày đều giảm mạnh hoặc không cải thiện vì nhãn ảo giác (thiếu vật, lệch hộp, vật ma) làm nhiễu biên quyết định của mô hình. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Việc nhân bản làm tăng số lượt mẫu danh nghĩa nhưng không bổ sung thông tin mới, khiến cỡ mẫu hiệu dụng (ESS) bị chặn trần thấp hơn nhiều so với 360 mẫu độc lập và dễ gây quá khớp cục bộ. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn (Targeted DR) sẽ cho kết quả tốt hơn vì căn chỉnh đúng phân phối và tỷ lệ mất tín hiệu thực tế, còn nhiễu quá rộng sẽ phá huỷ tín hiệu đặc trưng hữu ích. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` và `day_clear_recall` trên tập kiểm định thật sẽ giảm mạnh, cảnh báo hiện tượng mô hình quên đặc trưng nhóm ban ngày. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **0.988889 (98.89 %)**, đêm mưa `night_rain` = **0.633333 (63.33 %)**, `macro_recall` = **0.881944 (88.19 %)**.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **0.772727 (77.27 %)**, độ thổi phồng `optimism_gap` = **+0.139394 (+13.94 điểm %)**.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Ở `honest_split`, nhóm `day_clear` chiếm đa số (360/612 mẫu) với Recall 98.89 % nên kéo `overall_recall` lên tới 91.18 %, che lấp việc `night_rain` (120 mẫu) chỉ đạt 63.33 %. Khi chia sai theo khung (`leaky_split`), toàn bộ 432 khung kiểm định đều thuộc 216 cảnh bị trùng với tập train (`leaked_val_ratio = 1.0`), làm Recall `night_rain` bị thổi phồng giả tạo lên 77.27 % (`optimism_gap = +0.139394`).

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 mẫu | Kho dữ liệu AI sinh điều kiện cho ca `night_rain` trước khi lọc. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 218 mẫu (72 thiếu vật, 72 lệch hộp, 74 vật ma); còn **422 mẫu** (tỷ lệ giữ 65.94 %) | Precision mẫu sạch trên tập kiểm tay = **1.00 (100 %)**, `dirty_rejection_recall = 1.00`, `residual_noise_rate = 0.0` (35/35 mẫu giữ trong tập kiểm tay đều sạch). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 110 mẫu (23 rò rỉ tập val, 87 gần trùng); còn **312 mẫu**; chọn theo ngân sách còn **140 mẫu** | Loại bỏ được 23 mẫu rò rỉ sang `val` và 87 mẫu dư thừa gần trùng lặp trước khi chọn lọc theo độ bất định. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **ESS = 215.27** | So với số lượt danh nghĩa = **852.0** (tương ứng chỉ ~25.3 % so với 852 mẫu độc lập thực sự, trong khi tập tươi cùng cỡ có `ESS = 852.0`). |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0.270536 (27.05 %)**, khoảng cách chuẩn L2 `mean_l2_gap` = **9.052567**.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: `night_rain_recall = 0.633333`, `day_clear_recall = 0.988889` (`day_clear_f1 = 0.975342`), `macro_recall = 0.881944`.
  - `raw_sim`: `night_rain_recall = 0.683333`, nhưng làm sập nhóm ban ngày (`day_clear_recall = 0.494444`, `day_clear_f1 = 0.542683`), `macro_recall = 0.736111` — thất bại do lệch thang đo (L2 gap 9.05) và thiếu mô phỏng rớt tín hiệu.
  - `wide_dr`: `night_rain_recall = 0.766667`, `day_clear_recall = 0.983333` (`day_clear_f1 = 0.967213`), `macro_recall = 0.922222` — tốt hơn `raw_sim` nhưng nhiễu quá rộng làm mờ đặc trưng có ích.
  - `targeted_dr`: `night_rain_recall = 0.983333` (+35.00 điểm % so với `real_only`), `day_clear_recall = 0.961111` (`day_clear_f1 = 0.937669`), `macro_recall = 0.947222` — đạt hiệu năng cao nhất nhờ khớp đúng thống kê kênh hoạt động và tỷ lệ dropout 27.05 % của log thật.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0.30**; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): **0.45, 0.65, 0.85** (`baseline_day_clear_f1 = 0.975342`, ngưỡng tối thiểu cho phép `0.935342`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0.65** (FPR ban ngày = **0.05**), sai số hiệu chuẩn `ECE` = **0.040528**.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **0.633333**, F1 ban ngày = **0.975342**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **0.633333**, F1 ban ngày = **0.719780** (F1 ban ngày tụt hơn 25 điểm %).
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = **0.983333** (tại ngưỡng mặc định 0.5; đạt **0.950000** Recall và **0.966102** F1 tại ngưỡng hiệu chuẩn 0.65), F1 ban ngày = **0.937669** (tại ngưỡng 0.5).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Đường `corrupted_synth_test_recall` tiếp tục tăng cao khi đẩy `α` lên `0.45` (đạt 0.9671) – `0.85` (đạt 0.9539), tạo cảm giác `α` cao hơn là tốt hơn, nhưng thực chất đó là độ khớp với miền ảnh sinh chứ không phản ánh dữ liệu thật — ở `α = 0.85`, F1 ban ngày thật đã sập xuống 0.8022 (`macro_recall` tụt còn 0.8639).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`starter/audit.py::optimism_gap`): Trừ ngược `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`, làm đảo dấu độ thổi phồng thành âm (`-0.139394`) khiến dễ hiểu nhầm rằng chia sai không gây thổi phồng.
  - `B2` (`starter/label_trust.py::box_area`): Nhân trực tiếp `(x2 - x1) * (y2 - y1)` không kẹp `>= 0.0`, khiến hộp suy biến có cả `x2 < x1` và `y2 < y1` (như `[-1, -1, -1, -1]` hoặc hộp giao rời nhau) cho ra diện tích dương giả, làm sai `box_iou` và bỏ lọt mẫu thiếu vật.
  - `B3` (`starter/sim_adapt.py::channel_mean_std`): Tính `X.mean()` và `X.std()` gộp toàn bộ ma trận thành một hằng số chung rồi điền cho cả 32 kênh thay vì tính theo `axis=0`, làm mất toàn bộ cấu trúc phân phối riêng của từng kênh đặc trưng khi chuẩn hoá và áp `Targeted DR`.
  - `B4` (`starter/mixing.py::expected_calibration_error`): Tính trung bình cộng đều `np.mean(errs)` qua các bin khác rỗng thay vì trung bình có trọng số `n_b / N`, khiến bin rất thưa có sai số lớn thổi phồng sai lệch ECE.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Dự đoán 1 (Đúng):** Chia sai theo khung làm `night_rain` tăng giả từ `0.6333` lên `0.7727` (`optimism_gap = +0.1394`) do `leaked_val_ratio = 1.0`.
  2. **Dự đoán 2 (Đúng):** Trộn bừa `gen_pool` chưa lọc ở `α = 0.30` khiến `night_rain_recall` giậm chân ở `0.6333` và làm `day_clear_f1` sập từ `0.9753` xuống `0.7198`.
  3. **Dự đoán 3 (Đúng):** Oversample ×15 đẩy tổng lượt danh nghĩa lên `852.0` nhưng `ESS` chỉ đạt `215.27` (~25.3 % tập tươi).
  4. **Dự đoán 4 (Đúng):** `targeted_dr` đạt `night_rain_recall = 0.9833` và `macro_recall = 0.9472`, vượt trội `wide_dr` (`0.7667`) và `raw_sim` (`0.6833`, sập `day_clear_f1` còn `0.5427`).
  5. **Dự đoán 5 (Đúng):** Tại `α = 0.85`, `day_clear_f1` tụt từ `0.9753` xuống `0.8022` và `day_clear_recall` tụt xuống `0.8222`, bị cổng bảo vệ loại bỏ.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Đưa `results/candidate_v2.json` (`selected_alpha = 0.30`, `calibrated_threshold = 0.65`) vào quy trình phát lại nhật ký (log replay) và kiểm thử vòng kín trên các cảnh quay thật mới chưa từng thấy (đặc biệt kiểm tra tỷ lệ báo động giả ban ngày FPR ≤ 5 % và độ ổn định qua các điều kiện thời tiết chuyển tiếp) trước khi qua cổng phát hành.
