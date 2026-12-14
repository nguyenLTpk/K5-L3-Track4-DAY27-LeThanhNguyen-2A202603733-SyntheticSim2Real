# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Gemini
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Hỗ trợ rà soát yêu cầu bài lab, gợi ý cài đặt các hàm NumPy trong `starter/` (`audit.py`, `label_trust.py`, `curation.py`, `sim_adapt.py`, `mixing.py`), tổng hợp số liệu từ `results/*.json` vào báo cáo và rà soát kiểm thử tự động.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  - Tự kiểm chứng toàn bộ 25 unit test (`python run.py test`), 5 checkpoint (`python run.py check CP0` đến `CP6`), công cụ chấm thử công khai `python evaluate.py` (đạt 70.0/70.0 trên cả P1, P2 và thử thách mở `build_v2_recipe`), và `python run.py submit-check` (`SẴN SÀNG NỘP`).
  - Trong quá trình triển khai `build_v2_recipe`, bước đầu truy cập nhầm khoá `gen_pack["embs"]` / `gen_pack["labels"]` dẫn đến `KeyError: 'embs'` khi chạy `python evaluate.py`; đã phát hiện ngay qua log lỗi của `evaluate.py`, đối chiếu lại cấu trúc dữ liệu trong `evaluate.py` (`gen_pack["emb"]`, `gen_pack["label"]`) và sửa lại để đạt 15/15 điểm trên tập kiểm thử mở.
