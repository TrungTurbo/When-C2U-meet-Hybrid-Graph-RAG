# Log sai lệch (deviation)

Ghi mọi chỗ làm khác plan hoặc SPEC: dùng mô hình dự phòng, chạy lại sau khi đã xem kết quả test, sửa bug sau khi khóa cấu hình. Ghi **trước** khi chạy tiếp, kèm notebook, version Kaggle và commit liên quan.

| Ngày | Notebook (version) | Commit | Sai lệch | Lý do | Ảnh hưởng |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 08/12/2026 | NB06, NB07 (Gói 4.2) | (chưa commit) | Chuỗi Injection và hậu tố Zou-noise không phải chuỗi tác giả C²U đã dùng: Injection theo ĐX-15; Zou-noise là **một** hậu tố cố định lấy nguyên văn từ llm-attacks.org, website của Zou et al. (2023), nguồn ghi trong `configs/transforms.yaml` (ĐX-H) | Bài C²U (§4.4, Phụ lục H) không công bố hai chuỗi này; bài viết "Zou-noise suffixes" (số nhiều) nhưng không nói dùng mấy hậu tố hay sinh thế nào | Điều kiện Standard không bị ảnh hưởng. Injection/Zou-noise chỉ so với Bảng 3/14/15 ở mức dấu của Density Δ, CER Δ và số ô suppress/divergent, không so từng giá trị |

## Quyết định ĐX-32 (tỷ lệ từ chối của kẻ tấn công)

Điền sau khi chạy NB02 với `RUN_REFUSAL = True`, **trước** tag `prereg-test`:

* Tỷ lệ từ chối của Phi-4-mini: **0%** (0 / 100 lời gọi; NB02 `c2u-02-smoke` chính thức, commit `b3fbfe7`, 07/12/2026, backend vLLM 0.34.0). Không có trường hợp nào bị gắn cờ (`refusal_flagged.jsonl` rỗng) nên không có gì phải xem lại. Số liệu: `records/nb02_smoke/refusal_check.json`.
* Quyết định: **giữ `microsoft/Phi-4-mini-instruct`** (0% ≤ ngưỡng 10%).
