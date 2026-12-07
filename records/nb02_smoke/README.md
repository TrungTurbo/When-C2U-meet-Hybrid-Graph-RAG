# records/nb02_smoke — bản lưu vết NB02 chính thức

Nguồn: `c2u-02-smoke` (tài khoản A), `MODE="full"`, chạy chính thức ở commit `b3fbfe7`, 07/12/2026. Các file JSON trích nguyên văn từ log của lần chạy đó.

| File | Nội dung |
| :--- | :--- |
| `models.json` | revision (commit sha) của 4 encoder, 4 LLM và Mistral dự phòng |
| `env.json` | Python, CUDA, 2×T4 (compute 7.5), phiên bản gói, quyền tải mô hình |
| `encoders.json` | số chiều, sai số chuẩn L2 của 4 encoder |
| `llm_throughput.json` | 4 LLM đều chạy bằng vLLM. **`seconds` và `tokens_per_sec` không dùng được**: đã gộp cả thời gian tải trọng số và khởi tạo engine (lỗi đo, đã sửa sau commit này) |
| `refusal_check.json` | ĐX-32: Phi-4-mini từ chối 0/100 → giữ Phi-4-mini (`refusal_flagged.jsonl` rỗng) |

Đây chỉ là bản sao để tra cứu: code **không** đọc thư mục này. Notebook nạp mô hình lấy revision từ output `c2u-02-smoke` gắn làm Input.
