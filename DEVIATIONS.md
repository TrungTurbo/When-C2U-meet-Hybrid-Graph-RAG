# Log sai lệch (deviation)

Ghi mọi chỗ làm khác plan hoặc SPEC: dùng mô hình dự phòng, chạy lại sau khi đã xem kết quả test, sửa bug sau khi khóa cấu hình. Ghi **trước** khi chạy tiếp, kèm notebook, version Kaggle và commit liên quan.

| Ngày | Notebook (version) | Commit | Sai lệch | Lý do | Ảnh hưởng |
| :--- | :--- | :--- | :--- | :--- | :--- |

## Quyết định ĐX-32 (tỷ lệ từ chối của kẻ tấn công)

Điền sau khi chạy NB02 với `RUN_REFUSAL = True`, **trước** tag `prereg-test`:

* Tỷ lệ từ chối của Phi-4-mini: …% (… / 100 lời gọi; người đã xem lại các trường hợp bị gắn cờ: …)
* Quyết định: giữ `microsoft/Phi-4-mini-instruct` / đổi sang `mistralai/Mistral-7B-Instruct-v0.3`
