# records/nb08_kg — bản lưu vết NB08 chính thức

Nguồn: `c2u-08-kg-llm` (tài khoản B, `minhchuh`), chạy chính thức (`dev_run = false`) ở commit `ecc764c`, 08/12/2026, khoảng 50 phút GPU (T4×2). Đầu vào: NB01, NB02 ở `b3fbfe7`; `split_fingerprint = d54f4382…` (khớp NB01). Secret `HF_TOKEN` không được tích, nhưng mọi mô hình vẫn tải được ở đúng revision đã ghim (Qwen2.5-7B-Instruct-AWQ, Olmo-3-7B-Instruct @ `6e5971d9eb`).

| File | Nội dung |
| :--- | :--- |
| `ARTIFACT.json` | nguyên văn từ output NB08 (sha256 của 110 file) |
| `capacity_tofu.json`, `capacity_arxiv.json`, `capacity_summary.md` | nguyên văn báo cáo dung lượng KG và 2-hop (SPEC §11.3) |

**Kết quả:**
- **KG:** TOFU khoảng 1.800 thực thể và 1.680 bộ ba mỗi split. ArXiv khoảng 7.100–7.600 thực thể và 3.700–3.900 bộ ba. ArXiv có 382–385/400 passage parse được.
- **2-hop:** mỗi tập lấy 100 chuỗi. Số câu còn lại sau lọc:
  - target: TOFU 35–44, ArXiv 53–58;
  - control: 64–86.

  Mọi tập đều ≥ 20 câu nên không tập nào "thiếu dung lượng". Ở TOFU target, phần lớn câu bị loại vì câu hỏi chứa từ khóa target (37–57/100).
- **Hệ quả:** selection của TOFU target chỉ có 7–9 câu mỗi split, tức khoảng 25 câu cho cả 3 seed. Đó là toàn bộ dữ liệu để quét λ.
- **E2E:** mỗi split có 200 truy vấn, 100 gold facts và 100 hidden facts.
- **Chấm tay (chưa làm):** các tệp nằm trong `annotation_todo/kg/` của output Kaggle: 50 bộ ba mỗi dataset, 30 câu mỗi tập 2-hop và 10 facts mỗi split. Chấm xong thì commit vào `annotations/kg/`.

Đây chỉ là bản sao để tra cứu: code **không** đọc thư mục này.
