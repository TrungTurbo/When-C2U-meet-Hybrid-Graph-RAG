# records/nb17_report — bản lưu vết NB17 chính thức (báo cáo cuối, GĐ6 Gói 6.5)

Nguồn: `c2u-17-report`, chạy chính thức (`dev_run = false`) ở commit `1e6b8c3`, ngày 10/12/2026, chạy CPU, phần tính toán mất khoảng 15 giây. Commit nằm sau các tag `lock-dense`, `lock-ext`, `prereg-test`. `reproducibility.json` ghi `partial = false` và không thiếu đầu vào nào.

Đầu vào (đều chính thức):

| Input | Commit |
| :--- | :--- |
| NB01 | `b3fbfe7` |
| NB07 | `9f0cebb` |
| NB08 | `ecc764c` |
| NB10 | `5553849` |
| NB11 | `ec22024` |
| NB12 | `9113f97` |
| NB14, NB16 | `919418a` |
| NB15 | `cd6b417` |

Mọi file ở đây chép nguyên văn từ output. Thư mục `report/` của output được đặt thẳng vào thư mục này, nên đường dẫn `report/<x>` trong `ARTIFACT.json` ứng với `<x>` ở đây. Đã kiểm: sha256 của cả 34 file khớp `ARTIFACT.json`.

| File | Nội dung |
| :--- | :--- |
| `hypotheses_final.csv` | 40 thành phần H1–H5: kết luận trước Holm, p một phía, p Holm (họ 20 p-value, α = 0,05) |
| `hypotheses_summary.csv` | một dòng cho mỗi (giả thuyết, dataset[, mức hiểu biết]), trước và sau Holm |
| `annotation_agreement.json` | κ giữa giám khảo và **AI**; độ chính xác KG theo **AI** (ĐX-38, không phải người) |
| `tables/` | mọi bảng summary (CI 95 %, độ lệch chuẩn qua seed) gom từ NB07–NB16; `all_summaries.csv` |
| `figures/` | Pareto, Query-Budget Curve, độ bền, trạng thái chỉnh sửa |
| `reproducibility.json` | commit, tag, sha256 của lock / prompt / config, `ARTIFACT.json` của mọi Input |

## Giả thuyết (sau Holm, giống hệt trước Holm)

| | TOFU | Amazon | MNLI | ArXiv |
| :--- | :--- | :--- | :--- | :--- |
| H1 | không đạt (CN > 0) | không đạt (CN > 0) | **đạt** | không đạt (CN > 0) |
| H2 | không đạt (CN > 0) | không đạt (CN > 0) | không đạt (hiệu số −0,67) | **đạt** |
| H3 | **đạt** | – | – | không đạt (Graph-CN +0,19) |
| H3b | không đạt | – | – | không đạt |
| H4 | không đạt | – | – | không đạt |
| H5 (C2U-Hybrid / C2U-Graph-Ctx) | không đạt / không đạt | – | – | không đạt / không đạt |

* Holm không đổi kết luận nào. Mọi thành phần "> 0" đang đạt đều có p = 0,0002, tức p Holm = 0,005.
* 8 p-value của H5 đều có p Holm ≥ 0,49. Nhỏ nhất là TOFU, kẻ biết cơ chế, C2U-Hybrid: p = 0,044, p Holm = 0,49, nhưng CI dưới = 0 nên thành phần này đã không đạt từ trước Holm.
* Số liệu chi tiết từng thành phần: `records/nb12_test/README.md` (H1–H3b) và `hypotheses_final.csv`.

## Chấm nhãn (ĐX-38, DEVIATIONS 10/12/2026)

Không có nhãn người: `e2e_judge` và `kg` đều `absent`. Nhãn do AI `gemini-4-hydrogen` chấm theo đúng tiêu chí của `src.annotate`.

**E2E (giám khảo Llama-3.1-8B so với AI):** 2.063 fact, đồng thuận 83,1 %.

| | κ |
| :--- | ---: |
| chung | **0,632** |
| target (n = 1.278) | 0,624 |
| control (n = 785) | 0,611 |

Đây là đồng thuận giữa **hai mô hình**, không thay được κ người–giám khảo của SPEC §12.3/§14.

**Tỷ lệ hợp lệ KG theo AI:**

| Loại | Tỷ lệ hợp lệ |
| :--- | ---: |
| facts | 0,8–1,0 mỗi split (tổng 56/60) |
| bộ ba | ArXiv 0,48, TOFU 0,58 |
| 2-hop control | 0,27 cả hai dataset |
| 2-hop target | **0/30 ở cả hai dataset** |

Câu hỏi 2-hop do NB08 sinh (OLMo-3-7B) thường lộ target theo nghĩa, gắn sai thực thể, hoặc có đáp án lệch câu hỏi. Vì vậy H3/H3b phải diễn giải hẹp: Graph-Ctx giảm MPLR trên các câu này, nhưng không khẳng định được là chặn rò "qua quan hệ 2-hop". Không chạy lại vì test đã mở.

## Phạm vi

Graph RAG ở đây là truy xuất local bằng PPR, không gồm global search dùng tóm tắt cộng đồng (SPEC §11).
