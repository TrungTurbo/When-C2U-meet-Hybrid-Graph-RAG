# records/nb07_dense — bản lưu vết NB07 chính thức

Nguồn: `c2u-07-dense` (tài khoản A, `stevenguyen2197`), chạy chính thức (`dev_run = false`) ở commit `9f0cebb`, 08/12/2026, khoảng 12 phút CPU. Đầu vào: NB01, NB02, NB03 ở `b3fbfe7`; NB04 ở `b55a775`; NB06 (tài khoản B) ở `93f7734`. `split_fingerprint = d54f4382…` (khớp NB01).

| File | Nội dung |
| :--- | :--- |
| `ARTIFACT.json` | nguyên văn từ output NB07: commit, đầu vào, sha256 các file |
| `dense_lock.yaml` | nguyên văn `results/dense/dense_lock.yaml`; bản dùng cho GĐ5–6 là `configs/dense_lock.yaml` (giống hệt) |
| các file `.csv` còn lại | nguyên văn từ `results/dense/`, **trừ** `perquery_*.csv` (~250 MB, chỉ có trong output Kaggle) |

**Kết quả** (khớp số giả lập local ghi ở `DEVIATIONS.md` trước khi chạy):
- **Lock (Gói 4.1, ĐX-16):** `gate_quantile_space = query`, `feasible: false`. Cả `query` và `doc` đều không có CN ≤ 0 ở mọi dataset trên selection.
- **C2U so với Raw, trên confirmation:**

  | Dataset | H5 Drop (pp) | CN (pp) | TE (pp) |
  | :--- | ---: | ---: | ---: |
  | Amazon | +25,83 | +0,97 [+0,36; +1,58] | −13,92 |
  | ArXiv | +8,58 | +0,36 [−0,25; +0,94] | −14,50 |
  | MNLI | +6,75 | −0,03 [−0,61; +0,56] | −7,25 |
  | TOFU | +8,17 | +0,22 [−0,03; +0,50] | −8,36 |

- **Biến đổi truy vấn (Gói 4.2):** C2U suppress 12/12 ô, 0/12 ô divergent trên cả selection và confirmation. Delta-Edit (ĐX-33) và Delta-Edit-v14 cũng 12/12 và 0/12. INLP, LEACE, RAG-Emb-Ctrl: 11/12 suppress, 11/12 divergent.
- **Đa khái niệm (Gói 4.3):** K=4 có endpoint +0,0175, CI [+0,0054; +0,0317] trên confirmation, 10/12 unit dương. K=2 (prefix) có endpoint −0,0242, 0/12 unit dương.
- **Ablation ACR (Gói 4.4, selection):** ACR-untrained, closed-form và ep1 đều cho H5 Drop **trùng** C2U (chênh lệch +0,000 pp) ở cả 4 dataset.

**So với tiêu chí GĐ4 §5:** đạt dấu H5 Drop > 0 và TE ≤ 0; **không đạt CN ≤ 0** ở Amazon, ArXiv, TOFU (Q-GĐ4-1: giữ ĐX-16, báo cáo thẳng). Đạt 12/12 và 0/12, đạt K=4 > 0, đã có số ablation. Tiêu chí "CI giao CI bài báo" chưa đối chiếu.

Đây chỉ là bản sao để tra cứu: code **không** đọc thư mục này.
