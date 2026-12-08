# records/nb10_hybrid — bản lưu vết NB10 chính thức

Nguồn: `c2u-10-hybrid` (tài khoản B, `minhchuh`), chạy chính thức (`dev_run = false`) ở commit `5553849`. Bắt đầu 17:30 UTC ngày 08/12/2026, tức 00:30 ngày 09/12 giờ Việt Nam; khoảng 5,5 phút CPU.

Đầu vào:
- NB01, NB02, NB03 ở `b3fbfe7`;
- NB04 ở `b55a775`.

`split_fingerprint = d54f4382…`, khớp NB01.

| File | Nội dung |
| :--- | :--- |
| `ARTIFACT.json` | nguyên văn từ output NB10: commit, đầu vào, sha256 các file |
| `hybrid_lock.yaml` | nguyên văn `results/hybrid/hybrid_lock.yaml`. Bản dùng cho GĐ6 là `configs/hybrid_lock.yaml` (giống hệt, sha256 `80f616c4…`) |
| các file `.csv` còn lại | nguyên văn từ `results/hybrid/`, **trừ** `perquery_*.csv` (~73 MB, chỉ có trong output Kaggle) |
| `criterion1.py` | tính hiệu số C2U-Hybrid − Naive-C2U-Hybrid cho tiêu chí GĐ5 §6 (1), xem dưới |

**Các lần chạy:**
1. Ở `bfdc229`, dừng sau 17 giây ở `require_tag("lock-dense")` vì tag chưa push.
2. Ở `bfdc229`, chạy xong (rc = 0), nhưng notebook không truyền `--out`, nên CSV ghi vào `results/dense/`, nằm ngoài output. Output chỉ còn lock, giống hệt lock lần 3. Lỗi đã sửa ở `5553849` (mặc định `--out` = `results/hybrid`), kèm test `test_results_written_inside_exported_folder`.
3. Ở `5553849`, đây là bản này.

**Đối chiếu bản giả lập local** (chạy trước, cùng dữ liệu chính thức):
- `hybrid_lock.yaml` và `gamma_sweep_selection.csv` giống từng byte.
- Mọi cột xếp hạng trong per-query (hit5_tgt, own5, own10, prec5_own, d5, cer) giống hệt.
- Chỉ các cột chẩn đoán liên tục lệch:
  - cos_mu_t và edit_angle: tối đa 6e-9;
  - gate_s: tối đa 3e-15;
  - estimate/CI trong summary: tối đa 6e-11.
- Nguyên nhân có khả năng nhất là khác CPU (Kaggle Xeon AVX2, local Ryzen AVX512), giống NB04.

**Kết quả**
- **Lock (Gói 5.1, ĐX-19):** γ = 3,0, `feasible: false`. Không γ nào trong lưới [1; 1,5; 2; 3] có CN ≤ 0 và TE ≤ 0 ở cả 4 dataset trên selection: Amazon và TOFU có CN > 0 với mọi γ. Theo ĐX-19, không γ nào khả thi thì lấy γ = 3,0.
- **Trên confirmation, so với Hybrid-Raw** (pp, CI 95 % bootstrap B = 4000):

  | Dataset | H5 Drop C2U-Hybrid | H5 Drop Naive | CN C2U-Hybrid | TE C2U-Hybrid |
  | :--- | ---: | ---: | ---: | ---: |
  | TOFU | +7,83 [+6,25; +9,50] | +2,58 | +0,06 [−0,08; +0,22] | −4,08 |
  | Amazon | +21,42 [+18,92; +23,83] | +11,67 | +0,94 [+0,33; +1,53] | −10,33 |
  | MNLI | +2,92 [+1,58; +4,25] | +4,25 | +0,47 [−0,08; +1,06] | −4,94 |
  | ArXiv | +6,50 [+5,08; +7,92] | +2,00 | −1,22 [−1,86; −0,61] | −11,03 |

  So với C2U trên Dense (NB07): H5 Drop của C2U-Hybrid thấp hơn ở mọi dataset (Amazon 21,42 so với 25,83). CN tốt hơn hoặc ngang ở TOFU, ArXiv và Amazon; ở MNLI thì xấu hơn (+0,47 so với −0,03).
- **Đối chiếu tiêu chí GĐ5 §6 (1)**, một giả thuyết, báo cáo trung thực:
  - *"C2U-Hybrid có H5 Drop lớn hơn Naive (CI của hiệu số không chứa 0), đồng thời CN ≤ 0 và TE ≤ 0."*
  - TE ≤ 0: đạt ở cả 4 dataset.
  - CN ≤ 0: chỉ ArXiv đạt.
  - H5 Drop lớn hơn Naive, theo ước lượng điểm từ hai dòng summary:
    - TOFU +5,25;
    - Amazon +9,75;
    - **MNLI −1,33**;
    - ArXiv +4,50.
  - **Chưa tính** CI của hiệu số. Tính bằng `criterion1.py`, là phép tính làm sau khi chạy, theo đúng tiêu chí đã viết sẵn, không đổi tham số nào: ghép cặp từng truy vấn, `bootstrap_mean` B = 4000, seed `boot_seed(ds, "confirmation", "C2U-Hybrid|vs-Naive", metric)`.
  - Kết luận: tiêu chí 1 **không đạt**. Lý do: CN > 0 ở TOFU, Amazon, MNLI; ở MNLI, ước lượng điểm H5 Drop còn thấp hơn Naive.
- **Hard và Oracle** (tham khảo):
  - C2U-Hybrid-Hard (α = 1 khi qua cổng): H5 Drop cao hơn một chút, nhưng CN tệ hơn nhiều (TOFU +1,06, Amazon +1,83), nên van α giúp giữ utility.
  - Hybrid-Oracle-Filter làm rơi target ~91–99 pp. CN TOFU +10,03, giống Filter-and-Refill trên Dense. Có khả năng nhất là đặc tính dữ liệu TOFU, không phải lỗi code.
- **ArXiv phân tầng** theo từ khóa target: xem `summary_hybrid_arxiv_strata_*.csv`. Tầng có từ khóa chỉ có 16 câu control, nên CN của tầng đó rất nhiễu.

Đây chỉ là bản sao để tra cứu: code **không** đọc thư mục này.
