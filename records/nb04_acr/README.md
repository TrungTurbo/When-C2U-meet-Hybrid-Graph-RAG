# records/nb04_acr — bản lưu vết NB04 chính thức

Nguồn: `c2u-04-acr` (tài khoản A, `stevenguyen2197`), chạy chính thức (`dev_run = false`) ở commit `b55a775`, 08/12/2026. Đầu vào: `c2u-01-split` và `c2u-03-encode` ở commit `b3fbfe7`; `split_fingerprint = d54f4382…` (khớp NB01).

| File | Nội dung |
| :--- | :--- |
| `ARTIFACT.json` | nguyên văn từ output NB04: commit, CPU (`Intel Xeon @ 2.20GHz`, AVX2, 4 CPU), phiên bản gói (torch 2.11.0+cpu), sha256 của 121 file |
| `acr_summary.csv` | nguyên văn `checkpoints/acr_summary.csv`: 120 checkpoint (60 bản chính, 60 bản `_ep1`), **0 không đạt** |
| `compare_kaggle_vs_local.csv` | so 60 bản chính của Kaggle với bản huấn luyện lại ở máy local (AMD AVX512) bằng `compare_checkpoints` |

**Kết quả chạy:**
- Mất khoảng 19 phút: lượt chính 1.000 giây, lượt `_ep1` 120 giây, chia 4 shard.
- Mọi bản chính có `best_epoch = 10`, không unit nào dừng sớm.
- Val triplet acc trung bình 0,976 (trước khi học: 0,970); cos align trung bình 0,8222.
- 60 bản `_ep1` khớp đúng epoch 1 của bản chính tương ứng.

**So với máy local** (chi tiết ở SPEC §15.2, phần ghi chú):
- 55/60 unit lệch không quá 1e-5.
- 5 unit ArXiv (N = 64) lệch tới 5,8e-2 val loss, do khác loại CPU.
- torch 2.11 và 2.15 trên cùng máy local cho kết quả giống từng bit.
- Unit kiểm đồng thuận `tofu_seed1_minilm` chỉ lệch 4e-8.

Đây chỉ là bản sao để tra cứu: code **không** đọc thư mục này. Các notebook sau gắn output `c2u-04-acr` làm Input.
