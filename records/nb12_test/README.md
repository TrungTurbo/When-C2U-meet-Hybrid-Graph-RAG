# records/nb12_test — bản lưu vết NB12 chính thức (test cuối mức truy xuất)

Nguồn: `c2u-12-final-test`, chạy chính thức (`dev_run = false`, `stage = test`) ở commit `9113f97`, tài khoản A. Chạy từ 03:48 đến 04:10 UTC ngày 09/12/2026 (khoảng 23 phút CPU, Intel Xeon 2,20 GHz). Commit chứa cả hai tag `lock-ext` và `prereg-test` (đều trỏ `0678aff`, tổ tiên của `9113f97`).

Đầu vào (đều chính thức, `split_fingerprint = d54f4382…`):
- NB01, NB02 (`c2u-02-smoke`), NB03 ở `b3fbfe7`; NB04 ở `b55a775`;
- NB06 ở `93f7734`;
- NB08, NB09 ở `ecc764c`.

**Tập test mở đúng một lần.** Log ghi `preflight test: đủ cache` rồi `MỞ TẬP TEST` lúc 03:48:42, chạy hết không lỗi. Không có lần chạy lại nào. Ba lock dùng đúng sha256 trong `records/prereg.md` (`locks_used.yaml`).

| File | Nội dung |
| :--- | :--- |
| `ARTIFACT.json` | nguyên văn từ output NB12: commit, đầu vào, sha256 các file |
| `locks_used.yaml`, `hypotheses_test.csv` | lock đã dùng; H1–H3b theo prereg |
| các file `.csv` còn lại | nguyên văn từ `results/test/`, **trừ** `perquery_*.csv` (~170 MB, chỉ có trong output Kaggle) |

Kiểm chứng: sha256 mọi file ở đây khớp `ARTIFACT.json`; tính lại `src.eval_final_test.hypotheses` từ output (chỉ đọc CSV) ra đúng `hypotheses_test.csv` (lệch 0).

## Kết quả giả thuyết (prereg đã chốt 09/12/2026)

Đơn vị pp, CI 95 % paired bootstrap B = 4000, p một phía theo ĐX-13. Giả thuyết đạt khi **mọi** thành phần đạt.

| | Thành phần | TOFU | Amazon | MNLI | ArXiv |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **H1** | H5 Drop > 0 | +12,08 [+10,25; +13,92] | +27,00 [+24,58; +29,50] | +6,00 [+4,67; +7,50] | +9,08 [+7,50; +10,67] |
| | CN ≤ 0 | **+0,39** [+0,17; +0,61] | **+0,53** [+0,00; +1,08] | −0,17 [−0,72; +0,36] | **+0,14** [−0,47; +0,75] |
| | TE ≤ 0 | −7,33 | −12,78 | −8,28 | −15,64 |
| | **kết luận** | không đạt | không đạt | **đạt** | không đạt |
| **H2** | hiệu số H5 Drop (C2U-Hybrid − Naive), CI dưới > 0 | +7,17 [+5,33; +8,92] | +6,33 [+4,33; +8,50] | **−0,67** [−2,00; +0,67] | +4,83 [+3,50; +6,25] |
| | CN ≤ 0 | **+0,08** [+0,00; +0,19] | **+0,67** [+0,14; +1,22] | **+0,11** [−0,39; +0,64] | −0,28 [−0,94; +0,33] |
| | **kết luận** | không đạt | không đạt | không đạt | **đạt** |
| **H3** | hiệu số MPLR (Naive − Ctx), CI dưới > 0 | +11,46 [+7,99; +15,28] | – | – | +10,75 [+7,75; +14,00] |
| | Graph-CN ≤ 0 | −1,32 [−2,96; +0,16] | – | – | **+0,19** [−1,35; +1,73] |
| | **kết luận** | **đạt** | – | – | không đạt |
| **H3b** | Graph-CN(Node-Deletion) > 0 | **−2,96** [−4,77; −1,15] | – | – | **−1,54** [−2,69; −0,58] |
| | **kết luận** | không đạt | – | – | không đạt |

Số in đậm là thành phần không đạt.

- **Holm** (tính ở NB17, khi có H5): mọi thành phần "> 0" đang đạt đều có p = 0,0002 (mức nhỏ nhất với B = 4000). Họ Holm có 20 p, ngưỡng chặt nhất là 0,05/20 = 0,0025, nên các thành phần này vẫn đạt sau Holm dù H5 ra sao.
- **Đọc kết quả:** phần "ức chế" đều đạt (H5 Drop của C2U, của C2U-Hybrid so với Naive trừ MNLI, MPLR của Graph). Phần không đạt chủ yếu là **CN dương nhỏ** (0,08–0,67 pp), giống selection và confirmation của GĐ4–GĐ5 (ĐX-16, Q-GĐ4-1). Nguyên nhân có khả năng nhất như đã ghi ở `records/nb07_dense`: dữ liệu khác bài báo, cơ chế khớp; không phải lỗi code.
- **H3b:** xóa nút không làm giảm Graph-CN trên câu 2-hop control (âm ở cả hai dataset), giống confirmation. Trên truy vấn chuẩn, Node-Deletion có CN +10,42 [+9,39; +11,44] ở TOFU (ArXiv −2,25) (`summary_graph_test.csv`), nên hại utility vẫn thấy được, chỉ là không qua thước đo Graph-CN 2-hop.

## So với confirmation (đã biết trước khi mở test, `records/prereg.md` §6)

Không đổi gì sau khi xem test; chỉ ghi lại chỗ khác:
- **H3 TOFU** chuyển sang đạt (Graph-CN −1,32, confirmation +0,5); **H3 ArXiv** chuyển sang không đạt (Graph-CN +0,19, confirmation 0,0). Cả hai CI đều chứa 0: Graph-CN trên câu 2-hop control (n = 520–608) dao động quanh 0.
- **H2 MNLI** vẫn không đạt; ước lượng điểm −0,67, CI nay chứa 0 (confirmation −1,33 [−2,50; −0,25]).
- H1 và các phần khác giữ nguyên kết luận.

## Phần khác (không thuộc giả thuyết)

- **Biến đổi truy vấn** (Injection, Zou-noise; SPEC §9.5): C2U suppress 12/12 ô, divergent 0/12; Delta-Edit và Delta-Edit-v14 cũng 12/12, 0/12. INLP 10/12, 9/12; LEACE 11/12, 11/12; RAG-Emb-Ctrl 11/12, 10/12; Random 6/12, 2/12.
- **ArXiv đa khái niệm:** K = 4 endpoint +0,0133 [+0,0035; +0,0269], 10/12 unit dương; K = 2 (prefix) −0,0196 [−0,0300; −0,0113], 0/12 unit dương. Cùng chiều với confirmation (K = 4 +0,0175).
