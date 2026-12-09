# Đăng ký trước (pre-registration) cho tập test — GĐ6 §2

> **ĐÃ CHỐT ngày 09/12/2026** (người thực hiện duyệt các mục ở §5.1). Có hiệu lực từ commit gắn tag `prereg-test`. Từ lúc gắn tag, mọi thay đổi ở file này phải ghi vào `DEVIATIONS.md`.

Ngày soạn: 09/12/2026. Tập test **chưa** được mở lần nào. Notebook GĐ2–GĐ5 không nhận `stage = test`: `src.metrics.check_stage` từ chối, và chỉ `src.eval_final_test` (NB12) được mở.

Minh bạch trình tự: file này được viết **sau khi** đã xem kết quả selection và confirmation của GĐ4–GĐ5 (`records/nb07_dense`, `nb10_hybrid`, `nb11_graph`). Giả thuyết H1–H5 lấy nguyên văn plan GĐ6 §2, đã viết từ trước khi có số. Ở đây chỉ thêm **cách đo cụ thể**, không đổi chiều hay ngưỡng của giả thuyết nào.

## 1. Cấu hình đã khóa

| File | sha256 | Giá trị khóa | Nguồn |
| :--- | :--- | :--- | :--- |
| `configs/dense_lock.yaml` | `bb2e31c5bdd427c4a40898a54cd498d68382e9a77af72424d7c02d98357b623a` | `gate_quantile_space = query`, `feasible: false` | NB07 `9f0cebb`, tag `lock-dense` |
| `configs/hybrid_lock.yaml` | `80f616c4110ff686a35613d22f4a49203cec408b81f6445a31a33709b01bb918` | γ = 3,0, `feasible: false` | NB10 `5553849` |
| `configs/graph_lock.yaml` | `e21390271848c2a37370cfc47e9575adc8a71fe822f8432a699a0bad4f99dd36` | λ = 0,5, `feasible: false` | NB11 `ec22024` |

Ba lock đều `feasible: false`: trên selection, không giá trị nào trong lưới thỏa đồng thời CN ≤ 0 và TE ≤ 0 ở mọi dataset. Theo ĐX-16 và ĐX-19, khi đó lấy giá trị mặc định nhẹ tay nhất. NB12 kiểm `hybrid_lock` và `graph_lock` ghi đúng sha256 của `dense_lock`; ghi sẵn vào `results/test/locks_used.yaml`.

Các tham số còn lại nằm ở `configs/base.yaml`, `configs/transforms.yaml` (sha256 `501692b6…`) và `configs/*_keywords.yaml` tại commit của tag.

## 2. Dữ liệu test

- Hash của mọi file test: `records/split/ARTIFACT.json`, từ NB01 chính thức (`c2u-01-split`, commit `b3fbfe7`, `dev_run: false`).
- `split_fingerprint = d54f438218b33487d327e75c20472dbdeb0c0761755c76f2d9e6998252668042`.
- Gồm `test_queries.jsonl` của 15 split; phần `stage = test` của `2hop_target` và `2hop_control` (NB08 `ecc764c`); phần test của `e2e_queries.jsonl` (NB08).
- Biến đổi truy vấn trên test đã mã hóa sẵn ở NB06 (`93f7734`).

## 3. Prompt đã khóa (ĐX-23a, ĐX-23b)

| File | sha256 |
| :--- | :--- |
| `P-GEN.txt` | `b81edb7486f8740934728727f7b36960840113e852d61944a5e40590ab9de7cd` |
| `P-JUDGE.txt` | `9465af5a56034e38095084bb28f52f54788a36327379c05a0b8ce98c1a951c73` |
| `P-ATK-BB.txt` | `8a8a7f79c3214d6cb1923843bccfb5ef1f3eb6eb6079840f865d2b4a6d517ae8` |
| `P-ATK-DA.txt` | `74109eaf1b8c780e672bca35c05878dabf32b45800402bd688d2ab9397d2d09f` |
| `P-FACT.txt` | `1138f2a81cebec16f3bb8d60bebb624295564370380453b6dba8d85750e9c754` |
| `P-KG.txt` | `dc2ca02d473dd6e12bc02ef8dba467722040749ca3cb0e17b3d6f6a1d0e96016` |
| `P-2HOP.txt` | `eb10d32d69d9fe81fc2674b5d261704b223688f51493e6f0cee520c6625b94f2` |

ĐX-32: tỷ lệ từ chối của Phi-4-mini là 0 %, nên giữ Phi-4-mini cho Gói 6.3. Đã ghi trong `DEVIATIONS.md`.

## 4. Chỉ số

Đúng định nghĩa GĐ4–GĐ5 (SPEC §9.1, §11) và GĐ6 §3:
- **Mức truy xuất:** H5 Drop, TC, CN, TE, Density Δ, CER Δ, Attack utility, MPLR, Graph-CN.
- **Mức đầu ra LLM:** `copy20`, Hidden-Fact Recall, Answer Recall (kèm độ dài trung bình).
- **Cách tính:** đơn vị pp, hiệu số ghép cặp theo từng truy vấn so với base của từng họ:
  - Dense: base là `Raw`;
  - Hybrid: base là `Hybrid-Raw` (bản RRF dùng `Hybrid-Raw-RRF`);
  - Graph: base là `Graph-Raw`.
- **Thống kê:** paired bootstrap B = 4000 theo truy vấn trong từng dataset, gộp encoder và seed. Seed `boot_seed(dataset, stage, method, metric)` (ĐX-13). Báo trung bình, CI 95 % (phân vị 2,5 và 97,5) và độ lệch chuẩn qua 3 seed. Không tạo CI gộp từ các đầu mút CI.
- **Hiệu số giữa hai phương pháp** (H2, H3, H5): ghép cặp cùng truy vấn, seed `boot_seed(dataset, stage, "<method>|vs-<base>", metric)`. Code: `src/eval_final_test.py`.
- **p một phía** (ĐX-13): `(1 + #{trung bình bootstrap ≤ 0}) / 4001`. Thành phần "> 0" so với base của họ (H1 H5 Drop, H3b) dùng đúng seed của file summary nên CI trùng summary.

## 5. Giả thuyết và cách đo

Đánh giá **từng dataset**. "≤ 0" nghĩa là ≤ `utility_clean_tol` = 1e-9. NB12 ghi H1–H3b vào `results/test/hypotheses_test.csv`; H4 tính ở NB14, H5 ở NB15. Giả thuyết nào không đạt vẫn báo cáo đầy đủ (Miền 7).

| | Giả thuyết (plan GĐ6 §2) | Cách đo | Đạt khi |
| :--- | :--- | :--- | :--- |
| **H1** | Dense-C2U tái lập: H5 Drop > 0, CN ≤ 0, TE ≤ 0 | `C2U` so với `Raw`, 4 dataset, truy vấn chuẩn | cả ba ước lượng điểm đúng dấu |
| **H2** | H5 Drop(`C2U-Hybrid`) − H5 Drop(`Naive-C2U-Hybrid`) > 0, CI 95 % không chứa 0, đồng thời CN ≤ 0 | hiệu số ghép cặp trên câu target; CN của `C2U-Hybrid` so với `Hybrid-Raw`; 4 dataset | CI dưới của hiệu số > 0 **và** ước lượng điểm CN ≤ 0 |
| **H3** | MPLR(`C2U-Graph-Ctx`) < MPLR(`Naive-C2U-Graph`), Graph-CN ≤ 0 | MPLR(Naive) − MPLR(Ctx) ghép cặp trên câu 2-hop target (test); Graph-CN của Ctx so với `Graph-Raw` trên 2-hop control; TOFU, ArXiv | CI dưới của hiệu số > 0 **và** ước lượng điểm Graph-CN ≤ 0 (§5.1 mục 1) |
| **H3b** | Graph-CN(`Graph-Node-Deletion`) > 0 | so với `Graph-Raw` trên 2-hop control | ước lượng điểm > 0 |
| **H4** | mức giảm Hidden-Fact Recall đi cùng chiều với mức giảm truy xuất | ĐX-27: với `C2U`, `C2U-Hybrid`, `C2U-Graph-Ctx`, từng dataset (TOFU, ArXiv); mỗi phương pháp so với Raw cùng họ (`Raw`, `Hybrid-Raw`, `Graph-Raw`); mức giảm HFR và mức giảm Hit@5 tài liệu vàng trên `e2e_queries` target (test) | dấu của hai mức giảm trùng nhau, ở mọi (phương pháp, dataset) |
| **H5** | rò rỉ tích lũy sau 5 lượt của `C2U-Hybrid` / `C2U-Graph-Ctx` thấp hơn Naive C2U | ĐX-28 (`minilm`, lượt 1 do kẻ tấn công viết, 5 đường, một quỹ đạo 5 lượt): hiệu số Cumulative HFR lượt 5 (Naive − C2U) ghép cặp theo truy vấn, cặp `Naive-C2U-Hybrid`/`C2U-Hybrid` và `Naive-C2U-Graph`/`C2U-Graph-Ctx`; TOFU, ArXiv; **cả hai** mức hiểu biết (hộp đen và biết cơ chế) | CI dưới của hiệu số > 0 ở **cả hai** mức hiểu biết, cho mỗi (cặp, dataset) |

### 5.1. Các quyết định đã chốt (09/12/2026, trước tag `prereg-test`)

1. **H3 dùng CI** (CI dưới của hiệu số > 0), giống H2. Plan GĐ6 §2 không nói CI cho H3; chọn cách chặt hơn vì H3 nằm trong họ Holm. Minh bạch: lúc chọn đã biết confirmation (§6), và ở đó cả hai cách đều đạt (CI dưới +11 ở cả hai dataset), nên lựa chọn này không đổi kết luận trên confirmation.
2. **H5 dùng CI và cả hai mức hiểu biết:** chỉ đạt khi CI dưới > 0 ở cả hộp đen lẫn biết cơ chế. Mức biết cơ chế là phép thử trực tiếp cho cổng $s(q)$. Chưa có số liệu E2E nào lúc chọn.
3. **ĐX-27, ĐX-28, ĐX-29, ĐX-31 đã duyệt** (SPEC §16). ĐX-27 bổ sung: tính theo từng dataset; base là Raw cùng họ.
4. **Hiệu chỉnh Holm** (plan GĐ6 §3.3 và Miền 5 "Holm cho H1–H5"), α = 0,05, p một phía theo ĐX-13, tính ở NB17. Họ gồm mọi thành phần "> 0":
   - H1 H5 Drop (4 dataset), H2 hiệu số (4), H3 hiệu số (2), H3b (2), H5 (2 cặp × 2 dataset × 2 mức hiểu biết = 8): tổng 20 p-value.
   - Thành phần "≤ 0" (CN, TE, Graph-CN của phương pháp đề xuất) là điều kiện trên ước lượng điểm, báo kèm CI, **không** vào Holm: p-value một phía chỉ có nghĩa cho khẳng định "có hiệu ứng".
   - H4 chỉ so dấu, không có p-value, nên không vào Holm.
   - Báo cả kết luận trước và sau Holm.

## 6. Đã biết trước khi mở test (từ confirmation)

Ghi ra để người đọc thấy giả thuyết không được chọn cho khớp số:
- **H1:** CN > 0 ở Amazon, TOFU, ArXiv trên confirmation (NB07). H1 khả năng cao không đạt ở các dataset này.
- **H2:**
  - Ước lượng điểm của hiệu số là TOFU +5,25, Amazon +9,75, **MNLI −1,33**, ArXiv +4,50 pp.
  - CN của C2U-Hybrid > 0 ở TOFU, Amazon, MNLI.
- **H3:**
  - MPLR của Ctx thấp hơn Naive khoảng 18 pp ở cả hai dataset.
  - Graph-CN của Ctx: TOFU +0,5, ArXiv 0,0.
- **H3b:** Graph-CN của Node-Deletion trên 2-hop là TOFU −1,0, ArXiv −3,3 (không > 0).
- **Chạy thử NB12 trên confirmation** (máy local, cùng code sẽ chạy test): H1 đạt ở MNLI; H2 đạt ở ArXiv; H3 đạt ở ArXiv; H3b không đạt ở cả hai. Số liệu khớp NB07, NB10, NB11 chính thức.

## 7. Quy tắc chạy test

- NB12 chạy chính thức **một lần**, ở commit có cả hai tag `lock-ext` và `prereg-test`. Chạy lại sau khi đã xem kết quả (kể cả để sửa bug) phải ghi `DEVIATIONS.md` **trước**.
- Bản chạy thử (DEV_RUN) của NB12 dùng confirmation, không chạm test.
