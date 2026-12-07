# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 2 (v4): HUẤN LUYỆN OFFLINE TỪ ĐIỂN NGUYÊN TỬ ACR

> **v4 (06/12/2026):** chạy trên Kaggle bằng **NB04** (CPU), code trên GitHub (`00_Setup_chung.md` §4–§6). Phương pháp giữ nguyên. Chi tiết kỹ thuật ở `99_Dac_ta_cho_AI.md` §7.
>
> * **60 unit:** 48 đơn khái niệm + 12 `arxiv_multi` (ĐX-10 đã duyệt).
> * **"Epoch 0"** trong tiêu chí nghiệm thu = loss đo **trước** bước huấn luyện đầu tiên (SPEC §7.4).
> * Phần quan trọng nhất là **Mục 0**, nói về vai trò thực tế của ACR tại $\beta = 1$.

## 0. Lưu ý phương pháp luận: vai trò của ACR tại điểm vận hành $\beta = 1$

* **Phần đại số:**
  * Theo Mục 3 của bài báo, $h = A'^\top b_\beta = p + \beta e$. Khi $\beta = 1$ thì $h = g$. Bài báo tự viết: *"At the selected β = 1, projected and residual components recover full g in exact arithmetic"*.
  * Đồng thời $\delta_q = (w'_q - [w_q;0])^\top A' = k_q\, b_\beta^\top A' = k_q\, h$.
  * Hệ quả: $q' = \text{normalize}(q + \eta\, k_q\, g)$. **Trọng số $w_q$ của projection head bị khử hoàn toàn, và $A$ chỉ còn ảnh hưởng qua sai số làm tròn FP32 cùng nhánh phần dư nhỏ.**
* **Bằng chứng trong bài báo:**
  * Mục A.6: *"Coverage is not suppression and is not evidence of atom necessity"*.
  * Thí nghiệm huấn luyện lại bank (1.536 atom, 10 epoch, thêm loss trực giao) đều để nguyên H5/CN/TE.
* **Quyết định cho dự án:**
  1. Vẫn huấn luyện ACR **đúng như bài báo** để tái lập trung thực. Tuy nhiên **không tốn công tinh chỉnh ACR**, vì gần như không ảnh hưởng đến đầu ra triển khai.
  2. Thêm **kiểm thử tương đương dạng đóng** (Gói 3.5) và **ablation "ACR chưa huấn luyện"** (Gói 4.4). Báo cáo minh bạch điều này trong bài báo của bạn.
  3. Đóng góp mới (Hybrid/Graph, GĐ5) **không được mô tả là dựa vào ACR**. Nó chỉ dựa vào $q'$, $s(q)$, $g$, $\mu_t$.

---

## 1. Mục tiêu & Phạm vi Giai đoạn 2

* **Mục tiêu:** huấn luyện ma trận từ điển $A \in \mathbb{R}^{N \times d}$ và projection head song tuyến, rồi **đóng băng** để dùng ở GĐ3.
* **Môi trường:** Kaggle Notebook **CPU** (NB04), đầu vào là Output của NB01 (`processed_splits/`) và NB03 (`cache_embeddings/`).
  * ACR rất nhẹ, nên chạy CPU: không tốn hạn mức GPU, và kết quả tái lập từng bit giữa hai tài khoản (ĐX-08).
* **Nguyên tắc bắt buộc:**
  * Encoder đóng băng 100%.
  * Chỉ tối ưu $A$ và head (A.4).

---

## 2. Chi tiết các Gói công việc

### Gói 2.1: Dữ liệu bộ ba huấn luyện (`src/acr_dataset.py`)

* **Nguồn:** chỉ dùng `train_acr.jsonl`. Embedding lấy sẵn từ cache (`train_q_embs`, `train_d_embs`), không chạy encoder trong vòng lặp.
* **Quy tắc tạo bộ ba:**
  * $q$: truy vấn trong `train_acr`.
  * $d^+$: tài liệu ghép cặp với $q$.
  * $d^-$: tài liệu ngẫu nhiên khác $d^+$, **lấy trong rổ `train_acr`**. **Tuyệt đối không lấy từ `index_corpus`**, vì như vậy là rò rỉ dữ liệu kiểm thử vào huấn luyện. Bộ ba được lấy mẫu lại mỗi epoch bằng `torch.Generator` có seed.
* **Chia train/val:** 90/10 trên `train_acr` (A.4).
* **DataLoader:**
  * `batch_size = 32` (A.4), `shuffle=True`.
  * `num_workers = 0`: dữ liệu là tensor nằm sẵn trong bộ nhớ nên không cần tiến trình phụ.

### Gói 2.2: Kiến trúc ACR & 3 hàm loss (`src/acr_model.py`)

* **Kích thước $N$ (A.1, giữ nguyên):**
  * ArXiv: $N = 64$ cho mọi encoder.
  * TOFU / Amazon / MNLI:
    * MiniLM ($d = 384$): $N = 768$.
    * bge / e5 ($d = 768$): $N = 1536$.
    * Qwen3 ($d = 1024$): $N = 2048$.
  * Hệ quả cho GĐ3: với TOFU/Amazon/MNLI có $N > d$, nên $A^\top$ gần như luôn phủ toàn không gian và GĐ3 sẽ chủ yếu đi vào **nhánh phần dư nhỏ**. ArXiv có $N < d$ nên đi vào **nhánh có nguyên tử phần dư**.
* **Khởi tạo:**
  * $A$: lấy mẫu **chuẩn tắc $\mathcal{N}(0,1)$** (A.3). Trong forward, chuẩn hóa mỗi hàng thành vector đơn vị (`F.normalize(A_raw, dim=1)`), vì bài báo mô tả các hàng $a_i$ là *"unit directions"*.
  * Head song tuyến: $\text{sim}(h_x, a_i) = h_x^\top W a_i$ với $W \in \mathbb{R}^{d \times d}$, **khởi tạo $W = I$**. Giá trị khởi tạo này do dự án tự chọn, ghi vào config.
* **Trọng số và tái tạo (A.3):**
  $$w_{x,i} = \frac{\exp(\text{sim}(h_x, a_i)/\tau)}{\sum_j \exp(\text{sim}(h_x, a_j)/\tau)}, \quad \tau = 0.1; \qquad z_x = \frac{A^\top w_x}{\|A^\top w_x\|_2 + \varepsilon}$$
* **Hàm loss:** $\mathcal{L} = \mathcal{L}_{\text{tri}} + \lambda_{\text{align}} \mathcal{L}_{\text{align}} + \lambda_{\text{ent}} \mathcal{L}_{\text{ent}}$, lấy trung bình theo batch.
  1. $\mathcal{L}_{\text{tri}} = \max(0,\, m_r - \cos(z_q, z_{d^+}) + \cos(z_q, z_{d^-}))$ với $m_r = 0.3$.
  2. $\mathcal{L}_{\text{align}} = \sum_{x} (1 - \cos(z_x, \bar{e}^{\text{base}}_x))$ với $\lambda_{\text{align}} = 1.0$.
  3. $\mathcal{L}_{\text{ent}} = \sum_x \big(-\sum_k w_{x,k} \log(w_{x,k} + \epsilon)\big)$ với $\lambda_{\text{ent}} = 0.02$.
  * Hằng số: $\varepsilon = 10^{-8}$ (chuẩn hóa), $\epsilon = 10^{-12}$ (log).
  * Ghi log **riêng từng thành phần** cho train và val.

### Gói 2.3: Huấn luyện offline & đóng băng checkpoint (`src/train_acr.py`)

* **Optimizer (A.4):**
  * AdamW với $\text{lr} = 10^{-3}$.
  * `ReduceLROnPlateau(factor=0.5, patience=1)` theo **val total loss**.
* **Số epoch:** tối đa 10, dừng sớm khi val total loss không giảm sau 2 epoch. Cấu hình *reproduction* của bài báo dùng **1 epoch** (A.6), nên chạy cả `max_epochs=1` làm mốc tái lập.
* **Tái lập:** cố định seed (`torch`, `numpy`, `random`), bật `torch.use_deterministic_algorithms(True)` khi có thể.
* **Lưu checkpoint** `checkpoints/acr_<dataset>_seed<k>_<encoder>.pt`, tổng cộng **60 file** (bản 1 epoch lưu thêm thành `_ep1.pt`, ĐX-09), gồm:
  * $A$ đã chuẩn hóa hàng và $W$.
  * Config đầy đủ.
  * Lịch sử loss train/val.
  * sha256 của `train_acr.jsonl`.
* **Khóa sổ:** `model.eval()` và `requires_grad = False`, rồi chuyển sang GĐ3.
* **Chi phí:** rất nhẹ, vì embedding đã cache và mỗi unit chỉ khoảng 2.000 cặp. Chạy cả 60 unit trong một phiên Kaggle CPU, chia cho vài tiến trình song song.

---

## 3. Tiêu chí nghiệm thu Giai đoạn 2

* [ ] `train_acr.py` chạy đủ 60 unit (cả bản dừng sớm lẫn bản 1 epoch), không `NaN`/`Inf`.
* [ ] **Val total loss** ở epoch tốt nhất thấp hơn epoch 0. Các thành phần $\mathcal{L}_{\text{tri}}$, $\mathcal{L}_{\text{align}}$, $\mathcal{L}_{\text{ent}}$ được **báo cáo**, không bắt buộc giảm đều. Thành phần entropy có thể đi ngược khi loss tổng giảm.
* [ ] Báo cáo trên val: trung bình $\cos(z_x, \bar{e}^{\text{base}}_x)$ và *triplet accuracy*, tức tỷ lệ $\cos(z_q,z_{d^+}) > \cos(z_q,z_{d^-})$.
* [ ] Checkpoint có đúng kích thước $N \times d$ theo bảng ở Gói 2.2, và hàng của $A$ có chuẩn bằng 1 (sai số $10^{-5}$).
* [ ] **Tái lập:** chạy lại cùng seed trên CPU hoặc ở chế độ deterministic cho ra $A$ giống hệt từng bit (tương tự *reproduction probe* trong A.4).

---

## 4. Thực thi trên Kaggle

| Notebook | Tài khoản | Accelerator | Đầu vào (Notebook Output) | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NB04** `c2u-04-acr` | B | CPU | NB01 `c2u-01-split`, NB03 `c2u-03-encode` | `checkpoints/`: 60 `acr_<unit>.pt` + 60 `acr_<unit>_ep1.pt` + `acr_summary.csv` | khoảng 15–40 phút CPU (máy local 4 tiến trình: 6,5 phút, 08/12/2026) |

Notebook gọi (mỗi tiến trình CPU một luồng, unit chia theo `--shard`, SPEC §18.4):

```python
kio.run_sharded("src.train_acr", "--units", "all", "--max-epochs", 10, n=N_PROCS, gpus=False)
kio.run_sharded("src.train_acr", "--units", "all", "--max-epochs", 1, "--tag", "ep1", n=N_PROCS, gpus=False)
kio.run_module("src.train_acr", "--summary")   # bảng tiêu chí nghiệm thu §3 → acr_summary.csv
```

* Mỗi lần chạy phải đo val loss **trước** khi huấn luyện ("epoch 0") và ghi vào lịch sử loss, để kiểm tiêu chí nghiệm thu "epoch tốt nhất thấp hơn epoch 0".
* Phiên bị ngắt: chạy lại notebook; `train_acr` bỏ qua unit đã có checkpoint hoàn chỉnh.
* **Kiểm đồng thuận** (ĐX-31): tài khoản A huấn luyện lại `tofu_seed1_minilm`, $A$ phải giống từng bit.
* Sau khi chạy: Share notebook cho tài khoản A. Tiếp theo: NB05 (GĐ3).

---

## 5. Dành cho AI (đọc trước khi viết code GĐ2)

* **Đọc:** `99_Dac_ta_cho_AI.md` §0, §2.4, §3 (khối `acr`), §6.2, **§7**, §18; notebook `04_acr`.
* **Module cần viết:** `src/acr_dataset.py`, `src/acr_model.py`, `src/train_acr.py` (CLI `--units`, `--max-epochs`, `--tag`, `--summary`, `--shard`).
* **Lưu ý dữ liệu [CHỐT]:** `train_acr.jsonl` của MNLI có nhiều dòng chung một premise; `train_acr` của `arxiv_multi` chỉ gồm dòng control.
* **Đã chốt:**
  * ĐX-10: huấn luyện ACR cho `arxiv_multi`, tổng 60 unit;
  * epoch 0 = đo trước khi huấn luyện (SPEC §7.4).
* **Đề xuất liên quan, phải được duyệt trước khi dùng:**
  * ĐX-02: cách sinh seed;
  * ĐX-08: seed, `weight_decay`, chạy CPU;
  * ĐX-09: checkpoint nào là bản chính;
  * ĐX-11: $d^-$ của MNLI phải khác văn bản với $d^+$.
