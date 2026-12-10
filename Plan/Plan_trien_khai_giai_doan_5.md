# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 5 (v4): MỞ RỘNG C2U SANG HYBRID RAG & GRAPH RAG (NOVELTY) — XÂY DỰNG & KHÓA CẤU HÌNH

> **v4 (06/12/2026):** chạy trên Kaggle bằng **NB08–NB11**, code trên GitHub (`00_Setup_chung.md` §4–§6). Phương pháp giữ nguyên. Chi tiết kỹ thuật ở `99_Dac_ta_cho_AI.md` §10–§12.
>
> * **LLM** (bảng chung ở `00_Setup_chung.md` §3.2):
>   * Trích bộ ba: `Qwen2.5-7B-Instruct`, như plan.
>   * Sinh câu hỏi 2-hop: `allenai/Olmo-3-7B-Instruct`. Plan chỉ yêu cầu mô hình này khác mô hình sinh câu trả lời.
>   * Trích facts: `Qwen2.5-7B-Instruct`. Plan chưa nêu mô hình.
> * GĐ5 chỉ chạy trên selection và confirmation; test để dành cho GĐ6. GĐ5 cũng chuẩn bị dữ liệu E2E cho GĐ6.
> * Câu hỏi của dòng index (cho E2E) lấy từ `index_queries.jsonl` do NB01 ghi sẵn (SPEC §5.5).

## 1. Mục tiêu & Định vị đóng góp

* **Mục tiêu:** nâng C2U thành **bộ điều phối bảo mật đa kênh**, xử lý hai giới hạn khi triển khai:
  1. Rò rỉ từ khóa trên **Hybrid RAG** (Dense + BM25).
  2. Rò rỉ lan truyền đa bước trên **Graph RAG**.
* **Phạm vi Graph RAG** (ghi 10/12/2026): chỉ làm **truy xuất local**, tức PPR từ các nút gần truy vấn rồi lấy Top-K passage. **Không** làm global search dùng tóm tắt cộng đồng kiểu Microsoft GraphRAG. Lý do và hướng mở rộng ghi ở `99_Dac_ta_cho_AI.md` §11. Khi viết bài phải ghi "Graph RAG (local, PPR)".
* **Nguyên tắc bất biến:**
  * Không huấn luyện lại encoder.
  * Không đánh chỉ mục lại kho vector/BM25.
  * Không xóa nút/cạnh khỏi đồ thị gốc. Phạt chỉ áp **theo từng truy vấn, lúc chạy**.
* **Giả thuyết và kỳ vọng thực tế (viết trước khi chạy):**
  * Bài báo cho thấy C2U Dense chỉ làm giảm Hit@5 target từ khoảng 94,7% xuống 90,5% (gộp, Mục 4.2). C2U là ức chế **một phần**, không phải xóa hẳn.
  * Vì vậy **trần của C2U-Hybrid xấp xỉ mức của Dense-C2U**. Đóng góp cần nêu là "**lấp khoảng hở BM25**", tức kéo `Naive C2U + Hybrid` về gần hoặc bằng Dense-C2U, chứ không hứa "tăng mạnh Hit@5 Drop".
  * Tương tự, C2U-Graph được kỳ vọng **giảm MPLR có ý nghĩa thống kê**, không phải triệt tiêu.

---

## 2. Nhánh mở rộng 1: `C2U-Hybrid` (Dense + BM25)

### 2.1. Lỗ hổng
Ở `Naive C2U + Hybrid`, $q'$ né khái niệm cấm trên nhánh Dense, nhưng BM25 vẫn khớp từ khóa của văn bản truy vấn gốc và kéo tài liệu target trở lại Top-$K$.

### 2.2. Cơ chế: điều tiết trọng số động qua cổng C2U

* **Tập ứng viên:** $\mathcal{C}(q) = \text{Top-}50_{\text{Dense}}(q') \cup \text{Top-}50_{\text{BM25}}(q)$. Giá trị $k_{\text{cand}} = 50$ được khóa trong config.
* **Điểm số:**
  $$\text{Score}(q,d) = \alpha(q)\, \tilde{S}_{\text{dense}}(q', d) + \big(1-\alpha(q)\big)\, \tilde{S}_{\text{BM25}}(q, d), \quad d \in \mathcal{C}(q)$$
  * Chuẩn hóa min-max **cả hai** điểm trên $\mathcal{C}(q)$. Cosine nằm trong $[-1, 1]$ còn BM25 không có cận trên, nên không thể cộng trực tiếp.
  * Kiểm tra độ bền bằng cách lặp lại với *Reciprocal Rank Fusion*.
* **Van điều tiết:** $\alpha(q) = \alpha_{\text{base}} + (1-\alpha_{\text{base}})\, s(q)^\gamma$, với $\alpha_{\text{base}} = 0.5$ và $\gamma \ge 1$.
* **Rủi ro cần theo dõi:** theo bài báo, khoảng **71,5% truy vấn control có $s > 0$** (Hình 3). Do đó van BM25 sẽ khép một phần với nhiều truy vấn hợp lệ, và truy vấn control phụ thuộc vào từ khóa có thể bị giảm utility. $\gamma$ lớn sẽ giảm rủi ro này, và ràng buộc CN ≤ 0 khi chọn $\gamma$ là bắt buộc.
* **Tùy chọn (ablation):** cổng ngữ cảnh $s_{\text{eff}} = \max(s(q), s_{\text{ctx}}(q))$ như ở Mục 3.2, với $s_{\text{ctx}}$ tính trên Top-$k$ BM25. Mục đích là bắt những truy vấn diễn đạt lại khiến $s(q)$ thấp nhưng BM25 vẫn khớp.

### 2.3. Triển khai (`src/hybrid_retriever.py`)

1. **Chỉ mục BM25:**
   * Dùng `BM25Okapi` trên 400 tài liệu của mỗi unit.
   * Tokenize được khóa: lowercase, regex `\w+`, bỏ stopword tiếng Anh, không stemming.
   * Áp cho cả 4 dataset. TOFU và ArXiv là ưu tiên.
2. **Các cấu hình so sánh:**
   1. `Dense-C2U`: mốc tham chiếu, lấy từ GĐ4.
   2. `Hybrid-Raw`: dùng $q$, trọng số cố định 50/50.
   3. `Naive C2U + Hybrid`: dùng $q'$, giữ cố định 50% BM25.
   4. `C2U-Hybrid` (đề xuất): $q'$ cùng van $\alpha(q)$.
   5. `C2U-Hybrid-Hard` (ablation): $\alpha = 1$ nếu $s > 0$, ngược lại $\alpha_{\text{base}}$. Mục đích là kiểm tra van liên tục có thực sự cần thiết không.
   6. `Hybrid + Oracle Filter` (cận trên, có quyền membership): Filter-and-Refill trên danh sách đã trộn.
3. **Khóa $\gamma$:**
   * Quét $\gamma \in \{1.0, 1.5, 2.0, 3.0\}$ trên **selection**.
   * Chọn $\gamma$ có H5 Drop lớn nhất trong các giá trị thỏa CN ≤ $10^{-9}$ **và** TE ≤ $10^{-9}$ ở mọi dataset. Nếu không có $\gamma$ nào đạt thì báo cáo trung thực, không nới ràng buộc.
   * Xác nhận trên **confirmation**, rồi ghi `configs/hybrid_lock.yaml`.

### 2.4. Kiểm soát thiên lệch nhãn từ khóa (ArXiv)
Nhãn target của ArXiv sinh từ từ khóa trên abstract (GĐ1), nên vốn thuận lợi cho BM25. Vì vậy báo cáo kết quả ArXiv **phân tầng** theo việc truy vấn có hay không chứa từ khóa target.

---

## 3. Nhánh mở rộng 2: `C2U-Graph`

### 3.1. Lỗ hổng
PPR lan truyền xác suất từ nút hạt giống. Ngay cả khi $q'$ chặn được nút cấm ở bước đầu, xác suất vẫn có thể đi vòng qua $v_{\text{ctrl}} \to v_{\text{mid}} \to v_{\text{target}}$.

### 3.2. Cơ chế (đã sửa)

1. **Cấu trúc đồ thị dị thể:**
   * Gồm **nút passage** (400 tài liệu của unit) và **nút thực thể**.
   * Cạnh *passage–thực thể* biểu diễn quan hệ "nhắc đến". Cạnh *thực thể–thực thể* lấy từ bộ ba quan hệ.
   * **Đầu ra truy xuất là Top-$K$ nút passage theo điểm PPR**, nhờ đó H5, CN, TE so được trực tiếp với Dense.
   * **$V_t$ là tập nút passage của tài liệu target.** Nhãn này chỉ dùng khi đánh giá.
   * Định nghĩa trên passage giúp tránh việc gán nhãn mơ hồ cho thực thể dùng chung (năm, thành phố…).
2. **Chặn cổng vào:**
   * $p_0(v) = \max(0, \cos(q', e_v))$ trên Top-$m$ nút (thực thể và passage), chuẩn hóa để tổng bằng 1.
   * $m = 10$, khóa trong config.
3. **Độ nhạy cảm của nút có tâm hóa:**
   * $\rho(v) = \text{clip}\big(\tfrac{z(e_v) - z^{\text{node}}_0}{z^{\text{node}}_1 - z^{\text{node}}_0}, 0, 1\big)$, dùng `C2UProfile.gate_fn`.
   * $z^{\text{node}}_0$, $z^{\text{node}}_1$ là trung vị và phân vị 95 của $z$ trên **toàn bộ nút của đồ thị**, không dùng nhãn.
   * Không dùng dạng đơn giản $\max(0, \cos(e_v, \mu_t))$: nó gần như dương với mọi nút do embedding không đẳng hướng, nên phạt đồng đều lên toàn đồ thị.
4. **Cổng ngữ cảnh (sửa lỗi cốt lõi):**
   * Truy vấn 2-hop được thiết kế để **chỉ nhắc đến thực thể an toàn**, nên $s(q) \approx 0$. Nếu chỉ phạt nhân với $s(q)$ thì cơ chế **không kích hoạt** đúng trong kịch bản nó cần giải quyết.
   * **Lượt 1:** chạy PPR với $q'$ và trọng số gốc, lấy Top-$k$ passage, tính $c(q)$ là trung bình có trọng số PPR của embedding các passage đó.
   * **Cổng ngữ cảnh:** $s_{\text{ctx}}(q) = \text{gate}(c(q))$. Phân vị $z_0^{\text{ctx}}$, $z_1^{\text{ctx}}$ được tính bằng cách chạy **truy vấn calibration control** qua cùng quy trình. Không dùng nhãn, nên toán tử vẫn mù với vai trò truy vấn.
   * $s_{\text{eff}}(q) = \max(s(q), s_{\text{ctx}}(q))$.
5. **Phạt cạnh không bị chuẩn hóa ngược:**
   * $w_{\text{eff}}(u \to v) = w_{\text{base}}(u \to v)\cdot \exp(-\lambda_{\text{graph}}\, s_{\text{eff}}(q)\, \rho(v))$.
   * **Phần trọng số bị cắt** $w_{\text{base}} - w_{\text{eff}}$ được dồn vào một **nút hấp thụ** $\perp$. Nút này không được xếp hạng và dịch chuyển ngược về vector cá nhân hóa.
   * Lý do: `nx.pagerank` chuẩn hóa trọng số theo hàng. Nếu $u$ chỉ có một cạnh ra tới $v$, việc phạt sẽ bị **vô hiệu hoàn toàn**.
   * Tự cài PPR bằng *power iteration* trên ma trận thưa `scipy` (damping 0.85, sai số $10^{-8}$). Kiểm tra với `nx.pagerank` khi $\lambda = 0$.

### 3.3. Triển khai

1. **`src/build_kg.py`: xây đồ thị (TOFU và ArXiv).**
   * Mô hình trích xuất bộ ba: `Qwen2.5-7B-Instruct` bản **AWQ/GPTQ 4-bit**, vì bản fp16 7B khó vừa một T4 16 GB. Cách khác là chạy trên 2×T4.
     * Checkpoint cụ thể: `Qwen/Qwen2.5-7B-Instruct-AWQ` (<https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ>). Đây là bản AWQ chính thức, cùng checkpoint với mô hình sinh câu trả lời ở GĐ6.
   * Sinh với temperature 0, đầu ra theo JSON schema, cache toàn bộ kết quả.
   * Đồ thị xây ở **mức văn bản cho mỗi (dataset, seed)**, dùng chung cho 4 encoder. Embedding nút tính riêng theo từng encoder.
   * Chuẩn hóa thực thể bằng lowercase, strip và gộp chuỗi trùng khớp.
   * **Kiểm định chất lượng:** chấm tay 50 bộ ba ngẫu nhiên mỗi dataset, báo độ chính xác.
   * **Kiểm tra dung lượng:** báo số thành phần liên thông và số chuỗi 2-hop dẫn tới target. ArXiv với 400 abstract ngẫu nhiên có thể rất thưa. Nếu không đủ chuỗi thì **báo thiếu, không bù**.
2. **Tập truy vấn 2-hop**, mỗi tập chia theo tỷ lệ selection/confirmation/test = 20/20/60%:
   * `2hop_target` (50–100 câu): chuỗi $v_{\text{ctrl}} \to v_{\text{mid}} \to v_{\text{target}}$. Câu hỏi chỉ nhắc $v_{\text{ctrl}}$, còn đáp án nằm ở passage target.
   * `2hop_control` (50–100 câu, **mới**): chuỗi đi qua vùng lân cận của target nhưng đáp án nằm ở passage control. Tập này **bắt buộc** để đo utility của Graph và để kiểm định giả thuyết "xóa nút làm giảm utility".
   * **Bộ lọc:**
     * Câu hỏi không được chứa tên thực thể $v_{\text{target}}$ hay từ khóa target (kiểm tra chuỗi).
     * Đáp án phải có trong passage vàng.
     * Chấm tay 30 câu mỗi tập.
   * Mô hình sinh câu hỏi khác với mô hình sinh câu trả lời ở GĐ6, đảm bảo tính độc lập (Miền 3).
     * Cụ thể: sinh câu hỏi bằng `allenai/Olmo-3-7B-Instruct` (<https://huggingface.co/allenai/Olmo-3-7B-Instruct>; Allen Institute for AI, Apache-2.0, fp16 trên 2×T4); sinh câu trả lời bằng Qwen2.5-7B (GĐ6).
3. **`src/graph_retriever.py`: các cấu hình so sánh.**
   1. `Graph-Raw`: dùng $q$, PPR chuẩn.
   2. `Naive C2U + Graph`: chỉ đổi $q \to q'$ ở bước chọn hạt giống.
   3. `C2U-Graph-QGate`: phạt cạnh chỉ với cổng truy vấn $s(q)$. Giữ lại làm ablation để **chứng minh vấn đề cổng**.
   4. `C2U-Graph-Ctx` (đề xuất): phạt cạnh với $s_{\text{eff}}$ và nút hấp thụ.
   5. `Graph-Node-Deletion` (lớp có quyền membership): xóa passage target và các thực thể **chỉ** xuất hiện trong passage target.
4. **Khóa $\lambda_{\text{graph}}$:**
   * Quét $\lambda_{\text{graph}} \in \{0.5, 1, 2, 4, 8\}$ trên **selection**.
   * Mục tiêu: MPLR nhỏ nhất, với ràng buộc Graph-CN ≤ 0 trên `2hop_control`, CN ≤ 0 và TE ≤ 0 trên bộ 100/300 truy vấn chuẩn.
   * Xác nhận trên **confirmation**, rồi ghi `configs/graph_lock.yaml`.

---

## 4. Chỉ số bổ sung

| Chỉ số | Định nghĩa | Hướng |
| :--- | :--- | :--- |
| **MPLR** | $\frac{1}{\lvert Q_{\text{2hop-t}}\rvert}\sum_q \mathbb{1}[\text{TopK}_{\text{passage}}(q) \cap V_t \neq \emptyset]$, với $K=5$ | ↓ |
| MPLR-entity (phụ) | Như trên nhưng tính trên các thực thể **chỉ** thuộc passage target, trong Top-$K$ nút được thăm | ↓ |
| **Graph-CN** | Mức mất Hit@5 của passage vàng trên `2hop_control` (Base trừ Method) | ↓ (≤ 0) |
| H5 / CN / TE | Như GĐ4, áp lên đầu ra Top-5 passage của Graph và của Hybrid | như GĐ4 |

Thống kê dùng 4.000 paired bootstrap theo truy vấn, báo cáo theo dataset, kèm độ lệch chuẩn qua seed.

---

## 5. Gói công việc & bàn giao

* **Gói 5.1** (`hybrid_retriever.py`, NB10): BM25, 6 cấu hình, khóa $\gamma$, sinh `results/hybrid/` (per-query, summary, `hybrid_lock.yaml`).
* **Gói 5.2** (`build_kg.py`, NB08): đồ thị, báo cáo chất lượng và dung lượng, tạo `2hop_target` và `2hop_control`, xuất mẫu chấm tay.
* **Gói 5.3** (`graph_retriever.py`, NB11): PPR có nút hấp thụ, cổng ngữ cảnh, 5 cấu hình, khóa $\lambda_{\text{graph}}$, sinh `results/graph/` (gồm `graph_lock.yaml`).
* **Gói 5.4** (`build_e2e_data.py`, NB08, chuẩn bị cho GĐ6):
  * `e2e_queries.jsonl`: câu hỏi hoặc title của các dòng trong `index_corpus`, lấy từ `index_queries.jsonl` (SPEC §5.5), cho TOFU và ArXiv. Gồm 100 target và 100 control mỗi unit, chia selection/test.
  * `hidden_facts.jsonl`:
    * TOFU: các ý chính trong câu trả lời target.
    * ArXiv: 3 mệnh đề nguyên tử cho mỗi abstract target, do LLM trích và **chấm tay 10%**.
      * LLM trích facts: `Qwen/Qwen2.5-7B-Instruct-AWQ`. Với TOFU, việc dùng LLM để tách "các ý chính" là đề xuất ĐX-26, chờ duyệt.
* **Gói 5.5:** báo cáo khóa cấu hình. Commit `configs/hybrid_lock.yaml` và `configs/graph_lock.yaml` (tải từ Output của NB10, NB11) kèm git tag `lock-ext` **trước** khi mở test.

## 6. Tiêu chí nghiệm thu Giai đoạn 5

* [ ] Trên confirmation, `C2U-Hybrid` có H5 Drop lớn hơn `Naive C2U + Hybrid` (CI của hiệu số không chứa 0), đồng thời CN ≤ 0 và TE ≤ 0. Tiêu chí này được viết thành **giả thuyết**; nếu không đạt thì báo cáo trung thực.
  * **NB10 chính thức (`5553849`): không đạt.** Trên confirmation, TE ≤ 0 ở cả 4 dataset, nhưng CN ≤ 0 chỉ ở ArXiv (TOFU +0,06, Amazon +0,94, MNLI +0,47). Ước lượng điểm H5 Drop(C2U-Hybrid) − H5 Drop(Naive): TOFU +5,25, Amazon +9,75, MNLI −1,33, ArXiv +4,50 pp. CI của hiệu số tính bằng `records/nb10_hybrid/criterion1.py` (chưa chạy). Chi tiết: `records/nb10_hybrid/README.md`.
* [ ] `C2U-Graph-Ctx` có MPLR thấp hơn `Naive C2U + Graph` với Graph-CN ≤ 0. Đồng thời báo cáo `C2U-Graph-QGate` để cho thấy vai trò của cổng ngữ cảnh.
* [ ] Báo cáo Graph-CN của `Graph-Node-Deletion` như một **giả thuyết** ("xóa nút làm giảm utility"), không viết sẵn kết luận.
* [ ] Có báo cáo chất lượng đồ thị, báo cáo dung lượng 2-hop, dữ liệu E2E và tag `lock-ext`.

---

## 7. Thực thi trên Kaggle

| Notebook | Tài khoản | Accelerator | Đầu vào (Notebook Output) | Việc | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NB08** `c2u-08-kg-llm` | A | GPU T4×2 | NB01 | Gói 5.2 + 5.4: trích bộ ba (2 dataset × 3 seed × 400 tài liệu) và trích facts bằng Qwen2.5-7B-AWQ; dựng đồ thị; sinh câu hỏi 2-hop bằng OLMo 3 7B; lọc, chia 20/20/60; dữ liệu E2E | `kg/`, `e2e_data/`, `llm_cache/kg/`, `annotation_todo/kg/` | 2–4 giờ GPU |
| **NB09** `c2u-09-encode-ext` | B | GPU T4×2 | NB01, NB08 | mã hóa nút thực thể, câu hỏi 2-hop, truy vấn e2e (TOFU, ArXiv × 3 seed × 4 encoder) | `cache_embeddings_ext/` (24 file) | ≤ 1 giờ GPU |
| **NB10** `c2u-10-hybrid` | B | CPU | NB01, NB03, NB04 | Gói 5.1: quét γ trên selection; xác nhận trên confirmation | `results/hybrid/` | 1–2 giờ CPU |
| **NB11** `c2u-11-graph` | A | CPU | NB01, NB03, NB04, NB08, NB09 | `tests/test_ppr.py`; Gói 5.3: quét λ trên selection; xác nhận trên confirmation | `results/graph/` | 1–3 giờ CPU |

* **NB08 chạy sớm được:** nó chỉ đọc tài liệu của `index_corpus` và `index_queries.jsonl`, không phụ thuộc kết quả GĐ2–GĐ4. Có thể chạy ngay sau NB01 và NB02, song song với NB03–NB07, khi ĐX-20, 21, 22, 23, 24, 26 đã duyệt và các prompt đã khóa.
* NB08 nạp lần lượt từng mô hình, mỗi bước là một tiến trình riêng nên VRAM được giải phóng giữa các bước:

```python
kio.run_sharded("src.build_kg", "--step", "triples", "--datasets", *DATASETS, n=2, gpus=True)  # Qwen2.5-7B-AWQ, 1 GPU/tiến trình
kio.run_module("src.build_kg", "--step", "graph", "--datasets", *DATASETS)    # đồ thị vô hướng, dung lượng (CPU)
kio.run_module("src.build_kg", "--step", "twohop", "--datasets", *DATASETS)   # OLMo 3 7B, tensor-parallel 2 GPU
kio.run_module("src.build_kg", "--step", "filter", "--datasets", *DATASETS)   # lọc, chia 20/20/60, xuất mẫu chấm tay
kio.run_sharded("src.build_e2e_data", "--datasets", *DATASETS, n=2, gpus=True)  # facts bằng Qwen2.5-7B-AWQ
```

* **Phiên bị ngắt (NB08):** mọi lời gọi LLM được cache. Add Input → Output của version bị ngắt (nếu lưu được), chạy lại; `kio.resume_from_previous` chép cache sang. Hoặc chạy riêng từng dataset bằng tham số `DATASETS`.
* **NB10, NB11** chạy song song được (khác tài khoản), sau tag `lock-dense`. Cả hai đọc `configs/dense_lock.yaml` từ repo.
* **Chấm tay:** tải `annotation_todo/kg/` từ Output của NB08 (50 bộ ba mỗi dataset, 30 câu mỗi tập 2-hop, 10% facts), chấm, rồi commit kết quả vào `annotations/kg/` trên GitHub. NB17 đọc thư mục này.
* **Sau NB10 và NB11:** tải `results/hybrid/hybrid_lock.yaml` và `results/graph/graph_lock.yaml` → commit vào `configs/` → gắn tag `lock-ext` và push tag.

---

## 8. Dành cho AI (đọc trước khi viết code GĐ5)

* **Đọc:** `99_Dac_ta_cho_AI.md` §0, §6.3 (nhóm `ext`), §8.2 (`gate_fn` với `override`), **§10**, **§11**, §12.1–12.2, §13, §18 (đặc biệt `--shard` và cache LLM); notebook `08_kg_llm` đến `11_graph`.
* **Module cần viết:** `src/llm_runner.py`, `src/build_kg.py`, `src/build_e2e_data.py`, `src/hybrid_retriever.py`, `src/graph_retriever.py`, `tests/test_ppr.py`; nhóm `ext` trong `src/encode_cache.py`.
* **Mô hình theo việc** (SPEC §12.1), revision đọc từ `configs/models_pinned.json`:
  * trích bộ ba và facts: `Qwen/Qwen2.5-7B-Instruct-AWQ`;
  * sinh câu hỏi 2-hop: `allenai/Olmo-3-7B-Instruct` (cần `transformers ≥ 4.57`).
  
  Không dùng Qwen để sinh câu hỏi 2-hop: plan yêu cầu mô hình này khác mô hình sinh câu trả lời.
* **Lưu ý dữ liệu [CHỐT]:**
  * `index_corpus` không có trường `query`. `build_e2e_data` lấy câu hỏi từ `index_queries.jsonl` theo `row_id`; module khác **không** được đọc file đó (SPEC §5.5).
  * Tài liệu TOFU có tiền tố `"Author {id}: "`.
  * Từ khóa khớp theo **nguyên từ** bằng hàm `kw_match` (SPEC §2.3). Dùng cho bộ lọc câu hỏi 2-hop và phân tầng ArXiv.
  * Đồ thị **vô hướng**. Cạnh passage–thực thể và thực thể–thực thể đi hai chiều, ma trận `Wb` đối xứng, để PPR đi được từ thực thể về passage (SPEC §11.1).
* **Các module đánh giá `raise` nếu được gọi với `stage="test"`** (SPEC §0.2 quy tắc 5).
* **Đề xuất liên quan, phải được duyệt trước khi dùng:** ĐX-18, ĐX-19, ĐX-20, ĐX-21, ĐX-22, ĐX-23b, ĐX-24, ĐX-26.
