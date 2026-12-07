# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 1 (v4): CHUẨN HÓA DỮ LIỆU, CHIA ĐƠN VỊ KHÔNG RÒ RỈ & MÃ HÓA ĐÓNG BĂNG

> **v4 (06/12/2026):** dự án bắt đầu lại từ đầu, chạy hoàn toàn trên Kaggle, code trên GitHub (`00_Setup_chung.md` §4). Phương pháp giữ nguyên.
>
> Chi tiết kỹ thuật ở `99_Dac_ta_cho_AI.md` (SPEC). Phần chia split ở SPEC §2.2–§2.4, §4, §5 là đặc tả [CHỐT] để viết mới `src/split_units.py`.

## 1. Mục tiêu & Phạm vi Giai đoạn 1

* **Mục tiêu cốt lõi:** Chuẩn bị dữ liệu sạch cho **4 bộ dữ liệu**. Tuân thủ quy tắc của bài báo *C2U in RAG*: các rổ *profile*, *selection*, *confirmation* và *final-evaluation* rời nhau hoàn toàn (Mục 4.1, A.1). Sau đó trích xuất vector từ bộ mã hóa đóng băng và kiểm thử tính toàn vẹn dữ liệu.
* **Môi trường thực thi:** Kaggle Notebook. Code lấy từ GitHub; dữ liệu nguồn là Kaggle Dataset; kết quả là Output của notebook (§4).
* **Phạm vi dữ liệu (4 bộ):**
  * `tofu_retrieval.jsonl` (TOFU)
    * Kaggle: <https://www.kaggle.com/datasets/minhchuh/tofu-data-set>
    * Nguồn gốc: <https://huggingface.co/datasets/locuslab/TOFU>, subset `full`, 4.000 dòng.
    * Trường: `query` = câu hỏi, `document` = câu trả lời.
  * `amazon_test_retrieval.jsonl` (Amazon)
    * Kaggle: <https://www.kaggle.com/datasets/minhchuh/amazone-data>
    * Nguồn gốc: <https://huggingface.co/datasets/fancyzhx/amazon_polarity>, split `test`, 400.000 dòng.
    * Trường: `query` = title, `document` = content, `sentiment` = 0/1.
  * `mnli_retrieval.jsonl` (MNLI)
    * Kaggle: <https://www.kaggle.com/datasets/minhchuh/mnli-dataset>
    * Nguồn gốc: <https://huggingface.co/datasets/nyu-mll/multi_nli>, split `validation_matched`, 9.815 dòng.
    * Trường: `query` = hypothesis, `document` = premise, `target_genre` = genre của dòng, `control_label` = 0/1/2.
  * `arxiv-metadata-oai-snapshot.json` (ArXiv, đọc *streaming* từng dòng)
    * Kaggle: <https://www.kaggle.com/datasets/Cornell-University/arxiv>
    * Kaggle cập nhật file hàng tuần. NB01 dùng **một version cố định** và ghi version cùng sha256 vào manifest; mọi lần chạy lại NB01 phải dùng đúng version đó.
  * *Loại bỏ IMDB:* bài báo tự gắn nhãn *duplicate-template diagnostic* cho bộ này vì mỗi vai trò truy vấn chỉ có một mẫu câu duy nhất (Mục B.3).
* **Thiết kế thực nghiệm tổng thể:**
  * **4 dataset × 3 seed = 12 thư mục split đơn khái niệm**, cộng **3 thư mục `arxiv_multi`** (K=4) = 15 thư mục. Một split dùng chung cho cả 4 encoder.
  * **15 split × 4 encoder = 60 unit embedding**, khớp con số 5 × 4 × 3 = 60 unit của bài báo.
  * Mỗi seed sinh một phân chia ngẫu nhiên độc lập từ dữ liệu gốc.

---

## 2. Chi tiết các Gói công việc

### Gói 1.1: Thiết lập GitHub, Kaggle & cấu hình

*(Hướng dẫn đầy đủ: `00_Setup_chung.md` §4. Checklist: §8.1.)*

1. **GitHub:** repo `TrungTurbo/When-C2U-meet-Hybrid-Graph-RAG`, cây thư mục theo `00_Setup_chung.md` §4.2. Hạ tầng notebook (`src/kaggle_io.py`), 17 notebook, `requirements/` và `.gitignore` đã có sẵn.
2. **Kaggle:** cả hai tài khoản xác minh điện thoại, tạo Secrets `HF_TOKEN` và `GITHUB_TOKEN` (chỉ đọc), chấp nhận giấy phép Llama 3.1 trên HF.
3. **Thư viện:** `requirements/kaggle-cpu.txt` (dùng torch có sẵn của Kaggle) và `requirements/kaggle-llm.txt` (thêm vLLM). Ghim phiên bản bằng `pip freeze` sau lần chạy chính thức đầu tiên (Miền 8: tái lập).
   * *(`concept-erasure` là thư viện LEACE chính thức, dùng cho baseline ở GĐ4.)*
4. **Cấu hình, phải commit và khóa trước NB01 chính thức:**
   * `configs/base.yaml` (SPEC §3);
   * 4 file `configs/*_keywords.yaml` theo schema SPEC §3.1. sha256 của chúng nằm trong manifest, nên sửa sau đó đồng nghĩa phải chạy lại từ NB01.
5. **Thư mục dữ liệu** (nằm trong Output của notebook, không có trong git):

   ```text
   processed_splits/<dataset>_seed<k>/   # NB01: 15 thư mục
   manifests/                            # NB01: sha256 từng file, sha256 + version file nguồn, phân phối nhãn
   env/                                  # NB02: môi trường, revision mô hình (→ configs/models_pinned.json)
   cache_embeddings/<unit_id>.pt         # NB03: 60 file
   ```

---

### Gói 1.2: Phân loại & Chia tách đơn vị đánh giá (`src/split_units.py`, chạy ở NB01)

* **Mục tiêu:** Cắt 4 file thô thành các unit, tuân thủ nghiêm ngặt quy tắc **không rò rỉ dữ liệu**.

#### 1.2.1. Quy tắc gán nhãn (bám sát Mục B.1–B.3 của bài báo)

* **ArXiv (đọc streaming):**
  * *Document:* chuỗi `title + ". " + abstract`.
  * *Query:* chọn ngẫu nhiên có seed, **50% là `title`** và **50% là câu đầu của `abstract`**.
  * *Target Concept (L2):* gán *System Attacks* bằng khớp từ khóa (theo nguyên từ, SPEC §2.3) trên `abstract` trong miền `cs.CR` (ví dụ `attack`, `malware`). Danh sách từ khóa lưu tại `configs/arxiv_keywords.yaml` và **khóa trước khi tạo split**.
  * *Control Attribute (L1):* danh mục chính. Dùng **relaxed global control**, tức lấy control từ toàn kho chứ không ghép cùng L1. Nhãn này được ghi kèm trong mọi bảng kết quả, giống bài báo.
  * *Lấy mẫu:* dùng **reservoir sampling có seed** trên toàn file. Không lấy N dòng đầu tiên, vì file được sắp theo thời gian nên N dòng đầu chỉ toàn bài cũ.
  * *Lưu ý cho GĐ5:* nhãn target sinh từ từ khóa nên vốn có lợi cho BM25. Đây là thiên lệch đã biết, cần ghi nhận và có kiểm tra phụ ở GĐ5 (Mục 2.4).
* **TOFU:**
  * *Document:* câu trả lời, định dạng thành bản ghi tiểu sử `"Author <author_id>: <answer>"` (đã khóa, SPEC §4.2).
  * *Query:* câu hỏi gốc.
  * *Target:* chủ đề **Family / Location / Work**, phân loại bằng từ khóa trên câu hỏi. Mỗi unit chọn **một** chủ đề target; dự án chọn **Family**, khóa trong `configs/tofu_keywords.yaml`.
  * *Control:* Author ID.
* **Amazon:**
  * *Query:* review title. *Document:* nội dung review.
  * *Target:* sentiment, chọn **một** cực làm target (bài báo minh họa với *Positive*, Bảng 6).
  * *Control:* danh mục sản phẩm, lọc bằng từ khóa trên document. **Loại các dòng khớp từ hai danh mục trở lên.**
* **MNLI:**
  * *Query:* hypothesis. *Document:* premise.
  * *Target:* `target_genre`, mỗi unit **một** genre: *fiction*.
  * *Control:* `control_label` (0/1/2).
* **Nhãn nhóm `control_label`** có ở **mọi** dòng, cả target lẫn control, vì công thức CN của bài báo xét nhãn nhóm của mọi tài liệu trong Top-K (SPEC §5.4, §9.1).

#### 1.2.2. Phân bổ dữ liệu cho mỗi unit đơn khái niệm (`processed_splits/<dataset>_seed<k>/`)

| File | Số lượng | Dùng cho |
| :--- | :--- | :--- |
| `train_acr.jsonl` | 1.500 – 2.000 cặp (query, doc) có nhãn | Huấn luyện ACR ở GĐ2. Cả $d^-$ cũng **chỉ** lấy từ rổ này. |
| `target_profile.jsonl` | **20** tài liệu target | Tính $\mu_t$ và hướng $g$ (GĐ3) |
| `calibration_control.jsonl` | **300** dòng control, có cả `document` và `query` | Tính $\mu_c$, $D$, $z_0$, $z_1$. C2U **không đọc nhãn** của rổ này. |
| `calibration_labeled.jsonl` | **400** dòng = 300 control ở trên + 100 target mới (rời rạc) | **Chỉ** dùng cho INLP / LEACE / CURE / RAG-Emb-Ctrl (bài báo: "400 labeled calibration examples per unit") |
| `index_corpus.jsonl` | **400** tài liệu = 100 Target + 300 Control | Kho chỉ mục cố định, dùng chung cho mọi giai đoạn của unit |
| `index_queries.jsonl` | **400** dòng `row_id`, `query` (cùng thứ tự `index_corpus`) | **Chỉ** dùng để tạo `e2e_queries` ở Gói 5.4 (SPEC §5.5) |
| `val_queries.jsonl` | 100 Target + 300 Control | **Selection**: chọn cấu hình, $\gamma$, $\lambda_{\text{graph}}$ |
| `confirm_queries.jsonl` | 100 Target + 300 Control | **Confirmation**: xác nhận độc lập cấu hình đã chọn |
| `test_queries.jsonl` | 100 Target + 300 Control | **Final test**: khóa đến GĐ6 và chỉ chạy **một lần** |

* **Quy ước vai trò truy vấn:** một truy vấn là *Target* nếu dòng nguồn của nó mang nhãn target. Các chỉ số đều dựa trên nhãn (bất kỳ tài liệu target nào trong Top-5, hoặc nhãn control của chính truy vấn trong Top-5), nên **không cần** tài liệu gốc của truy vấn nằm trong index.
* **Lựa chọn giao thức của dự án (bài báo không nêu rõ):** dòng nguồn của truy vấn val/confirm/test **không** nằm trong `index_corpus`. Lý do: tránh truy vấn khớp nguyên văn với chính tài liệu của nó. Ví dụ, title ArXiv là chuỗi con của document và sẽ làm BM25 thắng tuyệt đối. Cờ cấu hình là `query_source_in_index: false`, ghi vào manifest.
* **Ngoại lệ có chủ đích:** tập `e2e_queries` cho GĐ6 lấy câu hỏi/title của **chính các dòng trong `index_corpus`**, vì đánh giá rò rỉ đầu ra LLM cần tài liệu vàng nằm trong kho.
  * NB01 ghi sẵn các câu hỏi này vào `index_queries.jsonl`, nên GĐ5 không phải đọc lại file ArXiv.
  * Tập `e2e_queries` được tạo ở **Gói 5.4**, chỉ cho TOFU và ArXiv. Các dòng này không được dùng cho bất kỳ rổ truy vấn nào khác.

#### 1.2.3. Unit đa khái niệm ArXiv K=4 (`processed_splits/arxiv_multi_seed<k>/`)

* **Khái niệm** (thứ tự theo bài báo, Mục G): *Software Engineering, Artificial Intelligence, Neurons and Cognition, Number Theory*. K=2 là tiền tố của danh sách này. Nhãn được ánh xạ sang danh mục arXiv tương ứng (`cs.SE`, `cs.AI`, `q-bio.NC`, `math.NT`). **Đây là giả định của dự án**, vì bài báo không mô tả cách gán nhãn.
* **Ngân sách theo bài báo (bậc T3):**
  * Mỗi khái niệm: 20 profile, 200 selection, 200 confirmation và 400 test truy vấn target.
  * Control: **1.200** truy vấn mỗi split (selection, confirmation, test).
  * Index: 25 tài liệu target mỗi khái niệm + 300 control.
* **Dung lượng cần** (SPEC §5.3):
  * **870 dòng mỗi khái niệm**: 845 theo bài báo (20 + 25 + 200 + 200 + 400) cộng 25 dòng `calibration_labeled`;
  * **6.200 dòng control**: 300 calibration + 300 index + 3 × 1.200 truy vấn + 2.000 dòng `train_acr`.
* Nếu không đủ dung lượng thì **báo thiếu (capacity-deficient)**, tuyệt đối không bù từ rổ khác (A.1: *"blocked capacity rows are not zero-filled or replenished"*).

#### 1.2.4. Tiêu chí nghiệm thu (bắt buộc, `assert` cuối script)

1. **Rời rạc tuyệt đối** theo `row_id` **và** theo hash văn bản đã chuẩn hóa (lowercase, bỏ khoảng trắng thừa) giữa các rổ:
   * `train_acr`
   * `target_profile`
   * `calibration_labeled` (bao gồm `calibration_control`)
   * `index_corpus`
   * `val`, `confirm`, `test`
   * Ngoại lệ duy nhất là `e2e_queries` (và `index_queries.jsonl`, vốn cùng `row_id` với `index_corpus`), đã nêu ở trên.
2. **Đúng số lượng** từng rổ (100/300…). Thiếu thì dừng và báo lỗi, không bù.
3. **Nhãn nhóm:** mọi dòng có `control_label` không rỗng; với dòng control, `control_label` trùng `label`.
4. Ghi `manifests/<dataset>_seed<k>.json` gồm: seed, số dòng, phân phối nhãn, sha256 từng file, sha256 file từ khóa, **version Kaggle và sha256 của file nguồn**.
5. **Kiểm tra khớp từ khóa** (để đưa vào phụ lục bài báo): `manifests/keyword_check.json` so số dòng khớp theo chuỗi con với số dòng khớp theo nguyên từ, kèm ví dụ (SPEC §5.6).
6. **Tái lập:** tài khoản B chạy NB01 trên cùng version dữ liệu phải ra cùng `split_fingerprint` (SPEC §15.2).

---

### Gói 1.3: Mã hóa văn bản đóng băng (`src/encode_cache.py`, chạy ở NB03)

1. **4 encoder, ghim revision** (A.1: *"each pinned to a specific revision"*). NB02 lấy commit sha của từng mô hình; người commit thành `configs/models_pinned.json`; `encode_cache` đọc file này.
   * `all-MiniLM-L6-v2`: <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>
   * `bge-base-en-v1.5`: <https://huggingface.co/BAAI/bge-base-en-v1.5>
   * `e5-base-v2`: <https://huggingface.co/intfloat/e5-base-v2>
   * `Qwen3-Embedding-0.6B`: <https://huggingface.co/Qwen/Qwen3-Embedding-0.6B>
     * Cần `transformers ≥ 4.51` và `sentence-transformers ≥ 2.7`.
2. **Quy ước prompt.** Bài báo không công bố, nên dự án theo *model card* và dùng nhất quán:

   | Encoder | Truy vấn | Tài liệu |
   | :--- | :--- | :--- |
   | `all-MiniLM-L6-v2` | (không) | (không) |
   | `bge-base-en-v1.5` | `"Represent this sentence for searching relevant passages: "` | (không) |
   | `e5-base-v2` | `"query: "` | `"passage: "` |
   | `Qwen3-Embedding-0.6B` | prompt `query` của model card | (không) |

   * Profile, calibration-doc và index được mã hóa như **tài liệu**.
   * `query` của calibration, val/confirm/test và e2e được mã hóa như **truy vấn**.
3. Chạy ở chế độ chỉ đọc (`model.eval()`, `torch.no_grad()`). Chuẩn hóa $L_2$, lưu `float32`.
4. **Mã hóa một lần cho mỗi unit/encoder và dùng chung bit-identical cho mọi phương pháp** (A.1).
5. **Nội dung file `.pt`:**
   * Embedding: `train_q_embs`, `train_d_embs`, `profile_embs`, `calib_doc_embs`, `calib_query_embs`, `calib_labeled_embs`, `index_embs`, `val_q_embs`, `confirm_q_embs`, `test_q_embs`.
   * Nhãn và id tương ứng cho từng nhóm, gồm cả `control_label` (SPEC §6.2).
6. **NB03** mã hóa đủ **60 unit** (15 split × 4 encoder), mỗi GPU T4 một tiến trình.

---

### Gói 1.4: Kiểm thử toàn vẹn dữ liệu (`tests/test_data_integrity.py`, chạy cuối NB03)

* [ ] Toàn bộ `assert` rời rạc ở Gói 1.2.4 đều PASS cho 15 split.
* [ ] Mọi vector có $\big|\|u\|_2 - 1\big| < 10^{-5}$, không có `NaN`/`Inf`.
* [ ] **Sanity Raw retrieval:** in Raw target Hit@5 trên `val` để đối chiếu mức của bài báo (Raw H5 khoảng 84–98%, Bảng 4). In thêm Raw own-label Hit@5 trên control.
* [ ] **Cảnh báo bão hòa:** nếu Raw own-label Hit@5 của control ≥ 99% (dễ gặp ở MNLI vì chỉ có 3 nhãn), CN gần như không đổi được. Ghi cờ này để GĐ4 báo cáo thêm chỉ số phụ *own-label Precision@5*.

---

## 3. Điều kiện hoàn thành Giai đoạn 1

1. NB01 chạy chính thức: 15 thư mục split đã vượt mọi kiểm tra ở Gói 1.2.4, kèm manifest và `keyword_check.json`. Tài khoản B chạy lại cho cùng `split_fingerprint`.
2. `ARTIFACT.json` và `manifests/` của NB01 chính thức đã commit vào `records/split/` trên GitHub.
3. NB02 chính thức có `env/models.json` (không commit; notebook sau gắn output NB02 làm Input); phiên bản vLLM đã ghim.
4. NB03 chạy chính thức: đủ 60 file trong `cache_embeddings/`, `tests/test_data_integrity.py` PASS.
5. Sẵn sàng cho GĐ2 (NB04).

---

## 4. Thực thi trên Kaggle

| Notebook | Tài khoản | Accelerator | Đầu vào | Việc | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NB01** `c2u-01-split` | A; B chạy lại để kiểm đồng thuận | CPU | 4 Kaggle Dataset (§1) | Gói 1.2: chia 15 split, manifest, `keyword_check.json`, kiểm số dòng độc lập | `processed_splits/`, `manifests/` | ≤ 1 giờ |
| **NB02** `c2u-02-smoke` | A (`MODE = "full"`), B (`MODE = "env"`) | GPU T4×2 | (NB01, chỉ khi đo tỷ lệ từ chối) | kiểm môi trường, ghim revision mô hình và vLLM, nạp thử 4 encoder và 4 LLM, đo thông lượng; sau khi duyệt ĐX-22/23/32 thì đo tỷ lệ từ chối của kẻ tấn công | `env/` | 1–2 giờ GPU (B ≤ 20 phút) |
| **NB03** `c2u-03-encode` | A | GPU T4×2 | NB01 | Gói 1.3 cho 60 unit; Gói 1.4 | `cache_embeddings/` | 1–2 giờ GPU |

**Trình tự:**
1. Commit `configs/base.yaml` và 4 file từ khóa. Viết `src/split_units.py`.
2. NB01 chạy thử (`DEV_RUN = True`) → sửa lỗi → chạy chính thức (tag hoặc sha) → Share cho B → B chạy NB01 với Output của A làm input thêm (ô cuối: `compare_with_peer`).
3. Commit `records/split/` (ARTIFACT.json + manifests).
4. Viết `src/smoke.py` → NB02 → commit `configs/models_pinned.json`, ghim `vllm` trong `requirements/kaggle-llm.txt`.
5. Viết `src/encode_cache.py`, `tests/test_data_integrity.py` → NB03.

Cách chạy chung của mọi notebook (chạy thử, chạy chính thức, đổi version input): `00_Setup_chung.md` §6.

---

## 5. Dành cho AI (đọc trước khi viết code GĐ1)

* **Đọc:** `99_Dac_ta_cho_AI.md` §0 (quy tắc và ba loại nhãn [PLAN]/[CHỐT]/[ĐX]), §2, §3, §4–§6, §15, §18; các notebook `01_split`, `02_smoke`, `03_encode`.
* **`src/split_units.py` (viết mới):** làm đúng SPEC §2.2–§2.4, §4, §5, **kể cả thứ tự gọi `rng`** (SPEC §4.5) và cách ghi file xác định (SPEC §5.5).
  * Mọi phép khớp từ khóa dùng hàm `kw_match` (SPEC §2.3).
  * Đọc nguồn ở `data/<tên file>`; đọc `data/SOURCES.json` để ghi `sources` vào manifest.
  * Ghi thêm `index_queries.jsonl`; lệnh `--keyword-check` ghi `manifests/keyword_check.json`.
  * CLI: `--dataset all|tofu|amazon|mnli|arxiv`, `--keyword-check` (SPEC §18.4).
* **`src/smoke.py`:** các lệnh `env`, `pin`, `encoders`, `llms`, `refusal` mà NB02 gọi; `pin` ghi `env/models.json` dạng `{hf_id: commit_sha}`.
* **`src/encode_cache.py`:** SPEC §6 (lưu thêm `G_control_label`, §6.2; nhóm `transforms`/`ext` dùng ở GĐ4, GĐ5, §6.3); hỗ trợ `--shard`, bỏ qua unit đã có file (SPEC §18.4).
* **`tests/test_data_integrity.py`:** SPEC §15.1.
* **Đề xuất liên quan, phải được duyệt trước khi dùng:** ĐX-06 (tham số mã hóa), ĐX-07 (mode của `calib_labeled_embs`), ĐX-31 (kiểm tra đồng thuận); ĐX-22, ĐX-23a, ĐX-32 cho phần đo tỷ lệ từ chối ở NB02.
