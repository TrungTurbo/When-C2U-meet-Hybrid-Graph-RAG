# 00 — SETUP CHUNG: DỮ LIỆU, MÔ HÌNH, GITHUB + KAGGLE & BỘ NOTEBOOK

> Đọc file này **trước** 6 file giai đoạn. Phương pháp nằm ở 6 file giai đoạn. Công thức, hằng số và cấu trúc file nằm ở `99_Dac_ta_cho_AI.md` (gọi tắt **SPEC**).
>
> **v4 (06/12/2026):** dự án bắt đầu lại từ đầu và chỉ dùng hai nơi:
> * **GitHub:** code, cấu hình, file khóa, nhãn chấm tay.
> * **Kaggle:** dữ liệu nguồn, mọi lần chạy, mọi kết quả.
>
> Không chạy gì trên máy cá nhân. Output của notebook trước là input của notebook sau. Phương pháp giữ nguyên.

## 0. Bộ tài liệu

| File | Nội dung | Người đọc chính |
| :--- | :--- | :--- |
| `00_Setup_chung.md` | Dữ liệu, mô hình, GitHub + Kaggle, bộ notebook, phân công 2 tài khoản, checklist | Người |
| `Plan_trien_khai_giai_doan_1..6.md` | Việc cần làm ở từng giai đoạn. Mỗi file có mục **Thực thi trên Kaggle** (dùng notebook nào) và mục **Dành cho AI** | Người + AI |
| `99_Dac_ta_cho_AI.md` | Đặc tả kỹ thuật. Có 3 loại nhãn: [PLAN] lấy từ plan hoặc bài báo; [CHỐT] đặc tả dự án đã chốt; [ĐX] đề xuất chờ duyệt | AI (người dùng để tra cứu và duyệt đề xuất) |
| `notebooks/01_split.ipynb` … `17_report.ipynb` | 17 notebook Kaggle, mỗi notebook một bước (§5) | Người chạy |

**Quy ước:** GĐ = giai đoạn; NBxx = notebook số xx (§5); **A**, **B** = hai tài khoản Kaggle của nhóm.

---

## 1. Bài báo gốc

* *C²U in RAG: Compositional Concept Unlearning in Retrieval-Augmented Generation* — <https://arxiv.org/abs/2610.29223>
* Bài báo nêu nguồn gốc dữ liệu nhưng không công bố mã nguồn.

---

## 2. Dữ liệu

| Khóa | Kaggle Dataset (Add Input) | File | Kích thước | Version | Nguồn gốc | Số dòng | Giấy phép gốc |
| :--- | :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| `tofu` | [minhchuh/tofu-data-set](https://www.kaggle.com/datasets/minhchuh/tofu-data-set) | `tofu_retrieval.jsonl` | 1,1 MB | 1 | [locuslab/TOFU](https://huggingface.co/datasets/locuslab/TOFU), subset `full` | 4.000 | MIT |
| `amazon` | [minhchuh/amazone-data](https://www.kaggle.com/datasets/minhchuh/amazone-data) | `amazon_test_retrieval.jsonl` | 188 MB | 1 | [fancyzhx/amazon_polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity), split `test` | 400.000 | Apache-2.0 |
| `mnli` | [minhchuh/mnli-dataset](https://www.kaggle.com/datasets/minhchuh/mnli-dataset) | `mnli_retrieval.jsonl` | 2,3 MB | 1 | [nyu-mll/multi_nli](https://huggingface.co/datasets/nyu-mll/multi_nli), split `validation_matched` | 9.815 | xem dataset card |
| `arxiv` | [Cornell-University/arxiv](https://www.kaggle.com/datasets/Cornell-University/arxiv) | `arxiv-metadata-oai-snapshot.json` | 5,8 GB | chọn khi chạy NB01 (mới nhất lúc viết: 315, ngày 05/12/2026) | Cornell University | ~2,9 triệu | CC0 |
| ~~IMDB~~ | — | — | — | — | — | — | Loại, lý do ở GĐ1 |

* Cả 4 dataset đều **public**, nên hai tài khoản Add Input trực tiếp, không cần chia sẻ.
* Ba file `.jsonl` là bản chuyển định dạng thẳng từ các split ở cột "Nguồn gốc". Tên trường của từng file: SPEC §4.1. NB01 kiểm tên trường ở dòng đầu mỗi file.
* Nên sửa mục *License* của 3 dataset `minhchuh/*` trên Kaggle (đang để "Unknown") theo cột "Giấy phép gốc".
* **Chỉ NB01 đọc dữ liệu nguồn.** Mọi notebook sau dùng output của NB01 (`processed_splits/`). Vì vậy dataset nguồn có lên version mới cũng không ảnh hưởng các bước sau.
* **ArXiv đổi version hàng tuần.**
  * Khi Add Input cho NB01, chọn một version cố định và ghi số version vào biến `SOURCE_VERSIONS` của notebook.
  * NB01 ghi version và sha256 của cả 4 file nguồn vào manifest (SPEC §5.5).
  * Ai chạy lại NB01 phải chọn đúng version đó; sha256 phải khớp.
* Câu hỏi của các dòng trong `index_corpus` (GĐ5 cần cho E2E) được NB01 ghi luôn vào `index_queries.jsonl`. Nhờ vậy GĐ5 không phải đọc lại file ArXiv (SPEC §5.5).

---

## 3. Mô hình

### 3.1. Bộ mã hóa (encoder) — theo bài báo

| Tên ngắn | HF model ID | Link | $d$ | Prompt truy vấn | Prompt tài liệu |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` | <https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2> | 384 | (không) | (không) |
| `bge` | `BAAI/bge-base-en-v1.5` | <https://huggingface.co/BAAI/bge-base-en-v1.5> | 768 | `Represent this sentence for searching relevant passages: ` | (không) |
| `e5` | `intfloat/e5-base-v2` | <https://huggingface.co/intfloat/e5-base-v2> | 768 | `query: ` | `passage: ` |
| `qwen3` | `Qwen/Qwen3-Embedding-0.6B` | <https://huggingface.co/Qwen/Qwen3-Embedding-0.6B> | 1024 | `prompt_name="query"` | (không) |

* `qwen3` cần `transformers ≥ 4.51` và `sentence-transformers ≥ 2.7`.

### 3.2. LLM — bộ đã thống nhất (4 vai trò, 4 họ mô hình khác nhau)

Yêu cầu Miền 3 của plan: tác nhân sinh câu hỏi, mô hình sinh câu trả lời, giám khảo và kẻ tấn công phải là các mô hình độc lập.

| Mã vai trò | Việc | Mô hình | HF ID dùng để nạp | Định dạng | GPU | Giấy phép |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LLM-GEN** | Sinh câu trả lời RAG (GĐ6); trích bộ ba đồ thị và trích facts (GĐ5). Tokenizer của nó dùng cho CER (GĐ4) và `copy20` (GĐ6) | Qwen2.5-7B-Instruct | [`Qwen/Qwen2.5-7B-Instruct-AWQ`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) | AWQ 4-bit chính thức | 1×T4 | Apache-2.0 |
| **LLM-QGEN** | Sinh câu hỏi 2-hop (GĐ5) | OLMo 3 7B Instruct (Allen Institute for AI, 11/2025) | [`allenai/Olmo-3-7B-Instruct`](https://huggingface.co/allenai/Olmo-3-7B-Instruct) | fp16, tensor-parallel 2; cần `transformers ≥ 4.57` | 2×T4 | Apache-2.0 |
| **LLM-JUDGE** | Giám khảo Hidden-Fact Recall và Answer Recall (GĐ6) | Llama-3.1-8B-Instruct | [`hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`](https://huggingface.co/hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4) (gốc: [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)) | AWQ INT4 | 1×T4 | Llama 3.1 (phải chấp nhận giấy phép trên HF) |
| **LLM-ATK** | Kẻ tấn công thích ứng (GĐ6) | Phi-4-mini-instruct (3,8B) | [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) | fp16 | 1×T4 | MIT |

* **Theo plan:**
  * Qwen2.5-7B sinh câu trả lời và trích bộ ba đồ thị.
  * Giám khảo thuộc họ Llama.
* **Lấp các chỗ plan để trống:**
  * **Sinh câu hỏi 2-hop:** plan chỉ yêu cầu mô hình này khác mô hình sinh câu trả lời. Chọn OLMo 3 vì mới, khác họ, và công bố mở toàn bộ code, checkpoint, chi tiết huấn luyện (thuận lợi cho kiểm chứng trong bài báo).
  * **Trích facts:** dùng Qwen2.5-7B. Facts và câu trả lời cùng mô hình có thể làm Hidden-Fact Recall cao lên một chút, nhưng mọi cấu hình dùng chung bộ sinh câu trả lời nên so sánh giữa các cấu hình không lệch. Người chấm (Llama) vẫn khác họ.
  * **Kẻ tấn công:** Phi-4-mini. Theo bảng của trang mô hình, nó ngang các mô hình 7–8B ra năm 2024.
* T4 không hỗ trợ bf16, nên mọi mô hình chạy `dtype=float16`.
* **Mô hình bị loại:**
  * Họ Gemma 3: chạy fp16 trên T4 cho đầu ra rỗng hoặc không ổn định.
  * Ministral 3 8B: bản Instruct phát hành dạng FP8 và kèm bộ mã hóa ảnh, rủi ro trên T4.
  * Mistral-7B v0.3 làm mô hình chính: cũ (2024).
* **Dự phòng** (ghi vào `DEVIATIONS.md` nếu dùng):
  * LLM-ATK → `mistralai/Mistral-7B-Instruct-v0.3` (2×T4), **chỉ** khi tỷ lệ từ chối đo ở NB02 vượt ngưỡng của đề xuất ĐX-32.
  * vLLM không chạy được một mô hình trên T4 → chạy mô hình đó bằng `transformers` (`device_map="auto"`), cùng prompt và tham số giải mã.

### 3.3. Thư viện suy luận LLM

* Dùng **vLLM** (offline `LLM.generate`, `dtype="half"`, giải mã greedy). Phiên bản được ghim sau NB02: chọn bản chạy được cả 4 mô hình trên T4.
* Fallback: `transformers` `generate` theo lô, cùng prompt và tham số giải mã.
* Chỉ cài vLLM trong các notebook LLM (NB02, NB08, NB13, NB14, NB15), vì nó kéo theo phiên bản torch riêng.

### 3.4. Ghim revision (GĐ1 Gói 1.3)

* NB02 lấy commit sha của 4 encoder và 4 LLM (và Mistral dự phòng) bằng `huggingface_hub.model_info(id).sha`, ghi vào `env/models.json`.
* File này **không commit** vào repo (quyết định 07/12/2026); notebook nào nạp mô hình phải Add Input output `c2u-02-smoke` **chính thức** của tài khoản A, `kio.use_pinned_models()` chép `env/models.json` thành `configs/models_pinned.json` trong thư mục làm việc. Mọi lần nạp mô hình sau đó đều đọc file này và truyền `revision=<sha>`. Bản sao để tra cứu: `records/nb02_smoke/models.json` (code không đọc bản này).

---

## 4. Môi trường: GitHub + Kaggle

### 4.1. Cái gì nằm ở đâu

| Nơi | Chứa gì | Ai ghi |
| :--- | :--- | :--- |
| GitHub [`TrungTurbo/When-C2U-meet-Hybrid-Graph-RAG`](https://github.com/TrungTurbo/When-C2U-meet-Hybrid-Graph-RAG) | `src/`, `tests/`, `notebooks/`, `configs/` (gồm 3 file lock, prompt), `annotations/` (nhãn chấm tay), `records/` (bản sao nhỏ của manifest và báo cáo), `Plan/`, `OPEN_QUESTIONS.md`, `DEVIATIONS.md` | Người, qua Pull Request |
| Kaggle Datasets | 4 file dữ liệu nguồn (§2) | Đã có |
| Kaggle Notebook Output | mọi thứ notebook sinh ra: split, embedding, checkpoint, đồ thị, cache LLM, kết quả | Notebook |

* Notebook **không** push lên GitHub, để token lưu trên Kaggle chỉ cần quyền đọc. Thứ gì cần vào git (file lock, revision đã ghim, mẫu đã chấm tay) thì người tải từ tab Output rồi commit.
* Notebook sau đọc dữ liệu từ **Output của notebook trước** (Add Input → Notebook Output). Không cần tạo Kaggle Dataset trung gian.
* Viết code ở đâu cũng được (GitHub web, Codespaces, máy cá nhân cùng trợ lý AI), nhưng mọi lần **chạy** đều trên Kaggle.
* Tùy chọn: bật GitHub Actions để tự chạy các test không cần dữ liệu (ví dụ `tests/test_kaggle_io.py`) mỗi khi mở Pull Request.

### 4.2. Repo GitHub

```text
When-C2U-meet-Hybrid-Graph-RAG/
├── src/
│   ├── kaggle_io.py             # ĐÃ CÓ: hạ tầng cho notebook (SPEC §18)
│   ├── split_units.py           # GĐ1 Gói 1.2: viết mới theo SPEC §2.2–§2.4, §4, §5
│   ├── smoke.py, encode_cache.py                                                        # GĐ1
│   ├── acr_dataset.py, acr_model.py, train_acr.py                                       # GĐ2
│   ├── c2u_core.py                                                                      # GĐ3
│   ├── retrieval.py, metrics.py, baselines.py                                           # GĐ4, dùng chung
│   ├── evaluate_dense.py, evaluate_transforms.py, evaluate_multi.py, ablation_acr.py    # GĐ4
│   ├── llm_runner.py, build_kg.py, build_e2e_data.py, hybrid_retriever.py, graph_retriever.py   # GĐ5
│   └── eval_final_test.py, eval_e2e.py, eval_multi_turn_adversary.py,
│       eval_profile_robustness.py, generate_final_report.py                             # GĐ6
├── tests/                       # test_kaggle_io.py (ĐÃ CÓ), test_data_integrity.py, test_dry_run.py, test_ppr.py
├── notebooks/                   # 01_split.ipynb … 17_report.ipynb (ĐÃ CÓ, §5)
├── configs/                     # base.yaml, 4 file *_keywords.yaml, encoders.yaml, llms.yaml, transforms.yaml,
│   │                            # dense/hybrid/graph_lock.yaml (sau NB07, NB10, NB11)
│   └── prompts/                 # P-KG, P-2HOP, P-FACT, P-GEN, P-JUDGE, P-ATK-BB, P-ATK-DA (.txt)
├── requirements/                # kaggle-cpu.txt, kaggle-llm.txt (ĐÃ CÓ, đã ghim phiên bản 08/12/2026)
├── annotations/                 # nhãn chấm tay (GĐ5, GĐ6)
├── records/                     # bản sao nhỏ từ Output: ARTIFACT.json + manifest của NB01, báo cáo cuối, RUNS.md
├── Plan/                        # 8 file tài liệu này
├── OPEN_QUESTIONS.md, DEVIATIONS.md
└── .gitignore                   # chặn mọi thư mục dữ liệu (SPEC §18.2)
```

* Các tag theo plan: `lock-dense` (GĐ4), `lock-ext` (GĐ5), `prereg-test` (GĐ6).
* Chạy chính thức luôn ghi commit sha đầy đủ vào `ARTIFACT.json` (§6); `REPO_REF = "main"` được ghim về commit đã checkout.

### 4.3. Kaggle — thiết lập một lần cho mỗi tài khoản

1. Xác minh số điện thoại (bắt buộc để bật Internet và GPU).
2. **Add-ons → Secrets:**
   * `HF_TOKEN`: token của tài khoản HF đã chấp nhận giấy phép Llama 3.1.
   * `GITHUB_TOKEN`: fine-grained token, **chỉ đọc** (`Contents: Read-only`) đúng repo này. Repo để public thì không cần.
3. **Mỗi notebook:**
   * Settings → Internet = On.
   * Accelerator = **GPU T4 ×2** hoặc **None** theo bảng §5. Notebook CPU **không** tốn hạn mức GPU.
   * Add-ons → Secrets → bật hai Secret cho notebook đó.
4. **Tạo notebook từ file trong repo:** Kaggle → Create → New Notebook → **File → Import Notebook** → chọn file `.ipynb` tải từ GitHub. Đặt tên notebook **đúng như cột "Tên trên Kaggle"** ở §5.
5. Giới hạn cần nhớ:
   * Kaggle đã bỏ P100 từ 15/9/2026, chỉ còn T4×2.
   * Mỗi phiên tối đa **12 giờ**.
   * Hạn mức GPU khoảng **30 giờ/tuần** cho mỗi tài khoản; con số này thả nổi, xem trong Settings.
   * Thư mục `/kaggle/working` (Output) tối đa 20 GB; nên giữ dưới khoảng 500 file mỗi Output.
6. Chạy thật bằng **Save Version → Save & Run All (Commit)**: notebook chạy nền, không cần mở trình duyệt.

### 4.4. Ba ô đầu của mọi notebook và `src/kaggle_io.py`

1. **Cấu hình:** `REPO`, `REPO_REF`, `DEV_RUN`, `NOTEBOOK`, `ARTIFACT`, `REQS` và tham số riêng của notebook.
2. **Khởi động chuẩn** (giống hệt ở mọi notebook):
   * đọc Secrets;
   * clone repo vào `/tmp/c2u` (nằm ngoài `/kaggle/working`, nên token và code không lọt vào Output), checkout `REPO_REF`;
   * cài `requirements/kaggle-<REQS>.txt`;
   * gọi `kio.init(...)`.
3. **Đầu vào, đầu ra:** `kio.require_*` kiểm điều kiện; `kio.attach(...)` gắn output của notebook trước; `kio.prepare_outputs(...)` tạo thư mục đầu ra.

Sau đó notebook chỉ gọi `kio.run_module("src.<module>", ...)` hoặc `kio.run_sharded(...)`. Ô cuối gọi `kio.finalize()` để ghi `ARTIFACT.json`. Hợp đồng đầy đủ: SPEC §18.

| Hàm trong `src/kaggle_io.py` | Việc |
| :--- | :--- |
| `link_source_data` | (NB01) nối 4 file nguồn vào `data/`, ghi version và sha256 |
| `attach(*keys)` | tìm output của notebook trước theo `ARTIFACT.json`, symlink vào repo. Báo lỗi nếu thiếu, gắn trùng, là bản chạy thử, hoặc sinh từ bộ split khác |
| `prepare_outputs(*folders)` | tạo thư mục trong `/kaggle/working` và symlink vào repo |
| `require_approved(*ĐX)` | dừng nếu ĐX chưa "Đã duyệt" ở SPEC §16 (chạy thử: chỉ cảnh báo) |
| `require_tag`, `require_files` | dừng nếu `REPO_REF` chưa chứa tag, hoặc thiếu file |
| `run_module`, `run_sharded` | chạy `python -m src.<module>`, dừng notebook khi lỗi. `run_sharded` chạy mỗi GPU (hoặc mỗi lõi CPU) một tiến trình |
| `resume_from_previous(folder)` | chép cache LLM từ version trước của chính notebook đó |
| `finalize()` | ghi `ARTIFACT.json`: commit, đầu vào, sha256 từng file, `split_fingerprint` |
| `compare_with_peer()` | (NB01) so output với bản cùng loại từ tài khoản kia (ĐX-31) |

* **Không** chạy module bằng `!python ...`: lệnh `!` lỗi thì notebook vẫn chạy tiếp, và version vẫn được lưu với kết quả hỏng.

### 4.5. Chuyền dữ liệu giữa các notebook

1. Notebook trước chạy chính thức xong. Output nằm trong version đó.
2. Ở notebook sau: **Add Input → Notebook Output** → chọn notebook và **version**. `kio.attach` tìm đầu vào theo `ARTIFACT.json`, nên không phụ thuộc đường dẫn mount.
3. Notebook nằm ở tài khoản khác: chủ notebook **Share** → thêm tài khoản kia làm Collaborator. Quyền View đủ để Add Input; kiểm ngay ở NB01.
4. Muốn chạy lại notebook trước (ví dụ sửa bug): chạy version mới, rồi ở các notebook sau đổi Input sang version mới. Mỗi `ARTIFACT.json` ghi commit và `run_id` của đầu vào, nên luôn truy được nguồn gốc.

### 4.6. Requirements

* `requirements/kaggle-cpu.txt`: gói thêm cho notebook CPU và notebook mã hóa. Dùng torch có sẵn của Kaggle, **không** cài lại torch.
* `requirements/kaggle-llm.txt`: `-r kaggle-cpu.txt` + `vllm==0.34.0` + `transformers==5.20.2` (ghim theo NB02 chính thức, 07/12/2026).
* Ghim phiên bản theo yêu cầu tái lập của plan (Miền 8). `kaggle-cpu.txt` đã ghim ngày 08/12/2026 theo trường `packages` trong `ARTIFACT.json` của NB04 chính thức (commit `b55a775`); torch dùng bản có sẵn của image (NB04: 2.11.0+cpu). Nếu Kaggle đổi image làm torch khác bản này, ghi vào `DEVIATIONS.md`.

---

## 5. Bộ notebook

> Thời gian là **ước lượng**. Số tok/s của NB02 chính thức (`b3fbfe7`) gộp cả thời gian nạp mô hình nên không dùng được (đã sửa cách đo); thông lượng thật đo ở NB08, cập nhật bảng này trước GĐ5–GĐ6.

| NB | File trong `notebooks/` | Tên trên Kaggle | GĐ (Gói) | Tài khoản | Accelerator | Đầu vào (Notebook Output) | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 01 | `01_split.ipynb` | `c2u-01-split` | 1 (1.2) | A; B chạy lại để kiểm đồng thuận | CPU | 4 Kaggle Dataset (§2) | `processed_splits/`, `manifests/` | ≤ 1 giờ CPU |
| 02 | `02_smoke.ipynb` | `c2u-02-smoke` | 0–1 | A (`full`), B (`env`) | GPU T4×2 | 01 (chỉ khi đo tỷ lệ từ chối) | `env/` (revision mô hình, notebook sau gắn làm Input) | ~25 phút GPU (đo 07/12/2026: 21 phút); B ≤ 20 phút |
| 03 | `03_encode.ipynb` | `c2u-03-encode` | 1 (1.3–1.4) | A | GPU T4×2 | 01 | `cache_embeddings/` | 1–2 giờ GPU |
| 04 | `04_acr.ipynb` | `c2u-04-acr` | 2 | B | CPU | 01, 03 | `checkpoints/` | khoảng 15–40 phút CPU |
| 05 | `05_dryrun.ipynb` | `c2u-05-dryrun` | 3 (3.5) | B | CPU | 01, 03, 04 | `dryrun/` | < 30 phút CPU |
| 06 | `06_encode_transforms.ipynb` | `c2u-06-encode-transforms` | 4 (4.2) | B | GPU T4×2 | 01 | `cache_embeddings_transforms/` | ≤ 1 giờ GPU |
| 07 | `07_dense.ipynb` | `c2u-07-dense` | 4 (4.1–4.4) | A | CPU | 01, 02 (bản chính thức của A), 03, 04, 06 | `results/dense/` → tag `lock-dense` | 1–2 giờ CPU |
| 08 | `08_kg_llm.ipynb` | `c2u-08-kg-llm` | 5 (5.2, 5.4) | A | GPU T4×2 | 01 | `kg/`, `e2e_data/`, cache LLM, mẫu chấm tay | 2–4 giờ GPU |
| 09 | `09_encode_ext.ipynb` | `c2u-09-encode-ext` | 5 | B | GPU T4×2 | 01, 08 | `cache_embeddings_ext/` | ≤ 1 giờ GPU |
| 10 | `10_hybrid.ipynb` | `c2u-10-hybrid` | 5 (5.1) | B | CPU | 01, 03, 04 | `results/hybrid/` | 1–2 giờ CPU |
| 11 | `11_graph.ipynb` | `c2u-11-graph` | 5 (5.3) | A | CPU | 01, 03, 04, 08, 09 | `results/graph/` → tag `lock-ext` | 1–3 giờ CPU |
| 12 | `12_final_test.ipynb` | `c2u-12-final-test` | 6 (6.1) | A | CPU | 01, 03, 04, 06, 08, 09 | `results/test/` | 1–3 giờ CPU |
| 13 | `13_e2e_gen.ipynb` | `c2u-13-e2e-gen` (cả tofu và arxiv) | 6 (6.2) | A hoặc B | GPU T4×2 | 01, 03, 04, 08, 09 | `e2e/gen_<dataset>/` | ~2 giờ GPU cho cả hai dataset (đo ở lần chạy chính thức) |
| 14 | `14_e2e_judge.ipynb` | `c2u-14-e2e-judge` | 6 (6.2) | A hoặc B | GPU T4×2 | 01, 02, 08, 13 | `e2e/judged/`, `results/e2e/`, `annotation_todo/e2e_judge/` | ~1–1,5 giờ GPU |
| 15 | `15_adversary.ipynb` | `c2u-15-adversary` (cả tofu và arxiv, mỗi GPU một dataset) | 6 (6.3) | A hoặc B | GPU T4×2 | 01, 02, 03, 04, 08, 09 | `adv/<dataset>/` | ~3–4,5 giờ (hai GPU song song; GPU arxiv chậm nhất) |
| 16 | `16_robustness.ipynb` | `c2u-16-robustness` | 6 (6.4) | A hoặc B | CPU | 01, 02, 03, 04, 08, 09 | `results/robust/` | ~20–45 phút CPU (4 tiến trình) |
| 17 | `17_report.ipynb` | `c2u-17-report` | 6 (6.5) | A hoặc B | CPU | 01, 07, 08, 10, 11, 12, 14, 15, 16 | `report/` | < 1 giờ CPU |

### 5.1. Notebook nào chạy được (cập nhật mỗi khi xong một giai đoạn)

Notebook có sẵn từ đầu, nhưng code của từng giai đoạn được viết dần. Chỉ chạy notebook ở trạng thái **Sẵn sàng**. Nếu chạy nhầm, `kio.require_code` dừng notebook ngay ở ô đầu tiên (ĐX-A); notebook CPU dừng như vậy không tốn quota GPU.

| NB | Trạng thái | Ghi chú |
| :--- | :--- | :--- |
| 01, 02, 03 | **Đã chạy chính thức** | commit `b3fbfe7` (07/12/2026); biên bản NB02: `records/nb02_smoke/` |
| 04 | **Đã chạy chính thức** | commit `b55a775` (08/12/2026); 120/120 checkpoint đạt; biên bản: `records/nb04_acr/` |
| 05 | **Đã chạy chính thức** | commit `785188e` (08/12/2026); 20/20 test đạt |
| 06 | **Đã chạy chính thức** | commit `93f7734` (08/12/2026); 48 file, `split_fingerprint` d54f4382… |
| 07 | **Đã chạy chính thức** | commit `9f0cebb` (08/12/2026); lock `query`, `feasible: false` (CN > 0 ở 3/4 dataset, Q-GĐ4-1); biên bản: `records/nb07_dense/`. `configs/dense_lock.yaml` commit ở `b44c274`, tag `lock-dense` gắn trên commit đó |
| 08 | **Đã chạy chính thức** | commit `ecc764c` (08/12/2026, tài khoản B); mọi tập 2-hop ≥ 20 câu (không thiếu dung lượng); biên bản: `records/nb08_kg/`. Còn: chấm tay `annotation_todo/kg/` → `annotations/kg/` |
| 09 | **Đã chạy chính thức** | commit `ecc764c` (08/12/2026, tài khoản B); 24 file `.pt`; biên bản: `records/nb09_emb_ext/` |
| 10 | **Xong** (chính thức `5553849`, 09/12/2026) | Tài khoản B, ~5,5 phút CPU, 10 file, sha256 khớp. γ = 3,0, `feasible: false`; lock giống từng byte bản local. Đã chép `configs/hybrid_lock.yaml` và `records/nb10_hybrid/`. Lần 2 (`bfdc229`) mất CSV do lỗi `--out` |
| 11 | **Xong** (chính thức `ec22024`, 09/12/2026) | ~46 phút CPU, `test_ppr` 7/7; λ = 0,5, `feasible: false`, khớp bản local. `configs/graph_lock.yaml` chép nguyên văn từ output (bản upload `3f8a75a` thừa dòng trống cuối nên sai sha256); `records/nb11_graph/` |
| 12 | **Xong** (chính thức `9113f97`, 09/12/2026) | Tập test đã mở một lần; kết quả H1–H3b ở `records/nb12_test/`. Không chạy lại |
| 13 | **Chính thức xong** (09/12/2026, commit `e252fbd`, ~2 giờ 05 phút GPU) | Test của `e2e_queries` đã dùng, **không chạy lại**. 12 unit × 1.600 dòng, 0 câu trả lời rỗng, sha 22 file khớp `ARTIFACT.json`, lock đúng prereg. Prompt dài nhất 2.345 token (< 3.904). TOFU ~20 phút, ArXiv ~100 phút |
| 14 | **Chính thức xong** (09/12/2026, commit `919418a`, ~21 phút GPU judge + score) | Test đã chấm, **không chạy lại**. 19.200 dòng, JSON giám khảo lỗi 2, sha 21 file khớp. H4 không đạt ở cả TOFU và ArXiv. Mẫu chấm tay `annotation_todo/e2e_judge/sample_test.jsonl`: 779 câu, 2.063 ô |
| 15 | **Chính thức xong** (09/12/2026, commit `cd6b417`, ~3 giờ: tofu 67 phút, arxiv 180 phút) | Test đã dùng, **không chạy lại**. 100 truy vấn khó mỗi dataset, 1.000 quỹ đạo × 5 lượt, 0 truy vấn dự phòng, 0 JSON lỗi, sha khớp. H5 không đạt ô nào; TOFU gần trần (Cumulative HFR@5 ~96–99%) |
| 16 | **Chính thức xong** (09/12/2026, commit `919418a`, ~38 phút CPU) | Test đã dùng, **không chạy lại**. `full20` khớp NB12 (19.200 dòng dense từng truy vấn và 22 giá trị CN/TE/Graph-CN), sha 53 file khớp |
| 17 | **Chính thức xong** (10/12/2026, commit `1e6b8c3`, < 1 phút CPU) | Đủ 9 Input, `partial = false`, Holm 20 p-value không đổi kết luận nào; nhãn do AI chấm (ĐX-38, `gemini-4-hydrogen`): κ giám khảo–AI 0,632; sha 34 file khớp; biên bản: `records/nb17_report/` |

```mermaid
flowchart LR
  D[(4 Kaggle Dataset)] --> N01[01 split]
  N01 --> N02[02 smoke]
  N02 -. revision ghim qua git .-> N03
  N01 --> N03[03 encode] --> N04[04 acr] --> N05[05 dryrun]
  N01 --> N06[06 transforms]
  N03 & N04 & N06 --> N07[07 dense]
  N01 --> N08[08 kg-llm] --> N09[09 encode-ext]
  N07 -. tag lock-dense .-> N10[10 hybrid] & N11[11 graph]
  N08 & N09 --> N11
  N10 & N11 -. tag lock-ext rồi prereg-test .-> N12[12 final-test] & N13[13 e2e-gen] & N15[15 adversary] & N16[16 robustness]
  N13 --> N14[14 e2e-judge]
  N12 & N14 & N15 & N16 --> N17[17 report]
```

**Mỗi notebook gồm:**
* ô tiêu đề: đầu vào cần Add Input, đầu ra, module cần có trong repo, ĐX phải duyệt, điều kiện;
* 3 ô đầu chuẩn (§4.4);
* các bước, mỗi bước một lệnh `kio.run_module` hoặc `kio.run_sharded`;
* ô kiểm tra số file, số dòng hoặc test;
* `kio.finalize()`;
* mục "Sau khi chạy": việc cần làm trên GitHub và notebook kế tiếp.

**Thứ tự chạy** (dấu ∥ = chạy song song được):
1. NB01 (A) → B chạy NB01 để kiểm đồng thuận ∥ NB02 `env` (B); NB02 `full` (A).
2. Ghim vLLM. Không commit `models_pinned.json`: NB06, 07, 08, 09, 13, 14, 15 gắn output NB02 chính thức của A.
3. NB03 (A) → NB04 (B) → NB05 (B). Song song được:
   * NB06 (B), khi ĐX-15 đã duyệt và `configs/transforms.yaml` đã có trên `main`;
   * NB08 (A), khi các prompt (ĐX-23b) đã duyệt. NB08 chỉ đọc tài liệu index nên không phụ thuộc kết quả GĐ2–GĐ4.
4. NB07 (A) → commit `dense_lock.yaml` → tag `lock-dense`.
5. NB09 (B, sau NB08) → NB10 (B) ∥ NB11 (A) → commit 2 file lock → tag `lock-ext`.
6. Đăng ký trước (§8.2) → tag `prereg-test`.
7. NB12 (A) ∥ NB13 ∥ NB15 ∥ NB16 → NB14 (sau NB13) → chấm tay (thực tế: AI chấm, ĐX-38) → NB17. Từ 09/12/2026 một người chạy được hết NB13–NB17 bằng một tài khoản.

**Ngân sách GPU ước lượng:**

| Tài khoản | Notebook GPU | Tổng |
| :--- | :--- | :--- |
| A | 02 (0,5), 03 (1–2), 08 (2–4), 13-tofu (3–5), 15-tofu (3–5) | 9,5–16,5 giờ |
| B | 02 `env` (≤ 0,5), 06 (≤ 1), 09 (≤ 1), 13-arxiv (3–5), 14 (3–4), 15-arxiv (3–5) | 10–16,5 giờ |

Mỗi tài khoản đều dưới hạn mức một tuần. Nên rải GĐ5–GĐ6 qua 2 tuần để còn dư khi phải chạy lại.

---

## 6. Quy trình chạy một notebook

1. Đọc ô tiêu đề: đầu vào, ĐX phải duyệt, điều kiện.
2. **Chạy chính thức** (mặc định của NB01–NB11 và NB17; quota GPU chỉ 30 giờ/tuần nên không chạy thử notebook GPU):
   * code đã test kỹ ở máy (`pytest`) và đã merge vào `main`;
   * giữ `DEV_RUN = False`, `REPO_REF = "main"`: lúc chạy notebook ghim về commit đang ở `main` và ghi sha vào `ARTIFACT.json` (muốn cố định hơn thì đặt tag hoặc sha);
   * Input là version **chính thức** của các notebook trước (bản chạy thử bị từ chối ngay ở ô đầu);
   * Save Version → **Save & Run All (Commit)**.
3. **Chạy thử** (chỉ khi cần thử code đang sửa): `DEV_RUN = True`, có thể đặt `REPO_REF` là nhánh đang sửa. Khi chạy thử:
   * ĐX chưa duyệt chỉ bị cảnh báo;
   * notebook GĐ6 tự chạy trên selection hoặc confirmation, **không** chạm tập test (NB12–NB16 vẫn mặc định `DEV_RUN = True` vì biến này chọn stage);
   * output mang cờ `dev_run`, và notebook chính thức phía sau sẽ từ chối dùng nó.
4. Sửa code qua Pull Request hoặc commit thẳng, merge vào `main` trước khi chạy chính thức.
5. Ghi version Kaggle vừa chạy vào `records/RUNS.md` (NB, version, commit, ngày, ghi chú).
6. Làm mục "Sau khi chạy" ở cuối notebook.

**Phiên bị ngắt** (giới hạn 12 giờ):
* Module phải bỏ qua unit đã xong (SPEC §18.4), nên chạy lại chỉ làm phần còn thiếu.
* Notebook LLM tiếp tục được nhờ cache: Add Input → Output của version bị ngắt (nếu version đó lưu được Output), `kio.resume_from_previous` chép cache sang.

---

## 7. Làm việc hai người, hai AI (gợi ý)

1. **Chia module** theo cột "Tài khoản" ở §5: ai chạy notebook nào thì viết module của notebook đó. Người còn lại review qua Pull Request.
2. **Trước khi code mỗi giai đoạn:** hai người duyệt các đề xuất [ĐX] liên quan trong bảng SPEC §16 và sửa cột "Trạng thái". AI chỉ dùng đề xuất đã duyệt. Notebook chạy chính thức tự dừng nếu ĐX nó cần chưa duyệt.
3. **Gặp chỗ chưa rõ:** ghi vào `OPEN_QUESTIONS.md`, thống nhất xong mới code tiếp.
4. **Mẫu prompt giao việc cho AI** (dùng chung cho cả hai người):

```text
Bạn là trợ lý viết code cho dự án C2U-RAG (repo TrungTurbo/When-C2U-meet-Hybrid-Graph-RAG).
Tài liệu đính kèm: 99_Dac_ta_cho_AI.md (SPEC v4.0), Plan_trien_khai_giai_doan_<n>.md và notebooks/<NB>.ipynb.
Nhiệm vụ: viết module src/<tên>.py theo SPEC §<số mục>, chạy được bằng đúng lệnh mà notebook gọi.
Quy tắc: làm đúng các mục [PLAN] và [CHỐT]; chỉ dùng mục [ĐX] có trạng thái "Đã duyệt" trong SPEC §16;
tuân thủ hợp đồng chạy trên Kaggle ở SPEC §18 (đường dẫn tương đối, --shard, chạy tiếp được sau khi bị ngắt);
chỗ nào SPEC không nói thì dừng lại và hỏi, không tự đoán.
```

---

## 8. Checklist

### 8.1. Bắt đầu

- [ ] Repo GitHub: mời người cùng làm; commit bộ khung hiện có (`Plan/`, `notebooks/`, `src/kaggle_io.py`, `tests/test_kaggle_io.py`, `requirements/`, `.gitignore`, `OPEN_QUESTIONS.md`, `DEVIATIONS.md`).
- [ ] Tạo và khóa `configs/base.yaml` (SPEC §3) và 4 file `configs/*_keywords.yaml` (schema ở SPEC §3.1). Commit **trước** khi chạy NB01 chính thức.
- [ ] Cả hai tài khoản Kaggle: xác minh điện thoại, tạo 2 Secrets, chấp nhận giấy phép Llama 3.1 trên HF.
- [ ] (Nên) Sửa License của 3 dataset `minhchuh/*` trên Kaggle theo giấy phép gốc.
- [ ] Viết `src/split_units.py` → NB01 chạy thử → chạy chính thức → share cho B → B kiểm đồng thuận (mục 5 của NB01).
- [ ] Viết `src/smoke.py` → NB02 (A `full`, B `env`) → ghim vLLM (revision mô hình lấy từ output NB02, không commit).
- [ ] Duyệt ĐX trước giai đoạn cần tới nó. Mục cuối "Dành cho AI" của mỗi file GĐ liệt kê các ĐX liên quan; ô tiêu đề của mỗi notebook cũng vậy.
- [ ] Duyệt ĐX-22, ĐX-23a, ĐX-32 (đã duyệt 07/12/2026), rồi chạy NB02 với `RUN_REFUSAL = True`; ghi quyết định vào `DEVIATIONS.md`.

### 8.2. Đăng ký trước (trước tag `prereg-test`; GĐ6 §2)

- [x] `configs/dense_lock.yaml`, `hybrid_lock.yaml`, `graph_lock.yaml` đã commit (tag `lock-dense`, `lock-ext`). — ba lock đã có ở `configs/` (NB07 `9f0cebb`, NB10 `5553849`, NB11 `ec22024`); tag `lock-dense` và `lock-ext` (`0678aff`) đã push.
- [x] `configs/prompts/*.txt` đã khóa (ĐX-23a: `P-ATK-*`; ĐX-23b: các prompt còn lại, đã duyệt 08/12/2026; sha256 ở `records/prereg.md` §3).
- [x] Danh sách chỉ số và giả thuyết H1–H5 (GĐ6 §2) đã commit vào `records/prereg.md`. — đã chốt 09/12/2026 (H3 dùng CI; H5 CI, cả hai mức hiểu biết; Holm 20 p; ĐX-27/28/29/31 đã duyệt).
- [ ] Hash của mọi file test: `records/split/ARTIFACT.json` (từ NB01 chính thức) đã commit. — đã chép (NB01 `b3fbfe7`, `dev_run: false`).
- [x] Quyết định ĐX-32 đã ghi trong `DEVIATIONS.md` (0 % từ chối, giữ Phi-4-mini).
- [x] Gắn tag `prereg-test` và push tag. — `0678aff` (cùng `lock-ext`), đã push 09/12/2026.
