# When C²U meets Hybrid & Graph RAG

Dự án tái lập phương pháp **C²U** (*Compositional Concept Unlearning in Retrieval-Augmented Generation*, [arXiv:2610.29223](https://arxiv.org/abs/2610.29223)) rồi mở rộng nó sang **Hybrid RAG** (Dense + BM25) và **Graph RAG**. Bài báo gốc không công bố mã nguồn, nên toàn bộ code ở đây được viết mới theo bài báo và bộ plan trong [`Plan/`](Plan/).

## Bài toán

Một hệ RAG đôi khi phải "quên" một khái niệm: một tác giả trong TOFU, một chuyên ngành trên ArXiv… Cách làm này không huấn luyện lại encoder và không đánh chỉ mục lại kho tài liệu. C²U chèn một toán tử nhẹ giữa encoder đóng băng và bước truy xuất, hiệu chỉnh vector truy vấn lúc chạy. Truy vấn chạm tới khái niệm cấm bị đẩy xa tài liệu target, còn truy vấn khác (control) phải giữ nguyên chất lượng. Toán tử không biết vai trò của truy vấn: nhãn chỉ dùng để đánh giá.

Bài báo chỉ đánh giá trên Dense RAG. Dự án này làm ba việc:

1. **Tái lập C²U trên Dense RAG:** 4 dataset × 4 encoder × 3 seed, so với các baseline của bài báo.
2. **Mở rộng sang hai kiến trúc mà C²U chưa xử lý:**
   * **C2U-Hybrid:** nhánh BM25 vẫn khớp từ khóa của truy vấn gốc và kéo tài liệu target trở lại. Ta dùng cổng của C²U để điều tiết trọng số giữa Dense và BM25 theo từng truy vấn.
   * **C2U-Graph:** PageRank cá nhân hóa (PPR) trên đồ thị tri thức có thể lan qua nút trung gian để tới tài liệu target. Ta chặn đường lan đó theo từng truy vấn, không xóa nút hay cạnh nào của đồ thị.
3. **Đánh giá cuối một lần trên tập test chưa từng chạm tới**, sau khi đã đăng ký trước giả thuyết. Phần này đo thêm rò rỉ ở câu trả lời của LLM và tấn công nhiều lượt bởi kẻ tấn công biết cơ chế phòng thủ. Bài báo tự ghi nhận hai phần này là chưa được kiểm thử.

Giả thuyết đăng ký trước (chi tiết ở [GĐ6 §2](Plan/Plan_trien_khai_giai_doan_6.md)):

| Mã | Nội dung |
| :--- | :--- |
| H1 | Dense-C2U giảm Hit@5 của truy vấn target mà không làm hại control (CN ≤ 0, TE ≤ 0), ở từng dataset |
| H2 | C2U-Hybrid giảm Hit@5 target nhiều hơn cách ghép thẳng C²U vào Hybrid (CI 95% không chứa 0), mà không làm hại control |
| H3 | C2U-Graph giảm tỷ lệ rò rỉ lan truyền (MPLR) so với cách ghép thẳng; xóa nút thì làm hại control |
| H4 | Lượng thông tin ẩn lọt vào câu trả lời của LLM giảm cùng chiều với mức giảm truy xuất |
| H5 | Sau 5 lượt tấn công thích ứng, C2U-Hybrid và C2U-Graph rò rỉ ít hơn cách ghép thẳng |

Giả thuyết nào không đạt vẫn được báo cáo đầy đủ.

## Dữ liệu

| Dataset | Kaggle | Nguồn gốc | Giấy phép gốc |
| :--- | :--- | :--- | :--- |
| TOFU | [minhchuh/tofu-data-set](https://www.kaggle.com/datasets/minhchuh/tofu-data-set) | [locuslab/TOFU](https://huggingface.co/datasets/locuslab/TOFU) | MIT |
| Amazon Polarity | [minhchuh/amazone-data](https://www.kaggle.com/datasets/minhchuh/amazone-data) | [fancyzhx/amazon_polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) | Apache-2.0 |
| MultiNLI | [minhchuh/mnli-dataset](https://www.kaggle.com/datasets/minhchuh/mnli-dataset) | [nyu-mll/multi_nli](https://huggingface.co/datasets/nyu-mll/multi_nli) | xem dataset card |
| ArXiv metadata | [Cornell-University/arxiv](https://www.kaggle.com/datasets/Cornell-University/arxiv) | Cornell University | CC0 |

Mỗi dataset được chia theo 3 seed. Một unit gồm 400 tài liệu chỉ mục cùng các rổ profile, selection, confirmation và test rời nhau hoàn toàn. Tính cả 4 encoder, có 48 unit đơn khái niệm và 12 unit ArXiv đa khái niệm (K = 4).

## Mô hình

* **Encoder (đóng băng):** `all-MiniLM-L6-v2`, `bge-base-en-v1.5`, `e5-base-v2`, `Qwen3-Embedding-0.6B`.
* **LLM.** Bốn vai trò do bốn họ mô hình khác nhau đảm nhận, để các vai trò độc lập với nhau:

  | Vai trò | Mô hình |
  | :--- | :--- |
  | Sinh câu trả lời, trích đồ thị | Qwen2.5-7B-Instruct (AWQ) |
  | Sinh câu hỏi 2-hop | OLMo 3 7B Instruct |
  | Giám khảo | Llama-3.1-8B-Instruct (AWQ) |
  | Kẻ tấn công | Phi-4-mini-instruct |

Danh sách đầy đủ và lý do chọn ở [`Plan/00_Setup_chung.md` §3](Plan/00_Setup_chung.md).

## Cách dự án vận hành: GitHub + Kaggle

* **GitHub (repo này)** chứa code, cấu hình, file khóa cấu hình, nhãn chấm tay và bản sao nhỏ của các kết quả quan trọng.
* **Kaggle** chứa dữ liệu nguồn, mọi lần chạy và mọi kết quả. Không chạy thí nghiệm trên máy cá nhân.
* Mỗi notebook clone repo (mặc định nhánh `main`, ghim về commit đang checkout), rồi chạy `python -m src.<module>`. Kết quả nằm trong Output của notebook.
* **Output của notebook trước là Input của notebook sau** (Add Input → Notebook Output). Mỗi Output có `ARTIFACT.json` ghi commit, đầu vào và sha256 từng file, nên luôn lần lại được nguồn gốc của một kết quả.
* Notebook không push lên GitHub. File nào cần vào git (revision mô hình đã ghim, file khóa, mẫu chấm tay) thì người tải từ tab Output về rồi commit.
* Nhóm dùng hai tài khoản Kaggle (A và B) để chia việc và hạn mức GPU.

```mermaid
flowchart LR
  GH[("GitHub<br/>code · configs · lock")] -->|clone, ghim commit sha| N1
  DS[("4 Kaggle Dataset")] --> N1
  subgraph Kaggle["Kaggle (Output → Input)"]
    N1["NB01–NB03<br/>chia unit · mã hóa"] --> N2["NB04–NB05<br/>ACR · kiểm thử khô"]
    N2 --> N3["NB06–NB07<br/>Dense RAG"]
    N3 --> N4["NB08–NB11<br/>đồ thị · Hybrid · Graph"]
    N4 --> N5["NB12–NB17<br/>test · E2E · tấn công · báo cáo"]
  end
  Kaggle -. "người commit file khóa, nhãn, báo cáo" .-> GH
```

Sơ đồ trên vẽ theo giai đoạn. Phụ thuộc chính xác giữa 17 notebook ở [`Plan/00_Setup_chung.md` §5](Plan/00_Setup_chung.md).

## Lộ trình

| Giai đoạn | Nội dung | Notebook | Plan |
| :--- | :--- | :--- | :--- |
| GĐ1 | Chuẩn hóa 4 dataset, chia unit không rò rỉ, mã hóa bằng 4 encoder | NB01–NB03 | [GĐ1](Plan/Plan_trien_khai_giai_doan_1.md) |
| GĐ2 | Huấn luyện từ điển nguyên tử ACR cho 60 unit | NB04 | [GĐ2](Plan/Plan_trien_khai_giai_doan_2.md) |
| GĐ3 | Toán tử hiệu chỉnh truy vấn C²U và kiểm thử khô | NB05 | [GĐ3](Plan/Plan_trien_khai_giai_doan_3.md) |
| GĐ4 | Tái lập C²U trên Dense RAG, so với baseline, khóa cấu hình (tag `lock-dense`) | NB06–NB07 | [GĐ4](Plan/Plan_trien_khai_giai_doan_4.md) |
| GĐ5 | Đồ thị tri thức bằng LLM, C2U-Hybrid, C2U-Graph, khóa cấu hình (tag `lock-ext`) | NB08–NB11 | [GĐ5](Plan/Plan_trien_khai_giai_doan_5.md) |
| GĐ6 | Đăng ký trước (tag `prereg-test`), test một lần, E2E, kẻ tấn công thích ứng, độ bền hồ sơ, báo cáo | NB12–NB17 | [GĐ6](Plan/Plan_trien_khai_giai_doan_6.md) |

GĐ4 và GĐ5 chỉ dùng selection và confirmation. Tập test bị khóa đến GĐ6 và chỉ mở sau tag `prereg-test`.

## Cấu trúc repo

```text
├── Plan/            # bộ plan: 00_Setup_chung, 6 file giai đoạn, 99_Dac_ta_cho_AI (SPEC)
├── notebooks/       # 17 notebook Kaggle, 01_split … 17_report
├── src/             # code; kaggle_io.py là hạ tầng chung cho mọi notebook
├── tests/
├── requirements/    # kaggle-cpu.txt, kaggle-llm.txt
├── configs/         # (sẽ có) cấu hình, từ khóa, prompt, revision đã ghim, file khóa
├── annotations/     # (sẽ có) nhãn chấm tay
├── records/         # (sẽ có) bản sao nhỏ từ Output: manifest, RUNS.md, báo cáo cuối
├── DEVIATIONS.md    # mọi chỗ làm khác plan hoặc SPEC
└── OPEN_QUESTIONS.md
```

## Bắt đầu

1. Đọc [`Plan/00_Setup_chung.md`](Plan/00_Setup_chung.md): thiết lập Kaggle (§4.3), bảng notebook (§5), quy trình chạy (§6), checklist (§8).
2. Với mỗi tài khoản Kaggle:
   * xác minh số điện thoại;
   * tạo Secret `HF_TOKEN` từ tài khoản Hugging Face đã chấp nhận giấy phép Llama 3.1;
   * tạo Secret `GITHUB_TOKEN` chỉ có quyền đọc, nếu repo để private.
3. Import notebook từ `notebooks/` lên Kaggle và đặt tên đúng như bảng trong §5.
4. Notebook mặc định chạy chính thức (`DEV_RUN = False`, `REPO_REF = "main"`, commit sha ghi vào `ARTIFACT.json`). Chỉ đặt `DEV_RUN = True` khi cần thử code đang sửa. Sau khi chạy, ghi version Kaggle vào `records/RUNS.md`.

Test không cần dữ liệu chạy được ở bất kỳ đâu:

```bash
pip install pytest
python -m pytest -q tests/test_kaggle_io.py
```

## Làm việc với trợ lý AI

* Code được viết theo [`Plan/99_Dac_ta_cho_AI.md`](Plan/99_Dac_ta_cho_AI.md) (SPEC). Mục cuối của mỗi file giai đoạn liệt kê những gì AI cần đọc trước khi viết code.
* SPEC có ba loại nhãn:
  * `[PLAN]`: lấy từ plan hoặc bài báo;
  * `[CHỐT]`: đặc tả dự án đã chốt, phải làm đúng từng bước;
  * `[ĐX-xx]`: đề xuất chờ duyệt.
* Notebook chính thức tự dừng nếu một ĐX nó cần chưa ở trạng thái "Đã duyệt" trong SPEC §16.
* Sai lệch so với plan ghi vào [`DEVIATIONS.md`](DEVIATIONS.md). Câu hỏi chưa thống nhất ghi vào [`OPEN_QUESTIONS.md`](OPEN_QUESTIONS.md).

## Trạng thái (06/12/2026)

* **Đã có:**
  * bộ plan v4 và SPEC v4.0;
  * `src/kaggle_io.py` cùng test;
  * 17 notebook;
  * file requirements, chưa ghim phiên bản.
* **Chưa có:**
  * các module `src/` của từng giai đoạn;
  * thư mục `configs/` (từ khóa, encoder, LLM, prompt).
* Chưa notebook nào chạy chính thức trên Kaggle. Bước kế tiếp là GĐ1: viết `src/split_units.py` theo SPEC §4–§5, rồi chạy NB01.
