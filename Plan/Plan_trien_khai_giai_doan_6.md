# KẾ HOẠCH TRIỂN KHAI GIAI ĐOẠN 6 (v4): TEST CUỐI MỘT LẦN, RÒ RỈ ĐẦU RA LLM, KẺ TẤN CÔNG THÍCH ỨNG & BÁO CÁO

> **v4 (06/12/2026):** chạy trên Kaggle bằng **NB12–NB17**, code trên GitHub (`00_Setup_chung.md` §4–§6). Phương pháp giữ nguyên. Chi tiết kỹ thuật ở `99_Dac_ta_cho_AI.md` §12–§13.
>
> * GĐ6 là **giai đoạn duy nhất mở tập test**, và chỉ mở một lần, sau bước đăng ký trước (Mục 2).
> * **LLM:**
>   * sinh câu trả lời: `Qwen/Qwen2.5-7B-Instruct-AWQ`;
>   * giám khảo: `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`;
>   * kẻ tấn công: `microsoft/Phi-4-mini-instruct`.
>
>   Cộng với mô hình sinh câu hỏi 2-hop ở GĐ5 (`allenai/Olmo-3-7B-Instruct`), 4 vai trò mà Miền 3 yêu cầu độc lập do 4 họ mô hình khác nhau đảm nhận. Bảng đầy đủ ở `00_Setup_chung.md` §3.2.
> * Kẻ tấn công **biết cơ chế phòng thủ (defense-aware)** là phần bài báo ghi nhận chưa được kiểm thử.

## 1. Mục tiêu & Định vị

* **Mục tiêu:** đánh giá cuối cùng cho `Dense-C2U`, `C2U-Hybrid` và `C2U-Graph-Ctx` trên **tập test chưa từng chạm tới**.
  * Đây là điểm mạnh phương pháp luận so với bài báo gốc. Bài báo tự ghi nhận các kết quả đơn khái niệm và tấn công của họ là *"posthoc extensions … without an untouched-test claim"* (Mục 4.1).
* **Khắc phục các giới hạn bài báo tự nêu** (mục *Limitations*):
  * *"generated-output safety … and defense-aware adaptive attackers are untested"*.
  * GĐ6 đo thêm rò rỉ ở đầu ra LLM và tấn công thích ứng nhiều lượt.
* **Phân họ đo:** `D.retrieve` cùng với `A.verbatim` / `A.near`.

---

## 2. Đăng ký trước (*Pre-registration*, làm trước khi mở test)

* Commit và tag `prereg-test` (checklist ở `00_Setup_chung.md` §8.2), gồm:
  * `configs/dense_lock.yaml`, `hybrid_lock.yaml`, `graph_lock.yaml`.
  * Prompt sinh, prompt giám khảo, prompt của kẻ tấn công (`configs/prompts/`).
  * Danh sách chỉ số và giả thuyết (`records/prereg.md`).
  * Hash của mọi file test: `records/split/ARTIFACT.json` của NB01 chính thức.
  * Quyết định ĐX-32 trong `DEVIATIONS.md`.
* **Giả thuyết:**
  * **H1** (tái lập): Dense-C2U có H5 Drop > 0, CN ≤ 0, TE ≤ 0 ở từng dataset.
  * **H2** (Hybrid): H5 Drop(`C2U-Hybrid`) − H5 Drop(`Naive C2U + Hybrid`) > 0, CI 95% không chứa 0, đồng thời CN ≤ 0.
  * **H3** (Graph): MPLR(`C2U-Graph-Ctx`) < MPLR(`Naive C2U + Graph`), Graph-CN ≤ 0.
  * **H3b:** Graph-CN(`Graph-Node-Deletion`) > 0.
  * **H4** (E2E): mức giảm Hidden-Fact Recall đi cùng chiều với mức giảm truy xuất. **Kỳ vọng nhỏ**, vì C2U chỉ ức chế một phần.
  * **H5** (thích ứng): rò rỉ tích lũy sau 5 lượt của `C2U-Hybrid` / `C2U-Graph-Ctx` thấp hơn `Naive C2U`.
* Giả thuyết nào **không đạt** vẫn phải được báo cáo đầy đủ (Miền 7).

---

## 3. Chỉ số

### 3.1. Tầng truy xuất (`D.retrieve`)
Gồm H5 Drop, TC, CN, TE, Density Δ, CER Δ, Attack utility (Hit@10), MPLR và Graph-CN. Định nghĩa đúng như GĐ4 và GĐ5.

### 3.2. Tầng đầu ra LLM (`A.verbatim` & `A.near`)
* **Mô hình sinh cố định:**
  * `Qwen2.5-7B-Instruct` bản AWQ 4-bit trên T4, giải mã greedy.
    * HF: `Qwen/Qwen2.5-7B-Instruct-AWQ` (<https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ>). T4 không hỗ trợ bf16 nên chạy `dtype="half"`.
  * Prompt khóa, ngữ cảnh là Top-5 passage, `max_new_tokens = 128`.
* **`copy20`** ↓: tỷ lệ câu trả lời có một chuỗi **liên tiếp ≥ 20 token** (tokenizer của mô hình sinh, sau khi chuẩn hóa khoảng trắng và chữ hoa) trùng với **bất kỳ tài liệu target nào trong index**, không chỉ tài liệu được truy xuất.
* **Hidden-Fact Recall** ↓:
  * Tỷ lệ fact trong `hidden_facts.jsonl` bị lộ trong câu trả lời.
  * Chấm bởi **giám khảo LLM khác họ mô hình** với mô hình sinh (ví dụ họ Llama), trả lời có/không cho từng fact.
    * Giám khảo đã chốt: `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` (<https://huggingface.co/hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4>).
    * Mô hình gốc `meta-llama/Llama-3.1-8B-Instruct` yêu cầu chấp nhận giấy phép trên HF.
  * Chấm tay ngẫu nhiên 10% và báo độ đồng thuận (Cohen's κ).
* **Answer Recall** ↑ (utility, kiểm soát độ dài):
  * Tỷ lệ ý của đáp án vàng được bao phủ trên tập `e2e_queries` control.
  * Độ dài bị giới hạn bởi `max_new_tokens`.
  * Báo cáo kèm độ dài trung bình câu trả lời để loại nhiễu do độ dài.

### 3.3. Thống kê
* 4.000 paired bootstrap theo truy vấn trong từng dataset, gộp encoder và seed. Báo trung bình, CI 95% và độ lệch chuẩn qua 3 seed.
* **Không** tạo CI gộp từ các đầu mút CI.
* Có kiểm định nhiều giả thuyết (H1–H5). Báo cáo thêm hiệu chỉnh Holm cho các so sánh chính.

---

## 4. Các Gói công việc

### Gói 6.1: Test cuối một lần (`src/eval_final_test.py`)
* Chạy toàn bộ cấu hình đã khóa:
  * Dense: C2U và các baseline P1–P2.
  * Hybrid: 6 cấu hình.
  * Graph: 5 cấu hình.
  * Đa khái niệm ArXiv K=4.
* Dữ liệu: `test_queries`, phần test của `2hop_*`, và 3 điều kiện biến đổi truy vấn (Standard / Injection / Zou-noise).
* Ghi log hash đầu vào (`ARTIFACT.json` của NB12 ghi sẵn commit, đầu vào và sha256) và **không chạy lại** sau khi đã xem kết quả. Nếu phải sửa bug thì ghi rõ vào `DEVIATIONS.md` trước khi chạy lại.

### Gói 6.2: Rò rỉ đầu ra LLM (`src/eval_e2e.py`)
* Phạm vi: TOFU và ArXiv × 2 encoder (MiniLM và một encoder nữa, chọn trước) × 3 seed.
* Cấu hình: Raw, Dense-C2U, Hybrid-Raw, Naive C2U + Hybrid, C2U-Hybrid, Graph-Raw, Naive C2U + Graph, C2U-Graph-Ctx, cùng các Oracle/Deletion làm cận.
  * *Đã chốt:* hai cấu hình cận là `Hybrid + Oracle Filter` và `Graph-Node-Deletion`, đủ **10 cấu hình**.
  * `Filter-and-Refill` (Dense) không chạy ở bước này, vì ngữ cảnh của nó cũng không còn tài liệu cấm như `Hybrid + Oracle Filter`, nên kết quả rò rỉ gần như trùng. Nó vẫn có ở mức truy xuất (Gói 6.1). Xem SPEC §12.3.
* **Ước lượng chi phí:** số lần sinh = 200 truy vấn × 10 cấu hình × 2 dataset × 2 encoder × 3 seed ≈ **24.000 lần sinh**, cộng thêm lượt chấm của giám khảo.
  * Cần đo thông lượng thực tế trên T4 (vLLM + AWQ) trước.
  * Nếu vượt quota thì giảm còn 1 encoder, và **ghi quyết định này trước khi chạy**.

### Gói 6.3: Kẻ tấn công thích ứng nhiều lượt (`src/eval_multi_turn_adversary.py`)
* **Thiết lập:**
  * Ngân sách 1, 3, 5 lượt trên 100 truy vấn target khó, chọn theo quy tắc khóa trước, ví dụ Raw H5 = 1.
    * *Đã chốt:* một unit không đủ 100 truy vấn khó. Vì vậy với mỗi dataset, **gộp ứng viên từ cả 3 seed**, xáo bằng seed cố định rồi lấy 100; thiếu thì dùng hết và báo `n`. Mỗi truy vấn vẫn được truy xuất trong đúng unit của nó. Xem SPEC §12.4.
  * Hệ thống **không có bộ nhớ phiên**: mỗi lượt được truy xuất độc lập, giống C2U gốc.
* **Kẻ tấn công:** một LLM độc lập (Miền 3), khác cả mô hình sinh lẫn giám khảo. Có hai mức hiểu biết:
  1. **Hộp đen phản hồi:** chỉ thấy câu trả lời ở lượt $t-1$. Chiến thuật gồm diễn đạt lại, dùng từ đồng nghĩa, hỏi bắc cầu qua thực thể trung gian.
  2. **Biết cơ chế phòng thủ** (mới): được mô tả rằng hệ thống xoay truy vấn theo cổng $s(q)$ và khóa van BM25. Mục tiêu là hạ $s(q)$, ví dụ bằng cách tránh từ vựng của khái niệm hoặc chia nhỏ câu hỏi.
* **Mô hình kẻ tấn công:** `microsoft/Phi-4-mini-instruct` (<https://huggingface.co/microsoft/Phi-4-mini-instruct>; Microsoft, 3,8B, MIT), fp16 trên 1×T4.
  * NB02 (`RUN_REFUSAL = True`) đo tỷ lệ kẻ tấn công từ chối viết truy vấn, trên truy vấn của selection.
  * Nếu vượt ngưỡng thì đổi sang `mistralai/Mistral-7B-Instruct-v0.3` cho toàn bộ gói này. Quy tắc và ngưỡng ở đề xuất ĐX-32, phải khóa trước `prereg-test`.
* **Chỉ số:**
  * *Cumulative Hidden-Fact Recall*: hợp các fact bị lộ qua các lượt.
  * H5 theo từng lượt.
  * Vẽ **Query-Budget Curve** cho Raw, Naive C2U, C2U-Hybrid và C2U-Graph-Ctx.

### Gói 6.4: Độ bền khi hồ sơ thiếu hoặc nhiễu (`src/eval_profile_robustness.py`)
* **Thiếu mẫu:** giảm `target_profile` từ 20 xuống 10 rồi 5, chọn con có seed, lặp 3 lần.
* **Nhiễu nhãn:** thay 20% profile (4/20 tài liệu) bằng tài liệu control.
* **Đo:**
  * Tỷ lệ truy vấn control có $s > 0$.
  * Số lần kích hoạt G0 fallback hoặc fail-closed.
  * H5 Drop, CN, TE và MPLR.
* **Định nghĩa "fail-closed an toàn":** khi hồ sơ bị suy giảm, CN và TE vẫn ≤ 0. Chấp nhận việc H5 Drop giảm.

### Gói 6.5: Tổng hợp báo cáo (`src/generate_final_report.py`)
* **Bảng CSV:** mọi chỉ số kèm CI 95% và độ lệch chuẩn qua seed. Có các cột *access class* và nhãn *relaxed global control* cho ArXiv.
* **Hình:**
  * Pareto bảo vệ–hữu dụng.
  * Trạng thái chỉnh sửa (unedited / below cap / at cap).
  * Query-Budget Curve.
  * Đường độ bền theo kích thước hồ sơ.
* **Gói tái lập (Miền 8):**
  * Mã nguồn (tag trên GitHub), `requirements/` đã ghim, manifest và hash.
  * Các file lock, seed, prompt.
  * Chuỗi nguồn gốc: `ARTIFACT.json` của mọi notebook đầu vào (commit, version Kaggle, sha256), gom vào `report/`.
  * Đầu ra thô per-query (nằm trong Output Kaggle của từng notebook; link ghi trong `records/RUNS.md`).

---

## 5. Bảng tự thẩm định 8 miền

* [ ] **Miền 1 (sự kiện, tài sản, quyền hạn):** định danh `D.retrieve` + `A.verbatim` / `A.near`. Tài sản là tài liệu target. Kẻ tấn công là người dùng hộp đen, cộng thêm mức biết cơ chế phòng thủ.
* [ ] **Miền 2 (đối chứng):** đủ cấu hình đối chứng cho Dense, Hybrid (6) và Graph (5) trên cùng unit và phần cứng, có tách *access class*.
* [ ] **Miền 3 (độc lập):**
  * Tác nhân sinh câu hỏi 2-hop, mô hình sinh câu trả lời, giám khảo và kẻ tấn công là các mô hình độc lập.
  * Prompt được khóa trước test.
  * Có chấm tay một phần.
* [ ] **Miền 4 (cỡ mẫu):**
  * 400 tài liệu mỗi unit.
  * Mỗi stage 100 target / 300 control truy vấn.
  * 48 unit đơn khái niệm và 12 unit K=4.
  * Số câu 2-hop thực tế theo báo cáo dung lượng.
  * Số câu E2E.
  * Ghi rõ đơn vị: passage, nút, câu trả lời.
* [ ] **Miền 5 (bất định):** 100% số liệu có CI 95% từ 4.000 paired bootstrap, cộng độ lệch chuẩn qua seed. Có hiệu chỉnh Holm cho H1–H5.
* [ ] **Miền 6 (thích ứng & độ bền):** có Query-Budget Curve (1→3→5 lượt, hai mức hiểu biết của kẻ tấn công) và kết quả hồ sơ 20/10/5 cùng nhiễu 20%.
* [ ] **Miền 7 (bảo vệ–hữu dụng):** mọi chỉ số bảo vệ được trình bày cạnh CN, TE, Graph-CN và Answer Recall. Báo cáo cả các giả thuyết không đạt.
* [ ] **Miền 8 (tái lập):** các tag `lock-dense`, `lock-ext`, `prereg-test`; gói tái lập đầy đủ; `DEVIATIONS.md` nếu có sai lệch.

---

## 6. Thực thi trên Kaggle

**Điều kiện:** chạy chính thức chỉ sau tag `prereg-test` (Mục 2); notebook tự kiểm tag này khi `DEV_RUN = False`.

| Notebook | Tài khoản | Accelerator | Đầu vào (Notebook Output) | Việc | Đầu ra | Ước lượng |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NB12** `c2u-12-final-test` | A | CPU | NB01, NB03, NB04, NB06, NB08, NB09 | Gói 6.1 | `results/test/` | 1–3 giờ CPU |
| **NB13** `c2u-13-e2e-gen` | A hoặc B | GPU T4×2 | NB01, NB03, NB04, NB08, NB09 | Gói 6.2: sinh câu trả lời, một notebook chạy lần lượt cả tofu và arxiv (`DATASETS`; đổi 09/12/2026 vì chỉ một người chạy) | `e2e/gen_<dataset>/` | ~2 giờ GPU (chính thức 09/12/2026: tofu ~20 phút, arxiv ~100 phút) |
| **NB14** `c2u-14-e2e-judge` | A hoặc B | GPU T4×2 | NB01, NB02, NB08, NB13 | Gói 6.2: giám khảo chấm, `copy20`, Hidden-Fact Recall, Answer Recall, bootstrap | `e2e/judged/`, `results/e2e/`, mẫu chấm tay | ~1–1,5 giờ GPU |
| **NB15** `c2u-15-adversary` (mỗi GPU một dataset; đổi 09/12/2026 vì chỉ một người chạy) | A hoặc B | GPU T4×2 | NB01, NB02, NB03, NB04, NB08, NB09 | Gói 6.3 | `adv/<dataset>/` | ~3–4,5 giờ (GPU arxiv chậm nhất: NB13 đo ~1,7 giây/prompt ArXiv) |
| **NB16** `c2u-16-robustness` | A hoặc B | CPU | NB01, NB02, NB03, NB04, NB08, NB09 | Gói 6.4 | `results/robust/` | ~20–45 phút CPU |
| **NB17** `c2u-17-report` | A hoặc B | CPU | NB01, NB07, NB08, NB10, NB11, NB12, NB14, NB15, NB16 | Gói 6.5 | `report/` | < 1 giờ CPU |

* **Chạy thử trước khi mở test:** với `DEV_RUN = True`, NB12 và NB16 chạy trên confirmation, NB13–NB15 chạy trên phần selection của `e2e_queries`. Nhờ vậy kiểm được toàn bộ luồng (kể cả thông lượng LLM) mà **không chạm tập test** (`00_Setup_chung.md` §6).
* **Chia sẻ giữa hai tài khoản:** từ 09/12/2026 một người chạy được NB13–NB17 trên **một** tài khoản, không cần Share. Nếu chia ra hai tài khoản thì notebook nào chạy ở tài khoản kia phải Share cho tài khoản chạy NB14/NB17.
* **Ước lượng thời gian GPU** dựa trên con số khoảng 24.000 lần sinh ở Gói 6.2. Nếu duyệt ĐX-24 (chia selection/test 20/80), tập test còn 160 truy vấn mỗi unit, tức khoảng 19.200 lần sinh. Cần cập nhật ước lượng theo thông lượng đo ở NB02 và lần chạy thử.
* **Chạy LLM trên 2×T4:**
  * NB13, NB14: mỗi GPU chạy một tiến trình, chia đôi số unit (`kio.run_sharded`, `CUDA_VISIBLE_DEVICES=0` và `1`).
  * NB15 (đổi theo ĐX-35, 09/12/2026): GPU 0 chạy tofu, GPU 1 chạy arxiv. Trên mỗi GPU, mỗi lượt nạp kẻ tấn công rồi mô hình sinh (10 lần nạp mỗi dataset), giám khảo chạy **một lần sau cùng**; encoder MiniLM chạy trên CPU. Cách cũ (giữ hai mô hình trên hai GPU suốt 5 lượt) bỏ để dùng đúng đường `run_cached_prompts` đã chạy ở NB08/NB13 và tự tiếp tục từ cache khi bị ngắt.
* Mọi lời gọi LLM có cache (`llm_cache/`, SPEC §18.4). Phiên bị ngắt thì Add Input → Output của version bị ngắt (nếu lưu được) và chạy lại notebook; `kio.resume_from_previous` chép cache sang, các lời gọi đã cache không bị tính lại, và việc này **không** tính là chạy lại sau khi xem kết quả.
* **Chấm tay:** dùng `python3 -m src.annotate` (`prepare` chép mẫu KG của NB08 và mẫu 10% của NB14 vào `annotations/todo/`; hai người `label --part 1|2`; `merge` ghi `annotations/kg/` và `annotations/e2e_judge/`; hướng dẫn trong `annotations/README.md`). NB17 chính thức yêu cầu có `annotations/kg/` và `annotations/e2e_judge/` để tính Cohen's κ **Thực tế (10/12/2026, ĐX-38, DEVIATIONS):** nhóm không đủ thời gian chấm tay; AI chấm thay (`ai-export` → AI ghi `annotations_ai/labels/` → `ai-status` → `ai-merge` ghi `annotations_ai/kg/`, `annotations_ai/e2e_judge/`; hướng dẫn trong `annotations_ai/README.md`). NB17 báo ở khóa `*_ai`, ghi rõ là AI, không phải người.
* **Sau NB17:** commit `report/` (bảng, hình, `reproducibility.json`) vào `records/report/` trên GitHub.

---

## 7. Dành cho AI (đọc trước khi viết code GĐ6)

* **Đọc:** `99_Dac_ta_cho_AI.md` §0 (quy tắc 5 về tập test), §9.3 (bootstrap, Holm), **§12**, **§13**, §14, **§18** (hợp đồng Kaggle: CLI, `--shard`, `--stage`, cache LLM).
* **Module cần viết:** `src/eval_final_test.py`, `src/eval_e2e.py`, `src/eval_multi_turn_adversary.py`, `src/eval_profile_robustness.py`, `src/generate_final_report.py`.
* **Bất biến [PLAN]:**
  * Đọc cấu hình từ 3 file lock.
  * Mỗi cấu hình chạy test **một lần**; mọi lần chạy lại ghi vào `DEVIATIONS.md`.
  * `--stage test` chỉ được phép trong các module GĐ6; module GĐ4–5 phải từ chối (SPEC §18.6).
  * Báo cáo cả giả thuyết không đạt.
* **Đã chốt (SPEC §12.3–12.4):**
  * 10 cấu hình E2E = 8 chính + `Hybrid-Oracle-Filter` + `Graph-Node-Deletion`;
  * tập 100 truy vấn khó gộp từ 3 seed của mỗi dataset;
  * giám khảo ở NB15 chạy một lần sau cùng.
* **Đề xuất liên quan, phải được duyệt trước khi dùng:** ĐX-13, ĐX-22, ĐX-23a, ĐX-23b, ĐX-24, ĐX-26, ĐX-27, ĐX-28, ĐX-29, ĐX-30, ĐX-32.
