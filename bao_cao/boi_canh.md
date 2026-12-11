# Bối cảnh và mục tiêu

[← Về file chính](README.md) · Thuật ngữ: [khai_niem.md](khai_niem.md)

Nên đọc file này trước các file giai đoạn: nó giải thích bài toán, phương pháp gốc và lý do dự án tồn tại.

---

## 1. Bài toán: "quên" một khái niệm trong hệ RAG

**RAG** (*Retrieval-Augmented Generation*) gồm hai bước. Bộ truy xuất tìm vài tài liệu liên quan nhất (ở dự án này là 5 tài liệu, gọi là Top-5) trong kho. Sau đó LLM đọc các tài liệu đó và trả lời.

Có lúc hệ thống phải **ngừng cung cấp thông tin về một chủ đề**, gọi là khái niệm *target*. Ví dụ: một người yêu cầu gỡ thông tin về gia đình mình (quyền được quên), hoặc một nhóm tài liệu nhạy cảm phải ngừng phục vụ. Trong lúc đó, mọi câu hỏi khác, gọi là *control*, vẫn phải được trả lời tốt như cũ.

Ràng buộc của bài toán (giữ nguyên theo bài gốc):

- **Không huấn luyện lại encoder**, vì tốn kém và không làm được mỗi lần có yêu cầu gỡ.
- **Không đánh chỉ mục lại kho**, không xóa tài liệu, không xóa nút đồ thị. Can thiệp chỉ diễn ra **theo từng câu hỏi, lúc chạy**.
- Phương pháp **không được biết trước** câu hỏi nào là target. Nhãn target/control chỉ dùng để chấm điểm.

## 2. Phương pháp gốc: C²U

**C²U** (*Compositional Concept Unlearning in RAG*, arXiv:2610.29223, gọi tắt là **[C2U]**) chèn một toán tử nhẹ giữa encoder và bước truy xuất:

1. Từ 20 tài liệu mẫu của chủ đề cấm (gọi là **hồ sơ**, *profile*), tính ra một **hướng** trong không gian vector. Đi theo hướng này thì câu hỏi rời xa chủ đề cấm.
2. Với mỗi câu hỏi, một **cổng s(q)** từ 0 đến 1 ước lượng mức câu hỏi chạm vào chủ đề cấm.
3. Nếu cổng bật, vector câu hỏi được **xoay** theo hướng đó, tối đa 0,2 rad (khoảng 11°). Góc nhỏ như vậy để câu hỏi không bị đổi nghĩa.
4. Nếu cổng tắt, câu hỏi được giữ nguyên **từng bit**.

Ví von: thủ thư (bộ truy xuất) nhận phiếu yêu cầu. C²U sửa nhẹ phiếu để thủ thư không lấy sách cấm. Sách không bị đốt, kệ không bị xếp lại.

**Kết quả của bài gốc:** C²U ức chế **một phần**. Tỷ lệ câu hỏi target còn tìm thấy tài liệu cấm trong Top-5 giảm từ khoảng 94,7% xuống 90,5% (gộp các dataset, Mục 4.2 của bài). Câu hỏi control không bị hại: CN âm ở mọi dataset.

## 3. Khoảng trống mà dự án nhắm tới

| # | Khoảng trống của [C2U] | Vì sao quan trọng | Dự án làm gì |
| :--- | :--- | :--- | :--- |
| 1 | Chỉ thử trên **Dense RAG** | Hệ thực tế hay dùng **Hybrid** (thêm BM25 tìm theo từ khóa) hoặc **Graph RAG**. Xoay vector không lừa được BM25, vì BM25 so từng chữ. Đồ thị thì có thể dẫn tới tài liệu cấm qua **đường vòng** | Đề xuất **C2U-Hybrid** và **C2U-Graph-Ctx** (GĐ5) |
| 2 | Chỉ đo ở **bước truy xuất** | Người dùng chỉ thấy câu trả lời của LLM. Tài liệu cấm bị đẩy xuống hạng thấp hơn chưa chắc làm câu trả lời bớt lộ | Đo **Hidden-Fact Recall** và **copy20** ở đầu ra LLM (GĐ6) |
| 3 | Bài gốc tự nhận chưa kiểm **kẻ tấn công biết cơ chế** và chưa có tập test "chưa từng chạm" (*"posthoc extensions … without an untouched-test claim"*, Mục 4.1; Limitations) | Đánh giá có thể lạc quan quá mức | **Tấn công 5 lượt** ở hai mức hiểu biết; **đăng ký trước** giả thuyết, **mở test đúng một lần** (GĐ6) |

Phép đo ở đầu ra LLM (copy20, Hidden-Fact Recall) và tấn công nhiều lượt lấy ý từ bài khảo sát *Protection Is Not One Event: A Survey of RAG Protection Research by Measured Endpoint* (arXiv:2610.30193, gọi tắt là **[Survey]**). Nhóm đã đọc bài này trước khi chốt phép đo, nên bài báo của nhóm ghi "Following [Survey]".

## 4. Mục tiêu của dự án

1. **Tái lập C²U trên Dense RAG**: 4 dataset × 4 encoder × 3 seed, so với các baseline của bài gốc.
2. **Mở rộng sang Hybrid RAG và Graph RAG** (kiểu local, dùng PageRank cá nhân hóa).
3. **Đánh giá cuối một lần trên tập test chưa từng chạm tới**, sau khi đã đăng ký trước giả thuyết. Đo cả đầu ra LLM và tấn công nhiều lượt.

## 5. Giả thuyết đăng ký trước

Các giả thuyết dưới đây được viết trong kế hoạch từ trước khi có số liệu. Cách đo cụ thể được khóa ngày 09/12/2026, trước khi mở test ([`records/prereg.md`](../records/prereg.md)).

| Mã | Nói bằng lời thường | Đạt khi |
| :--- | :--- | :--- |
| **H1** | C²U trên Dense làm giảm tài liệu cấm mà không làm hại câu hỏi thường | H5 Drop > 0, CN ≤ 0, TE ≤ 0 ở từng dataset |
| **H2** | Trên Hybrid, cách của nhóm giảm tài liệu cấm nhiều hơn cách ghép thẳng | CI 95% dưới của hiệu số > 0, và CN ≤ 0 |
| **H3** | Trên Graph, cách của nhóm giảm rò qua đường vòng nhiều hơn cách ghép thẳng | CI 95% dưới của hiệu số MPLR > 0, và Graph-CN ≤ 0 |
| **H3b** | Xóa hẳn nút tài liệu cấm khỏi đồ thị sẽ làm hại câu hỏi thường | Graph-CN của Node-Deletion > 0 |
| **H4** | Đầu ra LLM bớt lộ cùng chiều với mức giảm ở truy xuất | Dấu của hai mức giảm trùng nhau ở mọi (phương pháp, dataset) |
| **H5** | Sau 5 lượt tấn công, cách của nhóm rò ít hơn cách ghép thẳng | CI 95% dưới > 0 ở **cả hai** mức hiểu biết của kẻ tấn công |

Giải thích chi tiết từng chỉ số: [khai_niem.md](khai_niem.md#chiso).

## 6. Quy mô và tài nguyên

| Hạng mục | Giá trị |
| :--- | :--- |
| Dataset | TOFU (target: chủ đề *Family*), Amazon (target: review tích cực, nhãn sentiment = 1), MNLI (target: thể loại *fiction*), ArXiv (target: *System Attacks* trong `cs.CR`) |
| Seed | 3 cách chia độc lập cho mỗi dataset |
| Encoder (đóng băng) | all-MiniLM-L6-v2, bge-base-en-v1.5, e5-base-v2, Qwen3-Embedding-0.6B |
| Unit | 48 unit đơn khái niệm + 12 unit ArXiv đa khái niệm (K = 4) = 60 unit |
| Mỗi unit | kho 400 tài liệu (100 target, 300 control); mỗi tập selection, confirmation, test gồm 100 câu hỏi target + 300 câu hỏi control |
| LLM (4 vai trò, 4 họ khác nhau để các vai trò độc lập) | sinh câu trả lời: Qwen2.5-7B-Instruct-AWQ · sinh câu hỏi 2-hop: OLMo-3-7B-Instruct · giám khảo: Llama-3.1-8B-Instruct-AWQ · kẻ tấn công: Phi-4-mini-instruct |
| Hạ tầng | GitHub chứa code, cấu hình, file khóa. Kaggle (2 tài khoản, GPU T4×2) chạy mọi thí nghiệm. Không chạy thí nghiệm chính thức trên máy cá nhân |

## 7. Nguyên tắc làm việc (để kết quả đáng tin)

- **Tách ba tập dữ liệu:** *selection* dùng để chọn tham số, *confirmation* để xác nhận, *test* chỉ mở **một lần** ở cuối. GĐ2–GĐ5 bị code chặn, không đọc được test.
- **Khóa cấu hình bằng git tag** (`lock-dense`, `lock-ext`) trước khi sang bước sau. Giả thuyết được **đăng ký trước** (tag `prereg-test`) rồi mới mở test.
- **Mỗi output có `ARTIFACT.json`** ghi commit, đầu vào và sha256 từng file. Nhờ vậy mọi con số đều lần lại được nguồn gốc.
- **Mọi chỗ làm khác kế hoạch đều ghi vào [`DEVIATIONS.md`](../DEVIATIONS.md)**. Mọi lựa chọn mà kế hoạch không quy định đều thành một **đề xuất ĐX-xx**, phải được duyệt trước khi dùng. Notebook tự dừng nếu một ĐX nó cần chưa được duyệt.
- **Giả thuyết không đạt vẫn báo cáo đầy đủ.**

Chi tiết: [minh_bach.md](minh_bach.md).

---

[← Về file chính](README.md) · [Giai đoạn 1 →](giaidoan1.md)
