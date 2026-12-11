# Minh bạch, sai lệch và dòng thời gian

[← Về file chính](README.md) · [Tổng kết kết quả](tong_ket_ket_qua.md) · Thuật ngữ: [khai_niem.md](khai_niem.md)

Câu hỏi khó nhất với một nghiên cứu thực nghiệm thường là: **"Có chỉnh số hoặc chọn kết quả cho đẹp không?"** File này trả lời câu hỏi đó bằng ba thứ: cơ chế chặn ngay từ thiết kế, dòng thời gian, và danh sách đầy đủ những chỗ làm khác kế hoạch.

Nguồn gốc: [`DEVIATIONS.md`](../DEVIATIONS.md), [`OPEN_QUESTIONS.md`](../OPEN_QUESTIONS.md), [`records/prereg.md`](../records/prereg.md), lịch sử git.

---

## 1. Cơ chế chống "chỉnh số" có sẵn trong thiết kế

| Cơ chế | Cách hoạt động | Kiểm chứng ở đâu |
| :--- | :--- | :--- |
| **Tập test khóa bằng code** | Module của GĐ2–GĐ5 gặp `stage = test` thì báo lỗi và dừng. Chỉ module NB12 (GĐ6) mở được test | `src/metrics.py` (`check_stage`), `tests/` |
| **Mở test một lần** | NB12 chỉ chạy ở commit có tag `lock-ext` và `prereg-test`. Log ghi thời điểm mở test (03:48:42 UTC, 09/12/2026). Không chạy lại | [`records/nb12_test/README.md`](../records/nb12_test/README.md) |
| **Khóa cấu hình trước khi đi tiếp** | Tham số chọn trên selection được ghi vào file khóa, gắn tag git. Giai đoạn sau chỉ đọc, không chọn lại | tag `lock-dense`, `lock-ext`; `configs/*_lock.yaml` |
| **Đăng ký trước** | Giả thuyết, tiêu chí đạt, cách tính p-value, họ Holm được khóa trước khi mở test, kèm sha256 của file khóa và prompt | [`records/prereg.md`](../records/prereg.md), tag `prereg-test` |
| **Quy tắc cho trường hợp xấu được duyệt trước** | Nếu không tham số nào thỏa ràng buộc thì dùng mức nhẹ tay nhất, không chọn "ít vi phạm nhất" (ĐX-16, ĐX-19) | SPEC §16 |
| **Mọi lựa chọn kỹ thuật phải duyệt trước** | Notebook chính thức tự dừng nếu một ĐX nó cần chưa "Đã duyệt" | `kaggle_io.require_approved` |
| **Truy vết từng con số** | Mỗi output có `ARTIFACT.json` (commit, đầu vào, sha256). Báo cáo cuối gom tất cả vào `reproducibility.json`; 34/34 file khớp sha256 | [`records/nb17_report/reproducibility.json`](../records/nb17_report/reproducibility.json) |
| **Báo cáo cả giả thuyết không đạt** | Nguyên tắc ghi từ kế hoạch (Miền 7) | [tong_ket_ket_qua.md](tong_ket_ket_qua.md) |

## 2. Dòng thời gian

**Điểm mấu chốt: mọi thay đổi phương pháp đều nằm bên trái mốc "mở test".**

```text
 06/12        07/12          08/12                                 09/12                                  10/12        11/12
   │            │              │                                     │                                      │            │
 Plan v4    GĐ1 xong       GĐ2, GĐ3 xong                        tag lock-ext, prereg-test              ĐX-38 (AI chấm)  bản nháp
 SPEC       NB01–03        đổi Delta-Edit (sau selection) ──┐   ──▶ MỞ TEST (NB12, 1 lần) ──▶ NB13–16   NB17 báo cáo    bài báo
            ĐX-32          NB07, tag lock-dense            │
                           NB08–NB11 (sang 09/12 giờ VN)   └── mọi thay đổi phương pháp đều ở đây (trước test)
```

| Ngày | Sự kiện | Commit / tag |
| :--- | :--- | :--- |
| 06/12/2026 | Bộ kế hoạch v4, SPEC v4.0, hạ tầng notebook | `1340e32`, `7b288a4` |
| 07/12 | NB01, NB02, NB03 chính thức. ĐX-32: Phi-4-mini từ chối 0/100, nên giữ | `b3fbfe7`, `99a1463` |
| 08/12 | NB04 (ACR) | `b55a775` |
| 08/12 | NB05 (kiểm thử khô): 20/20 đạt | `785188e` |
| 08/12 | NB06 (mã hóa biến đổi truy vấn) | `93f7734` |
| 08/12 | **Đổi Delta-Edit ĐX-14 → ĐX-33**, sau khi xem selection (chạy local), trước confirmation | – |
| 08/12 | NB07 chính thức; CN > 0 → Q-GĐ4-1: không chỉnh, báo cáo thẳng | `9f0cebb` |
| 08/12 | Tag `lock-dense` | `b44c274` |
| 08/12 | NB08, NB09 (đồ thị, dữ liệu E2E) | `ecc764c` |
| 08–09/12 | NB10 (Hybrid), NB11 (Graph) | `5553849`, `ec22024` |
| 09/12 | **Chốt prereg**; tag `lock-ext` và `prereg-test` | `0678aff` |
| 09/12, 03:48 UTC | **Mở tập test** (NB12), một lần | `9113f97` |
| 09/12 | Chốt ĐX-34–37 (chi tiết vận hành NB14–NB17), trước khi chạy các notebook đó | `69058ea` |
| 09/12 | NB13 (sinh), NB14 (chấm), NB15 (tấn công), NB16 (độ bền) | `e252fbd`, `919418a`, `cd6b417` |
| 10/12 | **ĐX-38: AI chấm thay người**, trước khi xem bất kỳ κ nào | `9301e7b`, `1e6b8c3` |
| 10/12 | NB17 (báo cáo cuối) | `1e6b8c3` |
| 11/12 | Bản nháp bài báo (EN, VI), checklist trình bày | `8814b3f` … |

## 3. Các sai lệch so với kế hoạch

Bảng này viết lại [`DEVIATIONS.md`](../DEVIATIONS.md) bằng lời thường. Cột "Có lợi cho ai" cho biết sai lệch nghiêng kết quả về phía nào.

| # | Sai lệch | Vì sao | Lúc nào | Có lợi cho ai | Đã xử lý |
| :--- | :--- | :--- | :--- | :--- | :--- |
| D1 | **Chuỗi Injection và hậu tố Zou-noise** không phải chuỗi bài gốc dùng | Bài gốc không công bố hai chuỗi này | trước khi chạy NB06 | trung tính | chuỗi khóa trong `configs/transforms.yaml` kèm nguồn; chỉ so với bài gốc ở **mức dấu** |
| D2 | **Đổi công thức Delta-Edit** (ĐX-14 → ĐX-33) | Công thức đầu tiên đổi câu hỏi quá mạnh (H5 Drop 83–98 điểm %), trái mô tả "near-identity" của bài gốc | **sau khi xem selection**, trước confirmation, test vẫn khóa | **có lợi cho C²U** (baseline yếu đi) | báo cáo **cả hai bản**, ghi rõ trình tự; C²U và file khóa không đổi |
| D3 | **Tiêu chí CN ≤ 0 của GĐ4 không đạt** | Dữ liệu khác bài gốc (có khả năng nhất); không thấy lỗi code | sau NB07 | bất lợi cho nhóm | giữ quy tắc đã duyệt, **không chỉnh tham số**, báo cáo thẳng |
| D4 | **Thêm ĐX-34–37** (chi tiết vận hành NB14–NB17); NB15 nạp lại mô hình mỗi lượt | Kế hoạch chưa nói chi tiết vận hành | sau tag `prereg-test`, **trước** khi chạy NB14–NB16 | trung tính | giả thuyết và họ Holm không đổi; cách nạp mô hình không đổi kết quả (greedy, có cache) |
| D5 | **Không chấm tay; AI chấm thay** (ĐX-38) | Không đủ thời gian cho 1.059 mục | trước khi xem nhãn giám khảo hay bất kỳ κ nào | bất lợi về độ tin cậy | nhãn AI để riêng, ghi rõ "không phải người"; H1–H5 không dùng nhãn này |

## 4. Những quyết định dễ bị nghi ngờ, và câu trả lời

| Quyết định | Câu hỏi có thể gặp | Trả lời ngắn |
| :--- | :--- | :--- |
| Đổi Delta-Edit sau khi xem selection | "Có phải chỉnh baseline cho C²U thắng?" | Lý do đổi là bản cũ trái mô tả "near-identity" của bài gốc, chứ không phải để C²U thắng. Việc đổi diễn ra trước confirmation và test. Bản mới làm baseline yếu đi, tức **có lợi cho C²U**. Nhóm nói thẳng điều này, và chính vì vậy **báo cáo cả hai bản** kèm trình tự đổi, để người đọc tự so. Xem [GĐ4 §6.1](giaidoan4.md) |
| Prereg chốt sau khi xem confirmation | "Có chọn giả thuyết cho khớp số không?" | H1–H5 lấy nguyên văn kế hoạch viết từ trước. Prereg chỉ thêm cách đo, và §6 của prereg ghi rõ những gì đã biết lúc đó, kể cả "H1 khả năng cao không đạt". Nhóm chọn các tiêu chí **chặt hơn** (dùng CI cho H3, H5 phải đạt ở cả hai mức) |
| `feasible: false` ở cả 3 file khóa | "Không đạt ràng buộc mà vẫn đi tiếp?" | Quy tắc cho trường hợp này được duyệt trước khi chạy (ĐX-16, ĐX-19). Nhóm ghi `feasible: false` vào file và báo cáo |
| Dùng nhãn AI | "Nhãn này có tin được không?" | Đây là hạn chế, đã nói rõ. κ = 0,632 chỉ là đồng thuận giữa hai mô hình. Giả thuyết không phụ thuộc nhãn này. Có thể chấm tay mẫu nhỏ nếu thầy yêu cầu |
| Không chạy lại sau khi thấy kết quả kém | "Sao không sửa rồi chạy lại?" | Chạy lại sau khi xem test là phá giá trị của prereg. Mọi sửa lỗi đều làm **trước** khi mở test |

## 5. Sự cố vận hành (không ảnh hưởng kết quả)

Ghi lại để đầy đủ. Không sự cố nào chạm tới tập test hay làm đổi số liệu chính thức.

| Notebook | Sự cố | Xử lý |
| :--- | :--- | :--- |
| NB01 | Một lần chạy nhầm ở chế độ thử | Bỏ output đó. Đổi mặc định mọi notebook sang chạy chính thức |
| NB02 | Lần đầu dừng vì chưa tích Secret `HF_TOKEN`. Số đo tốc độ LLM gộp cả thời gian nạp mô hình | Chạy lại. Số tốc độ được đánh dấu "không dùng được", không dùng ở đâu |
| NB04 | 5/60 unit ArXiv lệch 5,8·10⁻² val loss giữa Kaggle và máy local, do khác loại CPU | Chỉ dùng checkpoint của Kaggle. ACR không ảnh hưởng tới q′ (GĐ4 ablation) |
| NB05 | Lần đầu dừng vì code GĐ3 chưa có trên `main` | Đẩy code, chạy lại |
| NB10 | Lần 1 dừng vì tag `lock-dense` chưa push. Lần 2 thiếu tham số `--out` nên CSV nằm ngoài output (file khóa giống từng byte lần 3) | Sửa, thêm test, chạy lần 3 chính thức |
| NB11 | `graph_lock.yaml` upload qua web thừa một dòng trống, nên sha256 khác | Chép lại nguyên văn từ output |

## 6. Những gì chưa làm hoặc chưa kiểm (nói trước)

| Mục | Trạng thái |
| :--- | :--- |
| Chấm tay bởi người (κ người–giám khảo, độ chính xác đồ thị) | chưa làm; thay bằng nhãn AI (ĐX-38) |
| Nguyên nhân CN dương | mới loại trừ lỗi code; nguyên nhân dữ liệu là "có khả năng nhất", **chưa chứng minh** |
| Vì sao lọc cứng vẫn để lộ 10% / 39% fact | **chưa phân tích**; có các giả thuyết ở [tong_ket_ket_qua.md N8](tong_ket_ket_qua.md) |
| CI của hiệu số Hybrid trên confirmation (`criterion1.py`) | chưa chạy; đã có CI đầy đủ trên test cho đúng phép so này |
| PISCES, DARE-GRL, CURE | không chạy lại (bài gốc tự gọi là bản phỏng theo nội bộ) |
| Graph RAG kiểu global; IMDB; đo khả năng nhận diện lại nguồn | ngoài phạm vi, đã ghi trong Limitations |

## 7. Về cách viết code

Bài gốc không công bố mã nguồn, nên toàn bộ code được viết mới theo bài báo và bộ kế hoạch. Code được viết với trợ lý AI, theo đặc tả kỹ thuật chi tiết [`Plan/99_Dac_ta_cho_AI.md`](../Plan/99_Dac_ta_cho_AI.md). Đặc tả phân biệt rõ phần lấy từ bài báo (`[PLAN]`), phần nhóm đã chốt (`[CHỐT]`) và phần chờ duyệt (`[ĐX]`). Mọi đoạn code được kiểm bằng 193 hàm test tự động, bằng kiểm thử khô trên dữ liệu thật (NB05), và bằng đối chiếu giữa bản chạy local với bản chạy Kaggle chính thức.

---

[← Về file chính](README.md) · [Tổng kết kết quả](tong_ket_ket_qua.md)
