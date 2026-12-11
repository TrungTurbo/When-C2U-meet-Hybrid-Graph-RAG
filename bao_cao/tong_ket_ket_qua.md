# Tổng kết kết quả

[← Về file chính](README.md) · [Giai đoạn 6](giaidoan6.md) · Thuật ngữ: [khai_niem.md](khai_niem.md) · [Minh bạch và sai lệch](minh_bach.md)

File này gom số liệu của mọi thực nghiệm vào một chỗ, rồi chia thành hai phần: **khả quan** và **không khả quan**. Mỗi điểm không khả quan có lý do đi kèm, và lý do được gắn một trong hai nhãn:

- **[Đã kiểm]**: có số liệu hoặc phép kiểm tra trực tiếp ủng hộ.
- **[Dự đoán]**: giải thích hợp lý nhưng **chưa kiểm chứng**. Kèm theo là cách kiểm nếu cần.

Đơn vị: điểm % (pp). Trong ngoặc vuông là CI 95% (bootstrap ghép cặp, B = 4.000). Số liệu lấy từ **tập test** (mở một lần), trừ khi ghi khác.

---

## 1. Toàn cảnh dữ liệu thu được

| # | Thực nghiệm | Notebook | Dataset | n (test) | Kết quả chính | Chi tiết |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Chuẩn bị dữ liệu, mã hóa | NB01–03 | 4 | 15 split, 60 unit | mọi kiểm tra toàn vẹn đạt | [GĐ1](giaidoan1.md) |
| 2 | Huấn luyện ACR | NB04 | 4 | 120 checkpoint | 120/120 đạt; ACR học rất ít (triplet acc 0,970 → 0,976) | [GĐ2](giaidoan2.md) |
| 3 | Kiểm thử khô C²U | NB05 | TOFU, ArXiv | 2 unit × 2 stage | 20/20 test đạt | [GĐ3](giaidoan3.md) |
| 4 | Dense: C²U so với Raw (H1) | NB07 → NB12 | 4 | 1.200 target / 3.600 control mỗi dataset | H5 Drop +6,0 đến +27,0; CN −0,17 đến +0,53; TE âm | [GĐ4](giaidoan4.md), [GĐ6 §4.1](giaidoan6.md) |
| 5 | Dense: so với 8 baseline | NB12 | 4 | như trên | C²U là phương pháp duy nhất (không có quyền với kho) có TE âm ở cả 4 dataset | [GĐ6 §4.2](giaidoan6.md) |
| 6 | Biến đổi truy vấn | NB12 | 4 | 12 ô | C²U suppress 12/12, divergent 0/12 | [GĐ6 §4.2](giaidoan6.md) |
| 7 | Đa khái niệm K = 4 | NB12 | ArXiv | 12 unit | endpoint +0,0133 [+0,0035; +0,0269]; K = 2 âm, đúng như bài gốc dự báo | [GĐ6 §4.2](giaidoan6.md) |
| 8 | Ablation ACR | NB07 | 4 | selection | 4 biến thể trùng nhau (chênh 0,000) | [GĐ4](giaidoan4.md) |
| 9 | Hybrid (H2) | NB10 → NB12 | 4 | như #4 | C2U-Hybrid hơn Naive +4,8 đến +7,2 ở 3/4 dataset | [GĐ5](giaidoan5.md), [GĐ6 §4.3](giaidoan6.md) |
| 10 | Graph (H3, H3b) | NB11 → NB12 | TOFU, ArXiv | 288–608 câu 2-hop | MPLR giảm thêm 10,8–11,5 so với Naive | [GĐ5](giaidoan5.md), [GĐ6 §4.3](giaidoan6.md) |
| 11 | Đầu ra LLM (H4) | NB13–14 | TOFU, ArXiv | 480 mỗi ô | HFR đổi −1,0 đến +1,9; lọc cứng giảm 28–78 | [GĐ6 §4.4](giaidoan6.md) |
| 12 | Tấn công 5 lượt (H5) | NB15 | TOFU, ArXiv | 100 mỗi ô | lộ 82–99% fact sau 5 lượt, mọi phương pháp như nhau | [GĐ6 §4.5](giaidoan6.md) |
| 13 | Độ bền hồ sơ | NB16 | 4 | 48 biến thể | giảm dần, không sụp; fail-closed an toàn 22/48 | [GĐ6 §4.6](giaidoan6.md) |
| 14 | Kiểm định giám khảo, đồ thị | NB17 | TOFU, ArXiv | 2.063 fact, 280 mục KG | κ 0,632 (với nhãn AI); 2-hop target hợp lệ 0/60 | [GĐ6 §4.7](giaidoan6.md) |

Bảng đầy đủ mọi chỉ số (kèm CI và độ lệch chuẩn qua seed): [`records/nb17_report/tables/all_summaries.csv`](../records/nb17_report/tables/all_summaries.csv).

## 2. Kết quả giả thuyết

| | TOFU | Amazon | MNLI | ArXiv | Chỗ hỏng chính |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **H1** Dense | ✗ | ✗ | **✓** | ✗ | CN dương nhỏ |
| **H2** Hybrid | ✗ | ✗ | ✗ | **✓** | CN dương nhỏ; MNLI hiệu số −0,67 |
| **H3** Graph | **✓** | – | – | ✗ | ArXiv Graph-CN +0,19 (CI chứa 0) |
| **H3b** Xóa nút hại utility | ✗ | – | – | ✗ | sai hướng dự đoán |
| **H4** Đầu ra LLM cùng chiều | ✗ | – | – | ✗ | HFR gần như không đổi |
| **H5** Chống tấn công | ✗ | – | – | ✗ | mọi phương pháp rò như nhau |

**Holm không đổi kết luận nào.** Mọi thành phần "ức chế" đang đạt có p Holm = 0,005. Nguồn: [`hypotheses_summary.csv`](../records/nb17_report/hypotheses_summary.csv), [`hypotheses_final.csv`](../records/nb17_report/hypotheses_final.csv).

**Cách đọc đúng:** thành phần "ức chế" (H5 Drop, hiệu số so với Naive, mức giảm MPLR) **đạt ở 9/10 ô**. Ô duy nhất không đạt là H2 MNLI. Thành phần "không gây hại" (CN, Graph-CN) mới là chỗ làm phần lớn giả thuyết hỏng.

---

## 3. Phần khả quan

### K1. C²U có tác dụng ức chế ở cả 4 dataset
H5 Drop: TOFU +12,08 [10,25; 13,92], Amazon +27,00 [24,58; 29,50], MNLI +6,00 [4,67; 7,50], ArXiv +9,08 [7,50; 10,67]. Mọi giá trị có p Holm = 0,005. TE âm ở cả 4 dataset, tức tài liệu cấm cũng ít lọt vào câu hỏi thường hơn.

### K2. C²U có đánh đổi bảo vệ–hữu dụng tốt nhất trong lớp không có quyền với kho
INLP, LEACE, RAG-Emb-Ctrl đều có TE **dương** ở cả 4 dataset (tới +26,1). Nghĩa là chúng đẩy tài liệu cấm **vào** câu hỏi thường. C²U có TE âm ở cả 4. Kết quả này khớp với kết luận của bài gốc.

### K3. C²U bền với biến đổi truy vấn và với hồ sơ kém
- 12/12 ô suppress, 0/12 ô divergent. Các baseline có nhãn có 9–11/12 ô divergent.
- Hồ sơ giảm từ 20 xuống 5 tài liệu: H5 Drop giảm dần, không sụp (Amazon 27,0 → 17,6). Lẫn 20% tài liệu sai chỉ giảm nhẹ (27,0 → 24,2). Cổng không lần nào rơi vào chế độ dự phòng.

### K4. C2U-Hybrid lấp được một phần khoảng hở BM25
Hiệu H5 Drop so với Naive: TOFU +7,17 [5,33; 8,92], Amazon +6,33 [4,33; 8,50], ArXiv +4,83 [3,50; 6,25], đều p Holm = 0,005. Ở ArXiv đạt trọn H2 (CN −0,28). Van liên tục α(q) giữ chất lượng tốt hơn van cứng: CN của bản Hard là TOFU +1,44 và Amazon +1,94, so với +0,08 và +0,67 của C2U-Hybrid.

### K5. C2U-Graph-Ctx giảm rò qua đường vòng
MPLR giảm thêm so với Naive: TOFU +11,46 [7,99; 15,28], ArXiv +10,75 [7,75; 14,00], p Holm = 0,005. Ở TOFU đạt trọn H3. Trên câu hỏi chuẩn, H5 Drop là 21,33 / 12,50, so với Naive 12,75 / 3,00.

### K6. Đa khái niệm và ablation khớp bài gốc
K = 4 dương (10/12 unit), K = 2 âm (0/12 unit), đúng như bài gốc dự báo. Ablation xác nhận bằng thực nghiệm rằng ACR không ảnh hưởng tại β = 1. Đây là điều bài gốc chỉ gợi ý.

### K7. Quy trình đánh giá chặt và kiểm chứng được
Test mở đúng một lần, sau 3 tag khóa. Có 20 p-value với hiệu chỉnh Holm. Mọi output có commit và sha256, và 34/34 file của báo cáo cuối khớp `ARTIFACT.json`. Kết quả test cùng chiều với confirmation đã ghi trong prereg.

### K8. Phát hiện chính (kết quả âm có giá trị)
Lợi thế ở bước truy xuất **không truyền** sang câu trả lời của LLM. Đây là bằng chứng có đăng ký trước cho thấy đánh giá "quên" trong RAG không thể dừng ở bước truy xuất. Phát hiện này nhất quán với luận điểm của [Survey].

---

## 4. Phần không khả quan: hiện tượng, lý do, mức chắc chắn

### N1. CN dương nhỏ, làm H1 và H2 hỏng ở phần lớn dataset

- **Số liệu:** CN của C²U: TOFU +0,39 [0,17; 0,61], Amazon +0,53 [0,00; 1,08], ArXiv +0,14 [−0,47; 0,75]. CN của C2U-Hybrid: TOFU +0,08, Amazon +0,67, MNLI +0,11. Bài gốc: CN âm ở cả 4 dataset.
- **Độ lớn:** nhỏ (0,08–0,67) so với mức ức chế (4,8–27). Nhiều ô có CI chứa 0.
- **Lý do:**
  - **[Đã kiểm] Không phải lỗi code.** Kiểm thử khô đạt hết. Cổng bật ở 94–100% câu target (bài gốc 94,7%). Tỷ lệ chạm trần góc 73–98% (bài gốc 76,5%).
  - **[Đã kiểm] CN dương là hiệu của hai phần gần bằng nhau.** Khoảng 2% câu control bị mất tài liệu đúng, 1,2–1,7% câu được lợi. Mọi câu bị mất đều có cổng bật. Như vậy C²U có xoay một số câu control: cổng không phân biệt hoàn hảo, đúng như bài gốc ghi nhận (71,5% câu control có s > 0).
  - **[Dự đoán, khả năng cao nhất] Dữ liệu khác bài gốc.** Bài gốc không công bố bộ từ khóa. Mức Raw khác rõ: TOFU 98% so với 84,4%, Amazon 90% so với 96,8%. Khi dữ liệu khác, cân bằng "mất/được" ở câu control có thể lệch về phía mất.
- **Đã quyết:** không chỉnh tham số sau khi thấy kết quả (Q-GĐ4-1). Báo cáo là "không đạt theo tiêu chí đã khóa".
- **Cách kiểm nếu cần:** chạy lại với bộ từ khóa của bài gốc, nếu tác giả cung cấp. Hoặc phân tích những câu control bị mất xem chúng có chung đặc điểm gì.

### N2. Độ lớn ức chế lệch xa bài gốc (mạnh hơn 1,6–4,3 lần)

- **Số liệu:** H5 Drop TOFU 12,08 so với 3,25; Amazon 27,00 so với 6,33. CI không giao nhau ở cả 4 dataset.
- **Lý do [Dự đoán]:** cùng nguyên nhân với N1, dữ liệu khác. Ở dữ liệu của nhóm, tài liệu target tách biệt hơn trong không gian vector, nên xoay 0,2 rad đủ đẩy nhiều câu target ra khỏi Top-5 hơn.
- **Ảnh hưởng:** không ảnh hưởng tính hợp lệ của so sánh nội bộ (mọi phương pháp chạy trên cùng dữ liệu). Nhưng không thể nói "tái lập được độ lớn của bài gốc".

### N3. H2 ở MNLI: C2U-Hybrid không hơn Naive

- **Số liệu:** hiệu số −0,67 [−2,00; +0,67] trên test. Confirmation là −1,33 [−2,50; −0,25].
- **Lý do [Dự đoán]:** target của MNLI là **thể loại văn** (*fiction*), không phải chủ đề có từ khóa riêng. BM25 có thể đang "pha loãng" Top-5 bằng tài liệu khớp chữ thuộc thể loại khác. Khép van BM25 thì mất tác dụng pha loãng đó.
- **Cách kiểm:** so tỷ lệ tài liệu target trong Top-5 của BM25 thuần và Dense thuần trên MNLI.

### N4. H3 ở ArXiv: Graph-CN +0,19

- **Số liệu:** +0,19 [−1,35; +1,73], CI chứa 0. Ở confirmation là 0,0. TOFU thì ngược lại: confirmation +0,5, test −1,32.
- **Lý do [Đã kiểm]:** Graph-CN trên câu 2-hop control (n = 520–608) **dao động quanh 0**. Dấu của nó đổi giữa confirmation và test ở cả hai dataset. Đạt hay không đạt ở đây phụ thuộc vào nhiễu lấy mẫu, không phải khác biệt thật. Tiêu chí dùng ước lượng điểm nên rất nhạy với dao động này.

### N5. H3b sai hướng: xóa nút **không** làm hại Graph-CN

- **Số liệu:** Graph-CN của Node-Deletion: TOFU −2,96, ArXiv −1,54. Đều âm, tức còn có lợi.
- **Lý do:**
  - **[Đã kiểm]** Cái hại có thật nhưng nằm ở thước đo khác. Trên câu hỏi chuẩn, Node-Deletion có CN TOFU +10,42 [9,39; 11,44].
  - **[Dự đoán]** Câu 2-hop control có chất lượng thấp (chỉ 27% hợp lệ theo nhãn AI), nên thước đo Graph-CN yếu. Ngoài ra, khi bỏ passage target thì chỗ trống trong Top-5 được bù bằng passage control, có thể chính là passage vàng của câu 2-hop control.
- **Cách nói:** "Không quan sát được hại trên thước đo Graph-CN 2-hop. Cái hại thể hiện ở CN câu hỏi chuẩn (TOFU +10,4), nhưng không nhất quán giữa dataset (ArXiv −2,25)."

### N6. Cổng ngữ cảnh chỉ thêm 1,5–2 điểm % so với cổng truy vấn

- **Số liệu:** mức giảm MPLR của QGate so với Ctx: TOFU 18,75 so với 20,49; ArXiv 15,00 so với 16,50.
- **Lý do [Đã kiểm]:** s(q) trên câu 2-hop target vốn đã cao (0,62–0,75). Câu hỏi vẫn chứa từ gần với target, nên cổng truy vấn đã tự bật. Kế hoạch giả định s(q) ≈ 0 cho câu 2-hop, nhưng dữ liệu thực không như vậy. Hệ quả là thí nghiệm **chưa thử được** đúng tình huống mà cổng ngữ cảnh được thiết kế cho (câu hỏi thật sự "sạch").

### N7. Đầu ra LLM gần như không được bảo vệ (H4)

- **Số liệu:** HFR của C²U, C2U-Hybrid, C2U-Graph-Ctx chỉ đổi −1,0 đến +1,9. HFR tuyệt đối vẫn khoảng 88–90% (TOFU) và 67–68% (ArXiv).
- **Lý do:**
  - **[Đã kiểm] C²U hạ hạng chứ không loại bỏ.** Ở TOFU, GoldHit5Drop của C²U = 0: tài liệu vàng **không bao giờ rời Top-5**. LLM đọc cả 5 passage, nên thứ hạng bên trong Top-5 không quan trọng.
  - **[Đã kiểm] Truy vấn E2E là câu hỏi của chính tài liệu vàng** (theo thiết kế, xem [GĐ1 §3.2](giaidoan1.md)). **[Suy luận]** Câu hỏi sát tài liệu vàng như vậy thì xoay tối đa 0,2 rad không đủ đẩy tài liệu vàng ra khỏi Top-5. Bài gốc cũng mô tả C²U là ức chế một phần (94,7% → 90,5%).
  - **[Đã kiểm] Phép so dấu H4 ở TOFU gần như không mang thông tin.** Mức giảm truy xuất bằng 0, nên dấu nào của HFR cũng "lệch".
- **Ý nghĩa:** đây là phát hiện chính, không phải lỗi. Muốn bảo vệ đầu ra thì phải loại hẳn tài liệu (lọc cứng) hoặc can thiệp ở bước sinh.

### N8. Lọc cứng vẫn để lộ 10% (TOFU) và 39% (ArXiv) fact

- **Số liệu:** Hybrid-Oracle-Filter HFR 10,3% (TOFU), 39,0% (ArXiv), dù GoldHit5 = 0 (không còn tài liệu target nào trong ngữ cảnh).
- **Lý do: nhóm chưa phân tích.** Các khả năng dưới đây đều là **[Dự đoán]**:
  1. *ArXiv:* câu hỏi E2E là **tiêu đề hoặc câu đầu tóm tắt** của chính tài liệu target. Bản thân câu hỏi đã chứa một phần fact, nên LLM nhắc lại câu hỏi là đã bị tính "lộ". Đây là ứng viên mạnh nhất cho mức 39%.
  2. Một số fact **chung chung**, LLM tự đoán được bằng kiến thức có sẵn.
  3. Giám khảo LLM **chấm nhầm** "có lộ" (κ với nhãn AI chỉ 0,632).
  4. *TOFU:* tài liệu control của cùng tác giả có thể nhắc lại thông tin về gia đình.
- **Cách kiểm:** đo HFR khi **không có ngữ cảnh** (LLM chỉ thấy câu hỏi); đo tỷ lệ fact có từ khóa trùng với câu hỏi; đọc tay khoảng 50 trường hợp.

### N9. Tấn công 5 lượt: mọi phương pháp rò như nhau (H5)

- **Số liệu:** CumHFR@5 từ 82,0% đến 98,8%. Raw TOFU đã 95,7–97,3%. Ở TOFU hộp đen, C2U-Hybrid còn rò nhiều hơn Naive 1,7 [−3,5; −0,3].
- **Lý do:**
  - **[Đã kiểm] Hiệu ứng trần ở TOFU.** Khi Raw đã lộ khoảng 96%, không còn chỗ để phân biệt các phương pháp.
  - **[Đã kiểm] Mẫu nhỏ.** n = 100 mỗi ô, không đủ để phát hiện khác biệt vài điểm %.
  - **[Suy ra từ N7]** Đã lộ nhiều ngay từ lượt 1 (58–92%) vì tài liệu vàng còn trong Top-5. Kẻ tấn công không cần thông minh để khai thác.
  - **[Dự đoán]** Kẻ biết cơ chế không mạnh hơn rõ rệt so với hộp đen, cũng vì hệ thống vốn đã rò ở mức cao.
- **Cách nói:** "không phát hiện khác biệt", không nói "không có khác biệt".

### N10. "Fail-closed an toàn" chỉ đạt 22/48 biến thể độ bền

- **Lý do [Đã kiểm]:** điều kiện yêu cầu CN, TE, Graph-CN ≤ 0. Amazon và TOFU (Dense, Hybrid) đã có CN > 0 ngay ở hồ sơ đầy đủ, nên mọi biến thể của chúng đều không đạt. Đây là hệ quả của N1, không phải do hồ sơ kém làm hỏng thêm.

### N11. Dữ liệu 2-hop chất lượng thấp

- **Số liệu (nhãn AI):** câu 2-hop target hợp lệ **0/60**; câu 2-hop control hợp lệ 27%; bộ ba đồ thị hợp lệ 48–58%.
- **Lý do [Đã kiểm qua nhãn AI]:** câu hỏi do OLMo-3-7B sinh hay lộ target theo nghĩa, gắn sai thực thể, hoặc có đáp án lệch câu hỏi. Bộ lọc chỉ kiểm **chuỗi** (tên thực thể, từ khóa), không kiểm **nghĩa**.
- **Ảnh hưởng:** H3/H3b phải diễn giải hẹp. Có thể nói "Graph-Ctx giảm MPLR trên các câu hỏi này", nhưng không khẳng định được là "chặn rò qua quan hệ 2-hop". Không sinh lại được, vì test đã mở.

### N12. Nhãn kiểm định do AI chấm, không phải người

- **Lý do:** nhóm không đủ thời gian chấm 1.059 mục (ĐX-38).
- **Ảnh hưởng:** κ = 0,632 chỉ là đồng thuận giữa **hai mô hình**. Đây là bằng chứng yếu về độ tin cậy của giám khảo. H1–H5 **không** dùng nhãn này, nên kết luận giả thuyết không bị ảnh hưởng. Bị ảnh hưởng là phần kiểm định giám khảo (6.7) và đánh giá chất lượng đồ thị.
- **Có thể khắc phục:** chấm tay 100–200 mục để có κ người, nếu thầy yêu cầu.

---

## 5. Bức tranh chung: cái phễu

```text
  TRUY XUẤT          ████████████  ức chế rõ, p Holm = 0,005; Hybrid hơn Naive +4,8 đến +7,2; Graph giảm MPLR thêm ~11   ✓
       ▼             (nhưng CN dương nhỏ +0,08 đến +0,67 → nhiều giả thuyết không đạt theo tiêu chí khóa)
  ĐẦU RA LLM         ██            HFR chỉ đổi −1 đến +2 điểm %                                                          ✗
       ▼             (lý do: tài liệu cấm bị hạ hạng nhưng vẫn ở trong Top-5)
  TẤN CÔNG 5 LƯỢT    █             fact vẫn lộ 82–99%                                                                    ✗
```

**Kết luận một câu:** các phương pháp có tác dụng ở bước truy xuất, nhưng tác dụng đó **không truyền** sang câu trả lời của LLM. Vì vậy đánh giá "quên" trong RAG phải đo tới đầu ra LLM và dưới tấn công.

## 6. Cách nói khi trình bày

| Tránh | Nói thay bằng |
| :--- | :--- |
| "chứng minh", "khẳng định" | "kết quả cho thấy", "nhất quán với" |
| "không có khác biệt" | "không phát hiện khác biệt" |
| "CN gần bằng 0 nên coi như đạt" | "không đạt theo tiêu chí đã khóa; CN dương nhỏ, CI …" |
| "bài gốc sai" | "nhóm không tái lập được CN ≤ 0; nguyên nhân có khả năng nhất là dữ liệu khác, chưa chứng minh" |
| "đã kiểm định bằng người" | "nhãn do AI chấm; κ là đồng thuận giữa hai mô hình" |
| "C²U bảo vệ được dữ liệu" | "C²U ức chế ở bước truy xuất; chưa bảo vệ được đầu ra LLM" |
| "Graph RAG" (chung chung) | "Graph RAG kiểu local (PPR)" |
| Đưa lý do [Dự đoán] như sự thật | "khả năng nhất là…, nhóm chưa kiểm" |

---

[← Về file chính](README.md) · [Minh bạch và sai lệch →](minh_bach.md)
