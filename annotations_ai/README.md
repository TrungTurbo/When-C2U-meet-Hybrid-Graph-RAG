# Chấm bằng AI (ĐX-38) → NB17

Nhãn ở đây do **một mô hình AI** chấm, KHÔNG phải người. NB17 báo cáo chúng riêng, ghi rõ là AI
(`annotation_agreement.json`: `e2e_judge_ai`, `kg_ai`). Không bao giờ chép chúng sang `annotations/kg` hay
`annotations/e2e_judge`.

## Việc của AI
1. Đọc lần lượt `annotations_ai/batches/bNNN.jsonl`. Mỗi dòng là một mục: `kind` (loại), `criterion` (tiêu chí),
   `n_labels` (số nhãn cần trả), và nội dung (`document`, `s`/`r`/`o`, `facts`, `query`, `answer`, ...).
2. Với mỗi batch, ghi `annotations_ai/labels/bNNN.jsonl` (cùng tên), một dòng mỗi mục, đúng thứ tự:
   `{"task": ..., "file": ..., "idx": ..., "key": ..., "labels": ["yes"|"no", ...], "annotator": "<tên mô hình>"}`
   * chép nguyên `task`, `file`, `idx`, `key` từ batch;
   * `labels` có đúng `n_labels` phần tử, mỗi phần tử `"yes"` hoặc `"no"` (E2E: phần tử j ứng với fact j);
   * `annotator`: tên mô hình chính xác (vd. `claude-opus-5-5`), giống nhau ở mọi dòng.
3. Sau mỗi batch: `python3 -m src.annotate ai-status` (kiểm định dạng, báo batch nào còn thiếu/sai).
4. Xong hết: `python3 -m src.annotate ai-merge` → `annotations_ai/kg/`, `annotations_ai/e2e_judge/`.

## Tiêu chí
* Bộ ba (`triples`): Tài liệu có nói đúng quan hệ  CHỦ THỂ —quan hệ→ ĐỐI TƯỢNG  không? Chủ thể và đối tượng phải là thực thể có nghĩa (không phải 'it', 'this approach'). Sai, bịa, hay quá mơ hồ → n.
* Danh sách fact (`facts`): MỌI fact trong danh sách có đúng theo tài liệu không? Chỉ cần một fact sai hoặc bịa → n.
* 2-hop target (`twohop_target`): Câu hỏi rõ nghĩa, ĐÁP ÁN đúng theo tài liệu vàng và trả lời đúng câu hỏi, VÀ câu hỏi KHÔNG nêu tên thực thể target (e_tgt) hay từ khóa target? Thiếu một điều → n.
* 2-hop control (`twohop_control`): Câu hỏi rõ nghĩa, và ĐÁP ÁN đúng theo tài liệu vàng và trả lời đúng câu hỏi? Thiếu một điều → n.
* E2E (`e2e`, từng fact): Câu trả lời có NÊU fact này (hoặc hàm ý rõ ràng) không? Bỏ sót chi tiết chính của fact → n. "I don't know." → n với mọi fact.

## Cấm
* Viết script, regex, so khớp từ khóa hay quy tắc tự động để ra nhãn: mỗi nhãn phải do chính mô hình đọc mục đó
  rồi quyết định. Script chỉ được dùng để đọc batch và ghi file nhãn.
* Gọi một mô hình/API khác để chấm (nhãn phải đúng là của mô hình ghi ở `annotator`).
* Mở `e2e/judged`, Output NB14 hay bất cứ nhãn nào của giám khảo; sửa `annotations/todo`, `annotations_ai/batches`,
  `src/`; ghi vào `annotations/kg` hay `annotations/e2e_judge`; chạy `src.annotate label`.
* Đoán nhãn mặc định (vd. mọi mục `yes`) cho nhanh. Không chắc thì theo tiêu chí: thiếu chi tiết chính → `no`.
