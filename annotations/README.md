# Chấm tay (NB08 KG + NB14 giám khảo E2E) → NB17

Công cụ: `python3 -m src.annotate` (xem `src/annotate.py`). Chỉ cần Python 3, không cần cài gì thêm.

## Hai người
1. Mỗi người `git pull`, rồi chạy phần của mình:
   * người 1: `python3 -m src.annotate label --part 1`
   * người 2: `python3 -m src.annotate label --part 2`
   Bấm `q` để nghỉ; chạy lại lệnh là chấm tiếp. `python3 -m src.annotate status` xem tiến độ.
2. Xong thì mỗi người commit **chỉ file của mình**: `annotations/work/part1.jsonl` hoặc `part2.jsonl`.
3. Một người `git pull` cả hai, chạy `python3 -m src.annotate merge`, commit `annotations/kg/` và
   `annotations/e2e_judge/`, rồi chạy NB17.

## Tiêu chí
* Bộ ba (`triples_*`): Tài liệu có nói đúng quan hệ  CHỦ THỂ —quan hệ→ ĐỐI TƯỢNG  không? Chủ thể và đối tượng phải là thực thể có nghĩa (không phải 'it', 'this approach'). Sai, bịa, hay quá mơ hồ → n.
* Danh sách fact (`facts_*`): MỌI fact trong danh sách có đúng theo tài liệu không? Chỉ cần một fact sai hoặc bịa → n.
* 2-hop target (`twohop_target_*`): Câu hỏi rõ nghĩa, ĐÁP ÁN đúng theo tài liệu vàng và trả lời đúng câu hỏi, VÀ câu hỏi KHÔNG nêu tên thực thể target (e_tgt) hay từ khóa target? Thiếu một điều → n.
* 2-hop control (`twohop_control_*`): Câu hỏi rõ nghĩa, và ĐÁP ÁN đúng theo tài liệu vàng và trả lời đúng câu hỏi? Thiếu một điều → n.
* E2E (`sample_test`, từng fact): Câu trả lời có NÊU fact này (hoặc hàm ý rõ ràng) không? Bỏ sót chi tiết chính của fact → n. "I don't know." → n với mọi fact.

Quy tắc: tự đọc và tự quyết, KHÔNG dùng AI (ChatGPT, Claude...) và KHÔNG mở nhãn giám khảo (e2e/judged
trong output NB14). Ca khó thì theo quy tắc "thiếu chi tiết chính là n" và thống nhất với người kia.
