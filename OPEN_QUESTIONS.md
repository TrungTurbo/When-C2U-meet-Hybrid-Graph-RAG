# Câu hỏi mở

Ghi mỗi câu một dòng, theo SPEC §0.2 quy tắc 3. Thống nhất xong thì sửa SPEC rồi đổi trạng thái thành "Đã chốt".

| Mã | Câu hỏi | Gợi ý | Trạng thái |
| :--- | :--- | :--- | :--- |
| Q-GĐ4-1 | Thử local trên output chính thức NB01/03/04: CN của C2U dương ở 3/4 dataset (confirmation: Amazon +0,97 pp CI [+0,36; +1,58], ArXiv +0,36, TOFU +0,22), cả hai ứng viên `query` và `doc` đều không khả thi → lock ghi `query`, `feasible: false` (ĐX-16). Tiêu chí GĐ4 "CN ≤ 0" không đạt. Chấp nhận và báo cáo, hay xử lý khác? | Giữ ĐX-16 như đã duyệt, ghi vào DEVIATIONS và báo cáo; không chỉnh tham số sau khi thấy kết quả | **Đã chốt** (08/12/2026): giữ ĐX-16, báo cáo thẳng; đã điều tra, không thấy lỗi code (DEVIATIONS) |
| Q-GĐ4-2 | Delta-Edit theo công thức ĐX-14 đổi truy vấn rất mạnh (H5 Drop ~83–99 pp, CN tới +33 pp), trái với "near-identity control" của bài báo. Giữ công thức ĐX-14 hay định nghĩa lại? | Nếu đổi thì phải là ĐX mới, duyệt trước khi chạy NB07 chính thức | **Đã chốt** (08/12/2026): ĐX-33; bản cũ chạy song song tên `Delta-Edit-v14`, báo cáo ở phụ lục |
| Q-GĐ4-3 | K=2 (đối chứng đa khái niệm) lấy hai khái niệm nào? Code đang lấy hai khái niệm đầu theo thứ tự `configs/arxiv_keywords.yaml` ("K = 2 is the prefix", Phụ lục bài báo) | Giữ prefix | **Đã chốt** (08/12/2026): hai khái niệm đầu theo thứ tự config |
