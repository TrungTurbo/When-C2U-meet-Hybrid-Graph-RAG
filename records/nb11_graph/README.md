# records/nb11_graph — bản lưu vết NB11 chính thức

Nguồn: `c2u-11-graph`, chạy chính thức (`dev_run = false`) ở commit `ec22024`. Bắt đầu 18:04 UTC ngày 08/12/2026 (01:04 ngày 09/12 giờ Việt Nam); khoảng 46 phút CPU. `tests/test_ppr.py`: 7 test đạt.

Đầu vào:
- NB01, NB02, NB03 ở `b3fbfe7`, NB04 ở `b55a775` (tài khoản A);
- NB08, NB09 ở `ecc764c` (tài khoản B).

`split_fingerprint = d54f4382…`, khớp NB01.

| File | Nội dung |
| :--- | :--- |
| `ARTIFACT.json` | nguyên văn từ output NB11: commit, đầu vào, sha256 các file |
| `graph_lock.yaml` | nguyên văn `results/graph/graph_lock.yaml`. Bản dùng cho GĐ6 là `configs/graph_lock.yaml` (giống hệt, sha256 `e2139027…`, xem ghi chú) |
| các file `.csv` còn lại | nguyên văn từ `results/graph/`, **trừ** `perquery_*.csv` (~16 MB, chỉ có trong output Kaggle) |

Ghi chú về lock: bản `configs/graph_lock.yaml` upload qua giao diện GitHub (`3f8a75a`) có thêm một dòng trống ở cuối, nên sha256 khác `ARTIFACT.json` dù nội dung giống hệt. Đã chép lại nguyên văn từ output để kiểm được hash.

**Kết quả**
- **Lock (Gói 5.3, ĐX-19):** λ = 0,5, `feasible: false`. Trên selection, không λ nào trong lưới [0,5; 1; 2; 4; 8] có đồng thời Graph-CN, CN và TE ≤ 0 ở cả TOFU và ArXiv: CN chuẩn của TOFU > 0 với mọi λ. Theo ĐX-19, không λ nào khả thi thì lấy λ = 0,5. Kết quả khớp bản chạy thử local ngày 08/12.
- **MPLR trên confirmation** (%, câu 2-hop target; thấp hơn là tốt hơn):

  | Phương pháp | TOFU (n = 100) | ArXiv (n = 136) |
  | :--- | ---: | ---: |
  | Graph-Raw | 92,0 | 89,7 |
  | Naive-C2U-Graph | 86,0 | 80,1 |
  | C2U-Graph-QGate | 70,0 | 64,7 |
  | C2U-Graph-Ctx | 68,0 [59; 77] | 63,2 [55,1; 71,3] |
  | Graph-Node-Deletion | 0,0 | 0,0 |

- **Graph-CN** (pp, câu 2-hop control, so với Graph-Raw):
  - C2U-Graph-Ctx: TOFU +0,5 [−1,0; +2,5], ArXiv 0,0 [−2,8; +3,3].
  - Graph-Node-Deletion: TOFU −1,0 [−3,0; +0,5], ArXiv −3,3 [−6,1; −1,1].
- **Truy vấn chuẩn, C2U-Graph-Ctx so với Graph-Raw:**
  - TOFU: H5 Drop +15,0; CN +0,47 [+0,22; +0,75]; TE −10,5.
  - ArXiv: H5 Drop +10,4; CN −0,33 [−1,00; +0,36]; TE −15,8.
  - Graph-Node-Deletion trên TOFU: CN +9,72, cùng cỡ với Filter-and-Refill trên Dense.
- **Đối chiếu tiêu chí GĐ5 §6** (giả thuyết, báo cáo trung thực):
  - (2) MPLR của C2U-Graph-Ctx thấp hơn Naive ở cả hai dataset, khoảng 18 pp mỗi bên. Graph-CN ≤ 0 đạt ở ArXiv (0,0); ở TOFU ước lượng là +0,5, CI chứa 0, nên **không đạt** theo ước lượng điểm.
  - Đã báo cáo C2U-Graph-QGate. Cổng ngữ cảnh chỉ thêm khoảng 1,5–2 pp so với QGate. Nguyên nhân có khả năng nhất: s(q) trên câu 2-hop target vốn đã cao (0,62–0,75), vì câu hỏi còn chứa từ liên quan tới target.
  - (3) Graph-CN của Node-Deletion âm hoặc chứa 0 trên câu 2-hop, tức là không thấy xóa nút làm giảm utility trên 2-hop. Nhưng CN chuẩn của TOFU là +9,72.
  - MPLR-entity (cột thêm ngoài SPEC §14) gần như không giảm với C2U-Graph-Ctx: TOFU 58 so với 58, ArXiv 56,6 so với 59,6.
- Tập 2-hop target của TOFU chỉ có 100 câu trên confirmation, nên CI rộng.

Đây chỉ là bản sao để tra cứu: code **không** đọc thư mục này.
