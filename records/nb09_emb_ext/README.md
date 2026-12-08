# records/nb09_emb_ext — bản lưu vết NB09 chính thức

Nguồn: `c2u-09-encode-ext` (tài khoản B, `minhchuh`), chạy chính thức (`dev_run = false`) ở commit `ecc764c`, 08/12/2026, khoảng 3 phút GPU. Đầu vào: NB01 và NB02 ở `b3fbfe7`, NB08 ở `ecc764c`. `split_fingerprint = d54f4382…` (khớp NB01).

- 24 file `cache_embeddings_ext/{tofu,arxiv}_seed{1,2,3}_{minilm,bge,e5,qwen3}.pt`, tổng 0,35 GB.
- Cả 2 shard kết thúc với mã 0. Không có lỗi.

`ARTIFACT.json` chép nguyên văn từ output NB09, gồm sha256 của từng file. Đây chỉ là bản sao để tra cứu: code **không** đọc thư mục này.
