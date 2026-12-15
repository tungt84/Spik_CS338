# Timeline thực nghiệm ev-CIVIL

Chạy `python experiments/run.py timeline` từ thư mục gốc. [Hướng dẫn pilot](pilots/README.md).

| Bước | Ngày | Code và lệnh | Câu hỏi | Kết quả hoặc quyết định |
|---|---|---|---|---|
| 01 | 12/12 | [`convergence`](pilots/01_convergence/) | Focal giúp hội tụ sớm hơn BCE? | BCE và Focal → BCE đều cần trung vị 1.280 bước. Chưa đạt mục tiêu giảm 20% số bước. |
| 02 | 13/12 | [`binary`](pilots/02_binary/) | Với Binary W60, phạt spike và chia bin theo event tác động thế nào? | Thử riêng và kết hợp. Nhánh kết hợp giảm firing 33,19% so với BCE trên validation. |
| 03 | 13/12 | [`lif2`](pilots/03_lif2/) | Spike, Retention và Density thay đổi theo cửa sổ 78, 85, 120 ms ra sao? | Pilot 1 seed × 4 epoch. Mỗi độ dài có BCE riêng vì nhãn trong cửa sổ có thể đổi. |
| 04 | 13/12 | [`leaky`](pilots/04_leaky/) | Bốn cấu hình của bước 02 hoạt động thế nào với Learnable Leaky W60? | Spike riêng giảm mAP. Kết hợp với chia bin theo event tăng mAP và giảm firing 27,80% so với BCE cùng encoder. |
