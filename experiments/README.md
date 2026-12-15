# Timeline thực nghiệm ev-CIVIL

Chạy `python experiments/run.py timeline` từ thư mục gốc. [Hướng dẫn pilot](pilots/README.md).

| Bước | Ngày | Code và lệnh | Câu hỏi | Kết quả hoặc quyết định |
|---|---|---|---|---|
| 01 | 12/12 | [`convergence`](pilots/01_convergence/) | Focal giúp hội tụ sớm hơn BCE? | BCE và Focal → BCE đều cần trung vị 1.280 bước. Chưa đạt mục tiêu giảm 20% số bước. |
| 02 | 13/12 | [`binary`](pilots/02_binary/) | Với Binary W60, phạt spike và chia bin theo event tác động thế nào? | Thử riêng và kết hợp. Nhánh kết hợp giảm firing 33,19% so với BCE trên validation. |
| 03 | 13/12 | [`lif2`](pilots/03_lif2/) | Spike, Retention và Density thay đổi theo cửa sổ 78, 85, 120 ms ra sao? | Pilot 1 seed × 4 epoch. Mỗi độ dài có BCE riêng vì nhãn trong cửa sổ có thể đổi. |
| 04 | 13/12 | [`leaky`](pilots/04_leaky/) | Bốn cấu hình của bước 02 hoạt động thế nào với Learnable Leaky W60? | Spike riêng giảm mAP. Kết hợp với chia bin theo event tăng mAP và giảm firing 27,80% so với BCE cùng encoder. |
| 05 | 14/12 | [`phase1`](1_losses/) | Khi cố định encoder E00, từng loss mang lại gì? | So B/S/R/D. Chọn SR để thăm dò thêm trên validation. Lưu `selection.json`. |

## 05 · Phase 1 · So sánh loss với Fixed E00

Dữ liệu gốc được giữ ngoài Git. Môi trường local đã thử dùng Python 3.13.18, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, spikingjelly 0.0.0.0.12, pycocotools 2.0.11, h5py 3.16.0, NumPy 2.5.4 và filelock trên RTX 5060 Ti. Dùng bản PyTorch và torchvision tương thích với GPU của máy chạy.

### Chạy local

Đặt đúng một thư mục `Field_dataset` và một `Laboratory_dataset` dưới `data`. Dùng cây thư mục gốc gồm các cặp `*_label.npy` và `*_events.h5`. Khi tạo protocol mới cần lịch sử manifest trong `pilot_runs/notebook-train` để loại trừ các recording cũ. Chạy preflight trên máy có đủ lịch sử trước khi chuyển gói. Tệp tùy chọn `recording_sessions.json` ánh xạ đường dẫn nhãn sang phiên thu nếu có bằng chứng gốc.

```powershell
$python = '.\.venv-pilot\Scripts\python.exe'
$entry = 'experiments/run.py'
$out = 'pilot_runs/loss-comparison-w60/e00-new-01'
$smoke = 'pilot_runs/loss-comparison-w60/smoke-new-01'
& $python -B -u $entry phase1 preflight --data data --history pilot_runs --output $out
& $python -B -u $entry phase1 smoke --data data --output $smoke
& $python -B -u experiments/run.py verify_loss_comparison --smoke $smoke --output $out
& $python -B -u experiments/run.py verify_loss_scoring
& $python -B -u $entry phase1 train --output $out
& $python -B -u $entry phase1 evaluate --data data --output $out
& $python -B -u $entry phase1 report --output $out
& $python -B -u $entry phase1 pack --output $out --archive pilot_runs/e00-backup-01.zip
```

Chạy lần lượt và dừng nếu một lệnh báo lỗi. Kiểm tra đối chiếu `verify_loss_comparison.py --output` dùng thêm runner lịch sử trên máy gốc. Smoke rút gọn chạy 3 epoch với 8 cửa sổ train, 4 validation và 4 cập nhật warm-up. Luôn tách đường dẫn smoke. Lượt chính dùng 3 seed × 4 nhánh × 8 epoch, cố định E00 và cùng 512 bước BCE đầu. Quyết định kết hợp chỉ dùng validation epoch 8. Các nhánh S, R, D lần lượt phạt spike, điều chỉnh objectness dương theo retention và theo mật độ event.

Lệnh train đọc latest.pth của từng nhánh và tự phục hồi ở ranh giới epoch. Có thể thử dừng bằng `--stop-after-epoch 1` hoặc `2`. Dùng lại chính lệnh train khi chưa có selection.json. Sau khi khóa lựa chọn, chỉ tiếp tục evaluate còn thiếu hoặc chạy lại report từ bằng chứng đã lưu. Đổi dữ liệu, nguồn hoặc tham số cần thư mục mới. Tệp `results.json` chứa số liệu đầy đủ và `report.md` chứa bảng đọc nhanh. Lệnh report kiểm lại hash, COCO, 5.000 mẫu bootstrap và các liên kết. Giữ nguyên các tệp trong thư mục chạy.

- `field_independent` cần đủ 16 recording mới mỗi lớp và chứng minh được tính độc lập.
- `field_reused` dùng lại 32 recording Field cũ đã tách train/validation, chỉ mô tả pilot.
- `validation_only` thiếu tập Field đủ điều kiện, chỉ báo pilot trên validation.

### Kaggle dự phòng

Giữa các lần chạy dùng lệnh pack với tên ZIP mới. Gói chứa source, cache E00, manifest, thống kê, checkpoint đã lưu trọn vẹn và bằng chứng đã chấm nếu có. Gói có dữ liệu dẫn xuất, cần giữ riêng tư. Dữ liệu event gốc được gắn riêng. Khi cần khôi phục, dùng notebook `kaggle_src/evcivil-loss-comparison-kaggle.ipynb` trong repo hoặc trong source của ZIP. Bật GPU, gắn ZIP riêng tư cùng hai dataset Field và Laboratory. Nếu Kaggle đã giải nén ZIP, chọn thư mục chứa inventory.json. Kiểm tra danh sách checkpoint, epoch và đường dẫn trước khi tiếp tục. Lưu ZIP mới ở Output.

Đã kiểm tra quy trình giải nén và khôi phục smoke trên máy local. Chưa chạy trên hạ tầng Kaggle. Nếu chuyển môi trường trong một lượt, chỉ diễn giải kết quả ở mức pilot cho đến khi chạy lại đủ nhánh của seed đó trong cùng một môi trường.
