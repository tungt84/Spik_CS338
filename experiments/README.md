# Timeline thực nghiệm ev-CIVIL

Chạy `python experiments/run.py timeline` từ thư mục gốc. [Hướng dẫn pilot](pilots/README.md).

| Bước | Ngày | Code và lệnh | Câu hỏi | Kết quả hoặc quyết định |
|---|---|---|---|---|
| 01 | 12/12 | [`convergence`](pilots/01_convergence/) | Focal giúp hội tụ sớm hơn BCE? | BCE và Focal → BCE đều cần trung vị 1.280 bước. Chưa đạt mục tiêu giảm 20% số bước. |
| 02 | 13/12 | [`binary`](pilots/02_binary/) | Với Binary W60, phạt spike và chia bin theo event tác động thế nào? | Thử riêng và kết hợp. Nhánh kết hợp giảm firing 33,19% so với BCE trên validation. |
| 03 | 13/12 | [`lif2`](pilots/03_lif2/) | Spike, Retention và Density thay đổi theo cửa sổ 78, 85, 120 ms ra sao? | Pilot 1 seed × 4 epoch. Mỗi độ dài có BCE riêng vì nhãn trong cửa sổ có thể đổi. |
| 04 | 13/12 | [`leaky`](pilots/04_leaky/) | Bốn cấu hình của bước 02 hoạt động thế nào với Learnable Leaky W60? | Spike riêng giảm mAP. Kết hợp với chia bin theo event tăng mAP và giảm firing 27,80% so với BCE cùng encoder. |
| 05 | 14/12 | [`phase1`](1_losses/) | Khi cố định encoder E00, từng loss mang lại gì? | So B/S/R/D. Chọn SR để thăm dò thêm trên validation. Lưu `selection.json`. |
| 06 | 14/12 | [`phase2`](2_encoder_loss/) | Cùng loss, Fixed và Learnable khác nhau thế nào? | Validation BCE epoch 8 chọn Learnable. Lưu `encoder_selection.json`. |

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

## 06 · Phase 2 · Fixed và Learnable Leaky trên ev-CIVIL W60/T16

Chạy tại gốc repo với CUDA FP32. Dùng cùng bộ dữ liệu Field_dataset và Laboratory_dataset dưới `data` hoặc chỉ định `--data`. Thư mục mặc định của Phase 2 là `pilot_runs/encoder-loss-w60`. Đặt tên mới khi thay protocol. Mặc định `--reference` trỏ tới `pilot_runs/loss-comparison-w60/e00-paired-01`. Nếu dùng lượt khác, truyền `--reference` nhất quán và xem kết quả kiểm tra tương thích trong `reuse_audit.json` trước khi tính số lượt cần train.

| Encoder | BCE | Spike-Regularized | Signal Retention |
|---|---|---|---|
| Fixed E00 | A | B | C |
| Learnable | D | E | F |

~~~powershell
$python = ".\.venv-pilot\Scripts\python.exe"
$cli = "experiments/run.py"
$ref = "pilot_runs/loss-comparison-w60/e00-paired-01"
$run = "pilot_runs/encoder-loss-w60/paired-new-01"
& $python $cli phase2 smoke --reference $ref --output pilot_runs/encoder-loss-w60/smoke-02
& $python $cli phase2 preflight --reference $ref --output $run
& $python $cli phase2 train --reference $ref --output $run
& $python $cli phase2 evaluate --reference $ref --output $run
& $python $cli phase2 report --reference $ref --output $run
& $python $cli phase2 pack --reference $ref --output $run --archive "$run-backup.zip"
~~~

Preflight kiểm dữ liệu và chấm lại chín best của B/S/R cũ. D cũ là Raw Density, bị loại. Chỉ nhập khi cả chín hợp lệ. Xem `reuse_audit.json` và `protocol.json` trước train. Ngân sách là 9 lượt mới khi nhập đủ, 18 lượt mới khi không nhập. Smoke chạy riêng 8/4 cửa sổ và ba epoch. Dùng `--stop-after-epoch 1` hoặc `2` trên smoke rồi chạy lại cùng lệnh bỏ tùy chọn để phục hồi. Sau khi khóa `encoder_selection.json`, chỉ tiếp tục evaluate, report và pack.

Mỗi bước đưa counts qua encoder đúng một lần rồi đến backbone, neck và YOLOX. τ_enc là hằng số thời gian của encoder, khởi tạo bằng −3,75/ln(0,3) ms. θ là ngưỡng phạt riêng của từng encoder và seed, bằng 0,8 lần tổng spike LIF backbone chia tổng số phần tử trong 512 bước train BCE đầu. Từ bước 513, B/E cộng 100 × max(0, firing_batch − θ). C/F tính K/N từ spike của chính forward đó, chỉ đổi trọng số objectness dương đã ghép GT. Trọng số tách gradient. Encoder Learnable vẫn nhận gradient từ detector từ bước 1. Lịch sử lưu theo encoder/seed/B|S|R với khóa đầy đủ trong biên bản chọn.

Chọn encoder cho Phase 3 chỉ bằng mAP50–95 trung bình validation epoch 8 của A và D, hòa xét firing thấp rồi Fixed. Chọn best riêng cho mỗi lượt, hòa lấy epoch sớm. Field cũ chỉ dùng mô tả pilot sau khi khóa chọn. Nếu thiếu hoặc không hợp lệ, dùng validation và ghi thiên lệch chọn mô hình. Xem `report.md` và `results.json`. Firing chỉ là tỷ lệ hoạt động trong backbone, chưa đo năng lượng.

### Bản sao riêng tư

Đóng gói khi runner đã dừng tại ranh giới epoch, mỗi lần dùng tên ZIP mới. Mở `kaggle_src/evcivil-encoder-loss-kaggle.ipynb`, bật GPU, gắn ZIP riêng tư (hoặc thư mục đã giải nén chứa inventory.json) và hai dataset Field/Laboratory riêng. Tệp ZIP có cache dẫn xuất, mã nguồn và checkpoint. Xác minh inventory, đường dẫn và epoch trước khi nạp. Dùng cùng môi trường cho các lượt đối chiếu. Khi GPU hoặc runtime thay đổi, chạy preflight trong thư mục mới và chạy lại đủ nhóm ghép cặp. Kiểm tra khôi phục ở local không chứng minh đã chạy trên Kaggle.

### Kiểm tra và đọc kết quả Phase 2

Các lệnh sau dùng biến PowerShell ở trên và bộ kết quả đã hoàn tất. Lệnh kiểm tra smoke đầu tiên cần thư mục gốc Phase 1. Khi chạy từ ZIP, dùng lệnh trong phần hướng dẫn ZIP ở đầu tài liệu.

~~~powershell
$run = "pilot_runs/encoder-loss-w60/paired-01"
& $python experiments/run.py verify_encoder_loss --smoke pilot_runs/encoder-loss-w60/smoke-02
& $python experiments/run.py verify_encoder_loss --report-fixtures
& $python experiments/run.py verify_encoder_loss --completed $run
& $python $cli phase2 report --output $run
~~~

Lệnh `verify_encoder_loss --completed` gọi `encoder_loss_report.read_choice` để kiểm tra lại hash, cặp checkpoint và quyết định trước khi chuyển Phase 3. Bất kỳ sai khác nào cũng chặn bước đọc này.

Lượt local `paired-01` dùng Python 3.13.18, PyTorch 2.11.0+cu130, RTX 5060 Ti. Đã kiểm tra phục hồi sáu nhánh từ ZIP giữa warm-up, chưa chạy Kaggle. Có 9 lượt Fixed nhập lại và 9 lượt Learnable train mới. Cả 18 best đều sau warm-up. Kết quả pilot dưới đây dùng 32 recording Field cũ, ba seed và 5.000 mẫu bootstrap ghép cặp.

- Chọn Learnable Leaky theo BCE validation epoch 8, mAP50–95 đạt 1,0320% so với 0,8932% của Fixed.
- Learnable + Spike đạt 0,6541% mAP50–95 Field, cao hơn Learnable + BCE 0,1834 điểm phần trăm. CI 95% từ −0,0057 đến +0,4774 điểm phần trăm và một seed giảm mAP. Firing giảm 18,27%, còn thiếu 1,73 điểm phần trăm so với mục tiêu 20%.
- Signal Retention tăng 0,0881 điểm phần trăm mAP trên Fixed và giảm 0,0558 điểm phần trăm trên Learnable so với BCE cùng encoder. Cả hai CI 95% chứa 0. Chưa có bằng chứng độc lập về lợi ích hay tương tác.
