# Timeline thực nghiệm ev-CIVIL

Chạy tại gốc repo. Hai lệnh đầu chỉ đọc dữ liệu và dùng được với Python chuẩn. Lệnh đầu liệt kê code và báo cáo mặc định cho từng bước. Lệnh thứ hai cần các bản ghi SOP và kết quả Phase 3 đã lưu trên máy.

~~~powershell
$python = '.\.venv-pilot\Scripts\python.exe'
$entry = 'experiments/run.py'
& $python $entry timeline
& $python $entry sop summary
~~~

## Từ câu hỏi nghiên cứu đến kết quả

Ngày trong bảng là ngày bắt đầu từng lượt local, tháng 12/2026. Các bước 01–04 là pilot riêng. Từ bước 05, đối chiếu trong cùng protocol, seed và tập dữ liệu. Bước 07 gồm hai nhánh 3A và 3B dùng chung đối chứng.

| Bước | Ngày | Code và lệnh | Câu hỏi | Kết quả hoặc quyết định |
|---|---|---|---|---|
| 01 | 12/12 | [`convergence`](pilots/01_convergence/) | Focal giúp hội tụ sớm hơn BCE? | BCE và Focal → BCE đều cần trung vị 1.280 bước. Chưa đạt mục tiêu giảm 20% số bước. |
| 02 | 13/12 | [`binary`](pilots/02_binary/) | Với Binary W60, phạt spike và chia bin theo event tác động thế nào? | Thử riêng và kết hợp. Nhánh kết hợp giảm firing 33,19% so với BCE trên validation. |
| 03 | 13/12 | [`lif2`](pilots/03_lif2/) | Spike, Retention và Density thay đổi theo cửa sổ 78, 85, 120 ms ra sao? | Pilot 1 seed × 4 epoch. Mỗi độ dài có BCE riêng vì nhãn trong cửa sổ có thể đổi. |
| 04 | 13/12 | [`leaky`](pilots/04_leaky/) | Bốn cấu hình của bước 02 hoạt động thế nào với Learnable Leaky W60? | Spike riêng giảm mAP. Kết hợp với chia bin theo event tăng mAP và giảm firing 27,80% so với BCE cùng encoder. |
| 05 | 14/12 | [`phase1`](1_losses/) | Khi cố định encoder E00, từng loss mang lại gì? | So B/S/R/D. Chọn SR để thăm dò thêm trên validation. Lưu `selection.json`. |
| 06 | 14/12 | [`phase2`](2_encoder_loss/) | Cùng loss, Fixed và Learnable khác nhau thế nào? | Validation BCE epoch 8 chọn Learnable. Lưu `encoder_selection.json`. |
| 07 | 15/12 | [`phase3`](3_spatial_retention/) | 3A phạt theo vùng. 3B phối hợp retention với density. | SP và H đều trượt tiêu chí. `candidates_locked.json` rỗng ở trường `candidates`. Không chạy SPH hoặc Phase 4. |
| 08 | 15/12 | [`sop`](3_spatial_retention/sop/) | Mức giảm firing chuyển thành bao nhiêu SOP ở backbone? | EQ so với BCE giảm 5,98% SOP trên validation và 2,44% trên Field dùng lại. Đo từ checkpoint đã có. |

**Chọn đúng số liệu.** Mục tiêu 20% ở bước 01 tính trên số lần cập nhật để đạt mAP mục tiêu. Ở bước 02 và 04, 20% là mức giảm firing tương đối với yêu cầu giữ ít nhất 95% mAP. SOP ở bước 08 tính từ số đầu vào khác 0 và số phép toán gắn với mỗi đầu vào của từng lớp được đo. Ba tỷ lệ này có mẫu số khác nhau.

## Kế thừa code của repo

Các lượt mới dùng detector và YOLOX từ repo. Đối chiếu với `origin/main` ở commit `5f76765`. Các lớp mở rộng nằm trong [shared/experiment_detector.py](shared/experiment_detector.py).

```text
spikformer.model.SpikformerYOLOXDetector
  └─ ExperimentDetector
       └─ ComparisonDetector        Phase 1
            └─ PairedDetector      Phase 2 và 3

yolox.head.YOLOXHead
  └─ ExperimentHead
       └─ ComparisonHead           Phase 1, 2 và 3
```

- **Detector** dùng `super().forward()` để chạy đúng một lần qua encoder, backbone, neck và head. Constructor của repo tạo sẵn head. Lớp con nạp lại đúng trọng số của head đó và giữ nguyên trạng thái RNG.
- **Objectness** dùng `super().get_assignments()` và `super().get_losses()`. YOLOX dùng chung một module BCE cho objectness và classification. Hook chỉ điều chỉnh BCE của cột objectness khi tensor trỏ đến đúng vùng nhớ của `outputs[:, :, 4:5]`. Nếu repo đổi cách tạo tensor và hook không nhận ra đúng một lần, lệnh dừng. Hook được tháo khi kết thúc forward, kể cả khi có lỗi.
- **Encoding** dùng `LearnableLeakyEventEncoder` trong [spikformer/model.py](../spikformer/model.py). Với Fixed Leaky, [encoder_loss_model.py](2_encoder_loss/encoder_loss_model.py) dùng lại hàm E00 của Phase 1 trên tensor đếm event. Nhánh retention quan sát đầu ra của encoder và tách gradient khỏi trọng số objectness.
- **Thực nghiệm riêng** gồm chọn cửa sổ W60, chia tập, tính ưu tiên box, phạt spike, chọn checkpoint và chấm COCO. SOP dùng `SOPSEstimator` từ [val_det.py](../val_det.py). Các kết quả pilot chỉ so sánh trực tiếp trong cùng protocol.

### Phân biệt lượt mới với lượt cũ

Chọn đường dẫn `--output` mới để sử dụng các lớp kế thừa. Ví dụ lệnh sau chạy kiểm tra nhanh Phase 3 khi có dữ liệu và quyết định Phase 2 trên máy.

~~~powershell
& $python $entry phase3 smoke --output pilot_runs/spatial-retention-w60/smoke-inherited-01
~~~

Các lượt cũ đã khóa checksum của YOLOX từng sửa trực tiếp. Khi **thư mục đích** chứa protocol đó, launcher thông báo `Historical protocol` và dùng [bản sao source cũ](../pilot_runs/legacy-evcivil-source-0f627ca.zip) đã kiểm SHA-256 trong thư mục tạm. Bản sao chỉ chứa những file thay đổi khi chuyển sang kế thừa. Giữ tệp ZIP này cùng `pilot_runs/` khi chuyển các lượt cũ sang máy khác. Git bỏ qua thư mục đó. `sop summary` chỉ đọc số liệu và không cần tệp ZIP.

Tham số `--reference` chỉ dùng để đối chiếu phase trước. Nó không chuyển lượt mới sang code cũ. Phase 2 và Phase 3 kiểm tra hash cấu hình gốc của phase cha, sau đó ghi hash code mới vào protocol riêng.

### Kiểm tra sau khi cập nhật repo

~~~powershell
git diff origin/main -- yolox/ spikformer/ evcivil_dataset.py evcivil_dataset_loader.py val_det.py
& $python -B -m unittest discover -s experiments/tests -v
& $python $entry verify_lif2_losses
& $python $entry verify_spatial_retention
~~~

## Tìm code, chạy và kiểm tra

- [Hướng dẫn pilot 01–04](pilots/README.md) có lệnh, cấu hình, cách phục hồi và notebook dự phòng từng pilot.
- [shared](shared/) chứa manifest W60, cách gom event thành cửa sổ, tín hiệu theo box và COCO. [run.py](run.py) chứa `STEPS`, nơi khai báo thứ tự, file chạy và đường dẫn kết quả.
- [tests](tests/) kiểm tra cấu trúc, tham số, notebook, các phép tính và tệp SOP. Có thể chạy khi chưa tải dataset.
- Từ bước 05 đến 07, chạy `smoke` ở thư mục riêng để thử nhanh. Với lượt chính, chạy `preflight` → `train` → `evaluate` → `report`, sau đó `pack` nếu cần sao lưu. Mỗi bước dùng thư mục kết quả riêng. Các ví dụ bên dưới dùng tên mới để tránh ghi vào lượt lịch sử.
- Khi xem kết quả cũ, dùng `timeline` để tìm đường dẫn. Trạng thái `found` chỉ xác nhận có tệp. Dùng các lệnh `verify_*` để kiểm tra protocol và bằng chứng.

~~~powershell
& $python $entry --help
& $python $entry phase1 --help
& $python $entry phase2 --help
& $python $entry phase3 --help
& $python $entry sop --help
& $python -B -m unittest discover -s experiments/tests -v
~~~

Các protocol cũ khóa tên, đường dẫn và hash của mã nguồn. Khi gọi một script, launcher tạo một bản sao mã nguồn tạm theo bố cục cũ để giữ nguyên kiểm tra đó. Dữ liệu và checkpoint vẫn ở `data/` và `pilot_runs/`. Dùng `run.py` khi chạy từ repo vì các module con dùng import theo bố cục đã khóa. Tên file cũ cũng được chấp nhận, ví dụ `python experiments/run.py verify_leaky_w60.py --help`.

**Khi chạy từ ZIP** đã giải nén, dùng notebook đi kèm hoặc chạy trực tiếp từ thư mục `source` theo đường dẫn phẳng trong gói. Ví dụ để tái lập báo cáo Phase 2, chạy `python experiments/evcivil_encoder_loss_comparison.py report --output ../resume`. Với Phase 1, dùng `python experiments/evcivil_loss_comparison.py report --output ../resume`.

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

## 07 · Phase 3 · Phạt theo vùng và ưu tiên theo tín hiệu

Dùng Learnable Leaky theo quyết định trong `pilot_runs/encoder-loss-w60/paired-01/encoder_selection.json`. [spatial_protocol.py](3_spatial_retention/spatial_protocol.py) khóa SHA-256 của quyết định này bằng `LOCK_SHA`. Lượt Phase 2 mới chỉ dùng được nếu khớp bản đã khóa. Preflight kiểm hash của quyết định, nguồn và kết quả validation. Cố định W60/T16, seed 11027, 24029, 37031. Mỗi lượt có hai epoch BCE và sáu epoch can thiệp. Kiểm tra `reuse_audit.json` trước khi train. Nhập đủ ba seed mỗi nhóm BCE/S/R. Khi nhập được 0, 1, 2 hoặc 3 nhóm, cần lần lượt 24, 21, 18 hoặc 15 lượt mới. Kết hợp SPH thêm 3 lượt duy nhất khi SP và H cùng đạt.

~~~powershell
$py = ".\.venv-pilot\Scripts\python.exe"
$ref = "pilot_runs/encoder-loss-w60/paired-01"
$run = "pilot_runs/spatial-retention-w60/paired-new-01"
& $py experiments/run.py verify_spatial_retention
& $py experiments/run.py phase3 smoke --reference $ref --output pilot_runs/spatial-retention-w60/smoke-new-01
& $py experiments/run.py phase3 preflight --reference $ref --output $run
& $py experiments/run.py phase3 train --output $run
& $py experiments/run.py phase3 evaluate --output $run
& $py experiments/run.py phase3 report --output $run
& $py experiments/run.py verify_spatial_retention --completed $run
& $py experiments/run.py phase3 pack --output $run --archive "$run-backup.zip"
~~~

**3A** đo foreground bằng hợp các box đã clip trên từng lưới LIF. S phạt toàn cục. EQ phạt riêng hai vùng với cùng trọng số. SP đặt trọng số foreground 0,25 và background 1. PAD giãn foreground thêm một ô. Khóa θ từng vùng bằng 0,8 lần tổng spike chia tổng phần tử qua 512 bước train đầu. Sau đó cộng 100 lần trung bình của max(0, firing − θ) có trọng số bằng diện tích nhân hệ số vùng. Vùng vắng đóng góp 0. Lưới thô có thể được phủ kín và mask chỉ biểu thị vị trí. Xem số batch vắng vùng và độ phủ từng lớp trong `history.json`.

**3B** dùng d = N/(16 × 2 × A) và r = K/N từ spike hiện tại. Phân vị giữa hạng của d được khớp trên train. H dùng u = 0,5(1 − r) + 0,5(1 − phân vị). R và DEN dùng riêng từng thành phần. Box N = 0 trung tính, K = 0 chỉ dùng được cho DEN. Sau SimOTA, chuẩn hóa trọng số positive hợp lệ về trung bình 1 trong [0,5, 1,5]. Tính δ = tổng |w − 1| chia số positive kể cả trung tính ở epoch 3–8. H bị loại nếu δ của H/R/DEN dưới 0,05 hoặc chênh H với từng đối chứng trên 0,01 ở bất kỳ seed nào.

### Kết quả pilot local ngày 15/12/2026

Đã hoàn thành 15 lượt mới và nhập 9 lượt BCE/S/R đã đối chiếu từ Phase 2. Tổng cộng 24 lượt × 8 epoch, 49.152 cập nhật. Sàng lọc dùng validation cuối epoch 8, trung bình ba seed trên 192 cửa sổ. Độ bao phủ đo sau NMS cho 80 GT Crack và 63 GT Spalling có retention thấp theo mốc E00. Các số dưới đây dùng đơn vị phần trăm.

| Nhánh | mAP50–95 | Firing | Giảm firing so với BCE | Bao phủ Crack yếu | Bao phủ Spalling yếu |
|---|---:|---:|---:|---:|---:|
| BCE | 1,0320 | 3,5640 | 0,0000 | 30,42 | 39,15 |
| S | 1,0945 | 2,8179 | 20,9342 | 30,42 | 40,21 |
| EQ | 1,1789 | 2,7778 | 22,0604 | 29,58 | 41,27 |
| SP | 0,8768 | 2,8516 | 19,9881 | 31,67 | 41,27 |
| PAD | 1,2170 | 2,8764 | 19,2938 | 32,08 | 43,39 |
| R | 1,3066 | 3,5792 | −0,4260 | 30,42 | 42,33 |
| DEN | 1,1930 | 3,5439 | 0,5641 | 27,08 | 38,10 |
| H | 1,0217 | 3,5362 | 0,7799 | 29,58 | 39,68 |

**Quyết định đã khóa**. SP tăng độ bao phủ ở cả hai lớp so với S nhưng giữ 84,96% mAP của BCE, dưới mốc 95%. Mức giảm firing dưới 20% khi xét số chưa làm tròn. H có cường độ tương đương R và DEN nhưng mAP thấp hơn cả BCE, R, DEN và độ bao phủ hai lớp đều thấp hơn R. Hai giả thuyết chưa đạt tiêu chí của pilot. EQ và PAD chỉ dùng để phân tích cơ chế.

Danh sách ứng viên rỗng. Bỏ qua SPH, giữ nguyên tập độc lập của Phase 4. Mốc chọn này có trước khi chấm lại Field cũ. Trên máy đã chạy, xem [báo cáo](../pilot_runs/spatial-retention-w60/paired-01/report.md), [quyết định](../pilot_runs/spatial-retention-w60/paired-01/candidates_locked.json) và [điểm theo lớp](../pilot_runs/spatial-retention-w60/paired-01/classes.csv). Khi dùng gói ZIP, những tệp này nằm trong thư mục `resume`. Thư mục `pilot_runs` được bỏ qua khi đưa mã nguồn lên Git.

Sau khi khóa quyết định, dùng checkpoint tốt nhất theo validation của từng lượt để chấm 256 cửa sổ thuộc 32 bản ghi Field cũ. mAP50–95 của BCE, S, EQ, SP, R và H lần lượt là 0,4707%, 0,6541%, 0,4492%, 0,2715%, 0,4149% và 0,3943%. Dự đoán của cả chín đối chứng nhập khớp Phase 2. Lợi thế mAP trung bình của EQ và R so với BCE trên validation không lặp lại ở phép đo này. Khoảng tin cậy mô tả 95% cho chênh lệch mAP của từng nhánh đó so với BCE đều bao gồm 0 ở cả hai phép đo. Field cũ chỉ dùng để mô tả.

### Khôi phục Phase 3 và Kaggle

Chạy lại cùng lệnh train để phục hồi ở biên epoch. Dùng `--stop-after-epoch 1` hoặc `2` với smoke để thử giữa warm-up. Chỉ đóng gói sau khi dừng tiến trình ghi. ZIP có mã nguồn phẳng, cache dẫn xuất, quyết định Phase 2 và checkpoint nên cần giữ riêng tư. Dùng tên mới cho mỗi bản sao. Sau khi giải nén, từ thư mục `source` có thể dùng `python experiments/evcivil_spatial_retention.py smoke --output ../resume` với ZIP smoke. Trên bản đầy đủ dùng train, evaluate hoặc report theo mốc đã lưu.

Trên Kaggle, gắn riêng Field_dataset, Laboratory_dataset và ZIP vào [notebook dự phòng](../kaggle_src/evcivil-spatial-retention-kaggle.ipynb). Kiểm đường dẫn, số checkpoint và epoch trước khi nạp. Chỉ tiếp tục train và inference khi runtime khớp, đổi GPU cần chạy lại các nhóm ghép cặp trong một protocol mới. Có thể tính lại báo cáo đã chấm từ ZIP. Kiểm thử local không xác nhận đã chạy trên Kaggle.

## 08 · Đo SOP từ Phase 3

[spatial_sop.py](3_spatial_retention/sop/spatial_sop.py) mở protocol và checkpoint. [spatial_sop_tables.py](3_spatial_retention/sop/spatial_sop_tables.py) tính số liệu theo seed, theo lớp và theo nhánh. Cả ba lệnh dùng chung cách tổng hợp.

| Lệnh sau `python experiments/run.py` | Khi nào dùng | Tệp đọc hoặc ghi |
|---|---|---|
| `sop summary` | Xem lại kết quả trên CPU | Đọc JSON của 8 nhánh × 3 seed × 2 tập. Đối chiếu CSV nếu có. |
| `sop verify` | Kiểm tra lại BCE và EQ bằng GPU | Chạy 6 lượt inference trên validation epoch 8, đối chiếu dự đoán, firing và số đếm từng lớp nếu đã lưu. Tạo log `eq-validation-*.log`. |
| `sop replay` | Tạo lại bảng khi thiếu tệp | Dùng lại các bản ghi hợp lệ, chạy inference cho phần thiếu. Cần dữ liệu Field nếu phải chấm lại Field. Tạo các CSV còn thiếu. |

Mặc định đọc `pilot_runs/spatial-retention-w60/paired-01` và lưu riêng trong `paired-01-sop` cùng cấp. Truyền `--study` để đổi lượt. `--output` mặc định ghép hậu tố `-sop` vào tên lượt đó. Nếu tệp đã có mâu thuẫn với kết quả tính lại, lệnh dừng và giữ nguyên dữ liệu cũ.

~~~powershell
$python = '.\.venv-pilot\Scripts\python.exe'
$entry = 'experiments/run.py'
$study = 'pilot_runs/spatial-retention-w60/paired-01'
& $python $entry verify_spatial_retention --completed $study
& $python $entry sop summary --study $study
& $python $entry sop verify --study $study
~~~

Để đo toàn bộ từ đầu, dùng thư mục đầu ra mới với `& $python $entry sop replay --study $study --output "$study-sop-new-01" --data data`. Lệnh dùng checkpoint có sẵn và không cập nhật trọng số. Sau khi giải nén bản sao Phase 3 có chứa script SOP, từ `source` dùng `python experiments/spatial_sop.py replay --study ../resume --data <duong-dan-data>` với runtime khớp protocol.

- `by-seed.csv` giữ 48 dòng, gồm cả epoch và số cửa sổ của từng lượt.
- `summary.csv` giữ 16 dòng. Mức giảm SOP bằng `100 × (1 − mean(SOP_nhánh) / mean(SOP_BCE))` trong cùng tập.
- `layer-summary.csv` cho biết số đầu vào khác 0 và số SOP tiết kiệm so với BCE trên mỗi lớp.
- Các script cũ trong thư mục kết quả chỉ còn là bản lưu local. Code chạy nằm trong `experiments/`.

Với 192 cửa sổ validation và ba seed, BCE dùng trung bình 386,626 triệu SOP mỗi cửa sổ, EQ dùng 363,510 triệu. Firing giảm từ 3,5640% xuống 2,7778%, tương ứng giảm tương đối 22,06%. SOP ước tính của 26 lớp backbone giảm 5,98%. Trên 256 cửa sổ Field dùng lại, phép so sánh dùng checkpoint tốt nhất của từng lượt và mức giảm SOP là 2,44%. Các số này chưa đo điện năng, độ trễ hay chi phí toàn detector.
