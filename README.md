# Phân vùng ngữ nghĩa ảnh UAV (ĐT10)

Dự án bài tập lớn môn Thị giác máy tính. Hệ thống gán mỗi pixel của ảnh chụp từ UAV vào một trong sáu lớp: **Building, Road, Vegetation, Sky, Land, Clutter**.

Hai phương pháp được huấn luyện và so sánh trên cùng một tập đã tiền xử lý:

- Cổ điển: superpixel SLIC (hoặc Mean Shift) + màu Lab/HSV + năng lượng lọc Gabor + SVM (RBF).
- Học sâu: U-Net (mặc định) hoặc DeepLabV3-ResNet50 của torchvision, với loss kết hợp Cross-Entropy và Dice.

Chỉ số báo cáo: Pixel Accuracy, IoU từng lớp, mIoU, và thời gian suy luận (ms/ảnh, FPS).

Sinh viên: Thái  
Môn: Thị giác máy tính — Đề tài 10

## Cấu trúc

```text
uav-semantic-segmentation/
├── config/config.yaml          # siêu tham số, palette, đường dẫn
├── data/dataloader.py          # UAVDataset
├── src/preprocessing/          # augmentation và superpixel
├── src/traditional/            # đặc trưng và SVM
├── src/deep_learning/          # U-Net, loss, vòng huấn luyện
├── src/evaluation/             # IoU và đo latency
├── scripts/                    # từng giai đoạn của pipeline
├── main.py                     # CLI
└── reports/                    # CSV, Markdown, đồ thị
```

## Cài đặt

Python 3.10 trở lên. Từ thư mục dự án:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`project.device` mặc định là `auto`. U-Net, DeepLab và đo tốc độ mạng dùng GPU khi `torch.cuda.is_available()` đúng, và tự chạy trên CPU khi không có GPU hoặc PyTorch đang là bản CPU. SVM vẫn chạy trên CPU.

`pip install -r requirements.txt` trên Windows thường cài `torch` bản CPU (`2.x.x+cpu`). Card NVIDIA có trong Task Manager vẫn không được dùng, vì bản đó không có CUDA. GTX 1660 Super là Turing (`sm_75`). PyTorch 2.15 chỉ phát hành wheel CUDA 13.2 và 13.4, cần driver NVIDIA từ 580 trở lên (máy này đang dùng driver 621). Sau khi cài `requirements.txt`, cài đè bản GPU:

```bash
pip install --upgrade --force-reinstall --no-deps torch==2.15.0+cu134 torchvision==0.29.2+cu134 --index-url https://download.pytorch.org/whl/cu134
```

Kiểm tra:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

Kết quả dùng được GPU có dạng `2.15.0+cu134 True NVIDIA GeForce GTX 1660 Super`. Nếu in `+cpu` hoặc `False`, huấn luyện vẫn chạy trên CPU.

Kiểm tra cài đặt:

```bash
pytest
```

`test_metrics.py` chỉ cần NumPy. `test_dataloader.py` cần PyTorch, OpenCV và Albumentations.

## Dữ liệu

### UAVid (khuyến nghị cho báo cáo)

Tải bộ có nhãn tại [uavid.nl](https://uavid.nl/). Giải nén sao cho thư mục gốc dự án thấy layout sau:

```text
data/raw/uavid_v1.5_official_release_image/uavid_train/seq1/Images/*.png
data/raw/uavid_v1.5_official_release_image/uavid_train/seq1/Labels/*.png
data/raw/uavid_v1.5_official_release_image/uavid_val/seq16/Images/*.png
data/raw/uavid_v1.5_official_release_image/uavid_val/seq16/Labels/*.png
```

Ảnh test chính thức của UAVid không có nhãn công khai. Script bỏ qua ảnh không có mask. Khi đó hãy đặt `evaluation.split: val` trong `config/config.yaml` để báo cáo số liệu trên tập validation.

Nhãn màu PNG gốc được map về 6 lớp của đề tài:

| Màu UAVid | Lớp UAVid | Lớp của đề tài |
| --- | --- | --- |
| (128, 0, 0) | Building | Building |
| (128, 64, 128) | Road | Road |
| (0, 128, 0) | Tree | Vegetation |
| (128, 128, 0) | Low vegetation | Land |
| (128, 255, 255) | Sky (chỉ có trong UAVid++) | Sky |
| (0, 0, 0) | Background clutter | Clutter |
| (64, 0, 128), (192, 0, 192) | Dynamic / static car | Clutter |
| (64, 64, 0) | Human | Clutter |

UAVid gốc không có lớp Sky: vùng trời, nếu có, nằm trong Background clutter. Muốn có giám sát cho lớp Sky thì dùng nhãn UAVid++ hoặc tự gán. Không nên bịa nhãn trời bằng luật màu, vì số IoU sẽ không còn là đánh giá trên ground truth.

Nếu mask là trainId một kênh của UAVidToolKit (0 clutter … 7 human), `prepare_data` tự remap. Mask đã là id 0..5 của dự án này được giữ nguyên. Nên dùng PNG, vì nén JPEG làm lệch màu nhãn và pixel sẽ thành `ignore_index = 255`.

### Thư mục phẳng tự chuẩn bị

```text
data/raw/images/<tên>.png
data/raw/masks/<tên>.png
```

Mask có thể là ảnh chỉ số hoặc ảnh RGB đúng palette trong `config.yaml`. Script chia 70% / 15% / 15% với seed cố định.

### Dữ liệu tổng hợp

Khi chưa tải được UAVid, lệnh dưới đây sinh một tập nhỏ (trời, đường, nhà, cây, đất, nhiễu) để kiểm tra toàn bộ pipeline. Số trên tập này chỉ dùng để xem mã chạy đúng, không đưa vào bảng kết quả môn học.

```bash
python main.py --mode prepare_data --synthetic --force
```

`--force` ghi đè `data/processed` nếu đã có ảnh train.

## Chạy pipeline

Mọi lệnh chạy tại thư mục `uav-semantic-segmentation`. Seed NumPy / PyTorch lấy từ `project.seed` trong YAML.

```bash
python main.py --mode prepare_data
python main.py --mode train_traditional
python main.py --mode train_deep
python main.py --mode evaluate
python main.py --mode demo
python main.py --mode demo --image_path data\processed\test\images\synthetic_0000.png
```

`demo` không cần `--image_path` sẽ lấy ảnh `demo.sample_index` trong split `demo.split` (mặc định: ảnh đầu tiên của `test`). Đổi ảnh demo trong `config/config.yaml` (`demo.sample_index: 2`, v.v.).

`prepare_data` không có `--synthetic` sẽ đọc UAVid hoặc `data/raw/images`. Nếu cả hai đều trống, script tự sinh dữ liệu tổng hợp và ghi cảnh báo.

Ảnh được resize về `image.height` × `image.width` (mặc định 256). Đây là cách để máy cá nhân xử lý được khung UAV 4K. Muốn thí nghiệm sắc hơn, tăng đồng thời `image.height`, `image.width` và `prepare.synthetic.image_size`, rồi chuẩn bị lại dữ liệu.

### Baseline cổ điển

`scripts/train_traditional.py` lấy tối đa `svm.max_images` ảnh train, chia SLIC, tính trung bình màu Lab (hoặc HSV) và năng lượng Gabor trên từng superpixel, rồi lấy nhãn đa số để học `sklearn.svm.SVC`. Đặc trưng được chuẩn hóa bằng `StandardScaler` vì màu và Gabor khác thang đo. Checkpoint nằm ở `checkpoints/svm_superpixel.joblib`.

Đổi sang Mean Shift bằng `superpixel.method: meanshift`. SLIC nhanh hơn và là lựa chọn mặc định.

### U-Net / DeepLabV3

`deep_learning.model` nhận `unet` hoặc `deeplabv3`. U-Net tự cài encoder–decoder, skip connection và BatchNorm. `deeplabv3` dùng DeepLabV3-ResNet50 của torchvision (ASPP). torchvision không đóng gói đúng DeepLabV3+; đầu decoder ASPP là baseline sâu có sẵn để so với U-Net.

Loss = `ce_weight * CrossEntropy + dice_weight * Dice`. Pixel `255` bị bỏ qua. Checkpoint tốt nhất theo validation mIoU là `checkpoints/unet_best.pth`. TensorBoard ghi vào `logs/tensorboard` khi `use_tensorboard: true`:

```bash
tensorboard --logdir logs/tensorboard
```

WandB chỉ bật khi `use_wandb: true` và đã `pip install wandb`.

Log `Using GPU: ...` nghĩa là vòng huấn luyện đang nằm trên card NVIDIA. Log cảnh báo về bản CPU nghĩa là vòng đó chạy trên CPU. GTX 1050 có 4 GB bộ nhớ; nếu báo hết VRAM, hạ `deep_learning.batch_size` xuống `2`. `num_workers: 0` tránh lỗi DataLoader trên Windows.

### Báo cáo

`python main.py --mode evaluate` chấm mọi checkpoint đang có trên split `evaluation.split` (mặc định test, tự lùi về val rồi train), đo latency end-to-end và ghi:

- `reports/metrics_summary.csv`
- `reports/comparison.md`
- `reports/figures/iou_comparison.png`
- ma trận nhầm lẫn trong `reports/figures/`

Latency của SVM gồm SLIC, Gabor và phân lớp. Latency của mạng gồm resize, chuẩn hóa và forward. Cả hai đo trên cùng một ảnh.

Demo ảnh ghi `reports/figures/demo_comparison.png` (một hàng: ảnh gốc | overlay SVM | overlay deep learning), cùng `demo_svm.png` và/hoặc `demo_deep.png` nếu có checkpoint tương ứng. Mặc định file so sánh được mở bằng ứng dụng xem ảnh của hệ điều hành (`demo.open_comparison: true`; đặt `false` để tắt). Demo video (`.mp4`, `.avi`, `.mov`, `.mkv`) dùng mạng nếu có checkpoint, và ghi file overlay cạnh đó. Video dài bị cắt ở `demo.max_video_frames`.

Notebook `notebooks/eda_and_demo.ipynb` vẽ palette và một mẫu. Mở Jupyter từ thư mục dự án rồi chọn kernel của virtualenv.

## Chỉ số

Với ma trận nhầm lẫn (hàng là ground truth, cột là dự đoán):

\[
\text{Pixel Accuracy} = \frac{\sum_i TP_i}{\text{tổng pixel hợp lệ}}
\]

\[
\text{IoU}_c = \frac{TP_c}{TP_c + FP_c + FN_c}
\]

\[
\text{mIoU} = \frac{1}{|C'|} \sum_{c \in C'} \text{IoU}_c
\]

\(C'\) là các lớp có mẫu số khác 0. Lớp không xuất hiện ở cả ground truth lẫn dự đoán không được tính vào trung bình. Pixel `ignore_index` không vào ma trận.

## Cấu hình nên đụng tới

| Khóa | Ý nghĩa |
| --- | --- |
| `project.seed` | Seed tái lập |
| `project.device` | `auto` dùng GPU khi CUDA sẵn sàng, không thì CPU. `cpu` ép CPU. `cuda` cũng rơi về CPU nếu GPU không dùng được |
| `superpixel.n_segments`, `compactness` | Độ mịn của SLIC |
| `features.color_space` | `lab` hoặc `hsv` |
| `features.gabor` | Tần số và hướng của ngân hàng lọc |
| `svm.C`, `svm.max_images`, `svm.max_samples` | SVM và lượng superpixel học |
| `deep_learning.epochs`, `learning_rate`, `batch_size` | Vòng huấn luyện |
| `deep_learning.loss` | Trọng số CE và Dice |
| `evaluation.measure_iters` | Số lần đo latency |

## Ghi chú khi viết báo cáo

So sánh công bằng khi cả hai mô hình học trên cùng ảnh đã resize và cùng bảng lớp. Nêu rõ UAVid 8 lớp đã bị gộp (xe và người vào Clutter, thảm cỏ thấp vào Land, tán cây vào Vegetation) vì đề không có lớp xe. Với ảnh 4K, báo cáo cần nói rằng suy luận cổ điển và mạng đều chạy ở độ phân giải cấu hình rồi mới phóng mask về kích thước gốc bằng láng giềng gần nhất.

Tăng `svm.max_images` khi chạy thí nghiệm đầy đủ. Giá trị mặc định 40 giữ thời gian Gabor ở mức chạy được trên laptop.
