# Phân đoạn polyp trên ảnh nội soi

**Nhóm 8 · Bài tập lớn Học sâu · Đề tài 02 — Phân đoạn ảnh y tế**

Bài tập lớn dùng thư viện chính là PyTorch để xây dựng và huấn luyện U-Net, TransUNet và SegFormer trên bộ ảnh nội soi Kvasir-SEG. Đầu vào là ảnh RGB, đầu ra là mask nhị phân đánh dấu từng pixel thuộc vùng polyp. Ba họ mô hình dùng chung quy trình huấn luyện và cùng cách chia tập train, validation và test.

## Tệp nộp kèm

| Tệp | Nội dung |
| --- | --- |
| [Báo cáo cuối](Nhom08_DeTai02.pdf) | Phương pháp, thiết lập, kết quả và phân tích trên Kvasir-SEG. |
| [Notebook tái lập 56 kết quả](eval_56_ckpts.ipynb) | Chạy đánh giá lại các checkpoint và xuất bảng Dice, IoU. |
| [Slide thuyết trình](Nhom08_DeTai02_Slide.pdf) | Tóm tắt thiết lập, thí nghiệm và kết quả của Nhóm 8. |

## Đóng góp

| Thành viên | MSSV | Công việc phụ trách | Tỷ lệ |
| --- | --- | --- | ---: |
| Nguyễn Danh Đạt | 24022285 | Thực nghiệm các biến thể TransUNet, tổng hợp kết quả của nhóm và viết báo cáo. | 35% |
| Vũ Hoàng Dũng | 24022303 | Thực nghiệm các cấu hình SegFormer và đánh giá SAM ở hai chế độ zero-shot và dùng box từ dự đoán U-Net. | 35% |
| Nguyễn Quang Trường | 24022479 | Thiết lập cấu hình baseline và thực nghiệm các cấu hình U-Net. | 30% |

## Cấu trúc thư mục

```text
.
├── Nhom08_DeTai02.pdf           # Báo cáo cuối của Nhóm 8
├── Nhom08_DeTai02_Slide.pdf     # Slide thuyết trình
├── eval_56_ckpts.ipynb          # Tái lập bảng Dice và IoU của 56 thực nghiệm
├── configs/                    # Các nhóm cấu hình Hydra
│   └── config.yaml             # Chọn cấu hình mặc định cho từng nhóm
├── src/
│   ├── data/                   # Dataset Kvasir-SEG và biến đổi ảnh, mask
│   ├── models/                 # U-Net, TransUNet và SegFormer
│   ├── losses/                 # Các hàm loss phân đoạn
│   ├── training/               # Vòng lặp train/validation, checkpoint, EMA và scheduler
│   └── utils/                  # Metric, seed và logger W&B
├── kaggle/
│   ├── btl-dl.ipynb             # Notebook train và test trên Kaggle
│   └── kernel-metadata.json    # Cấu hình notebook cho Kaggle CLI
├── kvasir-seg.json              # Danh sách ảnh của các tập train, validation và test
├── test_env.py                  # Kiểm tra dữ liệu, forward pass và loss trên một batch
├── train.py                     # Huấn luyện và lưu checkpoint
├── evaluate.py                  # Đánh giá checkpoint và xuất mask dự đoán
├── eval_sam_auto.py             # Đánh giá SAM ở chế độ tự động hoặc dùng box từ U-Net
├── export_test.py               # Xuất dự đoán và metric theo từng ảnh test
├── visualize_test.py            # Hiển thị mask dự đoán và mask chuẩn
├── demo.py                      # Giao diện Streamlit xem kết quả đã xuất
└── requirements.txt             # Thư viện Python cho môi trường local
```

## Tra cứu thực nghiệm

| Nơi xem | Nội dung |
| --- | --- |
| [Checkpoint trên Google Drive](https://drive.google.com/drive/folders/1eYx4Th59bUOHtsM1IhJCKlwVQBFoKbzJ?usp=sharing) | Trọng số và manifest cho 56 thực nghiệm. |
| [Project W&B của Nhóm 8 (chỉ xem)](https://forge.coreweave.com/wandb/DL_team_8/polyp-segmentation) | Cấu hình, lịch sử train/validation và kết quả của từng run. |
| [Bảng tổng hợp thực nghiệm](https://docs.google.com/spreadsheets/d/1mXF1I_niKJG-urhLO4s_fpYrDncpNuXm5sXGgYIopqI/edit?usp=sharing) | Mã thực nghiệm, cấu hình, threshold và kết quả test để đối chiếu. |

Tra mã ở cột **exp code** trong bảng tổng hợp thực nghiệm, rồi tìm tên tương ứng trên W&B. Ví dụ mã `st23` có run train `segformer_st23_train` và run test `segformer_st23_test`.

Để chạy lại, truyền các giá trị trong bảng qua Hydra CLI. Các tham số còn lại dùng giá trị mặc định của cấu hình đã chọn. Tên nhóm và tên tham số nằm trong [`configs/`](configs/), với các nhóm như `dataset/`, `model/`, `loss/`, `optimizer/`, `scheduler/` và `trainer/`. Chọn file YAML bằng cú pháp `nhóm=tên_file`, ví dụ `model=segformer` chọn `configs/model/segformer.yaml`. Đổi giá trị bên trong bằng cú pháp `nhóm.tham_số=giá_trị`, ví dụ `model.model_name=nvidia/mit-b4` hoặc `optimizer.lr=0.0001`.

## Dữ liệu

Dùng bản Kvasir-SEG [`datnd004/kvasir-seg`](https://www.kaggle.com/datasets/datnd004/kvasir-seg). Repo đọc danh sách tên ảnh của từng tập từ [`kvasir-seg.json`](kvasir-seg.json). Bộ chia cố định này gồm 1.000 cặp ảnh và mask, mỗi tên ảnh chỉ thuộc một tập. Các run dùng lại danh sách đó khi tải dữ liệu.

| Tập | Số cặp ảnh và mask | Vai trò |
| --- | ---: | --- |
| Train | 800 | Cập nhật trọng số mô hình. |
| Validation | 100 | Chọn checkpoint và chọn ngưỡng dự đoán khi bật `evaluation.tune_threshold=true`. |
| Test | 100 | Tính Dice và IoU của checkpoint đã chọn. |

Ảnh và mask của mỗi mẫu có cùng tên file.

```text
Kvasir-SEG/
├── images/
└── masks/
```

## Chạy trên Kaggle

1. Import notebook [`kaggle/btl-dl.ipynb`](kaggle/btl-dl.ipynb) vào Kaggle. Trong **Settings**, chọn **Accelerator → GPU** và bật **Internet** để tải repo và pretrained weights. Dùng bản PyTorch có sẵn trên Kaggle.
2. Trong **Add Input**, thêm dataset `datnd004/kvasir-seg`. Nếu đường dẫn trong mục **Input** khác đường dẫn mặc định của notebook, cập nhật `DATA_DIR`.
3. Để chạy lại thực nghiệm, tra mã thực nghiệm trong bảng tổng hợp rồi truyền các tham số tương ứng vào lệnh `train.py` qua Hydra CLI. Các tham số ngoài bảng dùng mặc định của cấu hình đã chọn. Khi chạy `evaluate.py`, dùng cùng kiến trúc và tiền xử lý ảnh, rồi trỏ `evaluation.checkpoint_path` tới checkpoint vừa train. Ví dụ chạy một luồng train/eval hoàn chỉnh nằm trong notebook [`kaggle/btl-dl.ipynb`](kaggle/btl-dl.ipynb)

### Cấu hình W&B

Dùng cùng cấu hình Hydra cho `train.py` và `evaluate.py`.

- **Tắt W&B** bằng `logger=none` trong cả lệnh train và evaluate. Trên Kaggle, bỏ đoạn đăng nhập W&B, dòng `logger.group=$model_name` trong cả hai lệnh và bỏ qua cell cuối quản lý artifact.
- **Bật W&B** bằng `logger=wandb logger.mode=online logger.entity=TEN_ENTITY project.name=TEN_PROJECT`. Thay `TEN_ENTITY` và `TEN_PROJECT` bằng workspace và project riêng. Lưu API key trong Kaggle Secrets với tên `WANDB_API_KEY` và cấp quyền cho notebook. Nếu chạy local, đăng nhập bằng `wandb login`.

## Chạy local

Các lệnh nhiều dòng bên dưới dùng dấu `\` của Bash. Trong PowerShell, viết lệnh trên một dòng hoặc thay dấu nối dòng bằng backtick. Trong cell Kaggle, thêm `!` trước lệnh shell; không thêm `!` khi chạy trong terminal.

### Cài môi trường

```bash
git clone https://github.com/DungVu06/DL26-Polyp-Segmentation.git
cd DL26-Polyp-Segmentation
python -m venv .venv
```

Kích hoạt môi trường bằng lệnh tương ứng.

- PowerShell trên Windows dùng `.\.venv\Scripts\Activate.ps1`.
- Bash trên Linux hoặc macOS dùng `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

Nếu chạy bằng GPU NVIDIA, chạy lại 2 lệnh:

```bash
python -m pip uninstall -y torch torchvision
```

```bash
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

### Kiểm tra dữ liệu, train và test

Chạy từ thư mục gốc của repo. KaggleHub tự tải dataset ở lần đầu. Nếu đã có dữ liệu, thêm `'dataset.root_dir=/duong/dan/Kvasir-SEG' dataset.download=false` vào cả ba lệnh dưới đây và sửa đường dẫn theo máy.

```bash
python test_env.py \
    dataset.batch_size=1 \
    dataset.num_workers=0

python train.py \
    model=transunet \
    loss=bce_dice \
    optimizer=adamw \
    scheduler=plateau \
    project.run_id=local01 \
    trainer.device=cuda \
    logger=none

python evaluate.py \
    model=transunet \
    loss=bce_dice \
    project.run_id=local01 \
    project.mode=test \
    trainer.device=cuda \
    logger=none \
    evaluation.checkpoint_path=outputs/checkpoints/transunet_local01/best.ckpt \
    evaluation.tune_threshold=true
```

`evaluation.tune_threshold=true` chọn threshold theo Dice trên validation rồi dùng threshold đó để tính Dice và IoU trên test. Khi bỏ override này, ngưỡng mặc định là `0.5`.

`test_env.py` đọc một batch và kiểm tra forward pass. Nếu chạy trên CPU, dùng `trainer.device=cpu` trong lệnh train và evaluate. Nếu muốn log online, chạy `wandb login` rồi thay `logger=none` ở cả hai lệnh thứ hai và thứ ba bằng `logger=wandb logger.mode=online logger.entity=TEN_ENTITY project.name=TEN_PROJECT`, thay các tên viết hoa bằng workspace và project.

Khi đổi mô hình, truyền cùng cấu hình mô hình và preprocessing cho cả train và test. Ví dụ, chọn SegFormer B4 bằng `model=segformer model.model_name=nvidia/mit-b4`. Xem các tham số của dataset, model, loss, optimizer, scheduler và trainer trong [`configs/`](configs/).

### Vị trí đầu ra

| Tệp hoặc thư mục | Nội dung |
| --- | --- |
| `outputs/hydra/<run_name>/.hydra/` | Cấu hình và CLI override của lần chạy. |
| `outputs/checkpoints/<model>_<run_id>/best.ckpt` | Checkpoint được chọn trên validation. Với các thực nghiệm dùng EMA, chỉ định `best-ema.ckpt` khi gọi `evaluate.py` nếu muốn test trọng số EMA. |
| `outputs/predictions/<model>_<run_id>_test/` | Mask PNG của 100 ảnh tập test xuất từ `evaluate.py` với `project.mode=test`. |

### Đánh giá SAM

`eval_sam_auto.py` dùng SAM 1 ViT-B (`facebook/sam-vit-base`), giữ nguyên trọng số khi suy luận.

**SAM auto:** tạo lưới điểm 8×8, sinh mask ứng viên và chọn mask có điểm chất lượng do SAM dự đoán cao nhất. Đây là zero-shot với prompt tự động; quy tắc chọn mask không bảo đảm chọn đúng polyp.

```bash
python eval_sam_auto.py \
    +sam_mode=auto +sam_grid_size=8 +sam_threshold=0.5 \
    dataset.batch_size=1 dataset.download=true \
    project.run_id=sam-auto-grid8 project.mode=test project.seed=42 \
    logger=none
```

**U-Net → SAM box:** dùng mask dự đoán của U-Net ở ngưỡng đã chọn để tạo box cho SAM. Script chấm cả U-Net baseline và kết quả sau SAM. SAM không học thêm.

Để tái lập thiết lập trong báo cáo, tải `checkpoints/ut13/best.ckpt` từ thư mục Google Drive ở mục **Tra cứu thực nghiệm** và đặt file theo đường dẫn đó trong repo. Đây là checkpoint mặc định của chế độ `unet_box`. Chạy lệnh sau với `logger=none` để đánh giá mà không cần tài khoản W&B.

```bash
python eval_sam_auto.py \
    +sam_mode=unet_box \
    +unet_checkpoint=checkpoints/ut13/best.ckpt \
    +unet_threshold=0.5 +sam_threshold=0.5 \
    dataset.batch_size=1 dataset.download=true \
    project.run_id=unet-ut13-sam-box project.mode=test project.seed=42 \
    logger=none
```

Nếu lưu checkpoint ở nơi khác, sửa `+unet_checkpoint` theo đường dẫn thực tế. Script khôi phục kiến trúc, kích thước ảnh và eval transform theo config checkpoint U-Net. Nếu dataset đã có, dùng `'dataset.root_dir=/duong/dan/Kvasir-SEG' dataset.download=false`.

`+unet_threshold` điều khiển mask U-Net dùng tạo box; `+sam_threshold` điều khiển mask đầu ra SAM. Đây là đặt ngưỡng thủ công, chưa có bước tự động tune trên validation trong script này.

Kết quả lưu tại `outputs/sam-auto/<run_id>/`: mask PNG từng ảnh và `metrics.json`. File JSON có Dice/IoU sau SAM; chế độ `unet_box` có thêm `unet_baseline`.

### Chạy demo trực quan hóa

Chạy hai lệnh dưới đây từ thư mục gốc repo sau khi kích hoạt môi trường Python.

**1. Xuất kết quả test.** Tải file `checkpoints/st23/best-ema.ckpt` từ thư mục Google Drive ở mục **Tra cứu thực nghiệm**.

Trong lệnh dưới đây, `--data-root` trỏ tới thư mục `Kvasir-SEG` chứa trực tiếp cả hai thư mục `images/` và `masks/`. Nếu dữ liệu nằm ở nơi khác, thay `"datasets/kvasir-seg/Kvasir-SEG"` bằng đường dẫn thực tế. Nếu checkpoint nằm ở nơi khác, thêm `--checkpoint "đường/dẫn/best-ema.ckpt"`.

```bash
python export_test.py --data-root "datasets/kvasir-seg/Kvasir-SEG" --output outputs/b4-st23-ema-test
```

Lệnh xuất 100 ảnh test ở ngưỡng mặc định `0.5`. Trọng số được đọc từ checkpoint tải về.

**2. Mở demo.** Chạy lệnh sau khi export hoàn tất.

```bash
python -m streamlit run demo.py --server.headless true --server.address 127.0.0.1 --server.port 8501
```

Mở [demo trên máy local](http://127.0.0.1:8501). Demo tự đọc `outputs/b4-st23-ema-test`, hiển thị ảnh và tính lại điểm khi đổi threshold.

Folder kết quả cần có cấu trúc:

```text
outputs/b4-st23-ema-test/
├── metrics.json
├── per-image.csv
├── figures/                 # Hình đã xuất cho từng ảnh
└── probabilities/           # Một file <tên_ảnh>.npz cho mỗi dòng CSV
```

Thanh threshold hoạt động khi có đủ file `probabilities/*.npz` tương ứng với các ảnh trong `per-image.csv`. Có thể chạy export trên Kaggle rồi tải cả thư mục kết quả về máy để mở trong demo.

Trong sidebar, dùng **Threshold phân đoạn**, **Khoảng Dice của ảnh**, thứ tự sắp xếp và tìm tên ảnh để khám phá kết quả. Bật **Hiển thị bộ ảnh sau lọc** rồi đặt **Số ảnh hiển thị tối đa** để giới hạn số ảnh visualize. Mỗi ảnh có Dice/IoU riêng cùng ảnh gốc, ground truth overlay và TP/FP/FN overlay (xanh lá/tím hồng/xanh dương).
