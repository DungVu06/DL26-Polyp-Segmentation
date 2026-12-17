"""Local viewer: streamlit run demo.py."""
from pathlib import Path
import csv
import hashlib
import json
import logging
import os

from filelock import FileLock
import numpy as np
from PIL import Image
import streamlit as st

from src.utils.drive import ensure_drive_checkpoint

ROOT = Path(__file__).resolve().parent
DEFAULT_FOLDER = ROOT / 'outputs/b4-st23-ema-test'
COLORS = {'TP': np.array([40,220,100]), 'FP': np.array([255,0,255]), 'FN': np.array([30,150,255])}


def has_results(folder):
    return (folder / 'per-image.csv').is_file() and (folder / 'metrics.json').is_file()


def run_inference(folder, checkpoint_path, data_root):
    import cv2
    import torch
    from hydra.utils import instantiate
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from omegaconf import OmegaConf

    split_file = ROOT / 'kvasir-seg.json'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_config = {**config['model'], 'pretrained': False}
    model = instantiate(OmegaConf.create(model_config)).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    epoch = checkpoint.get('epoch')
    del checkpoint

    dataset_config = dict(config['dataset'])
    dataset_config.update(
        root_dir=str(data_root), split_file=str(split_file), download=False,
        batch_size=1, num_workers=0, persistent_workers=False,
        train_transform=dataset_config['eval_transform'],
    )
    data = instantiate(OmegaConf.create(dataset_config))
    data.setup()
    test_count = len(data.splits['test'])
    if test_count != 100:
        raise ValueError(f'Tập test phải có 100 ảnh, hiện có {test_count}.')

    for subfolder in ('probabilities', 'figures', 'predictions', 'error_masks'):
        (folder / subfolder).mkdir(parents=True, exist_ok=True)
    threshold = 0.5
    rows = []
    progress = st.progress(0, text=f'Đã xử lý 0/{test_count} ảnh')
    try:
        with torch.inference_mode():
            for images, masks, (name,) in data.test_dataloader():
                logits = model(images.to(device))
                if logits.shape != masks.shape or not torch.isfinite(logits).all():
                    raise ValueError(f'Dự đoán không hợp lệ cho ảnh {name}.')
                probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
                target = masks[0, 0].numpy() > 0.5
                prediction = probability >= threshold
                measures = score(prediction, target)
                stem = Path(name).stem
                original_path = data.dataset_root / 'images' / name
                original = cv2.imdecode(np.frombuffer(original_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                rgb = cv2.cvtColor(cv2.resize(original, (target.shape[1], target.shape[0])), cv2.COLOR_BGR2RGB)

                np.savez_compressed(folder / 'probabilities' / f'{stem}.npz',
                                    probability=probability, ground_truth=target, image=rgb)
                Image.fromarray(prediction.astype(np.uint8) * 255).save(folder / 'predictions' / f'{stem}.png')

                errors = np.zeros_like(rgb)
                for label, region in [('TP', prediction & target), ('FP', prediction & ~target), ('FN', ~prediction & target)]:
                    errors[region] = COLORS[label]
                Image.fromarray(errors).save(folder / 'error_masks' / f'{stem}.png')
                truth_overlay = rgb.copy()
                truth_overlay[target] = 0.35 * rgb[target] + 0.65 * COLORS['TP']
                error_overlay = rgb.copy()
                foreground = prediction | target
                error_overlay[foreground] = 0.15 * rgb[foreground] + 0.85 * errors[foreground]

                figure = Figure(figsize=(12, 4))
                FigureCanvasAgg(figure)
                for ax, panel, title in zip(figure.subplots(1, 3), [rgb, truth_overlay, error_overlay],
                                            ['Image', 'Ground truth overlay', 'TP / FP / FN overlay']):
                    ax.imshow(panel, interpolation='nearest')
                    ax.set_title(title)
                    ax.set_axis_off()
                figure.suptitle(f"{stem} | Dice {measures['dice']:.5f} | IoU {measures['iou']:.5f}")
                figure.legend(handles=[Patch(color=color / 255, label=key) for key, color in COLORS.items()],
                              loc='lower center', ncol=3)
                figure.tight_layout(rect=(0, 0.07, 1, 0.92))
                figure.savefig(folder / 'figures' / f'{stem}.png', dpi=160)
                figure.clear()

                rows.append({'filename': name, **measures, 'TN': int((~prediction & ~target).sum())})
                progress.progress(len(rows) / test_count, text=f'Đã xử lý {len(rows)}/{test_count} ảnh')
    finally:
        progress.empty()

    with (folder / 'per-image.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals = {key: sum(row[key] for row in rows) for key in COLORS}
    tp, fp, fn = (totals[key] for key in ('TP', 'FP', 'FN'))
    summary = dict(checkpoint=str(checkpoint_path), images=test_count, threshold=threshold,
                   image_size=dataset_config['image_size'], model_config=config['model'], epoch=epoch,
                   split_sha256=hashlib.sha256(split_file.read_bytes()).hexdigest(), **totals,
                   dice=(2 * tp + 1e-7) / (2 * tp + fp + fn + 1e-7),
                   iou=(tp + 1e-7) / (tp + fp + fn + 1e-7))
    summary_temp = folder / 'metrics.json.tmp'
    summary_temp.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    summary_temp.replace(folder / 'metrics.json')


def generate_results(folder, run_code, entry):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder) + '.lock'):
        if has_results(folder):
            return
        data_root = ROOT / os.environ.get('POLYP_DATA_ROOT', 'datasets/kvasir-seg/Kvasir-SEG')
        if not all((data_root / name).is_dir() for name in ('images', 'masks')):
            raise FileNotFoundError(f'Thiếu images/ hoặc masks/ trong {data_root}. Đặt POLYP_DATA_ROOT tới thư mục Kvasir-SEG.')
        checkpoint_override = os.environ.get('POLYP_CHECKPOINT') if run_code == 'st23' else None
        if checkpoint_override:
            checkpoint = ROOT / checkpoint_override
            if not checkpoint.is_file():
                raise FileNotFoundError(f'Thiếu checkpoint tại {checkpoint}. Kiểm tra POLYP_CHECKPOINT.')
        else:
            with st.spinner(f'Đang chuẩn bị checkpoint {run_code} từ máy hoặc Google Drive.'):
                checkpoint = ensure_drive_checkpoint(ROOT / entry['path'], entry['drive_id'])
        run_inference(folder, checkpoint, data_root)


@st.cache_data
def load_data(folder, stamp):
    folder = Path(folder)
    rows = list(csv.DictReader((folder/'per-image.csv').open(encoding='utf-8-sig')))
    summary = json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    bundles = {}
    for row in rows:
        stem = Path(row['filename']).stem
        path = folder/'probabilities'/f'{stem}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as data:
                bundles[row['filename']] = {key: data[key] for key in ['probability','ground_truth','image']}
    return rows, summary, bundles

def score(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    return dict(TP=tp, FP=fp, FN=fn, dice=(2*tp+1e-7)/(2*tp+fp+fn+1e-7), iou=(tp+1e-7)/(tp+fp+fn+1e-7))

st.set_page_config(page_title='SegFormer · Test explorer', layout='wide')
checkpoint_registry = json.loads((ROOT / 'configs/segformer_demo_checkpoints.json').read_text(encoding='utf-8'))
run_code = st.sidebar.selectbox('Mã run SegFormer', list(checkpoint_registry),
                                index=list(checkpoint_registry).index('st23'), key='run_code')
run_folder = DEFAULT_FOLDER if run_code == 'st23' else ROOT / 'outputs' / f'segformer-{run_code}-test'
st.title(f'SegFormer · Kết quả test {run_code}')
st.caption('Khám phá kết quả từng ảnh • TP xanh lá / FP tím hồng / FN xanh dương')
custom_folder = st.sidebar.text_input('Folder kết quả', placeholder=str(run_folder.relative_to(ROOT)), key='folder').strip()
folder = (ROOT / custom_folder).resolve() if custom_folder else run_folder.resolve()
if not has_results(folder):
    if folder != run_folder.resolve():
        st.info('Chọn folder có per-image.csv và metrics.json.')
        st.stop()
    try:
        with st.spinner(f'Đang chuẩn bị kết quả test cho {run_code}. Lần đầu có thể mất vài phút.', show_time=True):
            generate_results(folder, run_code, checkpoint_registry[run_code])
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    except Exception as error:
        logging.getLogger(__name__).exception('Demo inference failed')
        st.error(str(error))
        st.stop()
stamp = ((folder/'per-image.csv').stat().st_mtime_ns, (folder/'metrics.json').stat().st_mtime_ns,
         tuple((p.name,p.stat().st_mtime_ns) for p in sorted((folder/'probabilities').glob('*.npz'))))
rows, summary, bundles = load_data(str(folder), stamp)
dynamic = len(bundles) == len(rows) and bool(rows)
threshold = st.sidebar.slider('Threshold phân đoạn', .01, .99, float(summary.get('threshold',.5)), .01,
                              disabled=not dynamic, key='threshold')
if not dynamic:
    threshold = float(summary.get('threshold', .5))
    st.sidebar.info('Đang xem mask đã lưu. Cần đủ file probabilities/*.npz để thay đổi threshold thật.')
dice_range = st.sidebar.slider('Khoảng Dice của ảnh', 0., 1., (0.,1.), .01, key='dice_range')
order = st.sidebar.selectbox('Sắp xếp Dice', ['Thấp → cao','Cao → thấp'], key='order')
search = st.sidebar.text_input('Tìm tên ảnh', key='search')
alpha = st.sidebar.slider('Độ đậm overlay', .1, 1., .8, .05, key='alpha', disabled=not dynamic)
records = []
for row in rows:
    name = row['filename']
    values = score(bundles[name]['probability'] >= threshold, bundles[name]['ground_truth'].astype(bool)) if dynamic else {k:float(row[k]) for k in ['dice','iou','TP','FP','FN']}
    records.append(dict(filename=name, **values))
filtered = sorted([r for r in records if dice_range[0] <= r['dice'] <= dice_range[1] and search.lower() in r['filename'].lower()],key=lambda r:r['dice'],reverse=order=='Cao → thấp')
tp,fp,fn = (sum(r[k] for r in records) for k in ['TP','FP','FN'])
cols = st.columns(4)
for col,label,value in zip(cols,['Ảnh sau lọc','Dice toàn test','IoU toàn test','Threshold'],[f'{len(filtered)}/{len(records)}',f'{(2*tp+1e-7)/(2*tp+fp+fn+1e-7):.5f}',f'{(tp+1e-7)/(tp+fp+fn+1e-7):.5f}',f'{threshold:.2f}']):
    col.metric(label,value)
st.caption('Metric toàn test gộp pixel trên tất cả ảnh; bộ lọc Dice chỉ chọn ảnh để xem.')
if not filtered:
    st.info('Không có ảnh trong khoảng đã chọn. Hãy mở rộng khoảng Dice.'); st.stop()
name = st.selectbox('Chọn ảnh', [r['filename'] for r in filtered], format_func=lambda n: f"{n} · Dice {next(r['dice'] for r in filtered if r['filename']==n):.5f}", key='image')
selected = next(r for r in filtered if r['filename']==name)
st.subheader(f"Dice {selected['dice']:.5f} · IoU {selected['iou']:.5f}")
st.caption(f"TP {int(selected['TP']):,} · FP {int(selected['FP']):,} · FN {int(selected['FN']):,}")
if dynamic:
    data = bundles[name]; image = data['image']; gt = data['ground_truth'].astype(bool); pred = data['probability'] >= threshold
    gt_view = image.copy(); gt_view[gt] = (image[gt]*(1-alpha)+COLORS['TP']*alpha).astype(np.uint8)
    error_view = image.copy()
    for label,region in [('TP',pred&gt),('FP',pred&~gt),('FN',~pred&gt)]:
        error_view[region] = (image[region]*(1-alpha)+COLORS[label]*alpha).astype(np.uint8)
    for col,title,panel in zip(st.columns(3),['Ảnh gốc','Ground truth overlay','TP / FP / FN overlay'],[image,gt_view,error_view]):
        col.image(panel, caption=title, alt=f'{title} của {name}', width='stretch')
else:
    figure = folder/'figures'/f'{Path(name).stem}.png'
    if figure.is_file(): st.image(str(figure), alt=f'Ảnh gốc, ground truth và TP FP FN của {name}', width='stretch')
    else: st.warning('Không tìm thấy hình đã xuất cho ảnh này.')
    st.caption('Độ đậm overlay cố định trong ảnh đã lưu; điều khiển overlay dùng khi có dữ liệu xác suất.')
st.divider()
show_gallery = st.sidebar.checkbox('Hiển thị bộ ảnh sau lọc', key='show_gallery')
limit = st.sidebar.number_input('Số ảnh hiển thị tối đa', min_value=1, max_value=max(1,len(records)), value=min(6,len(records)), step=1, key='image_limit')
if show_gallery:
    st.subheader(f'Bộ ảnh sau lọc · {min(int(limit),len(filtered))}/{len(filtered)} ảnh')
    st.caption('Giới hạn chỉ áp dụng phần visualize; metric toàn test và danh sách số liệu giữ nguyên.')
    for record in filtered[:int(limit)]:
        filename = record['filename']
        st.markdown(f"**{filename} · Dice {record['dice']:.5f} · IoU {record['iou']:.5f}**")
        if dynamic:
            item = bundles[filename]
            rgb = item['image']; target = item['ground_truth'].astype(bool)
            prediction = item['probability'] >= threshold
            truth_overlay = rgb.copy()
            truth_overlay[target] = (rgb[target]*(1-alpha)+COLORS['TP']*alpha).astype(np.uint8)
            errors = rgb.copy()
            for label, region in [('TP',prediction & target),('FP',prediction & ~target),('FN',~prediction & target)]:
                errors[region] = (rgb[region]*(1-alpha)+COLORS[label]*alpha).astype(np.uint8)
            for col,title,panel in zip(st.columns(3),['Ảnh gốc','Ground truth overlay','TP / FP / FN overlay'],[rgb,truth_overlay,errors]):
                col.image(panel,caption=title,alt=f'{title} của {filename}',width='stretch')
        else:
            path = folder/'figures'/f'{Path(filename).stem}.png'
            if path.is_file():
                st.image(str(path),alt=f'Kết quả phân đoạn của {filename}',width='stretch')
st.caption('Danh sách ảnh sau lọc')
st.dataframe(filtered, hide_index=True, width='stretch')
