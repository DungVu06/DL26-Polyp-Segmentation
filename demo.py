"""Local viewer: streamlit run demo_b4.py."""
from pathlib import Path
import csv
import json
import numpy as np
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent
COLORS = {'TP': np.array([40,220,100]), 'FP': np.array([255,0,255]), 'FN': np.array([30,150,255])}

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

st.set_page_config(page_title='SegFormer B4 · Test explorer', layout='wide')
st.title('SegFormer B4 · Test explorer')
st.caption('Khám phá kết quả từng ảnh • TP xanh lá / FP tím hồng / FN xanh dương')
folder = Path(st.sidebar.text_input('Folder kết quả', str(ROOT/'outputs/b4-st23-ema-test'), key='folder'))
if not (folder/'per-image.csv').is_file():
    st.info('Chọn folder có per-image.csv và metrics.json.'); st.stop()
stamp = ((folder/'per-image.csv').stat().st_mtime_ns,
         tuple((p.name,p.stat().st_mtime_ns) for p in sorted((folder/'probabilities').glob('*.npz'))))
rows, summary, bundles = load_data(str(folder), stamp)
dynamic = len(bundles) == len(rows) and bool(rows)
threshold = st.sidebar.slider('Threshold phân đoạn', .01, .99, float(summary.get('threshold',.5)), .01,
                              disabled=not dynamic, key='threshold')
if not dynamic:
    threshold = float(summary.get('threshold', .5))
    st.sidebar.info('Đang xem mask đã lưu. Cần đủ file probabilities/*.npz để thay đổi threshold thật.')
    st.sidebar.code('python export_test.py --output outputs/b4-st23-ema-test')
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
st.caption('Danh sách ảnh sau lọc')
st.dataframe(filtered, hide_index=True, width='stretch')
