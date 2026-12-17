"""Export all test predictions from a local checkpoint or a W&B artifact."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from tqdm import tqdm


DEFAULT_CHECKPOINT = Path('checkpoints/st23/best-ema.ckpt')


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT,
                        help=f'Path to a local model checkpoint (default: {DEFAULT_CHECKPOINT.as_posix()})')
    source.add_argument('--artifact', help='Download this W&B artifact explicitly')
    parser.add_argument('--data-root', help='Directory containing images/ and masks/')
    parser.add_argument('--split', default='kvasir-seg.json')
    parser.add_argument('--output', default='outputs/b4-st23-ema-test')
    parser.add_argument('--threshold', type=float, default=.5)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        raise ValueError('threshold must lie between zero and one')
    checkpoint_path = args.checkpoint
    if args.artifact:
        import wandb

        artifact = wandb.Api(timeout=120).artifact(args.artifact, type='model')
        folder = Path(artifact.download())
        candidates = [p for p in folder.rglob('*') if p.suffix in {'.ckpt', '.pt', '.pth'}]
        if len(candidates) != 1:
            raise RuntimeError(f'Expected one checkpoint: {candidates}')
        checkpoint_path = candidates[0]
        provenance = {'artifact': args.artifact, 'digest': artifact.digest}
    else:
        if not checkpoint_path.is_file():
            parser.error(f'Checkpoint not found: {checkpoint_path}. Download it from the Google Drive '
                         'folder linked in README.md, or pass --checkpoint with an existing file.')
        provenance = {'checkpoint': str(checkpoint_path)}
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    cfg = checkpoint['config']
    if OmegaConf.is_config(cfg):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    print('Restored model config:', cfg['model'])
    model_cfg = dict(cfg['model']); model_cfg['pretrained'] = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = instantiate(OmegaConf.create(model_cfg)).to(device).eval()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    dataset_cfg = dict(cfg['dataset'])
    dataset_cfg.update(root_dir=args.data_root, split_file=str(Path(args.split).resolve()),
                       download=not bool(args.data_root), batch_size=1,
                       num_workers=0, persistent_workers=False)
    # Only evaluation is needed; do not instantiate obsolete training profiles.
    dataset_cfg['train_transform'] = dataset_cfg['eval_transform']
    data = instantiate(OmegaConf.create(dataset_cfg)); data.setup()
    if len(data.splits['test']) != 100:
        raise ValueError(f"Expected 100 test images, got {len(data.splits['test'])}")
    output = Path(args.output)
    for sub in ['figures', 'predictions', 'error_masks', 'probabilities']:
        (output/sub).mkdir(parents=True, exist_ok=True)
    colors = {'TP': (40, 220, 100), 'FP': (255, 0, 255), 'FN': (30, 150, 255)}
    rows = []
    with torch.inference_mode():
        for images, masks, names in tqdm(data.test_dataloader(), total=100):
            logits = model(images.to(device))
            assert logits.shape == masks.shape and torch.isfinite(logits).all()
            probability = torch.sigmoid(logits)[0,0].cpu().numpy()
            pred = probability >= args.threshold
            gt = masks[0,0].numpy() > .5
            tp, fp, fn, tn = pred & gt, pred & ~gt, ~pred & gt, ~pred & ~gt
            counts = {key: int(value.sum()) for key,value in [('TP',tp),('FP',fp),('FN',fn),('TN',tn)]}
            dice = (2*counts['TP']+1e-7)/(2*counts['TP']+counts['FP']+counts['FN']+1e-7)
            iou = (counts['TP']+1e-7)/(counts['TP']+counts['FP']+counts['FN']+1e-7)
            name=names[0]; stem=Path(name).stem
            raw=cv2.imdecode(np.fromfile(data.dataset_root/'images'/name,dtype=np.uint8),cv2.IMREAD_COLOR)
            image=cv2.cvtColor(cv2.resize(raw,(gt.shape[1],gt.shape[0])),cv2.COLOR_BGR2RGB)
            np.savez_compressed(output/'probabilities'/f'{stem}.npz',
                                probability=probability, image=image, ground_truth=gt)
            error=np.zeros_like(image)
            for key,region in [('TP',tp),('FP',fp),('FN',fn)]: error[region]=colors[key]
            gt_overlay=image.copy()
            gt_overlay[gt]=(image[gt]*.35+np.array(colors['TP'])*.65).astype(np.uint8)
            error_overlay=image.copy()
            foreground=tp | fp | fn
            error_overlay[foreground]=(image[foreground]*.15+error[foreground]*.85).astype(np.uint8)
            fig,axes=plt.subplots(1,3,figsize=(12,4))
            for ax,panel,title in zip(axes,[image,gt_overlay,error_overlay],['Image','Ground truth overlay','TP / FP / FN overlay']):
                ax.imshow(panel,interpolation='nearest');ax.set_title(title);ax.axis('off')
            fig.suptitle(f'{stem} | Dice {dice:.5f} | IoU {iou:.5f}',fontsize=13)
            fig.legend(handles=[Patch(color=np.array(c)/255,label=k) for k,c in colors.items()],loc='lower center',ncol=3)
            fig.tight_layout(rect=(0,.07,1,.92));fig.savefig(output/'figures'/f'{stem}.png',dpi=160);plt.close(fig)
            from PIL import Image
            Image.fromarray(pred.astype(np.uint8)*255).save(output/'predictions'/f'{stem}.png')
            Image.fromarray(error).save(output/'error_masks'/f'{stem}.png')
            rows.append(dict(filename=name,dice=dice,iou=iou,**counts))
    with (output/'per-image.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    totals={key:sum(r[key] for r in rows) for key in colors}
    summary=dict(**provenance,images=len(rows),threshold=args.threshold,
                 image_size=dataset_cfg['image_size'],model_config=cfg['model'],epoch=checkpoint.get('epoch'),
                 split_sha256=hashlib.sha256(Path(args.split).read_bytes()).hexdigest(),**totals)
    summary['dice']=(2*totals['TP']+1e-7)/(2*totals['TP']+totals['FP']+totals['FN']+1e-7)
    summary['iou']=(totals['TP']+1e-7)/(totals['TP']+totals['FP']+totals['FN']+1e-7)
    (output/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    import shutil
    archive_path = shutil.make_archive(str(output), 'zip', output)
    print('ZIP:', ascii(archive_path))


if __name__=='__main__': main()
