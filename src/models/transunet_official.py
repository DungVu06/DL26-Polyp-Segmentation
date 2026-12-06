import sys
import subprocess
import hashlib
import copy
from pathlib import Path

import numpy as np
from torch import nn


class _PretrainedWeights:
    def __init__(self, archive):
        self.archive = archive

    def __getitem__(self, key):
        return self.archive[key.replace('\\', '/')]


class OfficialTransUNet(nn.Module):
    def __init__(self, source_dir, weights_path, name='transunet_official', input_size=224,
                 out_channels=1, n_skip=3, download=True, dropout: float | None = None):
        super().__init__()
        del name
        source = Path(source_dir).expanduser().resolve()
        weights = Path(weights_path).expanduser().resolve()
        if download and not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(['git', 'clone', 'https://github.com/Beckschen/TransUNet.git', str(source)], check=True)
            subprocess.run(['git', '-C', str(source), 'checkout', '--detach',
                            '02ef0010b36eb8328b5e689eadaf613602edf9b8'], check=True)
        if download and not weights.exists():
            from huggingface_hub import hf_hub_download

            weights = Path(hf_hub_download(repo_id='ccf92/ViT_IQA_Model',
                                            filename='R50+ViT-B_16.npz',
                                            revision='66c238e'))
            with weights.open('rb') as file:
                digest = hashlib.file_digest(file, 'sha256').hexdigest()
            if digest != 'ff009bf39bb4f9198b834cfe46aba2bfdaf730e933ab3e3c4b1edf4226eaafbe':
                raise ValueError(f'Pretrained weights checksum mismatch: {weights}')
        if not (source / 'networks' / 'vit_seg_modeling.py').is_file():
            raise FileNotFoundError(f'Official TransUNet source not found: {source}')
        if not weights.is_file():
            raise FileNotFoundError(f'Official pretrained weights not found: {weights}')
        sys.path.insert(0, str(source))
        from networks.vit_seg_modeling import CONFIGS, VisionTransformer

        config = copy.deepcopy(CONFIGS['R50-ViT-B_16'])
        if dropout is not None:
            config.transformer.dropout_rate = dropout
        config.n_classes = out_channels
        config.n_skip = n_skip
        config.patches.grid = (input_size // 16, input_size // 16)
        self.model = VisionTransformer(config, img_size=input_size, num_classes=out_channels)
        with np.load(weights) as pretrained:
            self.model.load_from(_PretrainedWeights(pretrained))

    def forward(self, x):
        return self.model(x)
