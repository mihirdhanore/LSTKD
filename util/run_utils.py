# -*- coding: utf-8 -*-
"""Shared helpers for training/testing/benchmarking runs.

Everything a run produces lives in <checkpoints_dir>/<name>/ (default C:/lstkd_runs/<name>):
config.json, epoch_metrics.csv, train_state files, final_test.csv, benchmark.csv, images.
"""
import csv
import json
import os
import platform
import random
import re
import subprocess
import sys
import time

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from util.image_pool import ImagePool

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_SIZE = 256  # every test loader (per-epoch test, test.py) loads and crops 256x256 test images

# KAIST test day sets. Scene names follow the KAIST multispectral benchmark set list
# (set06 day/campus, set07 day/downtown, set08 day/road). We could not re-verify this
# against the official README online, so the CSVs label them as unverified.
KAIST_SCENES = {'set06': 'campus', 'set07': 'downtown', 'set08': 'road'}
KAIST_SCENES_VERIFIED = False
SET_RE = re.compile(r'(set\d\d)_')


def run_dir(opt):
    path = os.path.join(opt.checkpoints_dir, opt.name)
    os.makedirs(path, exist_ok=True)
    return path


# ----------------------------------------------------------------------------- images / metrics
def tensor_to_uint8(t):
    """[-1,1] tensor (N,C,H,W) -> HxWxC uint8 of the first image (same conversion the code always used)."""
    img = ((t.detach() + 1) / 2) * 255
    return np.clip(img.cpu().numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)


def ssim_uint8(label, result):
    return structural_similarity(label, result, channel_axis=(-1 if label.ndim == 3 else None), data_range=255)


def psnr_uint8(label, result):
    return peak_signal_noise_ratio(label, result, data_range=255)


def compute_metrics(model, label, result, impl='skimage'):
    """SSIM/PSNR on uint8 images. 'skimage' is the same for every model (used for comparisons);
    'model' calls the model's own get_ssim/get_psnr (old behaviour; pix2pix uses pytorch_ssim there)."""
    if impl == 'model':
        return model.get_ssim(label, result), model.get_psnr(label, result)
    return ssim_uint8(label, result), psnr_uint8(label, result)


def kaist_set_id(path):
    m = SET_RE.search(os.path.basename(path))
    return m.group(1) if m else 'unknown'


# ----------------------------------------------------------------------------- environment / config
def git_commit():
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        commit = out.stdout.strip() if out.returncode == 0 else None
        dirty = subprocess.run(['git', 'status', '--porcelain'], cwd=PROJECT_ROOT, capture_output=True,
                               text=True, timeout=10)
        return commit, (bool(dirty.stdout.strip()) if dirty.returncode == 0 else None)
    except Exception:
        return None, None


def gpu_driver():
    try:
        import pynvml
        pynvml.nvmlInit()
        v = pynvml.nvmlSystemGetDriverVersion()
        pynvml.nvmlShutdown()
        return v.decode() if isinstance(v, bytes) else v
    except Exception:
        return None


def env_info():
    commit, dirty = git_commit()
    info = {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'gpu_driver': gpu_driver(),
        'git_commit': commit,
        'git_dirty': dirty,
        'command': ' '.join(sys.argv),
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    return info


def _jsonable(v):
    if isinstance(v, float) and (v == float('inf') or v != v):
        return str(v)
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return str(v)


def write_json(path, data):
    with open(path, 'w') as f:
        json.dump(_jsonable(data), f, indent=2)


# ----------------------------------------------------------------------------- CSV
def append_csv_row(path, row, fieldnames):
    """Append a dict row; writes the header if the file is new/empty."""
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)


def write_csv(path, rows, fieldnames):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- RNG / train state
def get_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def _image_pools(model):
    return {k: v for k, v in vars(model).items() if isinstance(v, ImagePool)}


def save_train_state(model, path, epoch, extra):
    """Optimizers, schedulers, epoch, RNG states and image pools, so a resumed run continues exactly."""
    pools = {k: {'num_imgs': getattr(p, 'num_imgs', 0), 'images': [im.cpu() for im in getattr(p, 'images', [])]}
             for k, p in _image_pools(model).items()}
    state = {
        'epoch': epoch,
        'optimizers': [o.state_dict() for o in model.optimizers],
        'schedulers': [s.state_dict() for s in model.schedulers],
        'image_pools': pools,
        'rng': get_rng_state(),
    }
    state.update(extra)
    torch.save(state, path)


def load_train_state(model, path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    for o, sd in zip(model.optimizers, state['optimizers']):
        o.load_state_dict(sd)
    for s, sd in zip(model.schedulers, state['schedulers']):
        s.load_state_dict(sd)
    for k, p in _image_pools(model).items():
        saved = state.get('image_pools', {}).get(k)
        if saved is not None and p.pool_size > 0:
            p.num_imgs = saved['num_imgs']
            p.images = [im.to(model.device) for im in saved['images']]
    return state


def peak_mem_mb():
    return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0
