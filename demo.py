# -*- coding: utf-8 -*-
"""Live presentation demo: teacher (LKAT-GAN) vs student (vs pix2pix) on KAIST thermal -> colour.

  python demo.py --teacher C:/lstkd_runs/lkat/best_net_G3.pth --student C:/lstkd_runs/<student_run>/best_net_<S>.pth
  python demo.py --teacher C:/lstkd_runs/lkat/best_net_G3.pth --baseline C:/lstkd_runs/pix2pix/best_net_G.pth
  python demo.py --teacher ... --student ... --baseline ... --device cpu --port 7860
  python demo.py --teacher C:/lstkd_runs/lkat_teacher/best_net_G3.pth                     (teacher only)
  python demo.py --teacher C:/lstkd_runs/lkat_teacher/best_net_G3.pth --compare_epoch 1   (vs its epoch-1 weights)
  python demo.py --teacher C:/lstkd_runs/lkat_teacher/best_net_G3.pth --student untrained (student speed/size only)

Then open http://127.0.0.1:7860. Needs gradio, which is not in requirements.txt:
  .venv\\Scripts\\pip.exe install "gradio>=5,<6"

Only the generators are built (same classes/constructor args as training), weights are loaded read-only and
nothing is trained. Measurements reuse benchmark.py (FLOPs, NVML power sampler: energy = avg power x time, as in
benchmark.csv) and util/run_utils.py (tensor_to_uint8, skimage SSIM/PSNR), so the numbers match the paper tables
(the demo uses batch 1 and far fewer runs, so expect more noise than benchmark.py's 300 iterations).

The UI has:
  Colorize and measure   warm-up + N timed runs per model, one model at a time, results table / banner / charts
  Stream sequence        consecutive frames of the first KAIST test sequence; every panel advances at its own speed
  Export                 PNGs + results.csv into <export_dir>/<timestamp>/ (the only thing this script writes)
"""
import argparse
import json
import os
import re
import sys
import threading
import time

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark import PowerSampler, count_flops
from data.image_folder import make_dataset
from models import networks
from models.lkat_model import LKAT_network
from util import run_utils as ru

SIZE = 256
SEQ_RE = re.compile(r'(set\d\d_V\d\d\d)_')
ROLES = [('teacher', 'Teacher (LKAT-GAN)'), ('earlier', 'Teacher (epoch %s)'), ('student', 'Student'),
         ('baseline', 'pix2pix')]
COLORS = {'teacher': '#4c72b0', 'earlier': '#8172b3', 'student': '#dd8452', 'baseline': '#55a868'}
SHORT = {'teacher': 'Teacher', 'earlier': 'Earlier epoch', 'student': 'Student',
         'baseline': 'pix2pix'}  # image titles while streaming
# names models/student_model.py may use for its generator (factory function or nn.Module class)
STUDENT_FACTORIES = ('LKATStudent_network', 'define_student', 'build_student', 'StudentGenerator', 'Student_network',
                     'StudentNetwork', 'LKAT_student', 'Student')
UNTRAINED = 'untrained'  # --student untrained: random-weight student, compute numbers only
PIP_HINT = '.venv\\Scripts\\pip.exe install "gradio>=5,<6"'


def get_args():
    p = argparse.ArgumentParser(description='LSTKD live demo', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--teacher', required=True, help='teacher generator checkpoint (<run>/<epoch>_net_G3.pth)')
    p.add_argument('--student', default='',
                   help="student generator checkpoint, or '%s' for random weights (speed/energy/size only, "
                        "no PSNR/SSIM)" % UNTRAINED)
    p.add_argument('--baseline', default='', help='pix2pix generator checkpoint (<run>/<epoch>_net_G.pth)')
    p.add_argument('--compare_epoch', default='',
                   help="also load <epoch>_net_G3.pth from the teacher's run folder (e.g. 1) to show training progress")
    p.add_argument('--student_width', type=int, default=None,
                   help="student width; default: 'student_width' in the run's config.json, else the class default")
    p.add_argument('--student_no_vit', action='store_true',
                   help="student without the ViT branch; default: 'student_no_vit' in the run's config.json")
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--runs', type=int, default=20, help='timed runs per model (UI slider 1-50)')
    p.add_argument('--warmup', type=int, default=5, help='warm-up runs per model before timing')
    p.add_argument('--min_energy_s', type=float, default=1.0,
                   help='keep running (untimed for latency) until the power window is at least this long; '
                        'NVML power updates too slowly for a 20 x 5 ms window')
    p.add_argument('--power_interval_ms', type=float, default=10.0, help='NVML power sampling interval')
    p.add_argument('--gallery', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     'datasets', 'kaist', 'test_all'),
                   help='aligned A_ir/B_rgb folder (same layout as --dataroot/--phase in training)')
    p.add_argument('--gallery_n', type=int, default=36, help='thumbnails shown (evenly spaced over the gallery)')
    p.add_argument('--stream_frames', type=int, default=200, help='frames of the stream sequence')
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--export_dir', default='C:/lstkd_runs/demo')
    args = p.parse_args()
    if args.compare_epoch:
        path = os.path.join(os.path.dirname(os.path.abspath(args.teacher)), '%s_net_G3.pth' % args.compare_epoch)
        if not os.path.exists(path):
            p.error('--compare_epoch %s: %s not found' % (args.compare_epoch, path))
    return args


# ----------------------------------------------------------------------------- checkpoints / models
def run_config(ckpt):
    """opt dict from the run's config.json (written by train_new.py), {} if missing."""
    path = os.path.join(os.path.dirname(os.path.abspath(ckpt)), 'config.json')
    try:
        with open(path) as f:
            return json.load(f).get('opt', {})
    except Exception:
        return {}


def checkpoint_epoch(ckpt):
    """'best' / 'latest' / '<epoch>' prefix of <epoch>_net_X.pth -> (epoch, test PSNR) from epoch_metrics.csv."""
    tag = os.path.basename(ckpt).split('_net_')[0]
    rows = ru.read_csv(os.path.join(os.path.dirname(os.path.abspath(ckpt)), 'epoch_metrics.csv'))
    if tag.isdigit():
        row = next((r for r in rows if r.get('epoch') == tag), None)
    elif tag == 'best':
        row = next((r for r in reversed(rows) if r.get('is_best') == '1'), None)
    elif tag == 'latest':
        row = rows[-1] if rows else None
    else:
        row = None
    if row is None:
        return (tag if tag.isdigit() else '?'), None
    return row['epoch'], float(row['test_psnr'])


def build_teacher(cfg):
    return LKAT_network()  # lkat_model.py: self.netG3 = LKAT_network()


def build_baseline(cfg):
    # same call as Pix2PixModel.initialize, but gpu_ids=[] (no DataParallel; the device is set by the demo)
    return networks.define_G(cfg.get('input_nc', 3), cfg.get('output_nc', 3), cfg.get('ngf', 32),
                             cfg.get('which_model_netG', 'gll'), cfg.get('norm', 'instance'),
                             not cfg.get('no_dropout', False), cfg.get('init_type', 'normal'), [])


def build_student(cfg, width, no_vit=False):
    try:
        from models import student_model
    except ImportError as e:
        sys.exit('--student given but models/student_model.py could not be imported (%s)' % e)
    width = width if width is not None else cfg.get('student_width')
    extra = {'use_vit': False} if (no_vit or cfg.get('student_no_vit')) else {}  # default: the class default (ViT on)
    for name in STUDENT_FACTORIES:
        factory = getattr(student_model, name, None)
        if factory is None:
            continue
        if width is None:
            return factory(**extra)
        for kw in ('width', 'student_width', 'out_planes', 'ngf'):
            try:
                return factory(**{kw: width}, **extra)
            except TypeError:
                pass
        sys.exit('%s in models/student_model.py takes none of width/student_width/out_planes/ngf; '
                 'edit build_student() in demo.py' % name)
    sys.exit('no student generator found in models/student_model.py (looked for %s); edit build_student() in demo.py'
             % ', '.join(STUDENT_FACTORIES))


def load_generator(net, ckpt):
    """Read-only state_dict load: strips DataParallel 'module.' prefixes, eval mode, no grads."""
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    if 'state_dict' in sd and isinstance(sd['state_dict'], dict):
        sd = sd['state_dict']
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
    own = net.state_dict()
    # old InstanceNorm checkpoints carry running stats the modules no longer have (as BaseModel.load_networks patches)
    for k in [k for k in sd if k not in own and k.rsplit('.', 1)[-1] in ('running_mean', 'running_var',
                                                                          'num_batches_tracked')]:
        sd.pop(k)
    net.load_state_dict(sd)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


class DemoModel:
    def __init__(self, key, label, ckpt, net):
        self.key, self.label, self.ckpt, self.net = key, label, ckpt, net
        self.untrained = ckpt == UNTRAINED
        if self.untrained:
            self.epoch, self.best_psnr = 'none (random weights, compute only)', None
        else:
            self.epoch, self.best_psnr = checkpoint_epoch(ckpt)
        self.params_m = sum(p.numel() for p in net.parameters()) / 1e6
        self.weight_mb = sum(t.numel() * t.element_size() for t in list(net.parameters()) + list(net.buffers())) / 2 ** 20
        self.flops_g = float('nan')

    def card(self):
        psnr = '' if self.best_psnr is None else ' · test PSNR %.2f dB' % self.best_psnr
        return ('### %s\n`%s` · epoch %s%s\n\n**%.2f M** params · **%.1f GFLOPs** @ %dx%d' % (
            self.label, os.path.basename(self.ckpt), self.epoch, psnr, self.params_m, self.flops_g, SIZE, SIZE))


# ----------------------------------------------------------------------------- images
def preprocess(img, resize=False):
    """PIL image -> 1x3x256x256 in [-1,1], as AlignedDataset at test time (RGB, ToTensor, fixed crop at offset 0,
    no flip, Normalize 0.5/0.5). Uploads (resize=True) and smaller images are resized to 256x256 first."""
    img = img.convert('RGB')
    if resize or img.size[0] < SIZE or img.size[1] < SIZE:
        img = img.resize((SIZE, SIZE), Image.BICUBIC)
    t = transforms.ToTensor()(img)[:, :SIZE, :SIZE]
    return transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(t).unsqueeze(0)


def short_name(path):
    """set06_V000_I00009.png -> 'V000 I00009' (gallery caption; the full name is shown after a run)."""
    parts = os.path.splitext(os.path.basename(path))[0].split('_')
    return ' '.join(parts[-2:])


def load_pair(a_path, b_path):
    return preprocess(Image.open(a_path)), preprocess(Image.open(b_path))


# ----------------------------------------------------------------------------- NVML
class Nvml:
    def __init__(self, index=0):
        self.handle, self.error = None, ''
        try:
            import pynvml
            pynvml.nvmlInit()
            self.pynvml = pynvml
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception as e:
            self.error = str(e)

    def busy_warning(self):
        """Text warning if another process is using the GPU ('' if idle or unknown)."""
        if self.handle is None:
            return ''
        nv = self.pynvml
        util, others = None, []
        try:
            util = nv.nvmlDeviceGetUtilizationRates(self.handle).gpu
        except Exception:
            pass
        try:  # on Windows (WDDM) pids are often hidden, so utilization is the main signal
            others = [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(self.handle) if p.pid != os.getpid()]
        except Exception:
            pass
        mem = ''
        try:
            info = nv.nvmlDeviceGetMemoryInfo(self.handle)
            mem = ', %.0f MB of GPU memory in use' % (info.used / 2 ** 20)
        except Exception:
            pass
        if (util is not None and util > 10) or others:
            return ('⚠️ **GPU busy**: utilization %s%%%s%s. Another process (e.g. training) is using the GPU, '
                    'so latency and energy will be inflated.' % (
                        '?' if util is None else util, mem,
                        (', other pids %s' % sorted(set(others))[:6]) if others else ''))
        return ''


# ----------------------------------------------------------------------------- the demo state
class DemoApp:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.nvml = Nvml(0)
        torch.backends.cudnn.benchmark = True  # as BaseModel.initialize does at test time
        self.startup_warning = self.nvml.busy_warning() if torch.cuda.is_available() else ''
        if args.device == 'cuda' and not torch.cuda.is_available():
            print('CUDA not available, using the CPU')
            args.device = 'cpu'
        self.device = torch.device(args.device)
        # name from NVML when possible: torch.cuda.get_device_name would create a CUDA context even with --device cpu
        self.gpu_name = ''
        if self.nvml.handle is not None:
            try:
                name = self.nvml.pynvml.nvmlDeviceGetName(self.nvml.handle)
                self.gpu_name = name.decode() if isinstance(name, bytes) else name
            except Exception:
                pass
        if not self.gpu_name and args.device == 'cuda':
            self.gpu_name = torch.cuda.get_device_name(0)

        self.models = {}
        paths = {'teacher': args.teacher, 'student': args.student, 'baseline': args.baseline, 'earlier': ''}
        if args.compare_epoch:
            paths['earlier'] = os.path.join(os.path.dirname(os.path.abspath(args.teacher)),
                                            '%s_net_G3.pth' % args.compare_epoch)
        for key, label in ROLES:
            ckpt = paths[key]
            if not ckpt:
                continue
            cfg = {} if ckpt == UNTRAINED else run_config(ckpt)
            if key == 'student':
                net = build_student(cfg, args.student_width, args.student_no_vit)
            elif key == 'baseline':
                net = build_baseline(cfg)
            else:  # teacher and its earlier epoch: same LKAT generator
                net = build_teacher(cfg)
            if key == 'earlier':
                label = label % args.compare_epoch
            if key == 'student' and ckpt == UNTRAINED:  # no weights to load
                label = 'Student (untrained)'
                for p in net.parameters():
                    p.requires_grad_(False)
                net.eval()
                print('Student (untrained): random weights, compute numbers only')
            else:
                print('loading %s from %s' % (label, ckpt))
                net = load_generator(net, ckpt)
            self.models[key] = DemoModel(key, label, ckpt, net)

        x = torch.randn(1, 3, SIZE, SIZE)
        for m in self.models.values():
            m.net.to(self.device)
            m.flops_g = count_flops(m.net, x.to(self.device)).get('flops_g', float('nan'))
            print('%-20s %.2f M params  %.1f GFLOPs' % (m.label, m.params_m, m.flops_g))
        self.warmup_all()

        self.pairs, self.thumb_idx, self.sequence = [], [], []
        if os.path.isdir(args.gallery):
            a_paths, b_paths = make_dataset(args.gallery)  # same sorted half/half A|B split as AlignedDataset
            self.pairs = list(zip(a_paths, b_paths))
        if self.pairs:
            n = min(args.gallery_n, len(self.pairs))
            self.thumb_idx = sorted(set(np.linspace(0, len(self.pairs) - 1, n).astype(int).tolist()))
            m = SEQ_RE.search(os.path.basename(self.pairs[0][0]))
            seq = [p for p in self.pairs if m and os.path.basename(p[0]).startswith(m.group(1) + '_')] or self.pairs
            self.sequence = seq[:args.stream_frames]
            self.sequence_name = m.group(1) if m else 'first %d test images' % len(self.sequence)
        else:
            print('no gallery found at %s (upload images instead)' % args.gallery)

    # ------------------------------------------------------------------ device
    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize()

    def warmup_all(self):
        x = torch.randn(1, 3, SIZE, SIZE, device=self.device)
        with torch.inference_mode():
            for m in self.models.values():
                for _ in range(self.args.warmup):
                    m.net(x)
        self.sync()

    def set_device(self, choice):
        dev = torch.device('cuda' if choice == 'GPU' else 'cpu')
        if dev.type == 'cuda' and not torch.cuda.is_available():
            return 'CUDA is not available, staying on %s' % self.device.type.upper()
        with self.lock:
            if dev != self.device:
                for m in self.models.values():
                    m.net.to(dev)
                self.device = dev
                if dev.type == 'cpu' and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.warmup_all()
        return 'Models on **%s**%s' % (self.device_name(), '' if dev.type == 'cuda' else
                                         ' (energy and peak memory are only measured on the GPU)')

    def device_name(self):
        return self.gpu_name if self.device.type == 'cuda' else 'CPU'

    # ------------------------------------------------------------------ measurement
    def measure(self, m, x, runs, warmup):
        """Warm-up, then `runs` timed batch-1 runs (synchronised perf_counter), as benchmark.py does."""
        net, cuda = m.net, self.device.type == 'cuda'
        res = {'key': m.key, 'label': m.label}
        with torch.inference_mode():
            for _ in range(warmup):
                net(x)
            self.sync()
            sampler, mem_before = None, 0
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                mem_before = torch.cuda.memory_allocated()
                if self.nvml.handle is not None:
                    sampler = PowerSampler(self.nvml.handle, self.args.power_interval_ms / 1000)
                    sampler.start()
            times = []
            t_start = time.perf_counter()
            try:
                for _ in range(runs):
                    t0 = time.perf_counter()
                    out = net(x)
                    self.sync()
                    times.append(time.perf_counter() - t0)
                n_total = runs
                if sampler is not None:  # extend the power window only; latency stays from the timed runs
                    while time.perf_counter() - t_start < self.args.min_energy_s:
                        net(x)
                        self.sync()
                        n_total += 1
                total = time.perf_counter() - t_start
            finally:
                if sampler is not None:
                    sampler.stop()
        t = np.array(times) * 1000
        res.update({'latency_ms': float(t.mean()), 'latency_std_ms': float(t.std()), 'fps': 1000.0 / float(t.mean()),
                    'energy_runs': n_total, 'avg_power_w': float('nan'), 'energy_j_per_img': float('nan'),
                    'peak_mem_mb': float('nan')})
        if sampler is not None and sampler.samples:
            res['avg_power_w'] = float(np.mean(sampler.samples))
            res['energy_j_per_img'] = res['avg_power_w'] * total / n_total  # benchmark.py: avg power x time
        if cuda:  # own weights + activations, as if this model were alone on the GPU (the others stay resident)
            res['peak_mem_mb'] = m.weight_mb + (torch.cuda.max_memory_allocated() - mem_before) / 2 ** 20
        res['image'] = ru.tensor_to_uint8(out)
        return res

    def run_once(self, keys, x, real, runs, warmup):
        rows = []
        with self.lock:
            x = x.to(self.device)
            for k in keys:  # one model at a time
                r = self.measure(self.models[k], x, runs, warmup)
                r['untrained'] = self.models[k].untrained
                if real is not None and not r['untrained']:
                    # same skimage SSIM/PSNR on uint8 as train_new.py/test.py (--metric_impl skimage)
                    r['ssim'], r['psnr'] = ru.compute_metrics(None, real, r['image'])
                else:
                    r['ssim'] = r['psnr'] = float('nan')
                rows.append(r)
        return rows


# ----------------------------------------------------------------------------- formatting
def fmt(v, spec='%.2f', missing='–'):
    return missing if v is None or v != v else spec % v


TABLE_HEADERS = ['Model', 'Latency ms (mean ± std)', 'FPS', 'Energy J/img', 'Power W', 'Peak MB', 'PSNR dB', 'SSIM']


def table_rows(rows, device_type):
    na_gpu = 'n/a (CPU)' if device_type == 'cpu' else '–'
    out = []
    for r in rows:
        na_q = 'n/a (untrained)' if r.get('untrained') else '– (no ground truth)'
        out.append([r['label'], '%.2f ± %.2f' % (r['latency_ms'], r['latency_std_ms']), '%.1f' % r['fps'],
                    fmt(r['energy_j_per_img'], '%.4f', na_gpu), fmt(r['avg_power_w'], '%.1f', na_gpu),
                    fmt(r['peak_mem_mb'], '%.0f', na_gpu), fmt(r['psnr'], '%.2f', na_q),
                    fmt(r['ssim'], '%.4f', '–')])
    return out


def ratio(a, b):
    return a / b if a == a and b == b and b > 0 else float('nan')


def banner(rows, models):
    """'Student: Xx faster, Yx less energy, Zx fewer params, PSNR diff d dB' (from the measured values)."""
    by = {r['key']: r for r in rows}
    t = by.get('teacher')
    lines = []
    for key in ('earlier', 'student', 'baseline'):
        s = by.get(key)
        if t is None or s is None:
            continue
        d = t['psnr'] - s['psnr']
        if key == 'earlier':  # same network: only the quality gained by training is meaningful
            lines.append('Training progress: final teacher vs %s, PSNR %s' % (
                models[key].label, ('**%+.2f dB**' % d) if d == d else 'n/a (no ground truth)'))
            continue
        parts = ['**%.1fx faster**' % ratio(t['latency_ms'], s['latency_ms'])]
        e = ratio(t['energy_j_per_img'], s['energy_j_per_img'])
        parts.append(('**%.1fx less energy**' % e) if e == e else 'energy not measured')
        parts.append('**%.1fx fewer params**' % ratio(models['teacher'].params_m, models[key].params_m))
        d = s['psnr'] - t['psnr']
        if models[key].untrained:
            parts.append('quality n/a (untrained, compute only)')
        else:
            parts.append(('PSNR diff **%+.2f dB**' % d) if d == d else 'PSNR n/a (no ground truth)')
        lines.append('%s vs teacher: %s' % (models[key].label, ', '.join(parts)))
    return '\n\n'.join('### ' + l for l in lines)


def make_chart(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [r['label'] for r in rows]
    colors = [COLORS[r['key']] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2))
    ax1.bar(names, [r['latency_ms'] for r in rows], yerr=[r['latency_std_ms'] for r in rows], color=colors, capsize=4)
    ax1.set_title('Latency per image (ms), lower is better')
    energy = [r['energy_j_per_img'] for r in rows]
    if all(e != e for e in energy):
        ax2.text(0.5, 0.5, 'energy is only measured on the GPU', ha='center', va='center', transform=ax2.transAxes)
        ax2.set_xticks([])
    else:
        ax2.bar(names, [0 if e != e else e for e in energy], color=colors)
    ax2.set_title('Energy per image (J), lower is better')
    for ax in (ax1, ax2):
        ax.tick_params(axis='x', labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    plt.close(fig)
    return fig


def export(app, last):
    """Input/outputs/real PNGs + results.csv into <export_dir>/<timestamp>/."""
    if not last:
        return 'Nothing to export yet: run **Colorize and measure** first.'
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = os.path.join(app.args.export_dir, stamp)
    os.makedirs(out, exist_ok=True)
    Image.fromarray(last['input']).save(os.path.join(out, 'input_ir.png'))
    if last['real'] is not None:
        Image.fromarray(last['real']).save(os.path.join(out, 'real_rgb.png'))
    rows = []
    for r in last['rows']:
        m = app.models[r['key']]
        Image.fromarray(r['image']).save(os.path.join(out, '%s.png' % r['key']))
        row = {k: v for k, v in r.items() if k != 'image'}
        row.update({'timestamp': stamp, 'device': last['device'], 'gpu': last['gpu'], 'runs': last['runs'],
                    'warmup': last['warmup'], 'source': last['source'], 'checkpoint': m.ckpt, 'epoch': m.epoch,
                    'params_m': m.params_m, 'flops_g': m.flops_g})
        rows.append(row)
    fields = ['timestamp', 'device', 'gpu', 'runs', 'warmup', 'source', 'key', 'label', 'checkpoint', 'epoch',
              'params_m', 'flops_g', 'latency_ms', 'latency_std_ms', 'fps', 'energy_runs', 'avg_power_w',
              'energy_j_per_img', 'peak_mem_mb', 'psnr', 'ssim']
    ru.write_csv(os.path.join(out, 'results.csv'), rows, fields)
    return 'Exported to `%s`' % out


# ----------------------------------------------------------------------------- UI
def import_gradio():
    try:
        import gradio as gr
    except ImportError:
        sys.exit('gradio is not installed. After training has finished run:\n  %s' % PIP_HINT)
    return gr


def run_ui(app):
    gr = import_gradio()
    args, models = app.args, app.models
    model_keys = [k for k, _ in ROLES if k in models]
    choices = []
    if 'student' in models:
        choices.append('Teacher vs Student')
    if 'baseline' in models:
        choices.append('Teacher vs pix2pix')
    if 'earlier' in models:
        choices.append('Teacher vs earlier epoch')
    if len(models) >= 3:
        choices.append('All')
    choices.append('Teacher only')
    choice_keys = {'Teacher vs Student': ['teacher', 'student'], 'Teacher vs pix2pix': ['teacher', 'baseline'],
                   'Teacher vs earlier epoch': ['teacher', 'earlier'], 'All': model_keys, 'Teacher only': ['teacher']}

    def get_input(gal_pos, upload):
        """-> (x tensor, IR uint8, real uint8 or None, source name)."""
        if upload is not None:
            x = preprocess(Image.fromarray(upload), resize=True)
            return x, ru.tensor_to_uint8(x), None, 'upload'
        if not app.pairs:
            raise gr.Error('No gallery images found; upload an IR image.')
        a, b = app.pairs[app.thumb_idx[gal_pos or 0]]
        x, y = load_pair(a, b)
        return x, ru.tensor_to_uint8(x), ru.tensor_to_uint8(y), os.path.basename(a)

    def image_updates(keys, imgs, labels=None):
        labels = labels or {}
        return [gr.update(value=imgs.get(k), visible=k in keys, label=labels.get(k, models[k].label))
                for k in model_keys]

    def on_colorize(choice, gal_pos, upload, runs):
        keys = choice_keys[choice]
        x, ir, real, source = get_input(gal_pos, upload)
        warn = app.nvml.busy_warning() if app.device.type == 'cuda' else ''
        rows = app.run_once(keys, x, real, int(runs), args.warmup)
        last = {'input': ir, 'real': real, 'rows': rows, 'device': app.device.type, 'gpu': app.device_name(),
                'runs': int(runs), 'warmup': args.warmup, 'source': source}
        status = '%s · %d timed runs + %d warm-up per model on %s' % (source, int(runs), args.warmup, app.device_name())
        return ([ir] + image_updates(keys, {r['key']: r['image'] for r in rows}) +
                [gr.update(value=real, label='Real colour' if real is not None else 'Real colour (none for uploads)'),
                 table_rows(rows, app.device.type), banner(rows, models), make_chart(rows),
                 (warn + '\n\n' if warn else '') + status, last])

    def on_stream(choice):
        """Frames of one sequence; the model that is furthest behind in its own inference time runs next, so
        each panel advances at its measured speed (as if every model had the GPU to itself)."""
        if not app.sequence:
            raise gr.Error('No gallery sequence found.')
        app.stop_flag.clear()
        keys = choice_keys[choice]
        n = len(app.sequence)
        st = {k: {'i': 0, 't': 0.0, 'j': 0.0, 'img': None} for k in keys}
        cuda = app.device.type == 'cuda'
        sampler = None

        def status_md(done=False):
            lines = ['| Model | Frames | Live FPS | Total J | J/frame |', '|---|---|---|---|---|']
            for k in keys:
                s = st[k]
                fps = s['i'] / s['t'] if s['t'] > 0 else 0.0
                j = ('%.2f' % s['j']) if sampler is not None else 'n/a'
                jf = ('%.4f' % (s['j'] / s['i'])) if sampler is not None and s['i'] else 'n/a'
                lines.append('| %s | %d / %d | %.1f | %s | %s |' % (models[k].label, s['i'], n, fps, j, jf))
            head = '**Stream: %s** on %s%s' % (app.sequence_name, app.device_name(), ' (finished)' if done else '')
            return head + '\n\n' + '\n'.join(lines)

        def updates(done=False):
            lead = max(keys, key=lambda k: st[k]['i'])
            f = max(st[lead]['i'] - 1, 0)
            labels = {k: '%s · %.1f FPS' % (SHORT[k], st[k]['i'] / st[k]['t'] if st[k]['t'] else 0.0) for k in keys}
            return ([gr.update(value=ru.tensor_to_uint8(frames[f]), label='IR · frame %d' % (f + 1))] +
                    image_updates(keys, {k: st[k]['img'] for k in keys}, labels) +
                    [gr.update(value=ru.tensor_to_uint8(reals[f]), label='Real · frame %d' % (f + 1)),
                     status_md(done)])

        with app.lock:
            frames, reals = [], []
            for a, b in app.sequence:  # loaded up front so disk reads are not timed
                x, y = load_pair(a, b)
                frames.append(x.to(app.device))
                reals.append(y)
            try:
                if cuda and app.nvml.handle is not None:
                    sampler = PowerSampler(app.nvml.handle, args.power_interval_ms / 1000)
                    sampler.start()
                last_yield = 0.0
                with torch.inference_mode():
                    while not app.stop_flag.is_set():
                        active = [k for k in keys if st[k]['i'] < n]
                        if not active:
                            break
                        k = min(active, key=lambda k: st[k]['t'])
                        s = st[k]
                        t0 = time.perf_counter()
                        out = models[k].net(frames[s['i']])
                        app.sync()
                        dt = time.perf_counter() - t0
                        s['t'] += dt
                        if sampler is not None and sampler.samples:
                            s['j'] += sampler.samples[-1] * dt  # latest NVML power x this frame's time
                        s['img'] = ru.tensor_to_uint8(out)
                        s['i'] += 1
                        if time.perf_counter() - last_yield > 1 / 15:  # ~15 UI updates per second
                            last_yield = time.perf_counter()
                            yield updates()
            finally:
                if sampler is not None:
                    sampler.stop()
            yield updates(done=True)

    with gr.Blocks(title='LSTKD demo') as demo:
        gr.Markdown('# LSTKD: thermal IR → colour, teacher vs student')
        warn = gr.Markdown(app.startup_warning)
        with gr.Row():
            for k in model_keys:
                gr.Markdown(models[k].card())
        with gr.Row():
            with gr.Column(scale=1):
                gallery = gr.Gallery(
                    value=[(ru.tensor_to_uint8(preprocess(Image.open(app.pairs[i][0]))), short_name(app.pairs[i][0]))
                           for i in app.thumb_idx],
                    label='KAIST test gallery (click to pick)', columns=3, height=260, allow_preview=False)
                upload = gr.Image(type='numpy', label='…or upload a thermal image (resized to 256x256)')
                choice = gr.Radio(choices, value=choices[0], label='Compare')
                device = gr.Radio(['GPU', 'CPU'] if torch.cuda.is_available() else ['CPU'],
                                  value='GPU' if app.device.type == 'cuda' else 'CPU', label='Device')
                runs = gr.Slider(1, 50, value=min(max(args.runs, 1), 50), step=1, label='Timed runs per model')
                with gr.Row():
                    go_btn = gr.Button('Colorize and measure', variant='primary')
                    stream_btn = gr.Button('Stream sequence')
                with gr.Row():
                    stop_btn = gr.Button('Stop', variant='stop')
                    export_btn = gr.Button('Export')
                status = gr.Markdown('Models on **%s**' % app.device_name())
            with gr.Column(scale=3):
                with gr.Row():
                    img_ir = gr.Image(label='Thermal IR', height=256, interactive=False)
                    img_models = [gr.Image(label=models[k].label, height=256, interactive=False,
                                           visible=k in choice_keys[choices[0]]) for k in model_keys]
                    img_real = gr.Image(label='Real colour', height=256, interactive=False)
                stream_md = gr.Markdown()  # live stream table, under the images
                summary = gr.Markdown()
                table = gr.Dataframe(headers=TABLE_HEADERS, interactive=False, label='Measured')
                chart = gr.Plot(label='Latency and energy')
        gal_pos = gr.State(0)
        last = gr.State(None)

        def on_select(evt: gr.SelectData):
            return evt.index, None

        outputs = [img_ir] + img_models + [img_real, table, summary, chart, status, last]
        gallery.select(on_select, None, [gal_pos, upload])
        device.change(app.set_device, device, status)
        go_btn.click(on_colorize, [choice, gal_pos, upload, runs], outputs)
        stream_evt = stream_btn.click(on_stream, choice, [img_ir] + img_models + [img_real, stream_md])
        stop_btn.click(lambda: app.stop_flag.set(), None, None, cancels=[stream_evt], queue=False)
        export_btn.click(lambda l: export(app, l), last, status)

    demo.queue(default_concurrency_limit=1)  # one measurement at a time on the device
    demo.launch(server_name='127.0.0.1', server_port=args.port)


if __name__ == '__main__':
    args = get_args()
    import_gradio()  # fail before loading any model
    run_ui(DemoApp(args))
