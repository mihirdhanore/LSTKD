"""Efficiency benchmark of a generator (inference only, batch 1, 3x256x256).

  python benchmark.py --model lkat --name <run> [--which_epoch best]   (omit --which_epoch for random init)
  python benchmark.py --model student --student_width 32 --name <run> [--which_epoch best]   (add --student_no_vit for a no-ViT student; also read from the run's config.json)
  python benchmark.py ... --device cpu   (CPU latency only; writes benchmark_cpu.csv, no power/energy/GPU memory)

Measures params, FLOPs/MACs, checkpoint size, CUDA-synchronised latency/FPS, peak inference memory,
average GPU power and energy per image (NVML), and training GPU-hours from the run's epoch_metrics.csv.
Writes <checkpoints_dir>/<name>/benchmark.csv.
"""
import copy
import os
import threading
import time

import numpy as np
import torch

from models import create_model
from options.test_options import TestOptions
from util import run_utils as ru

# which attribute is the inference generator for each model (students: add here)
GENERATOR_ATTR = {'lkat': 'netG3', 'student': 'netG3', 'pix2pix': 'netG', 'cycle_gan': 'netG_A'}


class BenchmarkOptions(TestOptions):
    def initialize(self, parser):
        parser = TestOptions.initialize(self, parser)
        parser.set_defaults(which_epoch='')
        parser.add_argument('--warmup', type=int, default=50, help='warm-up iterations')
        parser.add_argument('--iters', type=int, default=300, help='timed iterations (>=200)')
        parser.add_argument('--power_interval_ms', type=float, default=10.0, help='NVML power sampling interval')
        parser.add_argument('--idle_seconds', type=float, default=2.0, help='idle power measurement before the loop')
        parser.add_argument('--energy_counter', action='store_true',
                            help='also report NVML total-energy-counter J/img (on the RTX 5060 laptop it disagrees with '
                                 'power readings and nvidia-smi, so energy_j_per_img = avg power x time is the default)')
        parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'],
                            help='cpu: time the generator on the CPU (power/energy/GPU memory reported as N/A)')
        return parser


def get_generator(model, model_name):
    attr = GENERATOR_ATTR.get(model_name, 'net' + model.model_names[0])
    net = getattr(model, attr)
    return (net.module if isinstance(net, torch.nn.DataParallel) else net), attr


class PowerSampler(threading.Thread):
    def __init__(self, handle, interval_s):
        super().__init__(daemon=True)
        self.handle, self.interval_s = handle, interval_s
        self.samples, self._halt = [], threading.Event()

    def run(self):
        import pynvml
        while not self._halt.is_set():
            try:
                self.samples.append(pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0)
            except Exception:
                pass
            time.sleep(self.interval_s)

    def stop(self):
        self._halt.set()
        self.join()


def count_flops(net, x):
    out = {}
    try:  # torch's own counter: covers conv, linear, matmul and scaled_dot_product_attention
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(x)
        out['flops_g'] = fc.get_total_flops() / 1e9
        out['macs_g'] = out['flops_g'] / 2
    except Exception as e:
        print('FlopCounterMode failed:', e)
    try:  # thop (misses ops it has no hook for, e.g. fused attention) - kept as a cross-check
        from thop import profile
        with torch.no_grad():
            macs, _ = profile(copy.deepcopy(net), inputs=(x,), verbose=False)
        out['thop_macs_g'] = macs / 1e9
    except Exception as e:
        print('thop failed:', e)
    return out


def main():
    opt = BenchmarkOptions().parse()
    cpu = opt.device == 'cpu'
    assert cpu or torch.cuda.is_available(), 'benchmark needs a CUDA GPU (or --device cpu)'
    model = create_model(opt)
    if opt.which_epoch:
        model.load_networks(opt.which_epoch)
    net, attr = get_generator(model, opt.model)
    net.eval()
    device = model.device
    if cpu:  # models build on the GPU; time a CPU copy of the generator
        device = torch.device('cpu')
        net = net.to(device)
    out_dir = ru.run_dir(opt)
    sync = (lambda: None) if cpu else torch.cuda.synchronize
    x = torch.randn(1, opt.input_nc, opt.fineSize_h, opt.fineSize_w, device=device)

    res = {'model': opt.model, 'name': opt.name, 'generator': attr,
           'checkpoint': opt.which_epoch or 'random_init', 'input': 'x'.join(map(str, x.shape)),
           'device': 'cpu' if cpu else 'cuda',
           'gpu': 'N/A' if cpu else torch.cuda.get_device_name(0), 'torch': torch.__version__}
    if cpu:
        res['cpu'] = ru.platform.processor() or ru.platform.machine()
        res['cpu_threads'] = torch.get_num_threads()
    res['params_m'] = sum(p.numel() for p in net.parameters()) / 1e6
    res.update(count_flops(net, x))

    ckpt = os.path.join(out_dir, '%s_net_%s.pth' % (opt.which_epoch, attr[3:])) if opt.which_epoch else ''
    if ckpt and os.path.exists(ckpt):
        res['file_size_mb'] = os.path.getsize(ckpt) / 2 ** 20
    else:  # size of the fp32 state_dict as it would be saved
        tmp = os.path.join(out_dir, '_bench_tmp.pth')
        torch.save(net.state_dict(), tmp)
        res['file_size_mb'] = os.path.getsize(tmp) / 2 ** 20
        os.remove(tmp)

    handle = None
    if cpu:
        for k in ('idle_power_w', 'avg_power_w', 'energy_j_per_img', 'peak_infer_mem_mb', 'peak_infer_mem_above_weights_mb'):
            res[k] = 'N/A'
    try:
        if cpu:
            raise RuntimeError('--device cpu')
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(opt.gpu_ids[0] if opt.gpu_ids else 0)
    except Exception as e:
        print('NVML unavailable, no power/energy:', e)

    with torch.inference_mode():
        for _ in range(opt.warmup):
            net(x)
        sync()

        if handle is not None and opt.idle_seconds > 0:
            idle = PowerSampler(handle, opt.power_interval_ms / 1000)
            idle.start()
            time.sleep(opt.idle_seconds)
            idle.stop()
            res['idle_power_w'] = float(np.mean(idle.samples)) if idle.samples else float('nan')

        if not cpu:
            torch.cuda.reset_peak_memory_stats()
            mem_before = torch.cuda.memory_allocated()
        sampler = None
        energy0 = None
        if handle is not None and opt.energy_counter:
            try:
                energy0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)  # mJ
            except Exception:
                energy0 = None
        if handle is not None:
            sampler = PowerSampler(handle, opt.power_interval_ms / 1000)
            sampler.start()
        times = []
        t_start = time.perf_counter()
        for _ in range(opt.iters):
            t0 = time.perf_counter()
            net(x)
            sync()
            times.append(time.perf_counter() - t0)
        total = time.perf_counter() - t_start
        if sampler is not None:
            sampler.stop()
            energy1 = None
            if energy0 is not None:
                try:
                    energy1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
                except Exception:
                    pass
            res['avg_power_w'] = float(np.mean(sampler.samples)) if sampler.samples else float('nan')
            res['power_samples'] = len(sampler.samples)
            res['energy_j_per_img'] = res['avg_power_w'] * total / opt.iters
            if energy1 is not None:
                res['energy_counter_j_per_img'] = (energy1 - energy0) / 1000.0 / opt.iters

    t = np.array(times) * 1000
    res.update({'iters': opt.iters, 'latency_ms': float(t.mean()), 'latency_median_ms': float(np.median(t)),
                'latency_p95_ms': float(np.percentile(t, 95)), 'fps': 1000.0 / float(t.mean())})
    if not cpu:
        res.update({'peak_infer_mem_mb': torch.cuda.max_memory_allocated() / 2 ** 20,
                    'peak_infer_mem_above_weights_mb': (torch.cuda.max_memory_allocated() - mem_before) / 2 ** 20})

    em = ru.read_csv(os.path.join(out_dir, 'epoch_metrics.csv'))
    if em:
        res['train_epochs'] = len(em)
        res['train_time_s'] = float(em[-1]['train_time_cum_s'])
        res['train_gpu_h'] = res['train_time_s'] / 3600.0
        res['train_peak_mem_mb'] = max(float(r['peak_gpu_mem_mb']) for r in em)

    fields = ['model', 'name', 'generator', 'checkpoint', 'input'] + (['device', 'cpu', 'cpu_threads'] if cpu else []) + [
              'gpu', 'torch', 'params_m', 'flops_g', 'macs_g',
              'thop_macs_g', 'file_size_mb', 'iters', 'latency_ms', 'latency_median_ms', 'latency_p95_ms', 'fps',
              'peak_infer_mem_mb', 'peak_infer_mem_above_weights_mb', 'idle_power_w', 'avg_power_w',
              'power_samples', 'energy_j_per_img', 'energy_counter_j_per_img', 'train_epochs', 'train_time_s',
              'train_gpu_h', 'train_peak_mem_mb']
    if getattr(opt, 'student_width', None) is not None:
        res['student_width'] = opt.student_width
        fields.insert(fields.index('generator') + 1, 'student_width')
    if getattr(opt, 'student_no_vit', None) is not None:
        res['student_no_vit'] = int(opt.student_no_vit)
        fields.insert(fields.index('generator') + 1, 'student_no_vit')
    ru.write_csv(os.path.join(out_dir, 'benchmark_cpu.csv' if cpu else 'benchmark.csv'), [res], fields)
    for k in fields:
        if k in res:
            print('%-32s %s' % (k, res[k]))


if __name__ == '__main__':
    main()
