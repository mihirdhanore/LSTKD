"""Combine several run folders into paper tables and per-epoch figures.

  python scripts/combine_results.py --runs "CycleGAN=C:/lstkd_runs/cyclegan" "Pix2pix=C:/lstkd_runs/pix2pix" \
      "LKAT-GAN (ours, teacher)=C:/lstkd_runs/lkat" \
      --ablation "teacher=C:/lstkd_runs/lkat" "student=..." "student_kd=..." "student_kd_lora=..." \
      --out C:/lstkd_runs/tables

Each run folder may hold final_test.csv (test.py), benchmark.csv (benchmark.py) and epoch_metrics.csv
(train_new.py). Writes table_comparison.csv/.tex, table_ablation.csv/.tex, ssim_epochs.png/.pdf,
psnr_epochs.png/.pdf. Cited rows come from scripts/paper_reference.csv.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from util.run_utils import read_csv, write_csv  # noqa: E402

ABLATION_ROLES = [('teacher', 'Teacher (LKAT-GAN)'), ('student', 'Student'),
                  ('student_kd', 'Student + KD'), ('student_kd_lora', 'Student + KD + LoRA')]
COMP_COLS = ['Method', 'SSIM', 'PSNR', 'LPIPS', 'FID', 'Params M', 'FLOPs G', 'ms/img', 'FPS', 'GPU mem MB',
             'Power W', 'Energy J/img', 'Train GPU-h', 'Source']
# categorical slots in fixed order + a distinct marker per series (identity is never colour-alone)
COLORS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
MARKERS = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']


def parse_pairs(items):
    out = []
    for it in items or []:
        if '=' in it:
            label, path = it.split('=', 1)
        else:
            path = it
            label = None
        out.append((label, path))
    return out


def run_label(path):
    cfg = os.path.join(path, 'config.json')
    if os.path.exists(cfg):
        with open(cfg) as f:
            return json.load(f).get('opt', {}).get('model', os.path.basename(path.rstrip('/\\')))
    return os.path.basename(path.rstrip('/\\'))


def fnum(v):
    try:
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


def load_run(path):
    overall = next((r for r in read_csv(os.path.join(path, 'final_test.csv')) if r.get('scope') == 'overall'), {})
    bench = (read_csv(os.path.join(path, 'benchmark.csv')) or [{}])[0]
    epochs = read_csv(os.path.join(path, 'epoch_metrics.csv'))
    return overall, bench, epochs


def measured_row(label, path):
    overall, bench, _ = load_run(path)
    return {'Method': label, 'SSIM': fnum(overall.get('ssim')), 'PSNR': fnum(overall.get('psnr')),
            'LPIPS': fnum(overall.get('lpips')), 'FID': fnum(overall.get('fid')),
            'Params M': fnum(bench.get('params_m')), 'FLOPs G': fnum(bench.get('flops_g')),
            'ms/img': fnum(bench.get('latency_ms')), 'FPS': fnum(bench.get('fps')),
            'GPU mem MB': fnum(bench.get('peak_infer_mem_mb')), 'Power W': fnum(bench.get('avg_power_w')),
            'Energy J/img': fnum(bench.get('energy_j_per_img')), 'Train GPU-h': fnum(bench.get('train_gpu_h')),
            'Source': 'measured'}


FMT = {'SSIM': '%.4f', 'PSNR': '%.2f', 'LPIPS': '%.4f', 'FID': '%.2f', 'Params M': '%.2f', 'FLOPs G': '%.2f',
       'ms/img': '%.2f', 'FPS': '%.1f', 'GPU mem MB': '%.0f', 'Power W': '%.1f', 'Energy J/img': '%.3f',
       'Train GPU-h': '%.2f'}


def fmt(col, v):
    if v is None or v == '':
        return '--'
    return FMT[col] % v if col in FMT and isinstance(v, float) else str(v)


def tex_escape(s):
    return str(s).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('#', r'\#')


def write_tex(path, rows, cols, caption, label, footnote=None):
    lines = [r'\begin{table*}[t]', r'\centering', r'\caption{%s}' % caption, r'\label{%s}' % label,
             r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{l' + 'c' * (len(cols) - 1) + '}', r'\toprule',
             ' & '.join(tex_escape(c) for c in cols) + r' \\', r'\midrule']
    for r in rows:
        cells = [tex_escape(r['Method']) + (r'$^\dagger$' if r.get('Source') == 'cited' else '')]
        cells += [fmt(c, r.get(c)) for c in cols[1:]]
        lines.append(' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}']
    if footnote:
        lines.append(r'\\[2pt]{\footnotesize %s}' % footnote)
    lines.append(r'\end{table*}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write_table_csv(path, rows, cols):
    write_csv(path, [{c: fmt(c, r.get(c)) for c in cols} for r in rows], cols)


def plot_epochs(runs, metric, ylabel, epochs, out_base):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#555555', 'axes.linewidth': 0.8})
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    plotted = 0
    for k, (label, path) in enumerate(runs):
        rows = [r for r in read_csv(os.path.join(path, 'epoch_metrics.csv'))
                if epochs[0] <= int(r['epoch']) <= epochs[1] and fnum(r.get(metric)) is not None]
        if not rows:
            continue
        xs = [int(r['epoch']) for r in rows]
        ys = [float(r[metric]) for r in rows]
        ax.plot(xs, ys, color=COLORS[k % len(COLORS)], marker=MARKERS[k % len(MARKERS)], markersize=5,
                linewidth=1.6, label=label, markeredgecolor='white', markeredgewidth=0.6)
        plotted += 1
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(epochs[0], epochs[1] + 1))
    ax.grid(axis='y', color='#dddddd', linewidth=0.6)
    if plotted:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig('%s.%s' % (out_base, ext), dpi=300)
    plt.close(fig)
    return plotted


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='*', default=[], help='"Label=run_folder" (label optional) per measured method')
    p.add_argument('--ablation', nargs='*', default=[], help='"teacher|student|student_kd|student_kd_lora=run_folder"')
    p.add_argument('--reference', default=os.path.join(HERE, 'paper_reference.csv'))
    p.add_argument('--cite', default='', help='comma list of cited methods (default: cite_by_default=1 rows)')
    p.add_argument('--epochs', default='16-20', help='epoch range for the figures')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = [(label or run_label(path), path) for label, path in parse_pairs(a.runs)]

    # ---- comparison table: cited rows first, then measured
    ref = read_csv(a.reference)
    cite = [c.strip() for c in a.cite.split(',') if c.strip()] or [r['method'] for r in ref if r['cite_by_default'] == '1']
    rows = [{'Method': r['method'], 'SSIM': fnum(r['ssim']), 'PSNR': fnum(r['psnr']), 'Source': 'cited'}
            for r in ref if r['method'] in cite]
    rows += [measured_row(label, path) for label, path in runs]
    foot = (r'$^\dagger$ Reported in the LKAT-GAN paper on KAIST (23{,}925 test images, a different split); '
            r'SSIM/PSNR only. All other rows measured by us on our KAIST split with identical metrics and hardware.')
    write_table_csv(os.path.join(a.out, 'table_comparison.csv'), rows, COMP_COLS)
    write_tex(os.path.join(a.out, 'table_comparison.tex'), rows, COMP_COLS[:-1],
              'Comparison on KAIST (thermal $\\rightarrow$ RGB).', 'tab:comparison', foot)

    # ---- ablation table
    abl = dict((role, path) for role, path in parse_pairs(a.ablation))
    arows = []
    for role, name in ABLATION_ROLES:
        r = {'Method': name, 'PSNR': None, 'SSIM': None}
        if role in abl:
            m = measured_row(name, abl[role])
            r.update({'PSNR': m['PSNR'], 'SSIM': m['SSIM']})
        arows.append(r)
    write_table_csv(os.path.join(a.out, 'table_ablation.csv'), arows, ['Method', 'PSNR', 'SSIM'])
    write_tex(os.path.join(a.out, 'table_ablation.tex'), arows, ['Method', 'PSNR', 'SSIM'],
              'Ablation on KAIST.', 'tab:ablation')

    # ---- figures
    e0, e1 = (int(x) for x in a.epochs.split('-'))
    n1 = plot_epochs(runs, 'test_ssim', 'SSIM', (e0, e1), os.path.join(a.out, 'ssim_epochs'))
    n2 = plot_epochs(runs, 'test_psnr', 'PSNR (dB)', (e0, e1), os.path.join(a.out, 'psnr_epochs'))
    print('wrote tables and figures to %s (%d/%d runs had epochs %s)' % (a.out, n1, n2, a.epochs))
    with open(os.path.join(a.out, 'table_comparison.csv')) as f:
        print(f.read())


if __name__ == '__main__':
    main()
