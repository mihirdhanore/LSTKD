"""Fixed 2,000-pair KAIST test subset for per-epoch testing, evenly spaced over the sorted test_all list
(so every test video is represented). <src> is only read.

Writes <root>/test_2k/A_ir and B_rgb (copies) and <root>/test_2k/test2k_info.json (counts per set and video).

Usage:
    python scripts/make_test2k.py            (defaults: datasets/kaist/test_all -> datasets/kaist/test_2k, 2000 pairs)
"""
import argparse
import json
import os
import re
import shutil
from collections import Counter

from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME_RE = re.compile(r'(set\d\d)_(V\d\d\d)_')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=os.path.join(ROOT, 'datasets', 'kaist'), help='dataroot')
    parser.add_argument('--src_phase', default='test_all')
    parser.add_argument('--dst_phase', default='test_2k')
    parser.add_argument('--n', type=int, default=2000)
    args = parser.parse_args()

    src_a = os.path.join(args.root, args.src_phase, 'A_ir')
    src_b = os.path.join(args.root, args.src_phase, 'B_rgb')
    names = sorted(os.listdir(src_a))
    assert names == sorted(os.listdir(src_b)), 'A_ir and B_rgb file names differ'
    assert len(names) >= args.n, (len(names), args.n)
    picked = [names[i * len(names) // args.n] for i in range(args.n)]

    dst = os.path.join(args.root, args.dst_phase)
    for sub, src in (('A_ir', src_a), ('B_rgb', src_b)):
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
        for name in tqdm(picked, desc=sub, ascii=True):
            shutil.copy2(os.path.join(src, name), os.path.join(dst, sub, name))

    keys = [NAME_RE.match(n).groups() for n in picked]
    all_videos = sorted({NAME_RE.match(n).groups() for n in names})
    per_video = Counter('%s_%s' % k for k in keys)
    info = {'src': os.path.join(args.root, args.src_phase), 'src_count': len(names), 'count': len(picked),
            'rule': 'names[i * src_count // count] for i in range(count), sorted file list',
            'per_set': dict(sorted(Counter(k[0] for k in keys).items())),
            'per_video': dict(sorted(per_video.items())),
            'videos_total': len(all_videos), 'videos_covered': len(per_video),
            'files': picked}
    with open(os.path.join(dst, 'test2k_info.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print('%d pairs -> %s; per set %s; videos covered %d / %d'
          % (len(picked), dst, info['per_set'], len(per_video), len(all_videos)))


if __name__ == '__main__':
    main()
