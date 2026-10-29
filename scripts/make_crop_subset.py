"""Copy the fixed 256x256 crops (<src>/train_all, .png) of exactly the frames present in another dataroot
(e.g. a --full_frame --stride 3 export, .jpg), so crop and full-frame runs train on the same frames.
<src> and <match> are only read.

Usage:
    python scripts/make_crop_subset.py      (defaults: datasets/kaist + frames of datasets/kaist_full3 -> datasets/kaist_crop3)
"""
import argparse
import json
import os
import shutil

from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default=os.path.join(ROOT, 'datasets', 'kaist'), help='crop dataroot (read only)')
    parser.add_argument('--match', default=os.path.join(ROOT, 'datasets', 'kaist_full3'),
                        help='dataroot whose frames to take (read only)')
    parser.add_argument('--dst', default=os.path.join(ROOT, 'datasets', 'kaist_crop3'))
    parser.add_argument('--phase', default='train_all')
    args = parser.parse_args()

    stems = sorted(os.path.splitext(n)[0] for n in os.listdir(os.path.join(args.match, args.phase, 'A_ir')))
    src_names = {os.path.splitext(n)[0]: n for n in os.listdir(os.path.join(args.src, args.phase, 'A_ir'))}
    missing = [s for s in stems if s not in src_names]
    assert not missing, '%d frames of %s not in %s, e.g. %s' % (len(missing), args.match, args.src, missing[:3])
    for sub in ('A_ir', 'B_rgb'):
        os.makedirs(os.path.join(args.dst, args.phase, sub), exist_ok=True)
        for s in tqdm(stems, desc=sub, ascii=True):
            shutil.copy2(os.path.join(args.src, args.phase, sub, src_names[s]),
                         os.path.join(args.dst, args.phase, sub, src_names[s]))
    with open(os.path.join(args.dst, 'subset_info.json'), 'w') as f:
        json.dump({'src': args.src, 'match': args.match, 'phase': args.phase, 'count': len(stems),
                   'files': [src_names[s] for s in stems]}, f, indent=1)
    print('%d pairs -> %s' % (len(stems), os.path.join(args.dst, args.phase)))


if __name__ == '__main__':
    main()
