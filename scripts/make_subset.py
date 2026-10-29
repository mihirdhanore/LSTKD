"""Seeded KAIST subset for fast student tuning, taken from the KAIST TRAIN split only.

N_train pairs go to <dst>/train_all and N_val different pairs to <dst>/test_all, in the layout
data/aligned_dataset.py expects (<phase>/A_ir/<name>.png and <phase>/B_rgb/<name>.png). The subset's
test_all is a validation set: the real KAIST test set is never used for tuning. <src> is only read.
Writes <dst>/subset_info.json (seed, counts, file lists).

Usage:
    python scripts/make_subset.py            (defaults: datasets/kaist -> datasets/kaist_sub, 5000 / 1000, seed 0)
"""
import argparse
import json
import os
import random
import shutil

from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default=os.path.join(ROOT, 'datasets', 'kaist'), help='full dataroot (read only)')
    parser.add_argument('--dst', default=os.path.join(ROOT, 'datasets', 'kaist_sub'), help='subset dataroot')
    parser.add_argument('--n_train', type=int, default=5000)
    parser.add_argument('--n_val', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    src_a = os.path.join(args.src, 'train_all', 'A_ir')
    src_b = os.path.join(args.src, 'train_all', 'B_rgb')
    names = sorted(f for f in os.listdir(src_a) if os.path.isfile(os.path.join(src_b, f)))
    if args.n_train + args.n_val > len(names):
        raise SystemExit('only %d pairs in %s' % (len(names), src_a))
    if os.path.exists(args.dst) and os.listdir(args.dst):
        raise SystemExit('%s exists and is not empty; delete it first' % args.dst)

    picked = random.Random(args.seed).sample(names, args.n_train + args.n_val)
    splits = {'train_all': sorted(picked[:args.n_train]), 'test_all': sorted(picked[args.n_train:])}
    assert not set(splits['train_all']) & set(splits['test_all'])

    for phase, files in splits.items():
        for sub, src in (('A_ir', src_a), ('B_rgb', src_b)):
            out = os.path.join(args.dst, phase, sub)
            os.makedirs(out, exist_ok=True)
            for f in tqdm(files, desc='%s/%s' % (phase, sub), ascii=True):
                shutil.copy2(os.path.join(src, f), os.path.join(out, f))

    info = {'seed': args.seed, 'src': os.path.abspath(args.src), 'src_split': 'train_all',
            'src_pairs': len(names), 'n_train': args.n_train, 'n_val': args.n_val,
            'note': 'test_all here is a validation split drawn from the KAIST train split, disjoint from train_all',
            'train_all': splits['train_all'], 'test_all': splits['test_all']}
    with open(os.path.join(args.dst, 'subset_info.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print('wrote %d train / %d val pairs to %s' % (args.n_train, args.n_val, args.dst))


if __name__ == '__main__':
    main()
