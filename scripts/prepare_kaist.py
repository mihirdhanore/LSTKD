"""Build the paired 256x256 KAIST day dataset used by LKAT-GAN straight from kaist-cvpr15.tar.

Follows the paper: day images only, one random 256x256 crop per 640x512 pair
(the same crop for thermal and RGB). Reads the tar in place, so the 39 GB archive
is never extracted.

Output layout (what data/image_folder.make_dataset expects: the sorted list is split
in half, first half thermal (A), second half RGB (B), pairs in the same order):
    <out>/train_all/A_ir/setXX_VYYY_IZZZZZ.png
    <out>/train_all/B_rgb/setXX_VYYY_IZZZZZ.png
    <out>/test_all/A_ir/...   <out>/test_all/B_rgb/...

Usage:
    python scripts/prepare_kaist.py --tar C:/Users/Kartik/kaist-cvpr15.tar --out C:/Users/Kartik/datasets/kaist_lkat
"""
import argparse
import io
import os
import random
import re
import tarfile

from PIL import Image
from tqdm import tqdm

# KAIST standard split: set00-05 train, set06-11 test; day = 00-02 and 06-08
DAY_SETS = {'train_all': ['set00', 'set01', 'set02'], 'test_all': ['set06', 'set07', 'set08']}
NAME_RE = re.compile(r'images/(set\d\d)/(V\d\d\d)/(lwir|visible)/(I\d+)\.jpg$')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tar', required=True, help='path to kaist-cvpr15.tar')
    parser.add_argument('--out', required=True, help='output dataroot')
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=20)
    parser.add_argument('--limit', type=int, default=0, help='max pairs per split (0 = all), for quick tests')
    args = parser.parse_args()

    set_to_phase = {s: phase for phase, sets in DAY_SETS.items() for s in sets}
    rng = random.Random(args.seed)

    print('indexing tar (reads headers only)...')
    with tarfile.open(args.tar, 'r:') as tar:
        pairs = {}
        for member in tar:
            m = NAME_RE.search(member.name)
            if not m or m.group(1) not in set_to_phase:
                continue
            setname, video, modality, frame = m.groups()
            pairs.setdefault((setname, video, frame), {})[modality] = member

        for phase in DAY_SETS:
            keys = sorted(k for k, v in pairs.items()
                          if set_to_phase[k[0]] == phase and 'lwir' in v and 'visible' in v)
            unpaired = sum(1 for k, v in pairs.items() if set_to_phase[k[0]] == phase and len(v) != 2)
            if args.limit:
                keys = keys[:args.limit]
            dir_a = os.path.join(args.out, phase, 'A_ir')
            dir_b = os.path.join(args.out, phase, 'B_rgb')
            os.makedirs(dir_a, exist_ok=True)
            os.makedirs(dir_b, exist_ok=True)
            print('%s: %d pairs (%d unpaired frames skipped)' % (phase, len(keys), unpaired))
            for key in tqdm(keys, desc=phase, ascii=True):
                ir = Image.open(io.BytesIO(tar.extractfile(pairs[key]['lwir']).read())).convert('RGB')
                rgb = Image.open(io.BytesIO(tar.extractfile(pairs[key]['visible']).read())).convert('RGB')
                assert ir.size == rgb.size, (key, ir.size, rgb.size)
                w, h = ir.size
                x = rng.randint(0, w - args.size)
                y = rng.randint(0, h - args.size)
                box = (x, y, x + args.size, y + args.size)
                name = '%s_%s_%s.png' % key
                ir.crop(box).save(os.path.join(dir_a, name))
                rgb.crop(box).save(os.path.join(dir_b, name))


if __name__ == '__main__':
    main()
