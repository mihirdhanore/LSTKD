"""Final evaluation of one checkpoint on the KAIST test set.

Writes into the run folder <checkpoints_dir>/<name>/:
  final_test.csv                 overall + per-KAIST-set SSIM/PSNR/LPIPS (+ FID overall)
  final_test_<which_epoch>.csv   same, kept per checkpoint
  test_per_image_<which_epoch>.csv
  test_<which_epoch>/fake, real  generated / real PNGs used for FID; triplets/ sample triplets
"""
import csv
import os
import time

import cv2
import numpy as np
import torch
from tqdm import tqdm

from data import CreateDataLoader
from models import create_model
from options.test_options import TestOptions
from util import run_utils as ru


def main():
    opt = TestOptions().parse()
    opt.no_flip = opt.no_flip or not opt.test_flip  # evaluate the real, unflipped test images
    opt.loadSize_w = opt.loadSize_h = opt.fineSize_w = opt.fineSize_h = ru.TEST_SIZE  # 256x256, no random crop
    torch.manual_seed(opt.seed)
    data_loader_test = CreateDataLoader(opt)
    dataset_test = data_loader_test.load_data()
    model = create_model(opt)
    model.setup(opt)

    out_dir = ru.run_dir(opt)
    eval_dir = os.path.join(out_dir, 'test_%s' % opt.which_epoch)
    triplet_dir = opt.results_dir if opt.results_dir else os.path.join(eval_dir, 'triplets')
    fake_dir = os.path.join(eval_dir, 'fake')
    real_dir = os.path.join(eval_dir, 'real')
    for d in (triplet_dir, fake_dir, real_dir):
        os.makedirs(d, exist_ok=True)

    lpips_fn = None
    if not opt.no_lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex', verbose=False).to(model.device).eval()

    n_total = len(dataset_test) if opt.max_test <= 0 else min(opt.max_test, len(dataset_test))
    per_image = []
    t0 = time.time()
    with tqdm(total=n_total, ascii=True) as tt2:
        tt2.set_description('cal Test PSNR')
        for i, data in enumerate(dataset_test):
            if opt.max_test > 0 and i >= opt.max_test:
                break
            model.set_input(data)
            model.test()  # no_grad forward; fake_B is reused below (no second forward)
            result = ru.tensor_to_uint8(model.fake_B)
            labels = ru.tensor_to_uint8(model.real_B)
            nir = ru.tensor_to_uint8(model.real_A)
            ssim_test, psnr_test = ru.compute_metrics(model, labels, result, opt.metric_impl)
            lp = float('nan')
            if lpips_fn is not None:
                with torch.no_grad():  # LPIPS expects inputs in [-1, 1]
                    lp = float(lpips_fn(model.fake_B.clamp(-1, 1), model.real_B).mean())
            path = data['A_paths'][0]
            name = os.path.splitext(os.path.basename(path))[0]
            per_image.append({'image': name, 'set': ru.kaist_set_id(path), 'ssim': ssim_test,
                              'psnr': psnr_test, 'lpips': lp})

            if not opt.no_fid:
                cv2.imwrite(os.path.join(fake_dir, name + '.png'), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(real_dir, name + '.png'), cv2.cvtColor(labels, cv2.COLOR_RGB2BGR))
            if opt.num_triplets < 0 or i < opt.num_triplets:
                color_img_sum2 = cv2.cvtColor(np.hstack([labels, result, nir]), cv2.COLOR_BGR2RGB)
                cv2.imwrite(os.path.join(triplet_dir, 'test_' + str(opt.which_epoch) + '_' + str(i) + ".png"),
                            color_img_sum2)
            tt2.update(1)
    infer_time = time.time() - t0

    fid = float('nan')
    if not opt.no_fid:
        import torch_fidelity
        m = torch_fidelity.calculate_metrics(input1=fake_dir, input2=real_dir, cuda=torch.cuda.is_available(),
                                             fid=True, verbose=False)
        fid = float(m['frechet_inception_distance'])

    def summarize(rows, scope, scene):
        return {'which_epoch': opt.which_epoch, 'scope': scope, 'scene': scene, 'n': len(rows),
                'ssim': np.mean([r['ssim'] for r in rows]), 'psnr': np.mean([r['psnr'] for r in rows]),
                'lpips': np.mean([r['lpips'] for r in rows]),
                'ssim_std': np.std([r['ssim'] for r in rows]), 'psnr_std': np.std([r['psnr'] for r in rows])}

    overall = summarize(per_image, 'overall', 'all')
    overall['fid'] = fid
    rows = [overall]
    for s in sorted({r['set'] for r in per_image}):
        scene = ru.KAIST_SCENES.get(s, '?') + ('' if ru.KAIST_SCENES_VERIFIED else ' (unverified)')
        r = summarize([x for x in per_image if x['set'] == s], s, scene)
        r['fid'] = ''
        rows.append(r)
    fields = ['which_epoch', 'scope', 'scene', 'n', 'ssim', 'psnr', 'lpips', 'fid', 'ssim_std', 'psnr_std']
    for fn in ('final_test.csv', 'final_test_%s.csv' % opt.which_epoch):
        ru.write_csv(os.path.join(out_dir, fn), rows, fields)
    ru.write_csv(os.path.join(out_dir, 'test_per_image_%s.csv' % opt.which_epoch), per_image,
                 ['image', 'set', 'ssim', 'psnr', 'lpips'])

    for r in rows:
        print('%-8s %-22s n=%-6d SSIM %.4f  PSNR %.3f  LPIPS %.4f  %s' % (
            r['scope'], r['scene'], r['n'], r['ssim'], r['psnr'], r['lpips'],
            ('FID %.3f' % r['fid']) if r['scope'] == 'overall' else ''))
    print('inference+metrics time %.1f s' % infer_time)

    if opt.legacy_csv:
        with open('each_epoch_1101test_gll.csv', 'a', newline='') as f3:
            csv.writer(f3).writerow([opt.which_epoch, overall['ssim'], overall['psnr']])


if __name__ == '__main__':
    main()
