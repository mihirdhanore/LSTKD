# -*- coding: utf-8 -*-
"""Train lkat / pix2pix / cycle_gan (aligned KAIST pairs) with per-run logging.

Run folder <checkpoints_dir>/<name>/ gets: config.json, epoch_metrics.csv, best/latest/<epoch> nets,
<epoch>_train_state.pth (exact resume), train_img/ and test_img/ samples.
"""
import os
import time
from options.train_options import TrainOptions
from data import CreateDataLoader
from models import create_model
from util.visualizer import Visualizer
from util import run_utils as ru
from tqdm import tqdm
from options.test_options import TestOptions
import csv
import numpy as np
import cv2
import math
import torch
import random


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def save_triplet(path, labels, result, nir):
    img = cv2.cvtColor(np.hstack([labels, result, nir]), cv2.COLOR_BGR2RGB)
    cv2.imwrite(path, img)


def evaluate(model, dataset_test, opt, epoch, limit, test_img_dir):
    """SSIM/PSNR over the first `limit` test images (None = all). The test loader is unshuffled,
    so the subset is the same every epoch."""
    ssim_sum = psnr_sum = 0.0
    n = 0
    total = len(dataset_test) if limit is None else min(limit, len(dataset_test))
    with tqdm(total=total, ascii=True) as tt2:
        tt2.set_description('cal Test PSNR (%s)' % ('full' if limit is None else 'subset %d' % total))
        for i, data in enumerate(dataset_test):
            if limit is not None and i >= limit:
                break
            n += 1
            model.set_input(data)
            model.test()  # no_grad forward; reuse its fake_B instead of a second forward
            result = ru.tensor_to_uint8(model.fake_B)
            labels = ru.tensor_to_uint8(model.real_B)
            nir = ru.tensor_to_uint8(model.real_A)
            s, p = ru.compute_metrics(model, labels, result, opt.metric_impl)
            ssim_sum += s
            psnr_sum += p
            if i < 100:
                save_triplet(os.path.join(test_img_dir, 'test_' + str(epoch) + '_' + str(i) + ".png"),
                             labels, result, nir)
            tt2.update(1)
    return n, ssim_sum / max(n, 1), psnr_sum / max(n, 1)


if __name__ == '__main__':
    opt = TrainOptions().parse()
    setup_seed(opt.seed)
    opt2 = TestOptions().parse(ignore_unknown=True)
    opt2.serial_batches = False  # data/__init__.py uses shuffle=opt.serial_batches -> test loader is NOT shuffled
    opt2.no_flip = opt2.no_flip or not opt2.test_flip  # fixed (unflipped) test images unless --test_flip
    # the test options also parse the train command line: test at 256x256 whatever the training load/crop sizes
    # (load == fine -> crop offset is always 0, no random crop)
    opt2.loadSize_w = opt2.loadSize_h = opt2.fineSize_w = opt2.fineSize_h = ru.TEST_SIZE
    if opt.test_dataroot:
        opt2.dataroot = opt.test_dataroot
    if opt.test_phase:
        opt2.phase = opt.test_phase
    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    data_loader_test = CreateDataLoader(opt2)
    dataset_test = data_loader_test.load_data()
    assert isinstance(data_loader_test.dataloader.sampler, torch.utils.data.SequentialSampler), \
        'test loader must be unshuffled for a fixed per-epoch subset'

    dataset_size = len(data_loader)
    dataset_size_test = len(data_loader_test)
    print('#training images = %d' % dataset_size)
    print('#test images = %d' % dataset_size_test)

    out_dir = ru.run_dir(opt)
    n_epochs = opt.niter + opt.niter_decay

    # ---------------------------------------------------------------- resume
    resume_state = None
    if opt.continue_train:
        state_path = os.path.join(out_dir, '%s_train_state.pth' % opt.which_epoch)
        if os.path.exists(state_path):
            resume_state = torch.load(state_path, map_location='cpu', weights_only=False)
            # the lambda LR rule uses epoch_count; keep the original run's value so the restored
            # scheduler continues on the same curve
            opt.epoch_count = resume_state['epoch_count']
            opt.lr_rule = resume_state.get('lr_rule', 'legacy')  # states saved before --lr_rule used the legacy rule
        else:
            print('WARNING: %s not found - loading nets only (old --continue_train behaviour, starting at '
                  '--epoch_count %d with fresh optimizers)' % (state_path, opt.epoch_count))

    model = create_model(opt)
    model.setup(opt)
    visualizer = Visualizer(opt)
    total_steps = 0
    best_psnr = -1.0
    best_epoch = None
    train_time_cum = 0.0
    start_epoch = opt.epoch_count
    if resume_state is not None:
        ru.load_train_state(model, os.path.join(out_dir, '%s_train_state.pth' % opt.which_epoch))
        start_epoch = resume_state['epoch'] + 1
        total_steps = resume_state['total_steps']
        best_psnr = resume_state['best_psnr']
        best_epoch = resume_state.get('best_epoch')
        train_time_cum = resume_state['train_time_cum_s']
        ru.set_rng_state(resume_state['rng'])
        print('exact resume from epoch %d (best test PSNR %.4f at epoch %s)' % (resume_state['epoch'], best_psnr, best_epoch))

    train_img_dir = os.path.join(out_dir, 'train_img')
    test_img_dir = os.path.join(out_dir, 'test_img')
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(test_img_dir, exist_ok=True)

    # ---------------------------------------------------------------- config.json
    config = {'opt': vars(opt), 'test_opt': vars(opt2), 'train_size': dataset_size, 'test_size': dataset_size_test,
              'seed': opt.seed, 'start_epoch': start_epoch, 'resumed': resume_state is not None}
    config.update(ru.env_info())
    cfg_name = 'config.json' if start_epoch == 1 or not os.path.exists(os.path.join(out_dir, 'config.json')) \
        else 'config_resume_e%d.json' % start_epoch
    ru.write_json(os.path.join(out_dir, cfg_name), config)

    metrics_csv = os.path.join(out_dir, 'epoch_metrics.csv')
    loss_cols = ['loss_' + k for k in model.loss_names]
    fields = ['epoch', 'lr'] + loss_cols + ['train_ssim_sampled', 'train_psnr_sampled', 'train_n_sampled',
                                            'test_n', 'test_subset', 'test_ssim', 'test_psnr', 'is_best',
                                            'train_loop_time_s', 'test_time_s', 'epoch_time_s',
                                            'train_time_cum_s', 'peak_gpu_mem_mb']

    message = ''
    for epoch in range(start_epoch, n_epochs + 1):
        print(start_epoch, n_epochs + 1)
        ssim_sum = 0
        psnr_sum = 0
        metric_num = 0
        ssim_avg = psnr_avg = 0.0
        loss_sums = {k: 0.0 for k in model.loss_names}
        img_num = 0
        lr_epoch = model.optimizers[0].param_groups[0]['lr']
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        epoch_start_time = time.time()
        with tqdm(total=math.ceil(len(dataset)/opt.batchSize), ascii=True) as tt:
            tt.set_description('epoch: {}/{}'.format(epoch, n_epochs))
            iter_data_time = time.time()
            epoch_iter = 0
            t_data = 0.0
            for i, data in enumerate(dataset):
                img_num = img_num + 1
                iter_start_time = time.time()
                if total_steps % opt.print_freq == 0:
                    t_data = iter_start_time - iter_data_time
                total_steps += opt.batchSize
                epoch_iter += opt.batchSize
                model.set_input(data)
                model.optimize_parameters()
                for k in model.loss_names:  # summed on the GPU, no sync per step
                    v = getattr(model, 'loss_' + k)
                    loss_sums[k] = loss_sums[k] + (v.detach() if torch.is_tensor(v) else v)

                do_print = total_steps % opt.print_freq == 0
                do_img = total_steps % 1000 == 0
                if opt.train_metrics_every_step or do_print or do_img:
                    # same post-step generator output the old code computed every step
                    with torch.no_grad():
                        fake = model.get_img_gen(data)
                    result = np.clip(fake.cpu().data.numpy()[0], 0.0, 255.0).transpose([1, 2, 0]).astype(np.uint8)
                    labels = ru.tensor_to_uint8(model.real_B)
                    nir = ru.tensor_to_uint8(model.real_A)
                    if opt.train_metrics_every_step or do_print:
                        ssim, psnr = ru.compute_metrics(model, labels, result, opt.metric_impl)
                        ssim_sum = ssim_sum + ssim
                        psnr_sum = psnr_sum + psnr
                        metric_num += 1
                        ssim_avg = ssim_sum / metric_num
                        psnr_avg = psnr_sum / metric_num
                    if do_img:
                        save_triplet(os.path.join(train_img_dir, 'train_' + str(epoch) + '_' + str(i) + ".png"),
                                     labels, result, nir)

                tt.update(1)
                if do_print:
                    losses = model.get_current_losses()
                    t = (time.time() - iter_start_time) / opt.batchSize
                    visualizer.print_current_losses(epoch, epoch_iter, losses, t, t_data, ssim_avg, psnr_avg)
                    message = ""
                    for k, v in losses.items():
                        message += '%s: %.3f ' % (k, v)
                    message += '  '
                    if opt.legacy_csv:
                        with open('result1101_gll.csv', 'a', newline='') as f:
                            csv.writer(f).writerow([epoch, message, ssim_avg, psnr_avg])
                iter_data_time = time.time()
        train_loop_time = time.time() - epoch_start_time
        if opt.legacy_csv:
            with open('each_epoch_1101_gll.csv', 'a', newline='') as f2:
                csv.writer(f2).writerow([epoch, message, ssim_avg, psnr_avg])
        print('End of epoch %d / %d \t Time Taken: %d sec' % (epoch, n_epochs, train_loop_time))
        model.update_learning_rate()

        # ------------------------------------------------------------ per-epoch test
        test_start = time.time()
        full = opt.test_always_full or epoch >= opt.full_test_from
        test_n, ssim_test_avg, psnr_test_avg = evaluate(model, dataset_test, opt, epoch,
                                                        None if full else opt.quick_test_n, test_img_dir)
        test_time = time.time() - test_start
        print("TestSSIM:")
        print(ssim_test_avg)
        print("TestPSNR:")
        print(psnr_test_avg)
        if opt.legacy_csv:
            with open('each_epoch_1101test_gll.csv', 'a', newline='') as f3:
                csv.writer(f3).writerow([epoch, ssim_test_avg, psnr_test_avg])

        # ------------------------------------------------------------ checkpoints (best by TEST PSNR only)
        # note: subset and full-set PSNR are compared directly; set --full_test_from 1 for a full test every epoch
        is_best = psnr_test_avg > best_psnr
        if is_best:
            best_psnr, best_epoch = psnr_test_avg, epoch
            print('new best test PSNR %.4f - saving best (epoch %d)' % (best_psnr, epoch))
            model.save_networks('best')
        epoch_time = time.time() - epoch_start_time
        train_time_cum += epoch_time
        extra = {'epoch_count': opt.epoch_count, 'lr_rule': opt.lr_rule, 'total_steps': total_steps, 'best_psnr': best_psnr,
                 'best_epoch': best_epoch, 'train_time_cum_s': train_time_cum}
        model.save_networks('latest')
        ru.save_train_state(model, os.path.join(out_dir, 'latest_train_state.pth'), epoch, extra)
        if epoch % opt.save_epoch_freq == 0 or epoch == n_epochs:
            print('saving the model at the end of epoch %d, iters %d' % (epoch, total_steps))
            model.save_networks(epoch)
            ru.save_train_state(model, os.path.join(out_dir, '%d_train_state.pth' % epoch), epoch, extra)

        row = {'epoch': epoch, 'lr': lr_epoch,
               'train_ssim_sampled': ssim_avg, 'train_psnr_sampled': psnr_avg, 'train_n_sampled': metric_num,
               'test_n': test_n, 'test_subset': 'full' if full else 'first%d' % test_n,
               'test_ssim': ssim_test_avg, 'test_psnr': psnr_test_avg, 'is_best': int(is_best),
               'train_loop_time_s': round(train_loop_time, 2), 'test_time_s': round(test_time, 2),
               'epoch_time_s': round(epoch_time, 2), 'train_time_cum_s': round(train_time_cum, 2),
               'peak_gpu_mem_mb': round(ru.peak_mem_mb(), 1)}
        for k in model.loss_names:
            row['loss_' + k] = float(loss_sums[k]) / max(img_num, 1)
        ru.append_csv_row(metrics_csv, row, fields)
