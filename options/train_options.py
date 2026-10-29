from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        parser.add_argument('--batchSize', type=int, default=1, help='input batch size')
        parser.add_argument('--display_freq', type=int, default=100, help='frequency of showing training results on screen')
        parser.add_argument('--display_ncols', type=int, default=4, help='if positive, display all images in a single visdom web panel with certain number of images per row.')
        parser.add_argument('--update_html_freq', type=int, default=1000, help='frequency of saving training results to html')
        parser.add_argument('--print_freq', type=int, default=100, help='frequency of showing training results on console')
        parser.add_argument('--save_latest_freq', type=int, default=5000, help='frequency of saving the latest results')
        parser.add_argument('--save_epoch_freq', type=int, default=5, help='save numbered <epoch>_net_*.pth every N epochs (and the last epoch); latest/best are saved separately')
        parser.add_argument('--continue_train', action='store_true', help='continue training from --which_epoch; restores optimizers/schedulers/RNG/epoch exactly if <which_epoch>_train_state.pth exists')
        parser.add_argument('--epoch_count', type=int, default=1, help='the starting epoch count, we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>, ...')
        parser.add_argument('--phase', type=str, default='train_all/', help='train, val, test, etc')
        parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to resume from with --continue_train (old default 19)')
        parser.add_argument('--niter', type=int, default=10, help='# of iter at starting learning rate')
        parser.add_argument('--niter_decay', type=int, default=10, help='# of iter to linearly decay learning rate to zero')
        parser.add_argument('--beta1', type=float, default=0.5, help='momentum term of adam')
        parser.add_argument('--lr', type=float, default=0.0002, help='initial learning rate (paper 0.0002; old lkat default 0.0005)')
        parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'adamw'],
                            help='adam = LKAT-GAN paper; adamw = original lkat code (use with --lr 0.0005)')
        parser.add_argument('--full_test_from', type=int, default=16,
                            help='epochs >= this evaluate the full test set; earlier epochs a fixed subset (old: 15)')
        parser.add_argument('--quick_test_n', type=int, default=1000,
                            help='size of the fixed test subset (first N images of the unshuffled test set; old: 1001)')
        parser.add_argument('--test_dataroot', type=str, default='',
                            help='dataroot of the per-epoch test set (empty = --dataroot, old behaviour)')
        parser.add_argument('--test_phase', type=str, default='',
                            help='phase (subfolder) of the per-epoch test set, e.g. test_2k (empty = test_all/, old behaviour)')
        parser.add_argument('--test_always_full', action='store_true',
                            help='every per-epoch test uses the whole --test_phase set (ignores --quick_test_n/--full_test_from)')
        parser.add_argument('--train_metrics_every_step', action='store_true',
                            help='old behaviour: extra generator forward + train SSIM/PSNR on every step (slow); default only at print_freq')
        parser.add_argument('--no_lsgan', action='store_true', help='do *not* use least square GAN, if false, use vanilla GAN')
        parser.add_argument('--pool_size', type=int, default=50, help='the size of image buffer that stores previously generated images')
        parser.add_argument('--no_html', action='store_true', help='do not save intermediate training results to [opt.checkpoints_dir]/[opt.name]/web/')
        parser.add_argument('--lr_policy', type=str, default='lambda', help='learning rate policy: lambda|step|plateau')
        parser.add_argument('--lr_rule', type=str, default='pix2pix', choices=['pix2pix', 'legacy'],
                            help='lambda policy: pix2pix = constant niter epochs then linear decay (last epoch > 0); '
                                 'legacy = original rule (decay one epoch early, last epoch at lr 0)')
        parser.add_argument('--lr_decay_iters', type=int, default=50, help='multiply by a gamma every lr_decay_iters iterations')
        parser.add_argument('--serial_batches', type=bool,default=True,
                            help='if true, takes images in order to make batches, otherwise takes them randomly')
        self.isTrain = True
        return parser