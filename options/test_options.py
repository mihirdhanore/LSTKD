from .base_options import BaseOptions


class TestOptions(BaseOptions):
    def initialize(self, parser):
        parser = BaseOptions.initialize(self, parser)
        parser.add_argument('--batchSize', type=int, default=1, help='input batch size')
        parser.add_argument('--ntest', type=int, default=float("inf"), help='# of test examples.')
        parser.add_argument('--results_dir', type=str, default='', help='folder for test triplet images; empty = <run>/test_<which_epoch>/triplets (old default epoch_8_result_original/)')
        parser.add_argument('--aspect_ratio', type=float, default=1.0, help='aspect ratio of result images')
        parser.add_argument('--phase', type=str, default='test_all/', help='train, val, test, etc')
        parser.add_argument('--which_epoch', type=str, default='best', help='which checkpoint to load (best | latest | <epoch>); old default 19')
        parser.add_argument('--max_test', type=int, default=0, help='evaluate only the first N test images (0 = all; old code: 5001)')
        parser.add_argument('--num_triplets', type=int, default=100, help='save label|result|IR triplets for the first N images (-1 = all, old behaviour)')
        parser.add_argument('--no_lpips', action='store_true', help='skip LPIPS')
        parser.add_argument('--no_fid', action='store_true', help='skip FID')
        parser.add_argument('--how_many', type=int, default=1000, help='how many test images to run')
        parser.add_argument('--serial_batches', type=bool,default=False,
                            help='if true, takes images in order to make batches, otherwise takes them randomly')
        self.isTrain = False
        return parser
