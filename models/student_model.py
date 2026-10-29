import os
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.models_mae import MaskedAutoencoderViT
from models.lkat_model import RepLKBlock, ConvFFN, Atten


# LSTKD student (Option A): a slim copy of LKAT_network.
# Same three branches as the teacher (large-kernel U-Net, attention U-Net, ViT),
# with fewer channels, fewer blocks and a small ViT. The teacher is unchanged.
#
# Teacher (LKAT_network) for reference:
#   width 64, LK kernel 13, LK block pairs enc 2/6/2, dec 2/6/2 (+2 refine),
#   ViT embed 512, depth 12, heads 8, decoder 256 x 4.
# Student-S default (this file):
#   width 32, LK kernel 13, LK block pairs enc 1/2/1, dec 1/2/1 (+1 refine),
#   ViT embed 128, depth 4, heads 4, decoder 32 x 1.

def lk_stage(channels, ffn_ratio, pairs, lk_size):
    layers = []
    for _ in range(pairs):
        layers.append(RepLKBlock(channels, channels, lk_size))
        layers.append(ConvFFN(channels, channels * ffn_ratio, channels))
    return nn.Sequential(*layers)


def down(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=1, stride=1),
        nn.InstanceNorm2d(out_c),
        nn.GELU(),
        nn.Conv2d(out_c, out_c, kernel_size=3, stride=2, padding=1),
        nn.InstanceNorm2d(out_c),
        nn.GELU(),
    )


def conv_in_gelu(in_c, out_c, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, stride, 1),
        nn.InstanceNorm2d(out_c),
        nn.GELU(),
    )


# Mirrors lkat_model.Encoder (256 -> 128 -> 64 -> 32).
class StudentEncoder(nn.Module):
    def __init__(self, in_planes=3, width=32, blocks=(1, 2, 1), lk_size=13):
        super(StudentEncoder, self).__init__()
        self.down1 = down(in_planes, width)
        self.encoder_layers1 = lk_stage(width, 4, blocks[0], lk_size)
        self.down2 = down(width, width * 2)
        self.encoder_layers2 = lk_stage(width * 2, 4, blocks[1], lk_size)
        self.down3 = down(width * 2, width * 4)
        self.encoder_layers3 = lk_stage(width * 4, 4, blocks[2], lk_size)

    def forward(self, input):
        e = self.encoder_layers1(self.down1(input))
        e11 = self.encoder_layers2(self.down2(e))
        e22 = self.encoder_layers3(self.down3(e11))
        return e22, e11, e


# Mirrors lkat_model.Decoder (large-kernel U-Net). Output: width ch at 128x128.
class StudentLKUNet(nn.Module):
    def __init__(self, in_planes=3, width=32, enc_blocks=(1, 2, 1), dec_blocks=(1, 2, 1), lk_size=13):
        super(StudentLKUNet, self).__init__()
        self.encoder = StudentEncoder(in_planes, width, enc_blocks, lk_size)
        self.dense = nn.Sequential(
            nn.Conv2d(width * 4, width * 2, 3, 1, 1),
            lk_stage(width * 2, 4, dec_blocks[0], lk_size),
        )
        self.dense2 = nn.Sequential(
            nn.Conv2d(width * 2, width, 3, 1, 1),
            lk_stage(width, 4, dec_blocks[1], lk_size),
        )
        self.dense3 = lk_stage(width, 2, dec_blocks[2], lk_size)

    def forward(self, nir):
        fu_en = self.encoder(nir)
        ee = self.dense(F.interpolate(fu_en[0], scale_factor=2, mode="nearest")) + fu_en[1]
        ee1 = self.dense2(F.interpolate(ee, scale_factor=2, mode="nearest")) + fu_en[2]
        ee2 = self.dense3(ee1)
        return ee2, fu_en[0]


# Mirrors the parts of lkat_model.Decoder2 that the teacher's forward uses
# (3 levels with Atten). Input width ch at 128x128, output width ch at 256x256.
class StudentAttnUNet(nn.Module):
    def __init__(self, width=32):
        super(StudentAttnUNet, self).__init__()
        self.d = conv_in_gelu(width, width * 2)
        self.d2 = conv_in_gelu(width * 2, width * 4, stride=2)
        self.d3 = conv_in_gelu(width * 4, width * 8, stride=2)
        self.up = conv_in_gelu(width * 2, width)
        self.up2 = conv_in_gelu(width * 4, width * 2)
        self.up3 = conv_in_gelu(width * 8, width * 4)
        self.ct1 = Atten(width * 2)
        self.ct2 = Atten(width * 4)
        self.ct3 = Atten(width * 8)

    def forward(self, input):
        x1 = self.ct1(self.d(input))
        x2 = self.ct2(self.d2(x1))
        x3 = self.ct3(self.d3(x2))
        x31 = self.up3(F.interpolate(x3, scale_factor=2, mode="nearest")) + x2
        x21 = self.up2(F.interpolate(x31, scale_factor=2, mode="nearest")) + x1
        x11 = self.up(F.interpolate(x21, scale_factor=2, mode="nearest"))
        return x11


# Defines the student generator.
class LKATStudent_network(nn.Module):
    def __init__(self, in_planes=3, width=32, lk_size=13,
                 enc_blocks=(1, 2, 1), dec_blocks=(1, 2, 1),
                 use_vit=True, vit_dim=128, vit_depth=4, vit_heads=4,
                 vit_dec_dim=32, vit_dec_depth=1, vit_dec_heads=4):
        super(LKATStudent_network, self).__init__()
        self.width = width
        self.use_vit = use_vit
        self.decoder1 = StudentLKUNet(in_planes, width, enc_blocks, dec_blocks, lk_size)
        self.decoder2 = StudentAttnUNet(width)
        if use_vit:
            self.Ence = MaskedAutoencoderViT(img_size=128,
                patch_size=16, in_chans=width, embed_dim=vit_dim, depth=vit_depth, num_heads=vit_heads,
                decoder_embed_dim=vit_dec_dim, decoder_depth=vit_dec_depth, decoder_num_heads=vit_dec_heads,
                mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6))
            self.out = nn.Conv2d(width * 2, 3, 1, 1)
        else:
            self.out = nn.Conv2d(width, 3, 1, 1)

    # return_feats=True also returns the intermediate features at the same
    # points as the teacher (for feature distillation later):
    #   enc3 = deepest LK encoder features (32x32), mid = LK U-Net output (128x128),
    #   unet = attention U-Net output (256x256), vit = ViT output (256x256).
    def forward(self, nir_image, return_feats=False):
        mid, enc3 = self.decoder1(nir_image)
        d2 = self.decoder2(mid)
        feats = {'enc3': enc3, 'mid': mid, 'unet': d2}
        if self.use_vit:
            f_rgb_ence = self.Ence(mid)
            feats['vit'] = f_rgb_ence
            f = torch.cat((d2, f_rgb_ence), dim=1)
        else:
            f = d2
        f_rgb = self.out(f)
        if return_feats:
            return f_rgb, feats
        return f_rgb


# ----------------------------------------------------------------------------- training model (--model student)
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from models.lkat_model import LKAT_network, NLayerDiscriminator, check_img_data_range
from models.vgg import Vgg16
from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks

KD_FEAT_LAYERS = ('enc3', 'mid', 'unet', 'vit')


def run_config_opt(opt):
    """'opt' dict of <checkpoints_dir>/<name>/config.json (written by train_new.py), {} if missing."""
    try:
        import json
        with open(os.path.join(opt.checkpoints_dir, opt.name, 'config.json')) as f:
            return json.load(f).get('opt', {})
    except Exception:
        return {}
# teacher channels at the distilled points (LKAT_network, width 64)
TEACHER_FEAT_CH = {'enc3': 256, 'mid': 64, 'unet': 64, 'vit': 64}


def student_feat_ch(width):
    return {'enc3': width * 4, 'mid': width, 'unet': width, 'vit': width}


def teacher_feat_module(teacher, layer):
    # where each distilled feature comes out of LKAT_network (read with forward hooks)
    return {'enc3': teacher.decoder1.encoder,  # output[0]: 256ch @ 32x32
            'mid': teacher.decoder1,           # 64ch @ 128x128
            'unet': teacher.decoder2,          # 64ch @ 256x256
            'vit': teacher.Ence}[layer]        # 64ch @ 256x256


def load_teacher(path, device):
    """Frozen LKAT-GAN teacher from a G3 state_dict ('module.' prefixes stripped)."""
    teacher = LKAT_network()
    sd = torch.load(path, map_location='cpu', weights_only=True)
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
    teacher.load_state_dict(sd)
    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def sobel_magnitude(img):
    """Sobel gradient magnitude of the luminance of an (N,3,H,W) image."""
    y = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=img.device, dtype=img.dtype)
    k = torch.stack([kx, kx.t()]).unsqueeze(1)  # (2,1,3,3): d/dx, d/dy
    g = F.conv2d(F.pad(y, (1, 1, 1, 1), mode='replicate'), k)
    return torch.sqrt(g[:, 0:1] ** 2 + g[:, 1:2] ** 2 + 1e-6)


def gaussian_ssim(x, y, window_size=11, sigma=1.5):
    """Differentiable SSIM (gaussian window, valid conv, per channel) of images in [0, 1]."""
    c = x.shape[1]
    coords = torch.arange(window_size, device=x.device, dtype=x.dtype) - window_size // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :]).expand(c, 1, window_size, window_size).contiguous()
    mu_x = F.conv2d(x, w, groups=c)
    mu_y = F.conv2d(y, w, groups=c)
    sxx = F.conv2d(x * x, w, groups=c) - mu_x ** 2
    syy = F.conv2d(y * y, w, groups=c) - mu_y ** 2
    sxy = F.conv2d(x * y, w, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return s.mean()


class studentModel(BaseModel):
    """LSTKD student: lkatModel's training loop (same D, losses, optimizers, LR rule) with LKATStudent_network
    as netG3, plus optional edge/SSIM losses and output/feature distillation from a frozen LKAT-GAN teacher."""
    def name(self):
        return 'student_model'

    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        parser.add_argument('--student_width', type=int, default=32, help='student generator width (teacher: 64)')
        parser.add_argument('--student_no_vit', action='store_true',
                            help='student without the ViT branch (LKATStudent_network(use_vit=False)); at test time '
                                 'also taken from the run config.json')
        if is_train:
            parser.add_argument('--lambda_L1', type=float, default=100.0, help='weight for L1 loss')
            parser.add_argument('--teacher_ckpt', type=str, default='', help='teacher G3 .pth (LKAT_network state_dict)')
            parser.add_argument('--no_kd', action='store_true', help='baseline: no teacher, KD losses off')
            parser.add_argument('--w_kd_out', type=float, default=1.0, help='weight of the low-pass output KD loss')
            parser.add_argument('--kd_lowpass', type=int, default=8, help='avg-pool kernel for output KD (1 = no blur)')
            parser.add_argument('--w_kd_feat', type=float, default=0.5, help='weight of the feature KD loss')
            parser.add_argument('--kd_feat_layers', type=str, default='enc3,mid',
                                help='comma list of feature KD points among %s (empty = none)' % ','.join(KD_FEAT_LAYERS))
            parser.add_argument('--w_edge', type=float, default=0.0, help='weight of the Sobel edge loss')
            parser.add_argument('--w_ssim', type=float, default=0.0, help='weight of the (1 - SSIM) loss')
        return parser

    def initialize(self, opt):
        BaseModel.initialize(self, opt)
        self.isTrain = opt.isTrain
        # specify the training losses you want to print out. The program will call base_model.get_current_losses
        self.loss_names = ['G_GAN', 'L1', 'vgg', 'tv', 'edge', 'ssim', 'kd_out', 'kd_feat', 'D_real', 'D_fake']
        self.use_kd = self.isTrain and not opt.no_kd
        self.kd_layers = []
        if self.use_kd:
            self.kd_layers = [s.strip() for s in opt.kd_feat_layers.split(',') if s.strip()]
            bad = [s for s in self.kd_layers if s not in KD_FEAT_LAYERS]
            if bad:
                raise ValueError('--kd_feat_layers: unknown %s (choices: %s)' % (bad, ', '.join(KD_FEAT_LAYERS)))
            if opt.student_no_vit and 'vit' in self.kd_layers:
                raise ValueError('--kd_feat_layers vit needs the ViT branch (drop --student_no_vit)')
        if not self.isTrain and not opt.student_no_vit and run_config_opt(opt).get('student_no_vit'):
            opt.student_no_vit = True  # test.py / benchmark.py: build the run's no-ViT student
            print('student_no_vit=True from the run config.json')
        # specify the models you want to save to the disk. The program will call base_model.save_networks and base_model.load_networks
        # A = the KD feature adapters (training only, not part of the student generator G3)
        if self.isTrain:
            self.model_names = ['G3', 'D'] + (['A'] if self.kd_layers else [])
        else:  # during test time, only load Gs
            self.model_names = ['G3']
        # use_gan
        self.use_gan = opt.use_GAN
        self.w_vgg = opt.w_vgg
        self.w_tv = opt.w_tv
        self.w_gan = opt.w_gan
        self.use_condition = opt.use_condition
        # load/define networks
        self.netG3 = LKATStudent_network(width=opt.student_width, use_vit=not opt.student_no_vit).to(self.device)
        if self.isTrain:
            self.w_edge = opt.w_edge
            self.w_ssim = opt.w_ssim
            self.w_kd_out = opt.w_kd_out
            self.w_kd_feat = opt.w_kd_feat
            self.kd_lowpass = max(1, opt.kd_lowpass)
            if self.use_condition == 1:
                self.netD =NLayerDiscriminator(6).to(self.device)
            else:
                self.netD = NLayerDiscriminator(3).to(self.device)
            self.fake_AB_pool = ImagePool(opt.pool_size)
            # define loss functions
            self.criterionL1 = torch.nn.L1Loss()
            self.criterionGAN = networks.GANLoss(use_lsgan=opt.no_lsgan).to(self.device)
            # load vgg network
            self.vgg = Vgg16().to(self.device)
            # frozen teacher, read through forward hooks; 1x1 adapters (student ch -> teacher ch) trained with G
            self.teacher = None
            self.teacher_feats = {}
            g_params = list(self.netG3.parameters())
            if self.use_kd:
                if not opt.teacher_ckpt or not os.path.isfile(opt.teacher_ckpt):
                    raise FileNotFoundError('--model student needs --teacher_ckpt <teacher G3 .pth> (got %r), '
                                            'or --no_kd for the no-distillation baseline' % opt.teacher_ckpt)
                self.teacher = load_teacher(opt.teacher_ckpt, self.device)
                print('KD teacher loaded from %s' % opt.teacher_ckpt)
                for layer in self.kd_layers:
                    teacher_feat_module(self.teacher, layer).register_forward_hook(self._teacher_hook(layer))
                if self.kd_layers:
                    s_ch = student_feat_ch(opt.student_width)
                    self.netA = nn.ModuleDict({l: nn.Conv2d(s_ch[l], TEACHER_FEAT_CH[l], 1)
                                               for l in self.kd_layers}).to(self.device)
                    g_params += list(self.netA.parameters())
            self.optimizers=[]
            # initialize optimizers
            # --optimizer adam (default, LKAT-GAN paper) or adamw (original code, use with --lr 0.0005)
            self.optimizer_G = networks.make_optimizer(g_params, opt)
            self.optimizer_D = networks.make_optimizer(self.netD.parameters(), opt)
            self.optimizers.append(self.optimizer_G)
            self.optimizers.append(self.optimizer_D)
        # losses that are switched off stay 0 so every run logs the same columns
        zero = torch.zeros((), device=self.device)
        self.loss_edge = self.loss_ssim = self.loss_kd_out = self.loss_kd_feat = zero

    def _teacher_hook(self, layer):
        def hook(module, inputs, output):
            self.teacher_feats[layer] = output[0] if layer == 'enc3' else output
        return hook

    def set_input(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.image_paths = input['A_paths' if AtoB else 'B_paths']


    def forward(self):
        if self.kd_layers:
            self.fake_B, self.student_feats = self.netG3(self.real_A, return_feats=True)
        else:
            self.fake_B= self.netG3(self.real_A)
        if self.use_kd:
            with torch.no_grad():
                self.teacher_feats = {}
                self.teacher_B = self.teacher(self.real_A)

    # test / per-epoch evaluation: student only, no teacher forward
    def test(self):
        with torch.no_grad():
            self.fake_B = self.netG3(self.real_A)

    def backward_D(self):
        # Fake
        # stop backprop to the generator by detaching fake_B
        if self.use_condition == 1:
            fake_AB = self.fake_AB_pool.query(torch.cat((self.real_A, self.fake_B), 1))
        else:
            fake_AB = self.fake_B
        pred_fake = self.netD(fake_AB.detach())
        self.loss_D_fake = self.criterionGAN(pred_fake, False)

        # Real
        if self.use_condition == 1:
            real_AB = torch.cat((self.real_A, self.real_B), 1)
        else:
            real_AB = self.real_B
        pred_real = self.netD(real_AB)
        self.loss_D_real = self.criterionGAN(pred_real, True)

        # Combined loss
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5

        self.loss_D.backward()
    def backward_G(self):
        if self.use_condition == 1:
            fake_AB = torch.cat((self.real_A, self.fake_B), 1)
        else:
            fake_AB = self.fake_B
        pred_fake = self.netD(fake_AB)
        self.loss_G_GAN = self.criterionGAN(pred_fake, True)
        # Second, G(A) = B (unweighted, as in lkatModel: --lambda_L1 is parsed but not applied there either)
        self.loss_L1 = self.criterionL1(self.fake_B, self.real_B)
        # vgg loss
        self.real_B_features = self.vgg(self.real_B)
        self.fake_B_features = self.vgg(self.fake_B)
        self.loss_vgg = self.criterionL1(self.fake_B_features[1], self.real_B_features[1]) * 1 + self.criterionL1(
            self.fake_B_features[2], self.real_B_features[2]) * 1 + self.criterionL1(self.fake_B_features[3],self.real_B_features[
             3]) * 1 + self.criterionL1(self.fake_B_features[0], self.real_B_features[0]) * 1
        # TV loss
        diff_i = torch.sum(torch.abs(self.fake_B[:, :, :, 1:] - self.fake_B[:, :, :, :-1]))
        diff_j = torch.sum(torch.abs(self.fake_B[:, :, 1:, :] - self.fake_B[:, :, :-1, :]))
        self.tv_loss = (diff_i + diff_j) / (256 * 256)
        self.loss_tv = self.tv_loss

        self.loss_G = self.loss_G_GAN * self.w_gan + self.loss_vgg * self.w_vgg +self.tv_loss*self.w_tv+self.loss_L1
        # edge loss: L1 between Sobel gradient magnitudes of the luminance
        if self.w_edge > 0:
            self.loss_edge = self.criterionL1(sobel_magnitude(self.fake_B), sobel_magnitude(self.real_B))
            self.loss_G = self.loss_G + self.loss_edge * self.w_edge
        # SSIM loss: 1 - SSIM on images mapped from [-1, 1] to [0, 1]
        if self.w_ssim > 0:
            self.loss_ssim = 1 - gaussian_ssim((self.fake_B + 1) / 2, (self.real_B + 1) / 2)
            self.loss_G = self.loss_G + self.loss_ssim * self.w_ssim
        if self.use_kd:
            # output KD: L1 between low-passed (avg-pooled, kernel kd_lowpass) student and teacher outputs
            k = self.kd_lowpass
            if k > 1:
                self.loss_kd_out = self.criterionL1(F.avg_pool2d(self.fake_B, k), F.avg_pool2d(self.teacher_B, k))
            else:
                self.loss_kd_out = self.criterionL1(self.fake_B, self.teacher_B)
            self.loss_G = self.loss_G + self.loss_kd_out * self.w_kd_out
            # feature KD: mean over the selected layers of L1(adapter(student feature), teacher feature)
            if self.kd_layers:
                self.loss_kd_feat = sum(self.criterionL1(self.netA[l](self.student_feats[l]), self.teacher_feats[l])
                                        for l in self.kd_layers) / len(self.kd_layers)
                self.loss_G = self.loss_G + self.loss_kd_feat * self.w_kd_feat
        self.loss_G.backward()

    def optimize_parameters(self):
        self.forward()
        # update D
        self.set_requires_grad(self.netD, True)
        self.optimizer_D.zero_grad()
        self.backward_D()
        self.optimizer_D.step()
        # update G
        self.set_requires_grad(self.netD, False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()
    def get_img_gen(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        self.fake_B= self.netG3(self.real_A)
        return ((self.fake_B + 1) / 2)*255

    def get_img_label(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        return ((self.real_B + 1) / 2)*255

    def get_img_nir(self, input):
        AtoB = self.opt.which_direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        return ((self.real_A + 1) / 2)*255

    def get_psnr(self,img1, img2):
        return peak_signal_noise_ratio(img1, img2, data_range=check_img_data_range(img1))
    def get_ssim(self,img1, img2):
        return structural_similarity(img1, img2, channel_axis=(-1 if len(img1.shape)==3 else None), data_range=check_img_data_range(img1))
