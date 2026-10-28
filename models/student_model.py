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
