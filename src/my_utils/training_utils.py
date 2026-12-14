import os
import random
import argparse
import json
import torch
import torch.nn.functional as F_nn
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as F
from glob import glob
import numpy as np



class HistogramLayers(object):
    """
    Memory-efficient differentiable histogram.
    Uses linear interpolation between adjacent bins.
    Input: [B, H, W], values in [0, 1].
    """

    def __init__(self, out, tgt, args):
        self.bin_num = getattr(args, "bin_num", 128)

        self.maps_out = self.calc_histogram(out)
        self.maps_tgt = self.calc_histogram(tgt)

    def calc_histogram(self, img):
        """
        Linear-interpolation soft histogram.

        Returns:
            hist: [B, bin_num]
        """
        x = img.float().reshape(img.shape[0], -1)
        x = x.clamp(0.0, 1.0)

        batch_size, num_pixels = x.shape

        # Map pixel values to continuous bin coordinates
        pos = x * (self.bin_num - 1)

        idx_left = torch.floor(pos).long()
        idx_right = (idx_left + 1).clamp(max=self.bin_num - 1)

        weight_right = pos - idx_left.float()
        weight_left = 1.0 - weight_right

        # Accumulate histogram using scatter_add
        hist = torch.zeros(
            batch_size,
            self.bin_num,
            device=x.device,
            dtype=x.dtype
        )

        hist = hist.scatter_add(
            1, idx_left, weight_left
        )

        hist = hist.scatter_add(
            1, idx_right, weight_right
        )

        # Normalize to probability distribution
        hist = hist / max(num_pixels, 1)

        return hist

    def emd_loss(self, hist_out, hist_tgt):
        """
        Batch-level 1D Wasserstein distance.
        """
        # Aggregate marginal distributions across the batch
        p_out = hist_out.mean(dim=0)
        p_tgt = hist_tgt.mean(dim=0)

        # CDF difference
        cdf_diff = torch.cumsum(
            p_out - p_tgt, dim=-1
        )[:-1]

        # Discrete W1 for equally spaced bins in [0, 1]
        w1 = torch.abs(cdf_diff).sum() / (self.bin_num - 1)

        return w1

    def calc_hist_loss_tar_out(self):
        return self.emd_loss(
            self.maps_out,
            self.maps_tgt
        )



def rgb2ycbcr(img):
    """
    正交亮度-色度解耦转换（替代 HSI 以消除 Hue 通道 0/1 周期跳变）：
    输入支持 [-1, 1] 或 [0, 1]，输出 [B, H, W, 3] 严格位于 [0, 1]
    - 通道 0: Y  (Luminance 亮度)
    - 通道 1: Cb (Chrominance-Blue 蓝色色度)
    - 通道 2: Cr (Chrominance-Red 红色色度)
    """
    if isinstance(img, Image.Image):
        img = np.array(img).astype(np.float32)
    is_numpy = isinstance(img, np.ndarray)
    if is_numpy:
        img = torch.from_numpy(img).float().to("cuda" if torch.cuda.is_available() else "cpu")

    original_shape = img.shape
    if img.ndim == 4 and img.shape[1] == 3:
        img_rgb = img.permute(0, 2, 3, 1).contiguous()
    elif img.ndim == 3 and img.shape[0] == 3:
        img_rgb = img.permute(1, 2, 0).contiguous()
    elif (img.ndim == 3 and img.shape[-1] == 3) or (img.ndim == 4 and img.shape[-1] == 3):
        img_rgb = img
    else:
        raise ValueError(f"不支持的输入维度：{original_shape}")

    # 若输入在 [-1, 1]，映射至 [0, 1]
    if torch.max(img_rgb) <= 1.0 + 1e-6 and torch.min(img_rgb) >= -1.0 - 1e-6:
        if torch.min(img_rgb) < -1e-4:
            img_rgb = (img_rgb + 1.0) * 0.5

    img_rgb = torch.clamp(img_rgb, 1e-6, 1.0 - 1e-6)
    r, g, b = img_rgb[..., 0], img_rgb[..., 1], img_rgb[..., 2]

    y  =  0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr =  0.5 * r - 0.418688 * g - 0.081312 * b + 0.5

    img_ycbcr = torch.stack([y, cb, cr], dim=-1).clamp(0.0, 1.0).contiguous()
    if is_numpy:
        img_ycbcr = img_ycbcr.cpu().numpy()
    return img_ycbcr



def histogram_loss(src, out, tgt, args):
    """
    Batch-level YCbCr marginal distribution alignment.
    """

    out_ycc = rgb2ycbcr(out.float())
    tgt_ycc = rgb2ycbcr(tgt.float())

    hist_y = HistogramLayers(
        out=out_ycc[..., 0],
        tgt=tgt_ycc[..., 0],
        args=args
    )

    hist_cb = HistogramLayers(
        out=out_ycc[..., 1],
        tgt=tgt_ycc[..., 1],
        args=args
    )

    hist_cr = HistogramLayers(
        out=out_ycc[..., 2],
        tgt=tgt_ycc[..., 2],
        args=args
    )

    loss_y = hist_y.calc_hist_loss_tar_out()
    loss_cb = hist_cb.calc_hist_loss_tar_out()
    loss_cr = hist_cr.calc_hist_loss_tar_out()

    weighted_emd = (
        0.2 * loss_y
        + loss_cb
        + loss_cr
    ) / 2.2

    weight = getattr(args, "lambda_emd", 2.0)

    return weighted_emd * weight



def cmmd(x, y, sigma=10.0, scale=1000):
    """
    计算两个特征分布 x 和 y 的 CMMD 距离
    """
    x = x.float()
    y = y.float()

    x_sqnorms = torch.diag(torch.mm(x, x.t()))
    y_sqnorms = torch.diag(torch.mm(y, y.t()))
    gamma = 1 / (2 * sigma ** 2)

    k_xx = torch.exp(-gamma * (-2 * torch.mm(x, x.t()) + x_sqnorms.unsqueeze(1) + x_sqnorms.unsqueeze(0))).mean()
    k_xy = torch.exp(-gamma * (-2 * torch.mm(x, y.t()) + x_sqnorms.unsqueeze(1) + y_sqnorms.unsqueeze(0))).mean()
    k_yy = torch.exp(-gamma * (-2 * torch.mm(y, y.t()) + y_sqnorms.unsqueeze(1) + y_sqnorms.unsqueeze(0))).mean()

    return scale * (k_xx + k_yy - 2 * k_xy)


def parse_args_paired_training(input_args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--gan_disc_type", default="vagan_clip")
    parser.add_argument("--gan_loss_type", default="multilevel_sigmoid_s")
    parser.add_argument("--lambda_gan", default=0.5, type=float)
    parser.add_argument("--lambda_lpips", default=5, type=float)
    parser.add_argument("--lambda_l2", default=1.0, type=float)
    parser.add_argument("--lambda_clipsim", default=5.0, type=float)

    parser.add_argument("--dataset_folder", required=True, type=str)
    parser.add_argument("--train_image_prep", default="resized_crop_512", type=str)
    parser.add_argument("--test_image_prep", default="resized_crop_512", type=str)

    parser.add_argument("--eval_freq", default=100, type=int)
    parser.add_argument("--track_val_fid", default=False, action="store_true")
    parser.add_argument("--num_samples_eval", type=int, default=100)
    parser.add_argument("--viz_freq", type=int, default=100)
    parser.add_argument("--tracker_project_name", type=str, default="train_pix2pix_turbo")

    parser.add_argument("--pretrained_model_name_or_path")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--tokenizer_name", type=str, default=None)
    parser.add_argument("--lora_rank_unet", default=8, type=int)
    parser.add_argument("--lora_rank_vae", default=4, type=int)

    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--num_training_epochs", type=int, default=10)
    parser.add_argument("--max_train_steps", type=int, default=10_000)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-08)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--report_to", type=str, default="wandb")
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    parser.add_argument("--set_grads_to_none", action="store_true")

    return parser.parse_args(input_args) if input_args is not None else parser.parse_args()


def parse_args_unpaired_training():
    parser = argparse.ArgumentParser(description="BCG Unpaired Training Script")
    parser.add_argument("--seed", type=int, default=42)

    # 损失函数权重
    parser.add_argument("--gan_disc_type", default="vagan_clip")
    parser.add_argument("--gan_loss_type", default="multilevel_sigmoid")
    parser.add_argument("--lambda_gan", default=0.5, type=float)
    parser.add_argument("--lambda_idt", default=1.0, type=float)
    parser.add_argument("--lambda_cycle", default=1.0, type=float)
    parser.add_argument("--lambda_cycle_lpips", default=10.0, type=float)
    parser.add_argument("--lambda_idt_lpips", default=1.0, type=float)
    # 方案 A：1D-Wasserstein (Soft-CDF EMD) 损失权重（推荐默认 2.0 ~ 5.0，因 CDF L1 数值量级在 0.05~0.2 之间）
    parser.add_argument("--lambda_hist", default=4.0, type=float)
    parser.add_argument("--lambda_emd", default=2.0, type=float)
    parser.add_argument("--lambda_entropy", default=0.1, type=float)

    # 数据集与直方图参数
    parser.add_argument("--dataset_folder", required=True, type=str)
    parser.add_argument("--train_img_prep", required=True)
    parser.add_argument("--val_img_prep", required=True)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--max_train_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--min_val", type=int, default=0)
    parser.add_argument("--max_val", type=int, default=1)
    parser.add_argument("--bin_num", type=int, default=256)
    parser.add_argument("--kernel_width_ratio", type=float, default=2.0)

    # 模型与优化器配置
    parser.add_argument("--pretrained_model_name_or_path", default="stabilityai/sd-turbo")
    parser.add_argument("--revision", default=None, type=str)
    parser.add_argument("--variant", default=None, type=str)
    parser.add_argument("--lora_rank_unet", default=128, type=int)
    parser.add_argument("--lora_rank_vae", default=4, type=int)

    parser.add_argument("--viz_freq", type=int, default=20)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--report_to", type=str, default="wandb")
    parser.add_argument("--tracker_project_name", type=str, default="tmp")
    parser.add_argument("--validation_steps", type=int, default=500)
    parser.add_argument("--validation_num_images", type=int, default=-1)
    parser.add_argument("--checkpointing_steps", type=int, default=500)

    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-08)
    parser.add_argument("--max_grad_norm", default=10.0, type=float)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")

    return parser.parse_args()


def build_transform(image_prep):
    if image_prep == "resized_crop_512":
        T = transforms.Compose([
            transforms.Resize(512, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(512),
        ])
    elif image_prep == "resize_286_randomcrop_256x256_hflip":
        T = transforms.Compose([
            transforms.Resize((286, 286), interpolation=Image.LANCZOS),
            transforms.RandomCrop((256, 256)),
            transforms.RandomHorizontalFlip(),
        ])
    elif image_prep in ["resize_256", "resize_256x256"]:
        T = transforms.Compose([
            transforms.Resize((256, 256), interpolation=Image.LANCZOS)
        ])
    elif image_prep in ["resize_512", "resize_512x512"]:
        T = transforms.Compose([
            transforms.Resize((512, 512), interpolation=Image.LANCZOS)
        ])
    elif image_prep == "no_resize":
        T = transforms.Lambda(lambda x: x)
    return T


class PairedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_folder, split, image_prep, tokenizer):
        super().__init__()
        if split == "train":
            self.input_folder = os.path.join(dataset_folder, "train_A")
            self.output_folder = os.path.join(dataset_folder, "train_B")
            captions = os.path.join(dataset_folder, "train_prompts.json")
        elif split == "test":
            self.input_folder = os.path.join(dataset_folder, "test_A")
            self.output_folder = os.path.join(dataset_folder, "test_B")
            captions = os.path.join(dataset_folder, "test_prompts.json")
        with open(captions, "r") as f:
            self.captions = json.load(f)
        self.img_names = list(self.captions.keys())
        self.T = build_transform(image_prep)
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        input_img = Image.open(os.path.join(self.input_folder, img_name))
        output_img = Image.open(os.path.join(self.output_folder, img_name))
        caption = self.captions[img_name]

        img_t = F.to_tensor(self.T(input_img))
        output_t = F.normalize(F.to_tensor(self.T(output_img)), mean=[0.5], std=[0.5])

        input_ids = self.tokenizer(
            caption, max_length=self.tokenizer.model_max_length,
            padding="max_length", truncation=True, return_tensors="pt"
        ).input_ids

        return {
            "output_pixel_values": output_t,
            "conditioning_pixel_values": img_t,
            "caption": caption,
            "input_ids": input_ids,
        }


class UnpairedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_folder, split, image_prep, tokenizer):
        super().__init__()
        self.split = split
        if split == "train":
            self.source_folder = os.path.join(dataset_folder, "train_A")
            self.target_folder = os.path.join(dataset_folder, "train_B")
        elif split == "test":
            self.source_folder = os.path.join(dataset_folder, "test_A")
            self.target_folder = os.path.join(dataset_folder, "test_B")
        self.tokenizer = tokenizer
        with open(os.path.join(dataset_folder, "fixed_prompt_a.txt"), "r") as f:
            self.fixed_caption_src = f.read().strip()
            self.input_ids_src = self.tokenizer(
                self.fixed_caption_src, max_length=self.tokenizer.model_max_length,
                padding="max_length", truncation=True, return_tensors="pt"
            ).input_ids

        with open(os.path.join(dataset_folder, "fixed_prompt_b.txt"), "r") as f:
            self.fixed_caption_tgt = f.read().strip()
            self.input_ids_tgt = self.tokenizer(
                self.fixed_caption_tgt, max_length=self.tokenizer.model_max_length,
                padding="max_length", truncation=True, return_tensors="pt"
            ).input_ids

        self.l_imgs_src = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif"]:
            self.l_imgs_src.extend(glob(os.path.join(self.source_folder, ext)))
        self.l_imgs_tgt = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif"]:
            self.l_imgs_tgt.extend(glob(os.path.join(self.target_folder, ext)))
        self.T = build_transform(image_prep)

    def __len__(self):
        return len(self.l_imgs_src) + len(self.l_imgs_tgt)

    def __getitem__(self, index):
        if index < len(self.l_imgs_src):
            img_path_src = self.l_imgs_src[index]
        else:
            if self.split == "train":
                img_path_src = random.choice(self.l_imgs_src)
            else:
                img_path_src = self.l_imgs_src[index % len(self.l_imgs_src)]

        if self.split == "train":
            img_path_tgt = random.choice(self.l_imgs_tgt)
        else:
            img_path_tgt = self.l_imgs_tgt[index % len(self.l_imgs_tgt)]

        img_pil_src = Image.open(img_path_src).convert("RGB")
        img_pil_tgt = Image.open(img_path_tgt).convert("RGB")

        img_t_src = F.normalize(F.to_tensor(self.T(img_pil_src)), mean=[0.5], std=[0.5])
        img_t_tgt = F.normalize(F.to_tensor(self.T(img_pil_tgt)), mean=[0.5], std=[0.5])

        return {
            "pixel_values_src": img_t_src,
            "pixel_values_tgt": img_t_tgt,
            "caption_src": self.fixed_caption_src,
            "caption_tgt": self.fixed_caption_tgt,
            "input_ids_src": self.input_ids_src,
            "input_ids_tgt": self.input_ids_tgt,
        }
