import os
import argparse
import warnings
from PIL import Image
import torch
from torchvision import transforms
from cyclegan_turbo import CycleGAN_Turbo
from my_utils.training_utils import build_transform
from my_utils.condition_encoder import HistogramLikeEncoder


class LegacyPrior(torch.nn.Module):
    """Single-token PCE used by the original public checkpoint."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        current = HistogramLikeEncoder(output_dim=1024)
        self.spatial_encoder = current.spatial_encoder
        self.color_encoder = nn.Module()
        self.color_encoder.soft_hist = nn.Module()
        self.color_encoder.soft_hist.register_buffer("bin_centers", torch.linspace(0, 1, 32))
        self.color_encoder.color_mlp = current.color_encoder.color_mlp
        self.color_encoder.fusion = nn.Sequential(
            nn.Linear(166, 256), nn.LayerNorm(256), nn.GELU()
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(2304, 1024), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(1024, 1024), nn.LayerNorm(1024),
        )

    def forward(self, x):
        rgb = (x + 1) / 2
        centers = self.color_encoder.soft_hist.bin_centers
        delta = rgb.flatten(2).unsqueeze(-1) - centers
        # This version normalizes after summing pixels, with sigma = 0.01.
        hist = torch.exp(-delta.square() / (2 * 0.01**2)).sum(2)
        hist = hist / (hist.sum(-1, keepdim=True) + 1e-6)
        var, mean = torch.var_mean(rgb, dim=(2, 3))
        learned = self.color_encoder.color_mlp(rgb).flatten(1)
        stats = torch.cat([hist.flatten(1), mean, (var + 1e-6).sqrt(), learned], dim=1)
        color = self.color_encoder.fusion(stats)
        spatial = self.spatial_encoder(x).flatten(1)
        return self.fc_layers(torch.cat([spatial, color], dim=1)).unsqueeze(1)


def load_prior(weights):
    if "fc_layers.0.weight" in weights:
        warnings.warn("Legacy single-token PCE checkpoint. Paper results use the 19-token PCE.")
        encoder = LegacyPrior()
    else:
        encoder = HistogramLikeEncoder(output_dim=1024)
    encoder.load_state_dict(weights, strict=True)
    return encoder.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_image', type=str, required=True, help='path to the input image')
    parser.add_argument('--prompt', type=str, required=False, help='the prompt to be used. It is required when loading a custom model_path.')
    parser.add_argument('--model_name', type=str, default=None, help='name of the pretrained model to be used')
    parser.add_argument('--model_path', type=str, default=None, help='path to a local model state dict to be used')
    parser.add_argument('--output_dir', type=str, default='output', help='the directory to save the output')
    parser.add_argument('--image_prep', type=str, default='resize_512x512', help='the image preparation method')
    parser.add_argument('--direction', type=str, default=None, help='the direction of translation. None for pretrained models, a2b or b2a for custom paths.')
    parser.add_argument('--use_fp16', action='store_true', help='Use Float16 precision for faster inference')
    args = parser.parse_args()

    if args.model_name or not args.model_path or not args.prompt or args.direction not in ("a2b", "b2a"):
        parser.error("Use --model_path, --prompt and --direction a2b or b2a for BCG.")
    ckpt = torch.load(args.model_path, map_location="cpu", weights_only=True)
    hist_encoder = load_prior(ckpt["sd_hist_encoder"]).cuda()
    model = CycleGAN_Turbo(checkpoint=ckpt)
    del ckpt
    try:
        model.unet.enable_xformers_memory_efficient_attention()
    except (ImportError, ModuleNotFoundError, NotImplementedError):
        warnings.warn("xFormers unavailable. Using the default attention backend.")
    if args.use_fp16:
        model.half()

    T_val = build_transform(args.image_prep)

    input_image = Image.open(args.input_image).convert('RGB')
    # translate the image
    with torch.no_grad():
        input_img = T_val(input_image)
        x_t = transforms.ToTensor()(input_img)
        x_t = transforms.Normalize([0.5], [0.5])(x_t).unsqueeze(0).cuda()
        # Retain FP32 histogram accumulation even during half-precision denoising.
        condition = hist_encoder(x_t)
        if args.use_fp16:
            x_t, condition = x_t.half(), condition.half()

        output = model(x_t, direction=args.direction, caption=args.prompt, condition=condition)

    os.makedirs(args.output_dir, exist_ok=True)
    output_pil_256 = transforms.ToPILImage()(output[0].cpu() * 0.5 + 0.5)

    full_name = os.path.basename(args.input_image)
    name_no_ext, ext = os.path.splitext(full_name)

    new_file_name = f"{name_no_ext}_virtual.png"
    
    save_path = os.path.join(args.output_dir, new_file_name)
    output_pil_256.save(save_path)
