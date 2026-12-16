"""BCG interface for the shared, image-conditioned SD-Turbo backbone."""

import copy

import torch
from peft import LoraConfig
from transformers import AutoTokenizer, CLIPTextModel

from diffusion import (
    Diffusion_Backbone,
    VAE_decode,
    VAE_encode,
    initialize_unet,
    initialize_vae,
)
from model import make_1step_sched
from my_utils.unet_2d_condition import UNet2DConditionModel


def _restore_adapters(unet, checkpoint):
    """Load the three named LoRA groups saved by train_framework.py."""
    groups = (
        ("default_encoder", "l_target_modules_encoder", "sd_encoder"),
        ("default_decoder", "l_target_modules_decoder", "sd_decoder"),
        ("default_others", "l_modules_others", "sd_other"),
    )
    rank = checkpoint["rank_unet"]
    for name, targets, key in groups:
        config = LoraConfig(r=rank, lora_alpha=rank, target_modules=checkpoint[targets])
        unet.add_adapter(config, adapter_name=name)
        # PEFT strips the adapter name when saving each group separately.
        weights = checkpoint[key]
        loaded = set()
        suffix = f".{name}.weight"
        for param_name, param in unet.named_parameters():
            if "lora_" in param_name and param_name.endswith(suffix):
                saved = param_name[:-len(suffix)] + ".weight"
                if saved not in weights or weights[saved].shape != param.shape:
                    raise ValueError(f"Missing or incompatible {key} tensor: {saved}")
                with torch.no_grad():
                    param.copy_(weights[saved])
                loaded.add(saved)
        if not loaded or loaded != set(weights):
            raise ValueError(f"Unmatched {key} weights: {sorted(set(weights) - loaded)[:3]}")
    unet.set_adapters([name for name, _, _ in groups])


class CycleGAN_Turbo(torch.nn.Module):
    """One denoising step with text and BCG prior tokens, in either direction."""

    forward_with_networks = staticmethod(Diffusion_Backbone.forward_with_networks)

    @staticmethod
    def get_traininable_params(unet, vae_a2b, vae_b2a):
        # Keep the spelling used by the training entry point. LoRA projections
        # can also be children of conv_in or a skip convolution. Optimize once.
        params = Diffusion_Backbone.get_traininable_params(unet, vae_a2b, vae_b2a)
        return list(dict.fromkeys(params))

    def __init__(self, pretrained_name=None, pretrained_path=None, *, checkpoint=None):
        super().__init__()
        if pretrained_name is not None:
            raise ValueError("BCG requires a local trained checkpoint. Use --model_path.")
        if (checkpoint is None) == (pretrained_path is None):
            raise ValueError("Supply either pretrained_path or a loaded BCG checkpoint.")
        if checkpoint is None:
            checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=True)

        base = "stabilityai/sd-turbo"
        self.tokenizer = AutoTokenizer.from_pretrained(base, subfolder="tokenizer", use_fast=False)
        self.text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder")
        self.sched = make_1step_sched()
        self.unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet")
        _restore_adapters(self.unet, checkpoint)

        vae, targets = initialize_vae(checkpoint["rank_vae"], return_lora_module_names=True)
        if set(targets) != set(checkpoint["vae_lora_target_modules"]):
            raise ValueError("The checkpoint uses a different VAE adapter layout.")
        reverse_vae = copy.deepcopy(vae)
        self.vae_enc = VAE_encode(vae, reverse_vae)
        self.vae_dec = VAE_decode(vae, reverse_vae)
        self.vae_enc.load_state_dict(checkpoint["sd_vae_enc"], strict=True)
        self.vae_dec.load_state_dict(checkpoint["sd_vae_dec"], strict=True)
        self.cuda()
        self.eval()

    def forward(self, x_t, direction=None, caption=None, caption_emb=None, condition=None):
        if direction not in ("a2b", "b2a"):
            raise ValueError("Use direction='a2b' or 'b2a'.")
        if caption_emb is None:
            if not caption:
                raise ValueError("Provide a target caption or caption embedding.")
            tokens = self.tokenizer(
                caption, max_length=self.tokenizer.model_max_length,
                padding="max_length", truncation=True, return_tensors="pt",
            )
            caption_emb = self.text_encoder(tokens.input_ids.to(x_t.device))[0]
        if caption_emb.size(0) == 1 and x_t.size(0) > 1:
            caption_emb = caption_emb.expand(x_t.size(0), -1, -1)
        timesteps = torch.full(
            (x_t.size(0),), self.sched.config.num_train_timesteps - 1,
            dtype=torch.long, device=x_t.device,
        )
        return self.forward_with_networks(
            x_t, direction, self.vae_enc, self.unet, self.vae_dec, self.sched,
            timesteps, caption_emb, condition=condition,
        )
