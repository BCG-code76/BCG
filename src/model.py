"""SD-Turbo one-step scheduler and VAE skip connections used by BCG."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from diffusers import DDPMScheduler


def make_1step_sched(device="cuda"):
    scheduler = DDPMScheduler.from_pretrained("stabilityai/sd-turbo", subfolder="scheduler")
    scheduler.set_timesteps(1, device=device)
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(device)
    return scheduler


def my_vae_encoder_fwd(self, sample):
    """Cache pre-downsampling activations for the matching decoder pass."""
    hidden = self.conv_in(sample)
    skips = []
    for block in self.down_blocks:
        skips.append(hidden)
        hidden = block(hidden)
    self.current_down_blocks = skips
    hidden = self.mid_block(hidden)
    return self.conv_out(self.conv_act(self.conv_norm_out(hidden)))


def my_vae_decoder_fwd(self, sample, latent_embeds=None):
    hidden = self.mid_block(self.conv_in(sample), latent_embeds)
    hidden = hidden.to(dtype=next(self.up_blocks.parameters()).dtype)
    if not self.ignore_skip:
        skips = self.incoming_skip_acts
        if len(skips) != len(self.up_blocks):
            raise ValueError("The VAE encoder and decoder need matching skip levels.")
    for level, block in enumerate(self.up_blocks, start=1):
        if not self.ignore_skip:
            project = getattr(self, f"skip_conv_{level}")
            hidden = hidden + project(skips[-level] * self.gamma)
        hidden = block(hidden, latent_embeds)
    if latent_embeds is None:
        hidden = self.conv_norm_out(hidden)
    else:
        hidden = self.conv_norm_out(hidden, latent_embeds)
    return self.conv_out(self.conv_act(hidden))


def download_url(url, outf):
    """Support the legacy diffusion.py downloader without caching partial files."""
    path = Path(outf)
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=(10, 90)) as response:
        response.raise_for_status()
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        try:
            with tmp:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    tmp.write(chunk)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
