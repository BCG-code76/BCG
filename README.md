# Bidirectional Color-Guided Diffusion Framework for Virtual Chromoendoscopy

BCG generates a virtual Indigo Carmine (IC) view from a single white-light endoscopy (WLE) frame. It learns from **unpaired** image collections. At inference, the source frame supplies the image condition for a single denoising step. No matching stained frame is needed.

![Three WLE frames and their virtual staining results from five baselines and BCG, with unpaired real IC examples on the right](src/assets/bcg-comparison.png)

*Figure 3 from the paper.* Read each row from left to right. The first column is the WLE input and the penultimate column is BCG. The last column shows real IC images from other views, so it provides a color reference and cannot serve as pixel-level ground truth.

## How BCG works

![BCG training cycle with cross-attention conditioning and a YCbCr histogram loss, alongside the two branches of the prior condition encoder](src/assets/bcg-framework.png)

*Figure 2 from the paper.* The diagram shows the WLE → IC → WLE cycle. Training also uses the reverse cycle. The two color guidance paths play different roles.

- **Forward conditioning.** The [Prior Condition Encoder (PCE)](src/my_utils/condition_encoder.py) reads the input directly. A 4 × 4 grid supplies 16 spatial tokens. A soft RGB histogram, channel moments, and a learned color descriptor supply three more. The denoising network receives 19 tokens of dimension 1,024 through cross-attention.
- **Training supervision.** The [Chromatic Wasserstein Histogram (CWH) loss](src/my_utils/training_utils.py) compares the generated image with a randomly sampled target image. It matches the marginal distributions of Y, Cb, and Cr using differentiable cumulative histograms. The three channel distances are weighted by 0.2, 1, and 1 and divided by 2.2. This requires no pixel correspondences.

## Results reported in the paper

### Unpaired translation

| Method | FID ↓ | Source SSIM ↑ | CMMD ↓ |
| --- | ---: | ---: | ---: |
| CycleGAN | 48.07 | 0.404 | 27.391 |
| UNSB | 39.72 | 0.395 | 20.465 |
| CycleGAN-Turbo | 38.55 | 0.501 | 15.913 |
| SN-DCR | 40.15 | 0.210 | 18.355 |
| CycleDiff | 36.39 | 0.519 | 20.325 |
| **BCG** | **32.40** | **0.694** | **10.015** |

Table I compares 2,039 generated images with 2,113 real IC images for FID and CMMD. Source SSIM compares each generated image with its **own WLE input**. BCG took 0.1235 seconds per image at 256 × 256 with batch size 1 in the reported experiment.

### Downstream lesion segmentation

![WLE and virtual IC views with predicted lesion masks and the expert mask at the right](src/assets/bcg-segmentation.png)

*Figure 5 and Table V.* A single PraNet model was fine-tuned on 90 real IC image–mask pairs and then frozen for all virtual images. Evaluation used 60 held-out WLE frames with expert masks annotated on the original frames. BCG achieved **78.82% Dice**, **69.15% mIoU**, and **19.32 px HD95**. The raw WLE panel uses the original pretrained PraNet weights and is a separate reference.

## Using the code

> **Checkpoint compatibility.** The [BCG backbone](src/cyclegan_turbo.py) and [scheduler and VAE helpers](src/model.py) are included. Inference detects the PCE architecture from the checkpoint. The original public `model.pkl` uses a legacy single-token encoder. To evaluate the 19-token method described in the paper, use a checkpoint trained with the current PCE.

### Environment

Run the commands from the repository root with Python 3.10, a CUDA-capable PyTorch installation, and a compatible xFormers build. The scripts load components from [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo).

```bash
conda env create -f environment.yaml
conda activate BCG
python -m pip install accelerate vision_aided_loss
```

Alternatively, in a Python 3.10 virtual environment, install the dependencies with `python -m pip install -r requirement.txt accelerate`. The dependency files are starting points and do not pin every package version.

### Inference on a WLE frame

Use a trusted BCG checkpoint with the matching PCE weights under `sd_hist_encoder`. See the [checkpoint notes](src/ckpts/README.md) for the weight location. Place the file at `src/ckpts/model.pkl` or adjust the path below.

```bash
python src/inference.py \
  --input_image src/assets/examples/WLE_1.JPG \
  --model_path src/ckpts/model.pkl \
  --direction a2b \
  --prompt "picture of stained areas" \
  --image_prep resize_256x256 \
  --output_dir outputs/results
```

The [inference script](src/inference.py) writes `outputs/results/WLE_1_virtual.png`. Use `a2b` for WLE → IC and `b2a` for the reverse direction with the corresponding target prompt.

### Training on unpaired data

The clinical dataset is not distributed with this repository. To train on your own authorized data, prepare two independent image collections. Filenames across domains do not need to match. Use lowercase image extensions for the training loader.

```text
data/endoscopy/
├── train_A/             # WLE training frames
├── train_B/             # Real IC training frames
├── test_A/              # Held-out WLE frames
├── test_B/              # Held-out real IC frames
├── fixed_prompt_a.txt   # One text description of WLE
└── fixed_prompt_b.txt   # One text description of IC
```

The paper reports 6,000 AdamW steps on a single RTX 4090. The example below sets the CWH coefficient explicitly. In this implementation, `histogram_loss` multiplies by `lambda_emd`, and the [training loop](src/train_framework.py) multiplies again by `lambda_hist`. Setting them to 2 and 1 gives the paper's effective coefficient of 2.

```bash
accelerate config
accelerate launch --num_processes 1 src/train_framework.py \
  --pretrained_model_name_or_path stabilityai/sd-turbo \
  --dataset_folder data/endoscopy \
  --output_dir outputs/bcg \
  --train_img_prep resize_256x256 --val_img_prep resize_256x256 \
  --train_batch_size 1 --gradient_accumulation_steps 1 \
  --learning_rate 1e-5 --max_train_steps 6000 \
  --lambda_gan 0.5 --lambda_cycle 1 --lambda_idt 1 \
  --lambda_cycle_lpips 10 --lambda_idt_lpips 1 \
  --bin_num 256 --lambda_emd 2 --lambda_hist 1 \
  --validation_steps 500 --checkpointing_steps 500 --report_to none
```

**Evaluation note.** The paper defines CMMD using CLIP embeddings with an RBF kernel (σ = 10, scale = 1,000). The training script currently reuses CleanFID features for its online MMD calculation. Use a separate CLIP-based evaluation for comparisons with Table I.

## Acknowledgments

BCG builds on [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo) and [img2img-turbo](https://github.com/GaParmar/img2img-turbo). We thank the authors for releasing their work.

The virtual views are research outputs. Their appearance alone cannot establish diagnostic accuracy or replace clinical assessment.
