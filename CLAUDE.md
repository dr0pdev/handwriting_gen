# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a **latent diffusion model for handwriting generation** (DiffBrush, ICCV 2025). Given a style reference image and a text string, the model generates realistic handwritten text in that writer's style. It operates in the Stable Diffusion v1.5 VAE latent space.

## Commands

### Setup
```bash
uv sync
```

### Training
```bash
python train.py \
    --cfg configs/iam.yml \
    --image_path /path/to/IAM/images \
    --style_path /path/to/IAM/style_crops \
    --label_path /path/to/iam_labels.txt \
    --vae_path runwayml/stable-diffusion-v1-5 \
    --save_dir checkpoints/ \
    --save_every 10 \
    [--wandb] [--resume checkpoint.pkt]
```

### Generation
```bash
python generate.py \
    --cfg configs/iam.yml \
    --pretrained_model checkpoints/checkpoint_epoch_0431.pkt \
    --csv_path samples.csv \
    --save_dir Generated/ \
    [--style_image /path/to/style.png | --writer_id writer_folder] \
    --sampling_timesteps 50
```
`samples.csv` must have `Images` and `Text` columns. Style input priority: `--style_image` > `--writer_id` > random.

## Architecture

### Models (`models/`)

- **`encoder.py` — Mix_TR**: The conditioning encoder. Disentangles style and content:
  - *Style path*: grayscale crops → ResNet-18 → Dilated ResNet → two Transformer encoders (vertical head for height/baseline, horizontal head for spacing). During training, subsets of style images are randomly split between the two heads.
  - *Content path*: text string → per-character Unifont glyph images (from `files/unifont.pickle`) → ResNet-18 trunk
  - *Fusion*: cross-attention decoders where content queries attend to style features, producing a conditioning context tensor.
  - *Training*: supervised with ProxyAnchorLoss (`models/loss.py`) to cluster same-writer embeddings.

- **`unet.py` — UNet Denoiser**: Standard U-Net with ResBlocks and SpatialTransformer blocks that cross-attend to Mix_TR's context. Operates on 4-channel VAE latents at 8× downsampling.

- **`diffusion.py` — Diffusion**: Linear beta schedule (1000 steps), DDIM sampling at inference (deterministic, `eta=0` default). Maintains an EMA copy of the UNet (`beta=0.9999`); the EMA model is used for inference.

- **`transformer.py`**: Standard transformer encoder/decoder stacks with 1D/2D sinusoidal positional encodings, shared across Mix_TR.

- **`resnet_dilation.py`**: ResNet-18 with dilated convolutions in `conv5_x` only, used in the style path.

### Data (`data_loader/dataset.py`)

- **`IAMDataset`** (training): Loads RGB word images (64px height), grayscale style crops, and glyph sequences from IAM labels. Images are padded to `FIXED_LEN=1024` width; short lines are tiled horizontally to `CRITICAL_WIDTH=512` before padding.
- **`IAMGenerateDataset`** (inference): Loads style images from a CSV or writer folder.

Expected dataset layout:
```
IMAGE_PATH / writer_id / image_name.png     # RGB, 64px height
STYLE_PATH / writer_id / *.png              # Grayscale style crops
LABEL_PATH                                  # "writer_id,image_id transcription" per line
files/unifont.pickle                        # Character glyph matrices (required)
```

Character set: 84 printable ASCII characters. Writer classes: 496.

### Config & Utils

- **`configs/iam.yml`**: All hyperparameters (EMB_DIM=512, NUM_HEADS=4, BASE_LR=1e-4, EPOCHS=2000, BATCH_SIZE=8, proxy loss weight=0.1, grad clip=5.0, LR warmup=20k iters then cosine decay).
- **`utils/config.py`**: Loads YAML into an immutable `AttrDict`; CLI args override config fields.
- **`utils/helpers.py`**: Seed fixing, device detection, checkpoint save/load.

### Training Loss
```
L = MSE(predicted_noise, actual_noise) + 0.1 * (vertical_proxy_loss + horizontal_proxy_loss)
```

### Checkpoint Format
Each `.pkt` file contains: `unet`, `ema_unet`, `optimizer`, and `lr_scheduler` state dicts, plus the epoch number.
