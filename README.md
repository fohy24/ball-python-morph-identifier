# Ball Python Morph Identifier

A multi-label image classifier that identifies ball python morphs (genetic color and pattern traits) from photos. A single snake can carry several morphs at once, so the model predicts each of 37 morphs independently.

**Try it:** [huggingface.co/spaces/fohy24/ball-python-morph-identifier](https://huggingface.co/spaces/fohy24/ball-python-morph-identifier)

## Table of Contents

- [Results (v3)](#results-v3)
- [Identifiable morphs](#identifiable-morphs)
- [How v3 was built](#how-v3-was-built)
- [Installation](#installation)
- [Usage](#usage)
- [Training](#training)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Results (v3)

The v3 model is a ConvNeXt-Large backbone, trained on about 186k listing photos. Train, validation and test splits are grouped by listing, so no listing appears in more than one split.

| Metric | v2 (EfficientNetV2-L) | **v3 (ConvNeXt-Large)** |
|---|---|---|
| Validation mAP | 0.6835 | **0.7656** |
| Test mAP | 0.6789 | **0.7600** |
| Test mAP, per listing (photos averaged) | – | **0.7779** |
| Test ROC-AUC (macro) | – | 0.9458 |
| Test F1 (micro / macro) | – | 0.7893 / 0.7341 |
| Exact match, all 37 labels (image / listing) | – | 0.489 / 0.521 |

v3 metrics use flip TTA (horizontal and vertical flips) on 28,043 test images from 11,971 listings. Thresholds come from validation data only (each morph gets the threshold that maximizes its F1 on the precision–recall curve).

## Identifiable morphs

37 morphs:

Pastel, Clown, Yellow Belly, Enchi, Piebald, Leopard, Orange Dream, Fire, Mojave, Spotnose, Banana, Desert Ghost, Black Pastel, Hypo, Normal, Pinstripe, GHI, Lesser, Cinnamon, Red Stripe, Black Head, Chocolate, Axanthic (VPI), Super Pastel, Cypress, Vanilla, Gravel, Butter, Ultramel, Asphalt, Calico, Stranger, Lavender Albino, Spider, Hurricane, Albino, Mahogany

## How v3 was built

### 1. Label cleanup

- **Scraper fix** ([scraper/rescrape_images.py](scraper/rescrape_images.py)): listing pages also show trait chips for the sire, the dam, lineage and similar listings, and the old scraper picked those up too. That added parent genes to the baby's labels. Trait extraction now reads only the listing's own `Traits` container.
- **Het filtering** ([wrangle_labels.py](wrangle_labels.py)): recessive carrier tags such as `Het Clown`, `66% Het Hypo` and `Pos Het …` are removed because they are not visible in a photo. Visual morphs whose names start with "Het" (Het Red Axanthic, Het Daddy, Het Russo) are kept.
- **Noise audit** ([audit_label_noise.py](audit_label_noise.py)): combines biological and cross-scrape rule checks with out-of-sample Confident Learning, which uses the v2 model's predictions on validation and test images. It flags "phantom" genes: a morph on a listing's label that the model scores near zero in every photo of that listing.

### 2. Data pipeline

- **Leak-free stratified split** ([src/dataset.py](src/dataset.py)): an iterative multi-label stratified split at the listing level (68 / 17 / 15). It assigns the listings that carry the rarest morph first, so every class keeps the target ratio. The split is saved to a CSV so it stays the same in every run.
- **Colab shards** ([prepare_colab_dataset.py](prepare_colab_dataset.py)): about 80 GB of 1420px PNGs are resized to a 512px max side and saved as 4:4:4 JPEG at quality 95, which avoids chroma subsampling on color morphs. They are packed into about 1 GB `.tar` shards stored on a private Hugging Face dataset. The result is about 10–14 GB and decodes about 10× faster. The shards unpack onto Colab's local NVMe in about a minute.
- **Morph-aware augmentation** ([src/transforms.py](src/transforms.py)): images are letterboxed to a square instead of center-cropped, which keeps headstamps and pied tails in frame. Training uses flips, a single affine pass, light Gaussian blur and random erasing. Color jitter uses `hue=0`, and MixUp is off, because color is what defines many morphs. Normalization statistics come from the backbone's timm config.

### 3. Model

- **Backbone**: `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384` (timm; CLIP LAION-2B → ImageNet-12k → ImageNet-1k).
- **Head**: LayerNorm → Dropout → Linear (37 logits). A Query2Label-style head with spatial cross-attention per morph was also built ([src/model.py](src/model.py)), but the ablation below picked the linear head.
- **Loss**: Asymmetric Loss (γ⁻ = 2, clip = 0.02), always computed in fp32, with 0.02 label smoothing on positive labels only. The smoothing makes the model less sure of positive labels that may come from parent-gene leakage.

### 4. Training recipe ([train.py](train.py))

| Phase | Epochs | Resolution | Details |
|---|---|---|---|
| Head warmup | 2 | 384px | Backbone frozen and in `.eval()`, head LR 1e-3 |
| Full fine-tune | 12 | 384px | AdamW; backbone LR 1.5e-4 with layer-wise LR decay 0.8 per stage; linear warmup, then cosine; EMA with decay 0.9995 |
| Progressive resize | 4 | 480px | Lower LR, fresh EMA with decay 0.999 |

- bf16 autocast, channels-last, `torch.compile`, gradient clipping at 1.0, early-stopping patience of 4.
- After every epoch, both the live weights and the EMA weights are scored on validation data, and the better set is saved to `best.pt` (fp16). The best checkpoint was the EMA weights at epoch 9 (val mAP 0.7625 without TTA).
- The trainer writes a resumable `last.pt` and live `status.json` telemetry (throughput, ETA, per-epoch metrics), so runs can continue after a Colab disconnect.

### 5. Two-stage experiment on Colab (A100 40GB)

**Stage 1: ablations** ([run_stage1_ablations.py](run_stage1_ablations.py)) on a 25% subset of listings, with the same splits for every run:

| Run | Loss | Head | Val mAP (TTA) | Test mAP (TTA) |
|---|---|---|---|---|
| **s1_asl_linear** | ASL | Linear | **0.6716** | **0.6669** |
| s1_asl_attention | ASL | Attention | 0.6504 | 0.6450 |
| s1_bce_attention | BCE | Attention | 0.6331 | 0.6338 |

ASL scored 1.7 mAP points above BCE, and the linear head scored 2.1 points above the attention head. The winner was chosen on validation mAP only. Stage 1 took about 73 minutes.

**Stage 2: full run** ([run_stage2_flagship.py](run_stage2_flagship.py)) uses the Stage 1 winner on the full dataset (126k train, 32k validation and 28k test images). It took 5 h 36 m. After training it runs hvflip TTA evaluation, tunes thresholds on the PR curve, computes listing-level metrics and uploads the model to the Hugging Face Hub.

### 6. Serving ([app.py](app.py))

- A Gradio app on Hugging Face Spaces **ZeroGPU**. Weights load on the CPU at startup and move to the GPU inside the `@spaces.GPU` call.
- Several photos of the same snake run as one batch, and their probabilities are averaged, which is the same aggregation used for the listing-level metric.
- It uses hvflip TTA on the GPU and hflip on the CPU, with the tuned threshold for each morph.
- `load_model_from_checkpoint` loads both v3 timm checkpoints and legacy v1/v2 torchvision checkpoints, with each one's own normalization, image size and crop mode.

## Installation

```bash
git clone https://github.com/fohy24/morphmarket.git
cd morphmarket

# Recommended (uv + pyproject.toml)
uv sync

# Or with conda (legacy)
conda env create -f environment.yml
```

## Usage

Upload one or more photos of the same snake in the web app: [https://huggingface.co/spaces/fohy24/ball-python-morph-identifier](https://huggingface.co/spaces/fohy24/ball-python-morph-identifier)

To run the app locally with a checkpoint on disk:

```bash
LOCAL_MODEL_PATH=v3/v3_convnext_large/best.pt \
LOCAL_THRESHOLDS_PATH=v3/v3_convnext_large/optimal_thresholds.json \
python app.py
```

## Training

On Google Colab, open [colab_train.ipynb](colab_train.ipynb). It downloads the shards, runs Stage 1 and then Stage 2.

Local smoke test:

```bash
python train.py --subset 0.005 --head-epochs 1 --finetune-epochs 2 \
    --progressive-epochs 0 --batch-size 8 --grad-ckpt --num-workers 2 \
    --output-dir runs/smoke_test
```

Recompute thresholds from a checkpoint with [compute_thresholds_from_checkpoint.py](compute_thresholds_from_checkpoint.py).

## Repository layout

| Path | Purpose |
|---|---|
| `scraper/` | Listing and image scraper |
| `wrangle_labels.py`, `audit_label_noise.py` | Label wrangling and noise audit |
| `prepare_colab_dataset.py` | Packs 512px JPEG `.tar` shards |
| `src/` | Dataset and splits, transforms and TTA, model, losses, evaluation |
| `train.py` | Training pipeline (head warmup → fine-tune → progressive resize) |
| `run_stage1_ablations.py`, `run_stage2_flagship.py` | Colab experiment runners |
| `app.py` | Gradio / ZeroGPU inference app |
| `v3/` | v3 run outputs (metrics, thresholds, summaries) |

## Contributing

1. Fork the repository
2. Create a new branch (`git checkout -b feature-branch`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature-branch`)
5. Create a new Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

Sam Fo - [fohoyin@gmail.com](mailto:fohoyin@gmail.com)

Project Link: [https://github.com/fohy24/morphmarket](https://github.com/fohy24/morphmarket)
