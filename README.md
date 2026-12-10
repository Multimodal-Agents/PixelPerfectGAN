# PixelPerfectGAN

> **StyleGAN2-inspired pixel art GAN in JAX/Flax — ~25× fewer parameters, ~100× faster inference.**

Generate high-quality pixel art sprites, tiles, and icons at any retro resolution (8×8 → 256×256) using a compact GAN architecture purpose-built for pixel art — no bilinear blur, no 30M-parameter monster, no week-long training runs.

---

## Procedural sprites: biomes and conditioning

One 2.56M-parameter generator draws 32x32 plants for 24 biomes. The game passes a condition vector (biome
temperature and humidity, tags, a palette, an auto-found shape cluster, a few scalars) and gets a sprite that fits.
Every signal except the biome is computed from the sprites themselves, so the same recipe works on any sprite
collection. The condition vector adds 0.99% params and no measurable step time.

Real (left) vs generated from the same condition rows (right), a few of the 24 biomes:

![Six biomes, real vs generated](docs/assets/procedural/biomes_examples.png)

The temperature and humidity sliders on one seed, cold to hot (top: dry, bottom: wet):

![Biome slider](docs/assets/procedural/biome_slider.png)

The same recipe on a mixed set (creatures, items, weapons) with no labels at all, only image-derived signals.
Real, unconditional, conditioned:

![Mixed set, real vs uncond vs cond](docs/assets/procedural/mixed_examples.png)

| run (45k steps, batch 128) | within-group variety (real) | group accuracy (real) |
|---|---|---|
| 24 biomes, conditioned | 0.150 (0.140) | biome 0.90 (0.93) |
| mixed set, image signals only | 0.168 (0.173) | cluster 0.38 (0.46) |

<details><summary>All 24 biomes</summary>

![All 24 biomes, real vs generated](docs/assets/procedural/biomes_all24.png)

</details>

What makes it work:

- **Pixel-perfect fixes**: the mapping net applied its lr twice (W ~1e-13, so G ignored z), the palette lookup is a
  hard one-hot with a straight-through gradient, indexed data keeps transparency and outlines, ADA is palette-safe,
  and EMA / `w_avg` actually update. Regression tests in `tests/test_pixel_perfect.py`.
- **Speed**: `PPGAN_FAST=1` keeps data on device and runs one jitted D+G step, the modulated conv is one shared-kernel
  conv, and JAX compiles are cached.
- **Prep v2** (`scripts/prep.py`): bottom-anchored alignment, outline and colour-ramp clean-up, dedupe, a CLIP
  prompt-match filter, and the auto `palette` / `scalars` / DINOv2 `cluster` columns. Works on any sprite folder.
- **Condition vector** (`PPGAN_CVEC=palette,cluster,scalars,biome`): per-slot dropout so the game can pass any subset
  or nothing, a bounded offset in W for G, and a projection term in D.
- **Palette slot** (`PPGAN_PAL_ADH`, `PPGAN_PAL_SWAP`): an adherence loss plus palette swaps across rows, so a swapped
  palette actually recolours the sprite. Full GPU run in progress.

Training data is in [`datasets/`](datasets/) (Apache-2.0), rendered with FLUX.2-klein-4B and ready for the Hugging
Face Hub. Next up: seasons and statuses, a game-side sampler (generate N, keep the best), ONNX export. See
[PLAN-procedural-sprites.md](PLAN-procedural-sprites.md).

---

## Highlights

| Feature | PixelGAN | StyleGAN3 (256²) |
|---|---|---|
| Parameters (256²) | ~1.3M | ~30M |
| Inference latency (JIT) | ~1 ms | ~100 ms |
| Upsampling | Pixel shuffle (alias-free for art) | Alias-free bilinear |
| Output modes | RGB · RGBA · Palette-indexed | RGB |
| Latent space | Z → W mapping network | Z → W mapping network |
| Conditioning | Seed · Text · Image | — |
| Training framework | JAX · Flax · Optax | PyTorch |

---

## Architecture

PixelPerfectGAN is a from-scratch JAX/Flax implementation built on research from [**StyleGAN2**](https://arxiv.org/abs/1912.04958), [**StyleGAN3**](https://arxiv.org/abs/2106.12423), [**GigaGAN**](https://arxiv.org/abs/2303.05511) and [**CycleGAN**](https://arxiv.org/abs/1703.10593), whose PyTorch codebases we studied while designing it, plus design ideas from [**PixelGAN**](https://github.com/Multimodal-Agents/PixelGAN). The architecture is redesigned for pixel art constraints. Full citations are [below](#citations).

![Architecture: mapping network, condition vector, synthesis network, and one style block](docs/assets/figures/architecture.png)

*Left: z goes through the mapping net to w; the condition vector c goes through a small MLP and is added to w as a
bounded offset. w drives every synthesis layer. Right: one style block. Pixel shuffle replaces bilinear upsampling, so
the generator learns pixel-exact 2×2 patterns instead of blurring.*

![Training: projection discriminator, palette swap with adherence loss, and where c comes from](docs/assets/figures/training.png)

*(a) D sees the same c as G through a projection term. (b) For half the rows, G gets another row's palette; D sees
that row with its palette slot hidden, and a palette-adherence loss pulls the sprite's pixels onto the requested
colours. (c) Every slot of c except the biome is computed from the sprite itself by prep.*

Figures are drawn with matplotlib from `docs/assets/figures/*.py`.

---

### VQ-VAE latent pipeline (optional)

For 64×64+ resolution, you can pre-train a VQ-VAE and then train the GAN in the 8×8 latent space — analogous to Stable Diffusion's latent diffusion trick.

```mermaid
flowchart LR
    subgraph Stage1["Stage 1 — Train VQ-VAE (train_vqvae.py)"]
        IMG64["64×64×3 image"] --> ENC["Encoder\n(ResBlocks + ↓)"]
        ENC --> VQ["VectorQuantize\nK=256 codebook\neach D=64-d"]
        VQ --> IDX["indices 8×8"]
        IDX --> DEC["Decoder\n(ResBlocks + ↑)"]
        DEC --> RECON["64×64×3 recon"]
    end
    subgraph Stage2["Stage 2 — Train GAN in latent space (train.py --vqvae-path)"]
        Z2["z"] --> G2["Generator G\noutputs 8×8×D latent"]
        G2 --> FDEC["frozen Decoder"]
        FDEC --> FAKEIMG["64×64×3 fake"]
        FAKEIMG --> D2["Discriminator D"]
    end
```

---

### Discriminator

FromRGB, then a downsampling ResBlock per octave down to 4×4, minibatch std, a 3×3 conv, FC, and the logit (plus the projection term when conditioned).

Each ResBlock:  `Conv 3×3 → LeakyReLU → Conv 3×3 ↓2 → LeakyReLU` with a `Conv 1×1 ↓2` skip connection (outputs normalised by `1/√2`).

---

### Training objectives

| Term | Formula | Purpose |
|---|---|---|
| Non-saturating G loss | $-\log \sigma(D(G(z)))$ | Generator adversarial |
| R1 gradient penalty | $\frac{\gamma}{2} \mathbb{E}_x[\|\nabla D(x)\|^2]$ | Discriminator Lipschitz stabilisation |
| Path length regularisation | $\mathbb{E}[(\\|J^T y\\| - a)^2]$ | Smooth latent walk |
| ADA augmentation | flip · rotate · colour jitter at adaptive $p$ | Small-dataset overfitting prevention |

---

## Quick-start

### 1 — Install

```bash
git clone --recurse-submodules https://github.com/Multimodal-Agents/PixelPerfectGAN.git
cd PixelPerfectGAN
pip install -r requirements.txt
```

> Repo: https://github.com/Multimodal-Agents/PixelPerfectGAN

### 2 — Get a dataset

Ready-made sets live in [`datasets/`](datasets/) (`biomes-24`, `mixed-92`, `plants-40`). For your own sprites, point
`scripts/prep.py` at a parquet of 32x32 PNGs (or a folder of renders) to get the aligned, cleaned set with the auto
palette / scalars / cluster columns:

```bash
python scripts/prep.py my_sprites.parquet my_sprites_prep.parquet --k 32 --embed dino --clip
```

### 3 — Train

```bash
# Conditioned on biome + the auto signals (the 24-biome recipe, ~10 min on an A100)
env PPGAN_FAST=1 PPGAN_DIFFAUG=1 PPGAN_ADA_FIXED_P=0.3 PPGAN_MS=0.1 PPGAN_MS_SAMECOND=1 PPGAN_DBASE=32 \
    PPGAN_CVEC=palette,cluster,scalars,biome PPGAN_PAL_ADH=10 PPGAN_PAL_SWAP=0.5 \
    python scripts/train.py --size 32 --steps 45000 --batch-size 128 --g-lr 2e-4 --d-lr 2e-4 --r1-gamma 1 \
    --dataset datasets/biomes-24/prepped.parquet --output-mode rgb --channels 3 --output runs/biomes24

# Unconditional: drop PPGAN_CVEC / PPGAN_PAL_* (and PPGAN_MS_SAMECOND)
```

`scripts/variety_sweep.py` scores every checkpoint (variety, group accuracy, palette adherence, memorisation) so you
can pick the best one.

### 4 — Inference

```bash
python scripts/inference.py \
    --checkpoint runs/pixelgan/checkpoints/latest \
    --n 16 --size 32 --output outputs/samples.png
```

---

## Project structure

```
PixelGAN/
├── src/pixelgan/
│   ├── models/
│   │   ├── generator.py        # Synthesis network + pixel shuffle blocks
│   │   ├── discriminator.py    # PatchGAN ResNet discriminator
│   │   ├── mapping_network.py  # Z → W, text/image conditioning
│   │   ├── palette_head.py     # Palette-indexed output head
│   │   └── vqvae.py            # VQ-VAE for latent-space training
│   ├── data/
│   │   ├── sprite_generator.py   # Generic procedural sprites
│   │   └── tree_generator.py     # Procedural tree dataset
│   └── training/
│       ├── trainer.py          # Full GAN training loop (JAX JIT)
│       ├── condvec.py          # Condition vector layout and dropout
│       └── losses.py           # Non-sat loss, R1, path-length reg
├── scripts/
│   ├── train.py                # Training entry point
│   ├── train_vqvae.py          # VQ-VAE pre-training
│   ├── prep.py                 # Dataset prep: align, clean, auto condition columns
│   ├── variety_sweep.py        # Score checkpoints
│   ├── generate_trees.py       # Procedural tree dataset
│   └── inference.py            # Generate images from checkpoint
├── datasets/                   # biomes-24, mixed-92, plants-40 (Apache-2.0)
├── docs/assets/                # README images
└── requirements.txt
```

---

## Resolution presets

| Size | Era | Generator params | Blocks | Steps to convergence |
|---|---|---|---|---|
| 8×8 | NES | ~200k | 1 | ~2 000 |
| 16×16 | Game Boy | ~600k | 2 | ~5 000 |
| 32×32 | SNES | ~900k | 3 | ~10 000 |
| 64×64 | N64 | ~1.1M | 4 | ~20 000 |
| 128×128 | PS1 | ~1.2M | 5 | ~50 000 |
| 256×256 | GBA | ~1.3M | 6 | ~100 000 |

---

## Citations

If you use this project please cite:

**StyleGAN2** — the paper this architecture is derived from:
```bibtex
@inproceedings{karras2020analyzing,
  title     = {Analyzing and Improving the Image Quality of {StyleGAN}},
  author    = {Karras, Tero and Laine, Samuli and Aittala, Miikka and Hellsten, Janne
               and Lehtinen, Jaakko and Aila, Timo},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2020},
  url       = {https://arxiv.org/abs/1912.04958}
}
```

**StyleGAN3** — alias-free generator design; studied for the upsampling path, where we use pixel shuffle instead:
```bibtex
@inproceedings{karras2021alias,
  title     = {Alias-Free Generative Adversarial Networks},
  author    = {Karras, Tero and Aittala, Miikka and Laine, Samuli and H{\"a}rk{\"o}nen, Erik
               and Hellsten, Janne and Lehtinen, Jaakko and Aila, Timo},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2021},
  url       = {https://github.com/NVlabs/stylegan3}
}
```

**GigaGAN** — scaling GANs for text-to-image; studied for conditioning and generator design:
```bibtex
@inproceedings{kang2023gigagan,
  title     = {Scaling up {GANs} for Text-to-Image Synthesis},
  author    = {Kang, Minguk and Zhu, Jun-Yan and Zhang, Richard and Park, Jaesik
               and Shechtman, Eli and Paris, Sylvain and Park, Taesung},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2303.05511}
}
```

**CycleGAN** — unpaired image-to-image translation; studied for the training setup:
```bibtex
@inproceedings{zhu2017cyclegan,
  title     = {Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks},
  author    = {Zhu, Jun-Yan and Park, Taesung and Isola, Phillip and Efros, Alexei A.},
  booktitle = {Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  year      = {2017},
  url       = {https://arxiv.org/abs/1703.10593}
}
```

**Methods used in training and data prep:**
```bibtex
@inproceedings{karras2020ada,
  title = {Training Generative Adversarial Networks with Limited Data},
  author = {Karras, Tero and Aittala, Miikka and Hellsten, Janne and Laine, Samuli and Lehtinen, Jaakko and Aila, Timo},
  booktitle = {NeurIPS}, year = {2020}, url = {https://arxiv.org/abs/2006.06676}
}
@inproceedings{zhao2020diffaugment,
  title = {Differentiable Augmentation for Data-Efficient {GAN} Training},
  author = {Zhao, Shengyu and Liu, Zhijian and Lin, Ji and Zhu, Jun-Yan and Han, Song},
  booktitle = {NeurIPS}, year = {2020}, url = {https://arxiv.org/abs/2006.10738}
}
@inproceedings{miyato2018projection,
  title = {{cGANs} with Projection Discriminator},
  author = {Miyato, Takeru and Koyama, Masanori},
  booktitle = {ICLR}, year = {2018}, url = {https://arxiv.org/abs/1802.05637}
}
@inproceedings{mao2019msgan,
  title = {Mode Seeking Generative Adversarial Networks for Diverse Image Synthesis},
  author = {Mao, Qi and Lee, Hsin-Ying and Tseng, Hung-Yu and Ma, Siwei and Yang, Ming-Hsuan},
  booktitle = {CVPR}, year = {2019}, url = {https://arxiv.org/abs/1903.05628}
}
@inproceedings{liu2020selfcond,
  title = {Diverse Image Generation via Self-Conditioned {GANs}},
  author = {Liu, Steven and Wang, Tongzhou and Bau, David and Zhu, Jun-Yan and Torralba, Antonio},
  booktitle = {CVPR}, year = {2020}, url = {https://arxiv.org/abs/2006.16260}
}
@article{oquab2023dinov2,
  title = {{DINOv2}: Learning Robust Visual Features without Supervision},
  author = {Oquab, Maxime and others}, journal = {TMLR}, year = {2024}, url = {https://arxiv.org/abs/2304.07193}
}
@inproceedings{radford2021clip,
  title = {Learning Transferable Visual Models From Natural Language Supervision},
  author = {Radford, Alec and others}, booktitle = {ICML}, year = {2021}, url = {https://arxiv.org/abs/2103.00020}
}
@misc{bfl2025flux2klein,
  title = {{FLUX.2 [klein] 4B}}, author = {{Black Forest Labs}}, year = {2025},
  note = {Used to render the training datasets}, url = {https://huggingface.co/black-forest-labs/FLUX.2-klein-4B}
}
```

**PixelGAN** — multimodal pixel art generation architecture, design reference:
```bibtex
@misc{pixelgan2024,
  title  = {{PixelGAN}: Multimodal Pixel Art Generation},
  author = {Multimodal-Agents},
  year   = {2024},
  url    = {https://github.com/Multimodal-Agents/PixelGAN}
}
```

**PixelPerfectGAN** — this repository:
```bibtex
@misc{pixelperfectgan2026,
  title  = {{PixelPerfectGAN}: StyleGAN2-Inspired Pixel Art GAN in JAX/Flax},
  author = {Multimodal-Agents},
  year   = {2026},
  url    = {https://github.com/Multimodal-Agents/PixelPerfectGAN}
}
```

---

## Trained models

See [models/MODELS.md](models/MODELS.md) for the full model catalog.
Checkpoint files are attached to [GitHub Releases](https://github.com/Multimodal-Agents/PixelPerfectGAN/releases).

---

## License

Apache 2.0, see [LICENSE](LICENSE). Datasets in `datasets/` are under the same license.

