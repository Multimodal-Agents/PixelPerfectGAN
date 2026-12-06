---
license: apache-2.0
task_categories:
- unconditional-image-generation
- text-to-image
tags:
- pixel-art
- sprites
- synthetic
- game-assets
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: raw.parquet
---

# PixelPerfectGAN plants-40

The first, simpler plant set: 40 plant types with random leaf colour, bloom and pot, 32x32 RGBA. Superseded by biomes-24 but kept as a small baseline.

Columns: `seed`, `image` (PNG bytes), `prompt`, `n_colors`.

Generated with FLUX.2-klein-4B (Apache-2.0); see [../README.md](../README.md) for the pipeline. License: Apache-2.0.
