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
- config_name: prepped
  data_files:
  - split: train
    path: prepped.parquet
  default: true
- config_name: raw
  data_files:
  - split: train
    path: raw.parquet
---

# PixelPerfectGAN mixed-92

92 game subjects (slimes, knights, dragons, swords, gems, potions...) in 12 colours, 32x32 RGBA. Prompts from `generation/gen_job.py` (SET=mixed).

Columns: `seed`, `image` (PNG bytes), `prompt`, `n_colors`, `label` (subject index, 92), `colour_label` (colour index, 12), `plan` (coarse shape group, 10). `prepped.parquet` adds `palette`, `palette_mask`, `scalars` and `cluster` as in biomes-24. Prep kept 4,954 of 5,552.

Generated with FLUX.2-klein-4B (Apache-2.0); see [../README.md](../README.md) for the pipeline. License: Apache-2.0.
