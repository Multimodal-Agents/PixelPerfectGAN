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
- 10K<n<100K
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

# PixelPerfectGAN biomes-24

Potted and wild plants across 24 biomes (550 renders per biome), each one 32x32 RGBA. Prompts come from `generation/biomes.py`: biome, signature plant, biome palette, holder, plus a fixed style block (thick 1px outline, flat colours, front view, light from top left).

Columns: `seed`, `image` (PNG bytes), `prompt`, `n_colors`, `biome`, `temp` and `humid` (0 to 1), `tags` (coastal, volcanic, aquatic, underground, fantasy, corrupted), `plant`, `season`, `status` (all summer / healthy for now). `prepped.parquet` adds `palette` (8 colours, luminance-sorted), `palette_mask`, `scalars` (fill, colour count, symmetry, brightness) and `cluster` (DINOv2 k-means, K=32). Prep kept 11,350 of 13,200: 1,041 prompt mismatch, 597 style score, 209 broken outline, 3 other.

Generated with FLUX.2-klein-4B (Apache-2.0); see [../README.md](../README.md) for the pipeline. License: Apache-2.0.
