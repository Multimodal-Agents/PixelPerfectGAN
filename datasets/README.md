# Datasets

32x32 pixel-art sprites rendered with [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
(Apache-2.0) through Unsloth Studio on Colab GPUs, then cut down to real 32x32 sprites by `generation/compress.py`
(background flood, crop, palette quantize, per-cell majority vote). Every row is one RGBA PNG plus its prompt and metadata.

| folder | rows | what |
|---|---|---|
| [`biomes-24/`](biomes-24/) | 13,200 raw / 11,350 prepped | potted plants across 24 biomes, with temperature, humidity and tags |
| [`mixed-92/`](mixed-92/) | 5,552 raw / 4,954 prepped | 92 game subjects (creatures, items, weapons) in 12 colours |
| [`plants-40/`](plants-40/) | 3,000 | the first plant set: 40 plant types, no biome metadata |

`raw.parquet` is straight from compress. `prepped.parquet` is the output of `scripts/prep.py` (bottom-anchored
alignment, outline and colour clean-up, CLIP prompt-match filter, plus the auto `palette`, `scalars` and DINOv2
`cluster` columns the condition vector trains on). `palette65.json` is the shared palette used for inference snapping.

Load one:

```python
import io, pandas as pd
from PIL import Image
df = pd.read_parquet("datasets/biomes-24/prepped.parquet")
Image.open(io.BytesIO(df.image[0]))  # 32x32 RGBA
```

`generation/` holds the prompt grid (`biomes.py`), the Colab job (`gen_job.py`) and `compress.py`, so any set can be
re-rendered: seeds are fixed per row.

## License

The datasets are released under the [Apache License 2.0](../LICENSE), the same as this repo. They were generated
with FLUX.2-klein-4B, also Apache-2.0; use of the model itself is subject to Black Forest Labs' usage policy.
