# PixelPerfectGAN: procedural sprites plan

Goal: one tiny generator (~2.5M params, ~10 MB fp32, <1 ms/sprite) that a game calls with
`seed + biome (temp, humidity, tags) + season + status` and gets a clean, on-style 32x32 sprite.
Everything here has to work on **any** sprite collection, not just plants: every conditioning
signal is either computed from the sprites themselves or is a generic tag on the dataset.

Budget rules for every phase: generator stays under +5% params, no measurable step-time change,
no extra VRAM at inference. GPU work runs on Colab through colab-fleet only, logs exported
before every down.

Starting point: `exp/r3` (fast path, D32 + ADA p0.3 + MS 0.1, B128 lr 2e-4). Plants baseline at
5k steps: silhouette diversity 0.136 vs real 0.171, muddy foliage, ragged edges.
Already in the code: `class_embed` in G, projection term in D (`discriminator.py:239`),
`PPGAN_CLASS_CAP`, `PPGAN_DPROJ`. Conditioning today is one integer label only.

---

## Phase 1. Biome dataset (Colab, FLUX.2-klein-4B via Unsloth Studio)

1. **Prompt grid.** `sdgen/biomes.py`: 24 biomes, each with 10-15 signature plants, a palette
   family, temp/humidity values and tags (table below). Prompt =
   style block + plant + biome palette + holder. Style block is fixed for every sprite:
   front view, centred, thick 1px black outline, flat colours, light from top-left, plain
   background, plant standing on its base.
2. **Core 10 first**: desert, savanna, jungle, tropical, swamp, meadow, taiga, tundra,
   volcano, plus mesa. ~550 renders each -> ~500 kept -> ~5k sprites.
3. **Remaining 14** in a second pass (~7k more), same job, so the dataset grows without a
   redesign.
4. Every row stores: `seed, image, prompt, n_colors, biome, temp, humid, tags, plant, season,
   status` (season=summer, status=healthy for this phase).

Cost: GPU time only, ~1.5-2 h per 5k on a T4 (faster on A100/G4 if Colab hands one out).

## Phase 2. Prep v2: aligned, on-style, curated (CPU, any dataset)

`sdgen/prep.py`, replaces the ad-hoc compress step for training sets:

1. **Bottom-anchor alignment.** Content's lowest row pinned to row 30, horizontally centred,
   one scale rule for the whole set (fit tallest dimension to 28 px). Today each sprite is
   bbox-centred, so the base lands on a different row every time.
2. **Style enforcement.** Colour ramps (each hue snapped to a 2-3 shade ramp), closed 1px dark
   outline, lone-pixel removal.
3. **Curation.** Reject: outside coverage bounds, >8 colours after snap, broken outline,
   near-duplicates (perceptual hash), and the worst 5% by a simple style score.
4. **Auto features**, written as columns:
   - `palette`: up to 8 colours sorted by luminance (24 floats, padded + mask)
   - `scalars`: fill %, colour count, left/right symmetry, mean brightness
   - `cluster`: k-means (K~32) over offline image embeddings (DINOv2-small on Colab, or
     pixel features on CPU as a fallback). Prep-time only, never shipped.

Gate: real-vs-real metrics on the prepped set are at least as good as the old one, and a
visual grid looks consistent.

## Phase 3. Conditioned training

One condition vector instead of one integer label:

| slot | size | source | dropout |
|---|---|---|---|
| palette | 24 + 8 mask | auto | 30% |
| cluster | embed(K, w_dim) | auto | 30% |
| scalars | 4 | auto | 30% |
| biome | temp, humid (2) + tags (multi-hot, ~6) | dataset tag | 20% |
| season | sin, cos (2) | dataset tag | phase 4 |
| status | 1 slider per status | dataset tag | phase 4 |

- G: small MLP (cond -> w_dim) added to the mapping input, keeping the `PPGAN_CLASS_CAP`
  style of bounded offset so conditioning can't swamp z.
- D: projection term generalised from one-hot to the same condition vector (linear embed).
- Dropout per slot so the game can pass any subset or nothing.
- Clusters refreshed every N k steps from D features (self-conditioned GAN), optional.

Runs (one T4 each, alone on the GPU, ~40-50k steps, best checkpoint kept):
1. plants-biome **unconditional** (baseline at the same steps)
2. plants-biome **conditioned**
3. mixed r3 set, **conditioned with auto signals only** (proves it generalises)

Metrics: within-cluster diversity, separation, colours/sprite, speckle, memorisation NN,
condition adherence (does the palette/biome asked for come out), param count, ms/sprite.

## Phase 4. Seasons and statuses

| change | method | training needed |
|---|---|---|
| snow | rule: outer pixels with empty space above -> white/pale blue | no |
| autumn / winter colour | palette ramp swap | no |
| frozen, burnt, poisoned, night | palette ramp swap + pixel erosion | no |
| spring blossoms, bare winter branches | season slider (sin/cos) trained on season renders | yes |
| withered, overgrown, damaged | status slider, or a latent direction (w + a*d, ~2 KB each) | yes |
| growth stages (sprout -> bloom) | status slider, gives animation frames | yes |

Data: FLUX renders of each plant per season/status. First check whether klein's image-edit
mode works through the Unsloth Studio API (base render in, edited render out keeps the shape);
fall back to same-prompt + state word otherwise.

## Phase 5. Game-side sampler

- `sample(seed, temp, humid, tags, season, status, n=16)`: generate n, score each with D +
  rule checks (closed outline, colour count, speckle), return the best. Truncation knob =
  rarity (low = polished, high = weird).
- Post-process: ramp snap, outline, lone-pixel cleanup, snow rule, palette swaps.
- Determinism: same inputs -> same sprite on GPU and CPU (already verified for the base model).
- Export: ONNX first (any engine), C/C++ header later if wanted. Optional fp16 export.

## Biomes

| biome | temp | humid | tag | signature plants | palette | pass |
|---|---|---|---|---|---|---|
| desert | hot | dry | | cacti, succulents, agave | sand, terracotta | core |
| mesa | hot | dry | | scrub, dry grass, red cacti | banded red/orange clay | core |
| oasis | hot | wet | coastal | date palms, papyrus, lotus | sand + vivid green | 2 |
| salt flats | hot | dry | | saltbush, crystal-crusted stalks | white, pale pink | 2 |
| savanna | hot | mid | | tall grass, acacia shrubs | straw, olive | core |
| jungle | hot | wet | | vines, giant leaves, ferns | deep saturated greens | core |
| tropical | hot | wet | | hibiscus, monstera, orchids | vivid green, hot pink | core |
| mangrove | hot | wet | coastal | stilt roots, sea grass | teal, mud brown | 2 |
| island | warm | mid | coastal | palms, beach ferns | turquoise, bright green | 2 |
| mediterranean | warm | dry | | olive, lavender, rosemary | silver-green, purple | 2 |
| swamp | warm | wet | | reeds, lily pads, droopy moss | murky olive, brown | core |
| bamboo grove | warm | wet | | bamboo, bonsai shrubs | fresh green, cream | 2 |
| meadow | mild | mid | | wildflowers, clover, grasses | light green, multicolour | core |
| temperate forest | mild | mid | | ferns, saplings, mushrooms | standard greens | 2 |
| cherry blossom | mild | mid | | sakura, azalea | pink, white | 2 |
| taiga | cold | mid | | pine saplings, berries, moss | dark green, cold blue | core |
| alpine | cold | mid | | edelweiss, cushion plants | grey stone, white, blue | 2 |
| tundra | cold | dry | | lichen, dwarf shrubs | grey-blue, pale | core |
| glacier | cold | dry | | ice crystals, frost flowers | white, icy cyan | 2 |
| volcano | hot | dry | volcanic | charred stumps, ember fungi | black, ember orange | core |
| underwater / coral | any | wet | aquatic | kelp, coral, anemones | blue, coral pink | 2 |
| cave | any | wet | underground | glowing fungi, pale roots | dark, bioluminescent cyan | 2 |
| mushroom / magic | any | wet | fantasy | giant caps, crystal flowers | purple, cyan | 2 |
| blighted / haunted | any | any | corrupted | twisted, thorny, dead | grey, sickly green, purple | 2 |

Numeric mapping: temp hot=1, warm=0.66, mild=0.33, cold=0; humid wet=1, mid=0.5, dry=0;
"any" = 0.5 with the tag carrying the identity.

## Order

1. Phase 1 core 10 (Colab) in parallel with Phase 2 prep code (Mac).
2. Phase 2 on the core set -> Phase 3 runs 1-2.
3. Phase 1 pass 2 (remaining 14) while Phase 3 trains.
4. Phase 3 run 3 (generalisation proof).
5. Phase 4, then Phase 5.
