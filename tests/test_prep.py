"""Tests for scripts/prep.py (prep v2: alignment, style, curation, features)."""
import pytest
import io, json, os, sys
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import prep  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
PLANTS = os.path.join(ROOT, "sdgen", "data", "sprites_plants_32x32.parquet")


def _box_sprite(h, w, y0=3, x0=2, fill=(200, 60, 60), outline=(10, 10, 10)):
    im = np.zeros((32, 32, 4), np.uint8)
    im[y0:y0 + h, x0:x0 + w] = (*outline, 255)
    im[y0 + 1:y0 + h - 1, x0 + 1:x0 + w - 1] = (*fill, 255)
    return im


def _mask_box(img):
    ys, xs = np.where(img[..., 3] > 0)
    return ys.min(), ys.max(), xs.min(), xs.max()


def _raw_render(h=300, w=160):
    a = np.full((512, 512, 3), 250, np.uint8)
    y0, x0 = 60, 300
    a[y0:y0 + h, x0:x0 + w] = (15, 15, 15)
    a[y0 + 16:y0 + h - 16, x0 + 16:x0 + w - 16] = (40, 170, 60)
    return a


def test_native_sprite_bottom_anchored_and_centred():
    img, met = prep.prep_one(*prep.sprite_to_labels(_box_sprite(20, 9, y0=2, x0=1)), True)
    y0, y1, x0, x1 = _mask_box(img)
    assert y1 == prep.BOTTOM
    assert (y1 - y0 + 1, x1 - x0 + 1) == (20, 9)          # fits already: pixel grid kept
    assert abs((x0 + x1) / 2 - 15.5) <= 0.5


def test_raw_render_fit_to_28_bottom_30():
    labels, pal = prep.raw_to_labels(_raw_render())
    img, met = prep.prep_one(labels, pal, False)
    y0, y1, x0, x1 = _mask_box(img)
    assert y1 == prep.BOTTOM and y1 - y0 + 1 == prep.FIT
    assert x1 - x0 + 1 == round(160 * prep.FIT / 300)
    assert met["n_colors"] == 2 and met["outline_gap"] == 0.0


def test_oversized_native_sprite_is_refit():
    img, _ = prep.prep_one(*prep.sprite_to_labels(_box_sprite(32, 12, y0=0)), True)
    y0, y1, _, _ = _mask_box(img)
    assert y1 - y0 + 1 == prep.FIT and y1 == prep.BOTTOM


def test_ramp_snap_caps_each_hue_at_three_shades():
    im = np.zeros((32, 32, 4), np.uint8)
    for k, v in enumerate(np.linspace(80, 240, 6).astype(int)):
        im[5 + k * 3:8 + k * 3, 5:20] = (20, v, 30, 255)
    im[24:27, 5:20] = (200, 40, 40, 255)                     # a second hue stays separate
    out = prep.ramp_snap(im)
    cols = {tuple(c) for c in out[..., :3][out[..., 3] > 0]}
    assert len(cols) == 4
    assert (200, 40, 40) in cols


def test_clean_lone_rules():
    im = _box_sprite(16, 16, y0=8, x0=8)
    im[2, 2] = (200, 60, 60, 255)                            # floating speck -> removed
    im[12, 12] = 0                                           # 1px hole -> filled
    im[14, 14] = (255, 255, 255, 255)                        # high-contrast dot (an eye) -> kept
    im[17, 17] = (215, 70, 70, 255)                          # low-contrast speckle -> absorbed
    out, n = prep.clean_lone(im)
    assert out[2, 2, 3] == 0
    assert out[12, 12, 3] == 255
    assert tuple(out[14, 14]) == (255, 255, 255, 255)
    assert tuple(out[17, 17, :3]) == (200, 60, 60)
    assert n == 3


def test_close_outline_measures_and_closes_gaps():
    im = _box_sprite(12, 12, y0=10, x0=10)
    im[10, 12:18, :3] = (200, 60, 60)                        # 6 of 44 boundary pixels light
    out, gap = prep.close_outline(im)
    assert abs(gap - 6 / 44) < 1e-9
    b = prep.boundary(out[..., 3] > 0)
    assert (prep.lum(out[b][:, :3]) < prep.DARK).all()


def test_rejects_too_many_colors_and_coverage():
    im = _box_sprite(26, 24, y0=2, x0=2)
    hues = [(230, 30, 30), (30, 230, 30), (30, 30, 230), (230, 230, 30), (230, 30, 230),
            (30, 230, 230), (240, 140, 20), (140, 20, 240), (120, 120, 120)]
    for k, c in enumerate(hues):
        im[4 + k * 2:6 + k * 2, 4:24, :3] = c
    assert prep.prep_one(*prep.sprite_to_labels(im), True) == (None, "too_many_colors")
    tiny = _box_sprite(3, 3)
    assert prep.prep_one(*prep.sprite_to_labels(tiny), True) == (None, "coverage")


def test_broken_outline_rejected():
    im = _box_sprite(20, 20)
    im[..., :3][im[..., 3] > 0] = (200, 60, 60)              # no dark outline at all
    assert prep.prep_one(*prep.sprite_to_labels(im), True) == (None, "broken_outline")


def test_features():
    im = _box_sprite(20, 10)
    im[8:10, 5:9, :3] = (250, 250, 250)
    img, _ = prep.prep_one(*prep.sprite_to_labels(im), True)
    pal, mask = prep.palette_feature(img)
    pal = np.array(pal).reshape(8, 3)
    assert mask == [1, 1, 1, 0, 0, 0, 0, 0]
    L = prep.lum((pal[:3] + 1) * 127.5)
    assert np.all(np.diff(L) > 0)
    fill, ncol, sym, bright = prep.scalars(img)
    assert ncol == 3 and sym == 1.0 and 0 < fill < 1 and 0 < bright < 1
    d = prep.phash_rgb(img) != prep.phash_rgb(img[:, ::-1])
    assert d.sum() <= prep.DUP_BITS


def _write_parquet(path, imgs):
    rows = []
    for k, im in enumerate(imgs):
        b = io.BytesIO(); Image.fromarray(im, "RGBA").save(b, "PNG")
        rows.append({"seed": k, "image": b.getvalue(), "prompt": f"p{k}", "label": k % 3})
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_run_dedups_keeps_columns_and_logs(tmp_path):
    a = _box_sprite(20, 10)
    b = _box_sprite(18, 14, fill=(60, 60, 200))
    c = _box_sprite(22, 8, fill=(60, 200, 60))
    src, out = str(tmp_path / "in.parquet"), str(tmp_path / "out.parquet")
    _write_parquet(src, [a, b, a.copy(), c])
    df, rejects, summary = prep.run(src, out, k=2, embed="pixel", worst=0)
    assert list(df.seed) == [0, 1, 3]
    assert rejects == [{"seed": 2, "reason": "duplicate", "of": 0, "dist": 0}]
    for col in ("seed", "image", "prompt", "label", "n_colors", "palette", "palette_mask", "scalars", "cluster"):
        assert col in df.columns
    assert summary["by_reason"] == {"duplicate": 1}
    assert [json.loads(l)["reason"] for l in open(str(tmp_path / "out.rejects.jsonl"))] == ["duplicate"]


def test_raw_folder_input(tmp_path):
    d = tmp_path / "raw"; d.mkdir()
    Image.fromarray(_raw_render()).save(d / "00007.png")
    Image.fromarray(_raw_render(200, 260)).save(d / "00009.png")
    df, rejects, _ = prep.run(str(d), str(tmp_path / "o.parquet"), k=2, embed="pixel", worst=0)
    assert list(df.seed) == [7, 9] and not rejects
    for b in df.image:
        y0, y1, x0, x1 = _mask_box(np.asarray(Image.open(io.BytesIO(b)).convert("RGBA")))
        assert y1 == prep.BOTTOM and max(y1 - y0, x1 - x0) + 1 == prep.FIT


def test_plants_sample(tmp_path):
    if not os.path.exists(PLANTS):
        import pytest
        pytest.skip("plants parquet not present")
    src = str(tmp_path / "p.parquet")
    pd.read_parquet(PLANTS).head(60).to_parquet(src)
    df, rejects, summary = prep.run(src, str(tmp_path / "o.parquet"), k=4, embed="pixel")
    assert len(df) + len(rejects) == 60 and len(df) >= 45
    assert all(r["reason"] in {"empty", "coverage", "too_many_colors", "broken_outline", "duplicate", "style_score",
                                     "no_subject", "prompt_mismatch"}
               for r in rejects)
    for b in df.image:
        im = np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"))
        assert _mask_box(im)[1] == prep.BOTTOM
        assert len(np.unique(im[..., :3][im[..., 3] > 0], axis=0)) <= prep.MAX_COLORS
    assert set(df.cluster) <= set(range(4))


def _rows_for_clip(n_groups=2, per=20):
    kept = []
    for g in range(n_groups):
        for i in range(per):
            seed = g * 100 + i
            kept.append(({"seed": seed, "prompt": f"p{seed}", "biome": f"b{g}", "plant": "fern"},
                         _box_sprite(20, 10), {}))
    return kept


def test_clip_filter_drops_no_subject_then_lowest_per_group(monkeypatch):
    kept = _rows_for_clip()
    sim = np.array([i % 20 for i in range(40)], float)          # seed x00 has the lowest similarity per group
    psub = np.full(40, 0.9)
    psub[[5, 25]] = 0.1                                          # an empty pot in each group
    calls = {}

    def fake(imgs, prompts, subjects):
        calls["subjects"] = set(subjects)
        return sim, psub
    monkeypatch.setattr(prep, "clip_scores", fake)
    out, rej = prep.clip_filter(kept, drop=0.06, min_subject=0.4)
    assert calls["subjects"] == {"fern"}
    by = {(r["reason"], r["seed"]) for r in rej}
    assert {("no_subject", 5), ("no_subject", 105)} <= by
    assert {r["seed"] for r in rej if r["reason"] == "prompt_mismatch"} == {0, 100}   # round(0.06*19) = 1 per group
    assert len(out) == 36


def test_clip_filter_default_is_relative_per_group(monkeypatch):
    kept = _rows_for_clip()
    sim = np.array([10.0 + i % 20 for i in range(40)])
    psub = np.full(40, 0.9) - 0.01 * (np.arange(40) % 20)       # everything above any absolute cut but seed x19
    psub[[19, 39]] = 0.1
    monkeypatch.setattr(prep, "clip_scores", lambda *a: (sim, psub))
    out, rej = prep.clip_filter(kept)                           # drop 0.08, no absolute cut
    assert all(r["reason"] == "prompt_mismatch" for r in rej)
    assert len(rej) == 4 and len(out) == 36                     # round(0.08*20) = 2 per group
    assert {0, 100} <= {r["seed"] for r in rej}                 # lowest similarity
    assert prep.CLIP_DROP == 0.08


class _Out(dict):                                               # transformers 5 ModelOutput stand-in
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


class _T:                                                       # tensor stand-in (has .float)
    def float(self):
        return self


def test_feats_unwraps_transformers5_output():
    t = _T()
    assert prep._feats(t) is t
    assert prep._feats(_Out(pooler_output=t, last_hidden_state=None)) is t


def test_clip_scores_with_wrapper_outputs(monkeypatch):
    torch = pytest.importorskip("torch")
    import transformers
    from transformers.modeling_outputs import BaseModelOutputWithPooling

    class FakeModel:
        def to(self, dev): return self
        def eval(self): return self
        def get_text_features(self, input_ids, **kw):
            return BaseModelOutputWithPooling(pooler_output=torch.nn.functional.one_hot(input_ids[:, 0] % 4, 4).float())
        def get_image_features(self, pixel_values, **kw):
            return BaseModelOutputWithPooling(pooler_output=torch.ones(len(pixel_values), 4))

    class FakeProc:
        def __call__(self, text=None, images=None, **kw):
            if text is not None:
                ids = torch.tensor([[len(t)] for t in text])
                return transformers.BatchEncoding({"input_ids": ids})
            return transformers.BatchEncoding({"pixel_values": torch.zeros(len(images), 3, 4, 4)})

    monkeypatch.setattr(transformers.CLIPModel, "from_pretrained", lambda *a, **k: FakeModel())
    monkeypatch.setattr(transformers.CLIPProcessor, "from_pretrained", lambda *a, **k: FakeProc())
    imgs = [_box_sprite(20, 10) for _ in range(3)]
    sim, psub = prep.clip_scores(imgs, ["a", "bb", "ccc"], ["fern", None, "fern"])
    assert sim.shape == (3,) and np.isfinite(sim).all()
    assert np.isnan(psub[1]) and 0 <= psub[0] <= 1


def test_clip_filter_skips_without_prompt(monkeypatch):
    monkeypatch.setattr(prep, "clip_scores", lambda *a: (_ for _ in ()).throw(AssertionError("called")))
    kept = [({"seed": 0}, _box_sprite(20, 10), {})]
    assert prep.clip_filter(kept) == (kept, [])


def test_run_with_clip_logs_reasons(tmp_path, monkeypatch):
    src, out = str(tmp_path / "in.parquet"), str(tmp_path / "out.parquet")
    imgs = [_box_sprite(20, 10 + (k % 6), fill=(40 * k % 255, 90, 200)) for k in range(12)]
    _write_parquet(src, imgs)
    monkeypatch.setattr(prep, "clip_scores", lambda im, p, s: (np.arange(len(im), dtype=float), np.full(len(im), np.nan)))
    df, rejects, summary = prep.run(src, out, k=2, embed="pixel", worst=0, clip=0.3)
    assert summary["by_reason"].get("prompt_mismatch", 0) >= 1           # grouped by `label`, no subject column
    assert all(r["reason"] in {"prompt_mismatch", "duplicate"} for r in rejects)


def test_selout_outline_passes_and_closes_with_neighbour_colour():
    im = _box_sprite(14, 14, y0=8, x0=8, fill=(120, 220, 80), outline=(70, 110, 30))   # dark-olive selout
    im[16:22, 8, :3] = (150, 90, 40)                     # a brown run on the left edge
    im[8, 12:16, :3] = (120, 220, 80)                    # 4 fill-coloured gaps on the top edge
    checked, ok = prep.outline_ok(im, prep.boundary(im[..., 3] > 0), im[..., 3] > 0)
    assert (checked & ~ok).sum() == 4                    # the olive and the brown (darker than the fill) both pass
    out, gap = prep.close_outline(im)
    assert tuple(out[8, 13, :3]) == (70, 110, 30)       # closed with the neighbouring outline colour
    img, met = prep.prep_one(*prep.sprite_to_labels(im), True)
    assert img is not None


def test_thin_parts_not_checked():
    im = _box_sprite(10, 10, y0=20, x0=10)
    im[10:20, 14, :] = (90, 200, 60, 255)                # 1px green stem, no outline
    checked, ok = prep.outline_ok(im, prep.boundary(im[..., 3] > 0), im[..., 3] > 0)
    assert not checked[10:19, 14].any()


def test_run_adds_layout_column(tmp_path):
    from pixelgan.training import condvec
    src, out = str(tmp_path / "in.parquet"), str(tmp_path / "out.parquet")
    _write_parquet(src, [_box_sprite(20, 10), _box_sprite(18, 14, fill=(60, 60, 200))])
    df, _, _ = prep.run(src, out, k=2, embed="pixel", worst=0)
    df = pd.read_parquet(out)
    assert all(len(v) == 65 for v in df.layout)
    for b, v in zip(df.image, df.layout):
        assert np.allclose(condvec.layout_from_png(b), v)
    assert np.array_equal(condvec.build_matrix(df, ("layout",), 0),
                          condvec.build_matrix(df.drop(columns=["layout"]), ("layout",), 0))
