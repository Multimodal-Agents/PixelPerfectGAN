# Runs on the VM via colab_studio.py api: STUDIO_BASE, STUDIO_TOKEN, call() are predefined.
import os, sys, time, json, random, itertools, urllib.request, urllib.error
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
LO, HI = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, N)
RES = int(sys.argv[4]) if len(sys.argv) > 4 else 512
sys.path.insert(0, "/content/ppgan_sd"); import io, compress, pandas as pd
from PIL import Image
OUT = "/content/ppgan_sd/raw" + ("_" + sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "mixed" else ""); os.makedirs(OUT, exist_ok=True)
SUBJECTS = """slime;bat;skeleton warrior;knight;wizard;goblin;dragon;ghost;mushroom creature;frog;cat;dog;owl;fox;rabbit;
spider;crab;octopus;robot;alien;zombie;vampire;ninja;pirate;archer;golem;treant;fire elemental;ice elemental;snake;
scorpion;beetle;bee;fish;shark;turtle;penguin;bear;wolf;boar;chicken;cow;pig;sheep;horse;unicorn;griffin;phoenix;
cyclops;minotaur;mermaid;fairy;imp;demon;angel;space invader;ufo;tank;spaceship;mech;treasure chest;potion bottle;
sword;shield;bow;staff;crown;gem;key;coin;heart;bomb;apple;mushroom;cactus;pine tree;oak tree;flower;rock;crystal;
campfire;torch;skull;slime king;eyeball monster;jellyfish;snail;worm;moth;dragonfly;tiny dinosaur;rubber duck""".replace("\n","").split(";")
COLORS = ["red","blue","green","purple","orange","yellow","teal","pink","brown","gray","gold","cyan"]
TPL = ("pixel art game sprite of a {c} {s}, 32x32 pixel art, large chunky square pixels, limited palette of 4 colors, "
       "thick black outline, flat colors, no gradients, no anti-aliasing, centered, full body, "
       "isolated on a plain solid white background, no text, no shadow")
done = set(os.listdir(OUT))
_s0, _st0 = call("GET", "/api/inference/images/status", None, STUDIO_TOKEN)
if not (isinstance(_st0, dict) and _st0.get("loaded")):
    s, r = call("POST", "/api/inference/images/load", {"model_path": "unsloth/FLUX.2-klein-4B", "model_kind": "pipeline"}, STUDIO_TOKEN, timeout=3600)
    print("load", s, str(r)[:300], flush=True)
for _ in range(360):
    s, st = call("GET", "/api/inference/images/status", None, STUDIO_TOKEN)
    if isinstance(st, dict) and (st.get("loaded") or st.get("status") in ("ready", "loaded")): break
    time.sleep(10)
print("status", str(st)[:300], flush=True)
SET = sys.argv[5] if len(sys.argv) > 5 else "mixed"
PLANTS = """potted fern;cactus;flowering cactus;succulent;aloe plant;monstera;snake plant;bonsai tree;sunflower;tulip;rose bush;
daisy;lavender;bamboo shoot;palm tree;pine sapling;oak sapling;flowering vine;venus flytrap;berry bush;basil herb;cherry blossom sapling;
orchid;lily;hanging plant;seedling sprout;cattail reeds;corn stalk;tomato plant;pumpkin vine;ivy;spider plant;rubber plant;
peace lily;poppy;carnivorous pitcher plant;clover patch;tall grass tuft;leafy shrub;dandelion""".replace("\n","").split(";")
HOLDERS = ["in a terracotta clay pot", "in a {pc} ceramic pot", "in a small wooden planter", "growing from a patch of dirt",
           "in a hanging basket", "with no pot, roots visible", "in a {pc} square pot"]
POTC = ["white", "blue", "red", "black", "yellow", "teal", "gray", "purple"]
BLOOM = ["red", "pink", "yellow", "white", "purple", "orange", "blue", "no"]
LEAF = ["bright green", "dark green", "lime green", "olive green", "teal green", "autumn orange"]
PTPL = ("pixel art game sprite of a {p} with {leaf} leaves{bloom}, {holder}, 32x32 pixel art, large chunky square pixels, "
        "limited palette of 4 colors, thick black outline, flat colors, no gradients, no anti-aliasing, centered, "
        "isolated on a plain solid white background, no text, no shadow")
rng = random.Random(0 if SET == "mixed" else 7); jobs = []
if SET.startswith("biomes"):
    import biomes; jobs = biomes.jobs(N, SET.split("_")[1] if "_" in SET else "core")
for i in range(0 if jobs else N):
    if SET == "plants":
        h = rng.choice(HOLDERS).format(pc=rng.choice(POTC))
        jobs.append((i, PTPL.format(p=rng.choice(PLANTS).strip(), leaf=rng.choice(LEAF), bloom=(lambda b: "" if b == "no" else f" and {b} flowers")(rng.choice(BLOOM)), holder=h), 50000 + i))
    else:
        jobs.append((i, TPL.format(c=rng.choice(COLORS), s=rng.choice(SUBJECTS).strip()), 1000 + i))
jobs = [j for j in jobs if LO <= j[0] < HI and f"{j[0]:05d}.png" not in done]
PART = f"/content/ppgan_sd/out/part_{SET}_{LO}_{HI}.parquet"; os.makedirs("/content/ppgan_sd/out", exist_ok=True)
rows = pd.read_parquet(PART).to_dict("records") if os.path.exists(PART) else []
nb = 0
meta = open("/content/ppgan_sd/meta.jsonl", "a"); t0 = time.time(); B = 16
k = 0
while k < len(jobs):
    chunk = jobs[k:k + B]
    body = {"prompt": chunk[0][1], "prompts": [j[1] for j in chunk], "seeds": [j[2] for j in chunk],
            "width": RES, "height": RES, "steps": 4}
    s, r = call("POST", "/api/inference/images/generate", body, STUDIO_TOKEN, timeout=1800)
    if s == 401:
        _u, _p = open("/content/sbx/login").read().split()[:2]
        STUDIO_TOKEN = call("POST", "/api/auth/login", {"username": _u, "password": _p})[1]["access_token"]
        print("relogin", flush=True); continue
    if s == 409:
        time.sleep(30); continue
    if s != 200:
        print("gen fail", s, str(r)[:400], flush=True); time.sleep(5); k += B; continue
    for j, img in zip(chunk, r["images"]):
        for _try in range(3):
            try:
                req = urllib.request.Request(STUDIO_BASE + img["url"], headers={"Authorization": "Bearer " + STUDIO_TOKEN})
                data = urllib.request.urlopen(req, timeout=120).read(); break
            except urllib.error.HTTPError as e:
                if e.code != 401: raise
                _u, _p = open("/content/sbx/login").read().split()[:2]
                STUDIO_TOKEN = call("POST", "/api/auth/login", {"username": _u, "password": _p})[1]["access_token"]
        open(f"{OUT}/{j[0]:05d}.png", "wb").write(data)
        sp, info = compress.snap(f"{OUT}/{j[0]:05d}.png")
        if sp is not None:
            b = io.BytesIO(); Image.fromarray(sp).save(b, "PNG")
            rows.append({"seed": j[0], "image": b.getvalue(), "prompt": j[1], "n_colors": int(info), **(j[3] if len(j) > 3 else {})})
        meta.write(json.dumps({"i": j[0], "prompt": j[1], "seed": img["seed"]}) + "\n")
        call("DELETE", f"/api/inference/images/gallery/{img['id']}", None, STUDIO_TOKEN)
    meta.flush(); nb += 1
    if nb % 4 == 0: pd.DataFrame(rows).to_parquet(PART + ".tmp", index=False); os.replace(PART + ".tmp", PART)
    k += B; n = k; print(f"{n}/{len(jobs)} {n / (time.time() - t0):.2f} img/s", flush=True)
pd.DataFrame(rows).to_parquet(PART, index=False)
print("DONE", len(os.listdir(OUT)), "kept", len(rows))
