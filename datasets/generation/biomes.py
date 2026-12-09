# Biome prompt grid for gen_job.py SET=biomes. temp/humid on 0..1, tags multi-hot.
import random

T = {"hot": 1.0, "warm": 0.66, "mild": 0.33, "cold": 0.0, "any": 0.5}
H = {"wet": 1.0, "mid": 0.5, "dry": 0.0, "any": 0.5}
TAGS = ["coastal", "volcanic", "aquatic", "underground", "fantasy", "corrupted"]

# name: (temp, humid, tags, plants, palette words, holders, core)
BIOMES = {
    "desert": ("hot", "dry", [], "saguaro cactus;barrel cactus;prickly pear cactus;agave;aloe;small succulent;desert marigold;flowering cactus;ocotillo;yucca;tumbleweed;desert sage",
               "sandy beige and terracotta tones", ["in a terracotta clay pot", "growing from a mound of sand", "in a cracked clay pot"], True),
    "mesa": ("hot", "dry", [], "red barrel cactus;dry scrub bush;juniper shrub;dry grass tuft;prickly pear cactus;sagebrush;desert paintbrush flower;cholla cactus;dead shrub;mesquite sapling",
             "banded red, orange and rust clay tones", ["growing from a red clay rock", "in a striped red clay pot", "growing from red dirt"], True),
    "oasis": ("hot", "wet", ["coastal"], "date palm;papyrus reeds;lotus flower;water lily;fan palm;reed tuft;banana sapling;bulrush;fig sapling;oleander bush",
              "golden sand and vivid green tones", ["growing from wet sand by water", "in a sandstone pot", "in a woven basket"], False),
    "salt flats": ("hot", "dry", [], "saltbush;salt crusted stalk;pickleweed;pale succulent;crystal crusted shrub;dry sedge;ice plant;white sage;dwarf saltgrass;crusted twig bush",
                   "white, pale pink and pale grey tones", ["growing from cracked white salt ground", "in a white stone pot", "growing from a salt crust"], False),
    "savanna": ("hot", "mid", [], "acacia sapling;tall golden grass tuft;baobab sapling;elephant grass;thorn bush;aloe;sorghum stalk;wild hibiscus;dry fern;umbrella thorn shrub",
                "straw yellow and olive green tones", ["growing from dry dirt", "in a clay pot", "in a woven basket"], True),
    "jungle": ("hot", "wet", [], "climbing vine;giant leaf plant;tree fern;elephant ear plant;strangler fig sapling;rubber plant;philodendron;pitcher plant;jungle palm;bromeliad;heliconia",
               "deep saturated green tones", ["growing from dark wet soil", "in a mossy stone pot", "growing on a mossy log"], True),
    "tropical": ("hot", "wet", [], "hibiscus;monstera;orchid;bird of paradise;banana plant;plumeria;bougainvillea;anthurium;croton;ginger lily;passion flower",
                 "vivid green, hot pink, orange and yellow tones", ["in a bright painted pot", "in a coconut shell", "growing from dark soil"], True),
    "mangrove": ("hot", "wet", ["coastal"], "mangrove sapling with stilt roots;sea grass tuft;salt marsh reed;nipa palm;mangrove fern;sea lavender;spartina grass;button mangrove",
                 "teal, olive and mud brown tones", ["growing from mud in shallow water", "with stilt roots over water", "in a muddy pot"], False),
    "island": ("warm", "mid", ["coastal"], "coconut palm;beach fern;sea grape bush;beach morning glory;dune grass;pandanus;frangipani;beach hibiscus;agave;sea oats",
               "turquoise, sand and bright green tones", ["growing from beach sand", "in a coconut shell", "in a seashell pot"], False),
    "mediterranean": ("warm", "dry", [], "olive sapling;lavender bush;rosemary;cypress sapling;oleander;thyme;fig sapling;lemon sapling;sage bush;bougainvillea",
                      "silver green, purple and warm stone tones", ["in a terracotta clay pot", "in a white stone urn", "growing from rocky soil"], False),
    "swamp": ("warm", "wet", [], "cattail reeds;lily pad with flower;droopy moss plant;swamp cypress sapling;pitcher plant;venus flytrap;marsh fern;bog rush;skunk cabbage;sundew",
              "murky olive, brown and dull green tones", ["growing from muddy water", "in a rotting wooden tub", "growing from a mossy stump"], True),
    "bamboo grove": ("warm", "wet", [], "bamboo shoots;bonsai pine;bonsai maple;lucky bamboo;moss ball plant;jade plant;peony;ginkgo sapling;tea plant;iris",
                     "fresh green and cream tones", ["in a blue glazed ceramic pot", "in a bonsai tray", "growing from mossy stones"], False),
    "meadow": ("mild", "mid", [], "daisy;poppy;clover patch;dandelion;cornflower;buttercup;tall grass tuft;foxglove;bluebell;wild rose;sunflower;lupine",
               "light green with colorful flowers", ["growing from grassy dirt", "in a terracotta clay pot", "in a small wooden planter"], True),
    "temperate forest": ("mild", "mid", [], "fern;oak sapling;maple sapling;red mushroom cluster;ivy;holly bush;birch sapling;trillium;moss mound;wild strawberry;bracken",
                         "standard natural green and brown tones", ["growing from forest soil", "growing from a mossy log", "in a wooden planter"], False),
    "cherry blossom": ("mild", "mid", [], "cherry blossom sapling;azalea bush;camellia;plum blossom branch;wisteria;magnolia sapling;peony;hydrangea;sakura bonsai",
                       "soft pink and white tones", ["in a white ceramic pot", "in a bonsai tray", "growing from grassy dirt"], False),
    "taiga": ("cold", "mid", [], "pine sapling;spruce sapling;lingonberry bush;blueberry bush;fir sapling;reindeer moss;fireweed;juniper shrub;larch sapling;horsetail",
              "dark green and cold blue tones", ["growing from rocky soil", "in a wooden bucket", "growing from a mossy stump"], True),
    "alpine": ("cold", "mid", [], "edelweiss;cushion plant;alpine gentian;mountain avens;saxifrage;dwarf pine;alpine poppy;rock jasmine;stonecrop;alpine aster",
               "grey stone, white and deep blue tones", ["growing from a rock crack", "in a grey stone pot", "growing from gravel"], False),
    "tundra": ("cold", "dry", [], "lichen patch;dwarf willow;arctic cotton grass;moss campion;dwarf birch;crowberry;arctic poppy;bearberry;sedge tuft;purple saxifrage",
               "grey blue and pale muted tones", ["growing from frozen gravel", "growing from a flat stone", "in a grey stone pot"], True),
    "glacier": ("cold", "dry", [], "ice crystal plant;frost flower;frozen fern;snow lotus;icicle shrub;crystalline moss;frost covered sapling;ice blossom",
                "white and icy cyan tones", ["growing from a block of ice", "in an ice pot", "growing from packed snow"], False),
    "volcano": ("hot", "dry", ["volcanic"], "charred tree stump with sprout;ember mushroom;glowing lava flower;obsidian crystal plant;ash fern;fire lily;scorched shrub;magma vine;smoldering cactus;sulfur moss",
                "black, ash grey and glowing ember orange tones", ["growing from black volcanic rock", "in an obsidian pot", "growing from cooled lava"], True),
    "underwater": ("any", "wet", ["aquatic"], "kelp strand;branching coral;brain coral;sea anemone;sea fan;seagrass tuft;tube sponge;sea whip;bubble algae",
                   "ocean blue, coral pink and sea green tones", ["growing from sandy sea floor", "on a rock", "in a giant clam shell"], False),
    "cave": ("any", "wet", ["underground"], "glowing mushroom cluster;pale cave root;bioluminescent fungus;cave moss;crystal sprout;glow worm vine;pale lichen;ghost pipe plant",
             "dark stone with glowing cyan and green tones", ["growing from dark cave rock", "in a stone bowl", "growing from a crystal"], False),
    "mushroom": ("any", "wet", ["fantasy"], "giant spotted mushroom;crystal flower;glowing puffball;magic sprout;rainbow fungus;star flower;moon bloom;spiral fern",
                 "purple, magenta and cyan tones", ["growing from glowing soil", "in a crystal pot", "growing from a mossy rock"], False),
    "blighted": ("any", "any", ["corrupted"], "twisted dead tree;thorny bramble;withered rose;cursed vine;dead shrub;sickly mushroom;black thorn bush;rotting stump with sprout",
                 "grey, sickly green and dark purple tones", ["growing from dead grey soil", "in a cracked black pot", "growing from bones"], False),
}
CORE = [b for b, v in BIOMES.items() if v[6]]

STYLE = ("32x32 pixel art, large chunky square pixels, limited palette of 4 colors, thick black outline, flat colors, "
         "no gradients, no anti-aliasing, front view, centered, standing upright on its base, lit from the top left, "
         "isolated on a plain solid white background, no text, no shadow")
TPL = "pixel art game sprite of a {p} from a {b} biome, {pal}, {h}, " + STYLE


def jobs(n, which="core", seed=11):
    seed_base = {"core": 200000, "rest": 300000}.get(which, 400000)
    names = CORE if which == "core" else [b for b in BIOMES if b not in CORE] if which == "rest" else list(BIOMES)
    rng, out = random.Random(f"{seed}-{which}"), []
    for i in range(n):
        b = names[i % len(names)]
        t, h, tags, plants, pal, holders, _ = BIOMES[b]
        p = rng.choice(plants.split(";")).strip()
        meta = {"biome": b, "temp": T[t], "humid": H[h], "tags": ",".join(tags), "plant": p,
                "season": "summer", "status": "healthy"}
        out.append((i, TPL.format(p=p, b=b.replace("underwater", "underwater coral reef"), pal=pal, h=rng.choice(holders)),
                    seed_base + i, meta))
    return out
