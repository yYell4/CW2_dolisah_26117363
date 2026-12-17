"""
A small hand-built ontology of video game review topics, and WordNet synonym helpers.

The ontology groups words from the 2,000-word vocabulary into two branches:
  * Game aspects - what a review talks about (graphics, gameplay, story, ...).
  * Topic entities - names of platforms, companies, titles and characters. These say what
    the review is about, not what the reviewer thinks, so they can carry topic bias.
Ambiguous words were left out on purpose (for example "link", "crash", "cloud", "snake",
"look"), because they have a common meaning outside the game names.
"""
import numpy as np

ONTOLOGY = {
    "Game aspects": {
        "Graphics": ["graphics", "graphic", "graphical", "graphically", "visual", "visuals",
                     "textures", "animation", "animations", "animated", "art", "colors",
                     "colorful", "color", "lighting", "resolution", "detailed", "scenery",
                     "backgrounds", "background", "blocky", "cg", "fmv", "rendered", "models",
                     "frame"],
        "Gameplay and controls": ["gameplay", "controls", "control", "controller", "controllers",
                                  "camera", "mechanics", "combat", "button", "buttons",
                                  "playability", "levels", "level", "missions", "mission",
                                  "puzzles", "puzzle", "multiplayer", "modes", "mode", "moves",
                                  "movement", "joystick", "interface", "menu", "physics", "ai",
                                  "boss", "bosses", "weapons", "weapon"],
        "Story and characters": ["story", "storyline", "plot", "characters", "character",
                                 "dialogue", "dialog", "ending", "endings", "acting", "actors",
                                 "cast", "twist", "twists", "cutscene", "cutscenes", "hero",
                                 "heroes"],
        "Audio": ["music", "sound", "sounds", "soundtrack", "audio", "voice", "voices", "song",
                  "songs"],
        "Difficulty and length": ["difficulty", "difficult", "challenge", "challenging", "easy",
                                  "easier", "hard", "harder", "short", "length", "hours",
                                  "replay", "linear"],
        "Technical quality": ["bugs", "bug", "buggy", "glitches", "crashes", "crashed", "lag",
                              "loading", "load", "install", "installed", "patch", "patches",
                              "servers", "server", "error"],
        "Price and value": ["price", "money", "worth", "value", "bucks", "dollars", "dollar",
                            "cost", "expensive", "cheap", "bargain", "rent", "rental", "rented",
                            "renting", "bought", "purchase", "paid", "pay"],
    },
    "Topic entities": {
        "Platforms and hardware": ["xbox", "n64", "playstation", "ps", "ps1", "ps2", "ps3",
                                   "psone", "psx", "gamecube", "dreamcast", "saturn", "genesis",
                                   "snes", "nes", "gameboy", "gba", "ds", "wii", "pc", "console",
                                   "consoles", "cartridge", "atari", "360", "windows",
                                   "keyboard", "mouse"],
        "Companies": ["nintendo", "sega", "sony", "microsoft", "capcom", "konami", "namco",
                      "squaresoft", "ea", "sierra", "blizzard"],
        "Titles, franchises and characters": [
            "mario", "luigi", "bowser", "zelda", "hyrule", "ocarina", "metroid", "sonic",
            "knuckles", "bandicoot", "spyro", "banjo", "kazooie", "donkey", "kong", "pokemon",
            "tetris", "halo", "doom", "quake", "goldeneye", "ff", "ff7", "ff8", "ffvii", "vii",
            "viii", "materia", "squall", "sephiroth", "aeris", "chrono", "suikoden",
            "castlevania", "diablo", "starcraft", "warcraft", "baldur", "planescape", "myst",
            "riven", "sims", "civ", "civilization", "gta", "gta3", "lara", "jill", "batman",
            "simpsons", "madden", "nfl", "nba", "nhl", "wwf", "smackdown", "tekken", "calibur",
            "kombat", "mk", "unreal", "fallout", "ultima", "jedi", "rayman", "cortex", "bond",
            "zombies", "pac"],
    },
}


def ontology_index(vocabulary):
    # Maps each category to the column numbers of its words in the vocabulary.
    position = {w: i for i, w in enumerate(vocabulary)}
    out = {}
    for branch in ONTOLOGY.values():
        for category, words in branch.items():
            missing = [w for w in words if w not in position]
            assert not missing, f"{category}: not in vocabulary {missing}"
            out[category] = [position[w] for w in words]
    return out


def entity_columns(vocabulary):
    # All columns that belong to the "Topic entities" branch.
    idx = ontology_index(vocabulary)
    return sorted({i for c in ONTOLOGY["Topic entities"] for i in idx[c]})


# ----------------------------------------------------------------------------------------
# WordNet helpers
# ----------------------------------------------------------------------------------------
def get_wordnet():
    # Loads WordNet, downloading it the first time if needed.
    import nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("good")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet as wn
    return wn


def synonyms(word, wn, pos=None):
    # All WordNet synonyms of a word (every sense), lower-case, without the word itself.
    # pos can limit the senses, e.g. ("a", "s", "r") for adjectives and adverbs.
    names = set()
    for s in wn.synsets(word):
        if pos is None or s.pos() in pos:
            names.update(l.name().lower() for l in s.lemmas())
    names.discard(word)
    return {n for n in names if "_" not in n}


def synonym_matrix(vocabulary, wn, pos=None):
    # S[i, j] = 1 when vocabulary words i and j are WordNet synonyms.
    position = {w: i for i, w in enumerate(vocabulary)}
    S = np.zeros((len(vocabulary), len(vocabulary)))
    for i, w in enumerate(vocabulary):
        for s in synonyms(w, wn, pos):
            if s in position:
                S[i, position[s]] = S[position[s], i] = 1
    return S
