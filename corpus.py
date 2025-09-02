"""Generate a synthetic corpus with clear semantic clusters, so a small
skip-gram model has real structure to discover."""
import random

ANIMALS = ["cat", "dog", "horse", "sheep", "wolf", "eagle"]
COLORS = ["red", "blue", "green", "white", "black"]
FOODS = ["bread", "meat", "milk", "apple", "tea"]
PLACES = ["steppe", "mountain", "river", "village", "city"]

TEMPLATES = [
    "the {a} and the {a2} ran across the {p}",
    "a {c} {a} slept near the {p}",
    "she gave the {a} some {f} and {f2}",
    "we saw a {c} {a} by the {p}",
    "the {a} ate {f} in the {p}",
    "he painted the fence {c} and {c2}",
    "grandmother brought {f} and {f2} from the {p}",
    "a {a} chased a {a2} through the {p}",
    "they drank {f} and watched the {c} sky over the {p}",
    "the {c} {a} guarded the {p}",
]


def generate(n_sentences=800, seed=7):
    rng = random.Random(seed)
    tokens = []
    for _ in range(n_sentences):
        t = rng.choice(TEMPLATES)
        s = t.format(
            a=rng.choice(ANIMALS), a2=rng.choice(ANIMALS),
            c=rng.choice(COLORS), c2=rng.choice(COLORS),
            f=rng.choice(FOODS), f2=rng.choice(FOODS),
            p=rng.choice(PLACES),
        )
        tokens.extend(s.split())
    return tokens
