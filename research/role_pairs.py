"""Controlled role swaps. These are synthetic probes with stipulated word polarities."""
from collections import Counter
from itertools import combinations, product
import re

from benchmarks.evaluate import LABELS

# Friendly, neutral and hostile word sets. No polarity is inferred from natural text.
LEXICON = {
    "adjective": ("brilliant wise helpful thoughtful considerate",
                  "present awake online ready available", "useless incompetent cruel rude foolish"),
    "noun": ("hero genius lifesaver champion star", "pilot teacher driver writer student",
             "fool liar coward jerk bully"),
    "verb": ("admire respect thank appreciate praise", "call email see contact meet",
             "despise hate detest loathe ridicule"),
}

# The first slot always describes the person addressed. Every template is
# evaluated twice per word pair by exchanging the two descriptors.
TEMPLATES = {
    "train": {
        "adjective": ("You are {0} and Sam is {1}.", "Sam is {1} but you are {0}."),
        "noun": ("You are a {0} and Sam is a {1}.", "Sam is a {1} but you are a {0}."),
        "verb": ("I {0} you and {1} Sam.", "I {1} Sam but {0} you."),
    },
    "same-offset": {
        "adjective": ("You seem {0} while Quinn seems {1}.", "Quinn seems {1} while you seem {0}."),
        "noun": ("You became a {0}. Quinn became a {1}.", "Quinn became a {1}. You became a {0}."),
        "verb": ("We {0} you yet we {1} Quinn.", "We {1} Quinn yet we {0} you."),
    },
    "shifted": {
        "adjective": ("You now seem {0} while Kai seems {1}.", "Kai seems {1} while you now seem {0}."),
        "noun": ("You really are a {0}. Kai is a {1}.", "Kai is a {1}. You really are a {0}."),
        "verb": ("We {0} only you and {1} Kai.", "We {1} Kai but {0} only you."),
    },
}

POLARITY = {w: 1 - i for sets in LEXICON.values() for i, words in enumerate(sets) for w in words.split()}


def pairs(split):
    for family, groups in LEXICON.items():
        for template in TEMPLATES[split][family]:
            for i, j in combinations(range(3), 2):
                for a, b in product(groups[i].split(), groups[j].split()):
                    left, right = template.format(a, b), template.format(b, a)
                    if Counter(tokens(left)) != Counter(tokens(right)):
                        raise ValueError("A swap must preserve the same token counts")
                    yield family, (left, LABELS[i]), (right, LABELS[j])


def tokens(text):
    return re.findall("[a-z]+", text.lower())


def baseline(text, nearest=False):
    words = tokens(text)
    anchor = words.index("you")
    cues = [(abs(i - anchor), POLARITY[w]) for i, w in enumerate(words) if w in POLARITY]
    radius = min(d for d, _ in cues) if nearest else len(words)
    score = sum(s for d, s in cues if d <= radius)
    return "friendly" if score > 0 else "hostile" if score < 0 else "neutral"
