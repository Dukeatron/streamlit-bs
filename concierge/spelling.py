"""Step 2a - Fix typos before searching, because the embedding model cannot read misspelled words."""
import re
from collections import Counter
from typing import Iterable

# The embedding model's vocabulary lists words roughly from most to least common. Words above this
# rank are ordinary English and left alone. Lower ones are rare enough to be typos ("wen", "dogg").
COMMON_WORDS = 15_000

# Chat shorthand that is too far from the real word to be found by counting letters.
SHORTHAND = {"wat": "what", "wut": "what", "wot": "what", "whats": "what's", "wheres": "where's", "whens": "when's",
             "hows": "how's", "tym": "time", "tmrw": "tomorrow", "pls": "please", "plz": "please", "frm": "from",
             "abt": "about", "u": "you", "ur": "your", "r": "are", "brekkie": "breakfast", "brekky": "breakfast"}

WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")


def distance(a: str, b: str, limit: int) -> int:
    """Letters added, dropped, changed or swapped to turn a into b. Gives up once past `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before, above = [], list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            cost = min(above[j] + 1, row[-1] + 1, above[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                cost = min(cost, before[j - 2] + 1)
            row.append(cost)
        if min(row) > limit:
            return limit + 1
        before, above = above, row
    return above[-1]


class Speller:
    def __init__(self, texts: Iterable[str], english: dict[str, int]):
        """`texts` are the hotel's chunks; `english` maps a word to how common it is (1 = most)."""
        self.hotel = Counter()
        for word in (w.lower() for text in texts for w in WORD.findall(text)):
            parts = re.split(r"['’-]", word)
            self.hotel.update(parts)
            if len(parts) > 1:
                self.hotel["".join(parts)] += 1         # so "wifi" and "checkout" are known
        self.english = {w for w, rank in english.items() if rank < COMMON_WORDS}

    def knows(self, w: str) -> bool:
        return w in self.hotel or w in self.english or (w.endswith("s") and w[:-1] in self.english)

    def fix_word(self, word: str) -> str:
        w = word.lower()
        if w in SHORTHAND:
            return SHORTHAND[w]
        if len(w) < 3 or not w.isalpha() or self.knows(w):
            return word
        limit = 1 if len(w) < 6 else 2      # two changes to a short word make a different word: tesla -> tea
        best = None
        for candidate, uses in self.hotel.items():
            if len(candidate) < 3 or (d := distance(w, candidate, limit)) > limit:
                continue
            # Fewest changes wins, then the same first letter, then not losing letters (people drop
            # letters more often than they add them), then the hotel's most-used word.
            rank = (d, candidate[0] != w[0], len(candidate) < len(w), -uses)
            if best is None or rank < best[0]:
                best = (rank, candidate)
        return best[1] if best else word

    def fix(self, question: str) -> str:
        """Correct words towards ones the hotel uses. Anything unrecognisable is left as typed."""
        return WORD.sub(lambda m: self.fix_word(m[0]), question)
