"""Room numbers the way people say them -> digits, for what the speech recogniser gives us.

  "two fourteen"            -> "214"       (read in pairs)
  "twenty eighty"           -> "2080"
  "two one four"            -> "214"       (digit by digit)
  "two hundred and fourteen"-> "214"
  "twelve hundred"          -> "1200"
  "two thousand eighty"     -> "2080"
  "oh one four dash one ninety" -> "014-190"
  "room A one forty"        -> "room A140"
  "C two point fifteen"     -> "C2.15"
  "2:14" (recogniser wrote it as a time) -> "214";  "2 fourteen" -> "214"

A lone small number word stays a word unless something before it says it's a number ("the
one on the left" is not room 1, "room one" / "level two" are): see CONTEXT.
"""
import re

UNITS = {"zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
         "six": 6, "seven": 7, "eight": 8, "nine": 9}
TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
         "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
        "seventy": 70, "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000}
SEPS = {"dash": "-", "hyphen": "-", "minus": "-", "point": ".", "dot": "."}
WORDS = {**UNITS, **TEENS, **TENS}
# Words after which even "one" or "two" is a number.
CONTEXT = {"room", "rm", "number", "no", "level", "floor", "storey", "ward", "wing", "block",
           "building", "gate", "exit", "platform", "bay", "unit", "suite", "lab", "zone",
           "basement", "bed", "door", "office", "lift", "elevator", "pod", "clinic"}


def _key(tok: str) -> str:
    """The word without surrounding punctuation ("fourteen," -> "fourteen"); inner
    punctuation stays, so "014-190" or "C2.15" is not a plain number."""
    return tok.lower().strip(",.!?;:'\"()")


def _is_num(k: str) -> bool:
    return k in WORDS or k in SCALES or k.isdigit()


def _group_digits(words: list[str]) -> str:
    """Number words (no separators) -> digit string, pieces read one after another."""
    pieces: list[str] = []
    comp = None           # a value being built with hundred / thousand
    room = 0              # largest value that can still be added to comp
    last_add = 0          # what was last added to comp ("three" in "two thousand three hundred")
    open_tens = False     # last piece is "twenty".."ninety": a unit may complete it

    def flush():
        nonlocal comp
        if comp is not None:
            pieces.append(str(comp))
            comp = None

    for w in words:
        if w == "and":
            continue
        if w.isdigit():
            flush()
            pieces.append(w)
            open_tens = False
            continue
        if w in SCALES:
            s = SCALES[w]
            if s == 100 and comp is not None and last_add and comp % 1000 == last_add:
                comp += last_add * 99          # "two thousand three hundred"
            elif comp is not None and s == 1000:
                comp *= 1000
            elif pieces and pieces[-1].isdigit():
                comp = int(pieces.pop()) * s
            else:
                comp = s                       # "hundred" alone: "a hundred"
            room, last_add, open_tens = s - 1, 0, False
            continue
        v = WORDS[w]
        if comp is not None and v <= room and (w not in UNITS or v > 0 or room >= 9):
            comp += v
            last_add = v
            room = 9 if (w in TENS and room >= 99) else 0
            continue
        flush()
        if open_tens and w in UNITS and v > 0:
            pieces[-1] = str(int(pieces[-1]) + v)
            open_tens = False
            continue
        pieces.append(str(v))
        open_tens = w in TENS
    flush()
    return "".join(pieces)


def spoken_to_digits(text: str, whole_is_number: bool = True) -> str:
    """Replace spoken numbers in `text` with digits (see the module doc). With
    `whole_is_number`, a reply that is only one number word ("fourteen") is converted too."""
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b", r"\1\2", str(text))
    text = re.sub(r"\ba (hundred|thousand)\b", r"one \1", text, flags=re.I)   # "a hundred"
    toks: list[str] = []
    for tok in text.split():
        parts = tok.split("-")
        if len(parts) > 1 and all(_key(p) in WORDS for p in parts):
            toks.extend(parts)                 # "twenty-eighty"
        else:
            toks.append(tok)
    keys = [_key(t) for t in toks]
    out: list[str] = []
    i = 0
    while i < len(toks):
        k = keys[i]
        starts = (_is_num(k) and k not in ("oh", "o")) or (
            k in ("oh", "o") and i + 1 < len(toks) and _is_num(keys[i + 1]))
        if not starts:
            out.append(toks[i])
            i += 1
            continue
        j, run = i, []                         # the run of number words (and seps / "and")
        while j < len(toks):
            kj = keys[j]
            nxt = keys[j + 1] if j + 1 < len(toks) else ""
            if _is_num(kj) or (kj in ("oh", "o") and run):
                run.append(kj)
            elif kj in SEPS and run and _is_num(nxt):
                run.append(kj)
            elif kj == "and" and run and run[-1] in SCALES and _is_num(nxt):
                run.append(kj)
            else:
                break
            j += 1
            if re.search(r"[,.!?;:]$", toks[j - 1]):
                break                          # "two, three" are two answers
        words_only = [w for w in run if not w.isdigit()]
        before = keys[i - 1] if i else ""
        lone = len(run) == 1 and words_only
        if lone and before not in CONTEXT and not (whole_is_number and len(toks) == 1):
            out.append(toks[i])                # "the one on the left"
            i += 1
            continue
        groups, seps, cur = [], [], []
        for w in run:
            if w in SEPS:
                groups.append(cur)
                seps.append(SEPS[w])
                cur = []
            else:
                cur.append(w)
        groups.append(cur)
        s = _group_digits(groups[0]) + "".join(sp + _group_digits(g)
                                               for sp, g in zip(seps, groups[1:]))
        tail = re.search(r"[,.!?;:]+$", toks[j - 1])
        out.append(s + (tail.group(0) if tail else ""))
        i = j
    t = " ".join(out)
    # A letter said before the number: "room A 140" -> "room A140", "C 2.15" -> "C2.15".
    t = re.sub(r"(^|\b(?:" + "|".join(sorted(CONTEXT)) + r")\s+)([A-Za-z])\s+(?=\d)",
               lambda m: m.group(1) + m.group(2).upper(), t, flags=re.I)
    t = re.sub(r"\b([B-HJ-Z])\s+(?=\d)", r"\1", t)   # capital letter (not "I" / "A") elsewhere
    # ...or after it, at the end: "120 B" -> "120B".
    t = re.sub(r"\b(\d+)\s+([A-Z])(?=[\s,.!?]*$)", r"\1\2", t)
    return t
