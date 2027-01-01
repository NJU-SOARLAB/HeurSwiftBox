"""Compile-time token dictionary for byte-counted C++ release sources."""

from collections import Counter
from functools import lru_cache
from itertools import product
from string import ascii_letters


@lru_cache(None)
def space(l, r):
    if not l or not r:
        return ""
    both = lambda x: x.isalnum() or x in "_'\""
    return (
        " "
        if (both(l) and both(r))
        or (l == "." and r.isdigit())
        or (r == "." and l.isdigit())
        or l + r
        in (
            "++",
            "--",
            "&&",
            "||",
            "//",
            "/*",
            "<<",
            ">>",
            "+=",
            "-=",
            "*=",
            "/=",
            "%=",
            "&=",
            "|=",
            "^=",
            "==",
            "!=",
            "<=",
            ">=",
            "<:",
            ":>",
            "<%",
            "%>",
            "->",
            "::",
            ".*",
            "##",
        )
        else ""
    )


def fmt(a):
    if not a:
        return ""
    return a[0] + "".join(space(x[-1], y[0]) + y for x, y in zip(a, a[1:]))


def symbols(taken):
    for n in range(1, 4):
        for letters in product(ascii_letters, repeat=n):
            k = "".join(letters)
            if k not in taken and k not in (
                "I",
                "E",
                "F",
                "PI",
                "ok",
                "do",
                "if",
                "or",
                "and",
                "not",
                "xor",
            ):
                yield k


def encode(
    tokens, window=22, delta=2.2, limit=24, margin=4, minimum=3, exact_cost=False
):
    # Macros only represent literal token sequences. Declarations and C ABI
    # names reappear verbatim after preprocessing. Count every definition.
    syms = symbols(set(tokens))
    text = list(tokens)
    conf = []
    key = next(syms)
    for phase in range(70):
        freq = Counter()
        for j in range(1, window + 1):
            freq.update(zip(*(text[i:] for i in range(j))))
        initial = phase == 0
        picks = []
        for phrase, c in freq.items():
            if c < minimum:
                continue
            raw = fmt(phrase)
            save = c * (len(raw) - delta) - len(raw) - 12
            if save > 0 or initial and len(raw) > 2 and c > 24:
                picks.append((save, phrase))
        picks.sort(reverse=True)
        got = 0
        indices = {}
        for j, t in enumerate(text):
            indices.setdefault(t, []).append(j)
        for _, phrase in picks:
            ends = 0
            places = []
            n = len(phrase)
            for i in indices.get(phrase[0], ()):
                if i >= ends and tuple(text[i : i + n]) == phrase:
                    places.append(i)
                    ends = i + n
            if len(places) < minimum:
                continue
            raw = fmt(phrase)
            digest = 0
            for i in places:
                left = text[i - 1] if i > 0 else ""
                right = text[i + n] if i + n < len(text) else ""
                first = left[-1:]
                last = right[:1]
                digest += (
                    len(raw)
                    + len(space(first, raw[0]))
                    + len(space(raw[-1], last))
                    - len(space(first, "Z"))
                    - len(space("Z", last))
                )
            # The C++ emitter reallocates names after encoding. A small C
            # program keeps the original keys, usually one byte each.
            width = len(key) if exact_cost else 2
            if digest - width * len(places) - 10 - width - len(raw) < margin and not (
                initial and len(conf) < 8 and digest - len(places) > 12 + len(raw)
            ):
                continue
            line = "#define " + key + " " + raw + "\n"
            conf.append(line)
            got += 1
            for i in places:
                text[i : i + n] = [key] + [""] * (n - 1)
            key = next(syms)
            if got >= limit:
                break
        text = [t for t in text if t]
        if got == 0:
            break
    stream = fmt(text)
    return "".join(conf) + stream + "\n"
