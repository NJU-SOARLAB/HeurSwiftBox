"""Create a portable single translation unit for the native C API.
The matching SBX file is counted separately. All inference code is present,
excluding the standard C/C++ headers and platform libraries.
"""

from pathlib import Path
import argparse, re, subprocess
from collections import Counter
from dictionary import encode, fmt, symbols

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[a-zA-Z_]\w*|(?:0x[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?(?:[pP][-+]?\d+)?|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)[fFlLuU]*|\S)"""
)

# Preserve every multi-character punctuator when replacing token sequences.
CPP = re.compile(
    TOKEN.pattern[:-3]
    + r"\.\.\.|->\*|<<=|>>=|::|\+\+|--|->|\.\*|&&|\|\||<<|>>|[+*/%&|^=!<>-]=|\S)"
)


def reuse_locals(tokens, kept):
    """Give unrelated local variables in separate function bodies shared names."""
    # Only the freestanding, preprocessed C++ subset emitted here is handled.
    # Never rename members, identifiers also seen outside functions, or names
    # used for calls. Each particular function keeps distinct names throughout.
    pairs = {}
    for left, right in [("(", ")"), ("{", "}")]:
        stack = []
        for i, token in enumerate(tokens):
            if token == left:
                stack.append(i)
            if token == right:
                start = stack.pop()
                pairs[start], pairs[i] = i, start
        assert not stack
    local = [False] * len(tokens)
    functions = []
    for i, token in enumerate(tokens):
        if token != "{" or local[i]:
            continue
        prev = i - 1 - (tokens[i - 1] == "const")
        if tokens[prev] != ")":
            continue
        start = pairs[prev]
        name = tokens[start - 1]
        if not name.isidentifier() or name in (
            "if",
            "for",
            "while",
            "switch",
            "catch",
            "constexpr",
        ):
            continue
        end = pairs[i] + 1
        local[start:end] = [True] * (end - start)
        functions.append((start, end))

    forbidden = set(kept)
    for i, token in enumerate(tokens):
        if (
            not local[i]
            or token.startswith(("sb_", "SB_", "__"))
            or tokens[i - 1] in (".", "->", "::")
            or tokens[i + 1 : i + 2] in (["::"], ["("])
        ):
            forbidden.add(token)
    types = set(
        (
            "float double int bool char unsigned size_t uint8_t uint16_t uint32_t int32_t "
            "auto byte const Window Rect sb_box sb_options sb_detector View Candidate Edge T"
        ).split()
    )
    assert not any(token.startswith("localname") for token in tokens)
    result, inverse = list(tokens), {}
    for first, end in functions:
        counts = Counter(
            t for t in tokens[first:end] if t.isidentifier() and t not in forbidden
        )
        aliases = {}
        for name, _ in counts.most_common():
            i = tokens.index(name, first, end) - 1
            while tokens[i] in ("*", "&", "&&"):
                i -= 1
            # A declaration can be the next item in a comma-separated list.
            if tokens[i] in types or tokens[i] == ",":
                aliases[name] = "localname" + str(len(aliases))
        for i in range(first, end):
            if tokens[i] in aliases:
                result[i] = aliases[tokens[i]]
                inverse[i] = result[i], tokens[i]
    return result, inverse


def encode_loops(tokens):
    """Share counted-loop headers without moving the bound or changing ++."""
    text = fmt(tokens)
    assert "loopA" not in text and "loopB" not in text
    # Restrict arguments to simple identifiers, indices and arithmetic.
    # Keep each invocation atomic until the dictionary has been emitted.
    # Otherwise a macro could consume a comma or closing parenthesis.
    pattern = re.compile(r"for\(int (\w+)=0;\1<([\w.*/\[\]]+);(\1\+\+|\+\+\1)\)")
    stream, end = [], 0
    for match in pattern.finditer(text):
        stream.extend(CPP.findall(text[end : match.start()]))
        variable, bound, step = match.groups()
        name = "loopB" if step.startswith("++") else "loopA"
        stream.append(f"{name}({variable},{bound})")
        end = match.end()
    stream.extend(CPP.findall(text[end:]))
    return (
        "#define loopA(i,j)for(int i=0;i<j;i++)\n"
        "#define loopB(i,j)for(int i=0;i<j;++i)\n"
        + encode(stream, window=22, delta=1.9, limit=12, margin=2, minimum=2)
    )


def remove_costly_definitions(payload):
    """Inline dictionary entries that cost more bytes than their actual uses.

    Later macros sometimes absorb enough uses to erase a phrase's initial
    saving. Walk back through the emitted definitions after renaming. The
    existing preprocessing check validates every expansion in the result.
    """
    rows = payload.splitlines()
    for i in reversed(range(len(rows))):
        definition = re.match(r"^#define (\w+) (.+)$", rows[i])
        if not definition:
            continue
        name, body = definition.groups()
        expansion = CPP.findall(body)
        edits = {}
        saving = len(rows[i]) + 1
        for j in range(i + 1, len(rows)):
            row = rows[j]
            if name not in row:
                continue
            header = re.match(r"^#define \w+(?:\(\w+,\w+\)| )", row)
            start = header.end() if header else 0
            tokens = CPP.findall(row[start:])
            if name not in tokens:
                continue
            replaced = [
                item for t in tokens for item in (expansion if t == name else (t,))
            ]
            edits[j] = row[:start] + fmt(replaced)
            saving += len(row) - len(edits[j])
        if saving > 0:
            rows[i] = ""
            for j, replacement in edits.items():
                rows[j] = replacement
    return "\n".join(row for row in rows if row) + "\n"


def build(coco=False):
    headers = set()
    seen = set()

    def expand(p):
        if p in seen:
            return ""
        seen.add(p)
        text = p.read_text()

        def inc(match):
            name = match[1]
            if name.startswith("<"):
                if name not in ("<immintrin.h>", "<wasm_simd128.h>", "<chrono>"):
                    headers.add(name)
                return ""
            name = name.strip('"')
            return expand(ROOT / ("include" if name == "swiftbox.h" else "src") / name)

        return (
            re.sub(
                r'(?m)^#include\s+([<"][^>"]+[>"])',
                inc,
                text.replace("#pragma once", ""),
            )
            + "\n"
        )

    raw = expand(ROOT / "src/core.cpp")
    # In a single translation unit the entry points are already defined in
    # dependency order. Keep the public types and move the export attribute
    # onto each definition, saving one copy of every C function signature.
    exports = set()

    def prototype(match):
        exports.add(match[1])
        return ""

    raw = re.sub(r"(?m)^SB_API [^;{}]*?\b(sb_\w+)\([^;{}]*;", prototype, raw)
    assert exports and "sb_detect" in exports
    for name in sorted(exports):
        raw, count = re.subn(rf"(?m)^([\w *]+?\b{name}\()", r"SB_API \1", raw)
        assert count == 1, name
    # Header boundaries need no closing and reopening of the same namespace.
    raw = re.sub(r"(?m)^\} // namespace sb\s*^namespace sb \{", "", raw)
    command = ["c++", "-std=c++17", "-E", "-P", "-x", "c++", "-DSB_PORTABLE=1"]
    if coco:
        command.append("-DSB_COCO80=1")
    bare = subprocess.run(
        [*command, "-"], input=raw, text=True, capture_output=True, check=True
    ).stdout
    prefix = "".join("#include" + h + "\n" for h in sorted(headers))

    # Remove whitespace between tokens unless joining would change their meaning.
    def gap(m):
        l, r = bare[m.start() - 1 : m.start()], bare[m.end() : m.end() + 1]
        if not l or not r:
            return ""
        if (
            (l.isalnum() or l in '_."')
            and (r.isalnum() or r in '_."')
            or l + r
            in (
                "++",
                "--",
                "&&",
                "||",
                "//",
                "/*",
                ">>",
                "<<",
                "+=",
                "-=",
                "*=",
                "/=",
                ">=",
                "<=",
                "==",
                "!=",
                "<:",
                ":>",
                "<%",
                "%>",
                "->",
                "::",
                ".*",
                "&=",
                "|=",
                "^=",
                "%=",
            )
        ):
            return " "
        return ""

    # Preserve quoted text and preprocessor-generated string literals verbatim.
    s = re.sub(
        r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\s+)""",
        lambda m: gap(m) if m[0].isspace() else m[0],
        bare,
    )
    # Portable private symbols have no externally visible names or effects.
    # Rename only project identifiers. Keep all sb_* entry points and labels.
    # Reserve C++ keywords, external member names and public ABI fields.
    # First make every private project name at most two letters. After
    # dictionary substitution, give the one-letter names to the most
    # frequent remaining tokens, including macro invocations.
    avoid = set(TOKEN.findall(s))
    avoid.update(
        {
            "or",
            "if",
            "do",
            "xor",
            "and",
            "not",
            "int",
            "std",
            "new",
            "for",
            "asm",
            "try",
            "bit",
            "PI",
            "is",
            "in",
        }
    )
    aliases = (name for name in symbols(avoid) if len(name) == 2)
    kept = set(
        (
            "int float std const return for auto max void min false struct abs resize bool constexpr inline "
            "unsigned end continue sqrt begin else true break static class size_t char namespace "
            "__attribute__ visibility copy_n template operator push_back fill_n sizeof array memcpy "
            "assign nullptr typedef enum using floor int8_t int64_t uint32_t uint16_t add emplace_back "
            "while reserve case extern default exp set alignas accumulate static_assert clamp try catch "
            "partial_sort sort nth_element vector reverse fill iota back this pair erase unique copysign "
            "numeric_limits is_iec559 memcmp static_cast empty unique_ptr new release delete switch SIZE_MAX "
            "size data clear front first second swap score label stride format nms candidates density passes threshold"
        ).split()
    )
    scoped, local_names = reuse_locals(CPP.findall(s), kept)
    stream = iter(scoped)
    s = CPP.sub(lambda _: next(stream), s)
    names = Counter(t for t in TOKEN.findall(s) if t.isidentifier() and len(t) > 2)
    short = {
        t: next(aliases)
        for t, n in names.most_common()
        if t not in kept and not t.startswith(("sb_", "SB_", "__"))
    }
    s = TOKEN.sub(lambda m: short.get(m[0], m[0]), s)
    tokens = CPP.findall(s)
    payload = encode_loops(tokens)
    private = set(short.values()) | {x for x in tokens if x.isalpha() and len(x) == 1}
    macro = set(re.findall(r"(?m)^#define (\w+)", payload))
    before = CPP.findall(payload)
    counts = Counter(x for x in before if x in private or x in macro)
    before_reserved = set(tokens) - private
    after = symbols(
        before_reserved | {"tm", "va", "is", "in", "or", "eq", "no", "if", "do"}
    )
    rename = {x: next(after) for x, _ in counts.most_common()}
    payload = TOKEN.sub(lambda m: rename.get(m[0], m[0]), payload)
    payload = remove_costly_definitions(payload)
    tokens = [rename.get(x, x) for x in tokens]
    # Headers are separate. The preprocessor must recover the same token
    # sequence, including class names in the label strings and ABI symbols.
    expanded = subprocess.run(
        ["c++", "-std=c++17", "-E", "-P", "-x", "c++", "-"],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    assert CPP.findall(expanded) == tokens, "token dictionary did not round-trip"
    restore = {rename.get(v, v): k for k, v in short.items()}
    restore.update({rename[v]: v for v in private if len(v) == 1 and v in rename})
    plain = [restore.get(v, v) for v in tokens]
    for index, (alias, name) in local_names.items():
        assert plain[index] == alias
        plain[index] = name
    assert plain == CPP.findall(bare), "renaming did not round-trip"
    return (prefix + payload).encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=ROOT / "portable")
    cfg = p.parse_args()
    cfg.dir.mkdir(exist_ok=True, parents=True)
    for name, extra in [("swiftbox.cpp", False), ("swiftbox80.cpp", True)]:
        data = build(extra)
        (cfg.dir / name).write_bytes(data)
        print(name, len(data), "B")
