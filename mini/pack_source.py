"""Compress repeated C tokens after training and prove preprocessor equivalence."""

from pathlib import Path
import os
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from amalgamate import CPP
from dictionary import encode


def compact(path):
    original = path.read_text(encoding="ascii")
    if original.startswith("#define"):
        return
    original_tokens = CPP.findall(original)
    tokens = original_tokens
    prefix = ""
    if path.stem in ("sweep", "weave") and "__builtin_fabsf" in tokens:
        assert "A" not in tokens
        prefix = "#define A __builtin_fabsf\n"
        tokens = ["A" if t == "__builtin_fabsf" else t for t in tokens]
    margin = -2 if path.stem in ("sweep", "weave") else -4
    candidate = (
        prefix
        + encode(
            tokens,
            window=12,
            delta=1.15,
            limit=2,
            margin=margin,
            minimum=2,
            exact_cost=True,
        ).rstrip()
    )
    if len(candidate) >= len(original):
        return
    expanded = subprocess.run(
        [os.getenv("CC", "cc"), "-xc", "-std=c11", "-E", "-P", "-"],
        input=candidate,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    if CPP.findall(expanded) != original_tokens:
        raise ValueError(f"Token stream changed for {path.name}")
    path.write_bytes(candidate.encode("ascii"))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for key in ("grain", "fold", "trit", "lite", "sweep", "weave"):
        path = folder / f"{key}.c"
        if path.is_file():
            compact(path)
