"""Edits copies of two Windows checkers engines so that they build elsewhere.

python3 -I port.py <guinn source folder> <simple checkers source folder>
"""

import re
import sys
from pathlib import Path


def edit(path, *changes):
    text = path.read_text(encoding="latin-1")
    for old, new in changes:
        assert old in text, f"{path} has changed: {old!r} not found"
        text = text.replace(old, new)
    path.write_text(text, encoding="latin-1")


def cut(path, start, end):
    text = path.read_text(encoding="latin-1")
    first = text.index(start)
    last = text.index(end, first) if end else len(text)
    path.write_text(text[:first] + text[last:], encoding="latin-1")


def drop_includes(path, *names):
    text = path.read_text(encoding="latin-1")
    for name in names:
        text = re.sub(rf'#include [<"]{re.escape(name)}[>"].*', "", text)
    path.write_text(text, encoding="latin-1")


guinn, simple = map(Path, sys.argv[1:])

# x86 vector code off: the plain loops are used, and the compiler vectorizes them
edit(guinn / "defines.h", ("#define USE_AVX2", "//"), ("#define USE_SSE2", "//"),
     ("aligned_alloc(align, count * sizeof(T))",
      "aligned_alloc(align, (count * sizeof(T) + align - 1) / align * align)"))
simd = guinn / "NeuralNet/mathSimd.h"
cut(simd, "\t// Horizontal sum", "\t// (32-bit) returns the dot-product")
cut(simd, "\tstatic inline float dotProductFloat", "\t// v1 = v1 + v2")
# the plain loop lacks the clamp that both vector versions have, which would change how the engine plays
edit(simd, ("*v2 = (int16_t)(*v1 >> shift);", "*v2 = (int16_t)std::min(std::max(*v1 >> shift, 0), 32767);"))
edit(guinn / "NeuralNet/NeuralNet.cpp", ("template class NeuralNetwork<nnInt_t>;", ""),
     ("T alignas(64) TempValues", "alignas(64) T TempValues"))
with open(guinn / "NeuralNet/NeuralNet.cpp", "a") as file:
    file.write("\ntemplate struct NeuralNetwork<nnInt_t>;\n")
edit(guinn / "moveGen.h", ("if (bb == 0) return 0;", "if (moves == 0) return 0;"),
     ("__builtin_ctzll(bb)", "__builtin_ctzll(moves)"), ("__builtin_clzll(bb)", "__builtin_clzll(moves)"),
     ("__builtin_popcountll(Moves)", "__builtin_popcountll(moves)"))
edit(guinn / "uncompress.h", ("unsigned char (buffer", "(unsigned char)(buffer"), ("register int", "int"))

# no window, registry or thinking thread
for name in ["engine", "openingBook", "search", "transcript", "database", "checkersNN"]:
    drop_includes(guinn / f"{name}.cpp", "conio.h", "resource.h", "registry.h", "learning.h", "guiWindows.h",
                  "checkersGui.h")
cut(guinn / "engine.cpp", "const char* GetNodeCount", "void Engine::NewGame")
cut(guinn / "engine.cpp", "// TODO : convert to std::thread", None)
edit(guinn / "search.cpp",
     ('#include "kr_db.h"', '#include "kr_db.h"\nvoid RunningDisplay(SearchInfo&, const Move&, bool);'))

edit(simple / "simplech.c", ("#define LOG_TIME_MGMT", ""),
     ("#define MAXDEPTH 99", "extern int max_depth;\n#define MAXDEPTH max_depth"))
