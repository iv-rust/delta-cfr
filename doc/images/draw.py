"""Draws the PNG diagrams in this folder: python3 draw.py. Uses sips, which comes with macOS.

The strength chart rates ../results/checkers.tsv with the checkers example.
"""

import re
import subprocess
import tempfile
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
INK, MUTED, HAIR, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
WASH = {BLUE: "#eaf3fd", ORANGE: "#fef0e8", AQUA: "#e5f8f4", AXIS: "#f7f7f7"}


class Figure:
    def __init__(self, name, title, subtitle, width, height):
        self.name, self.width, self.height = name, width, height
        self.parts = []
        self.text(48, 58, title, 28, weight=700)
        self.text(48, 88, subtitle, 16, MUTED)

    def text(self, x, y, text, size=15, color=INK, anchor="start", weight=400):
        for i, line in enumerate(text.split("\n")):
            self.parts.append(
                f'<text x="{x}" y="{y + i * size * 1.4:.1f}" font-size="{size}" fill="{color}" '
                f'text-anchor="{anchor}" font-weight="{weight}">{escape(line)}</text>'
            )

    def box(self, x, y, w, h, title, body="", color=AXIS, center=False):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{WASH[color]}" '
            f'stroke="{color}" stroke-width="1.5"/>'
        )
        at, anchor = (x + w / 2, "middle") if center else (x + 16, "start")
        top = y + 28 if body or not center else y + h / 2 + 6
        self.text(at, top, title, 16, anchor=anchor, weight=600)
        if body:
            self.text(at, top + 24, body, 14, MUTED, anchor)

    def arrow(self, *points, color=MUTED, dashed=False, label="", at=None, anchor="middle"):
        path = "M" + " L".join(f"{x},{y}" for x, y in points)
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        self.parts.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round"{dash}/>'
        )
        # sips does not draw SVG markers, so the arrowhead is its own shape
        (x0, y0), (x, y) = points[-2:]
        dx, dy = (x > x0) - (x < x0), (y > y0) - (y < y0)
        corners = [(x + 2 * dx, y + 2 * dy), (x - 10 * dx - 5 * dy, y - 10 * dy - 5 * dx),
                   (x - 10 * dx + 5 * dy, y - 10 * dy + 5 * dx)]
        shape = " ".join(f"{a},{b}" for a, b in corners)
        self.parts.append(f'<polygon points="{shape}" fill="{color}"/>')
        if label:
            self.text(*at, label, 14, MUTED, anchor)

    def line(self, x1, y1, x2, y2, color=HAIR, width=1, dash=""):
        self.parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def dot(self, x, y, color, r=6):
        self.parts.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="#fff" stroke-width="2"/>'
        )

    def save(self):
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * self.width}" height="{2 * self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" '
            'font-family="Helvetica Neue, Arial, sans-serif">'
            f'<rect width="{self.width}" height="{self.height}" fill="#fff"/>'
            f'{"".join(self.parts)}</svg>'
        )
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "figure.svg"
            source.write_text(svg)
            target = str(HERE / f"{self.name}.png")
            subprocess.run(["sips", "-s", "format", "png", source, "--out", target], check=True, capture_output=True)


def network():
    f = Figure("network", "The network: one body, two answers",
               "Sizes are for the checkers example (128 wide, 4 blocks). Every size is an option.", 1600, 800)
    f.text(48, 146, "INPUT: WHAT THE ENCODER WRITES", 13, MUTED, weight=600)
    f.box(48, 160, 330, 84, "Table 0: the cluster", "pieces left on the board, 25 rows", ORANGE)
    f.box(48, 260, 330, 84, "Table 1: pieces", "kind x square, 128 rows, one per piece", BLUE)
    f.box(48, 360, 330, 84, "Table 2: jumping piece", "32 rows, only during a multiple jump", BLUE)
    f.box(48, 460, 330, 84, "5 numbers x U", "piece counts and turns without progress", BLUE)
    f.box(470, 290, 130, 124, "Add up", "x, which has\n128 values", center=True)
    for y in (202, 302, 402, 502):
        f.arrow((378, y), (424, y), (424, 352), (468, 352))
    f.text(672, 142, "BODY: SHARED BY BOTH ANSWERS", 13, MUTED, weight=600)
    f.box(672, 210, 250, 284, "Blocks 1 to 3", "multiply up to 256, add bias\nbend (ReLU)\nmultiply down to 128, add bias\nadd to x", BLUE)
    f.arrow((600, 352), (670, 352))
    f.arrow((636, 352), (636, 186), (946, 186), (946, 348), dashed=True, label="skip connection: each block adds to x", at=(791, 178))
    f.box(972, 210, 250, 284, "Block 4", "multiply up to 256, add bias\nbend (ReLU)\n\n\n\n\nmultiply down, add to x", BLUE)
    f.box(988, 318, 218, 88, "x multiplier row", "256 values, picked by\nthe cluster", ORANGE)
    f.arrow((922, 352), (970, 352))
    f.arrow((345, 160), (345, 118), (1097, 118), (1097, 206), color=ORANGE)
    f.text(1112, 142, "the same cluster also scales block 4", 14, MUTED)
    f.box(1290, 222, 262, 112, "Value", "tanh, from -1 to 1\nwho is winning, and how soon", AQUA)
    f.box(1290, 370, 262, 112, "Moves", "softmax over the legal moves\n128 slots: square x direction", AQUA)
    f.arrow((1222, 352), (1256, 352), (1256, 278), (1288, 278))
    f.arrow((1222, 352), (1256, 352), (1256, 426), (1288, 426))
    f.line(48, 590, 1552, 590)
    notes = [
        ("Why tables", "Most inputs are yes or no, such as\n\"a king on square 14\". A table row is\nread directly instead of multiplied."),
        ("Why the multiplier", "The opening and the endgame need\ndifferent play. The cluster turns parts of\nthe last block up or down."),
        ("Why one network", "Judging a position and choosing a move\nneed the same knowledge. Sharing the\nbody learns it once."),
        ("Always the mover's side", "The board is turned around every turn,\nso both players use the same weights\nand each game teaches both sides."),
    ]
    for i, (title, body) in enumerate(notes):
        f.text(48 + i * 384, 630, title, 16, weight=600)
        f.text(48 + i * 384, 658, body, 14, MUTED)
    return f


def self_play():
    f = Figure("self-play", "Self-play: how it learns without examples",
               "Search plays better than the network alone, so the network copies the search, which makes the next search better.", 1600, 820)
    f.text(48, 142, "THE LOOP", 13, MUTED, weight=600)
    f.box(48, 160, 330, 126, "1  Play", "1,000 games at once on all cores\nrandom first moves, for variety\nsearch picks every move", BLUE)
    f.box(438, 160, 330, 126, "2  Remember", "position, search's move shares,\nand the final result\nkeeps the newest 1,000,000", BLUE)
    f.box(828, 160, 330, 126, "3  Learn", "300 batches of 1,024 positions\nvalue copies the result\nmoves copy the search", BLUE)
    f.box(1218, 160, 334, 126, "4  Replace", "the new network plays next\nno test match in between", BLUE)
    for x in (378, 768, 1158):
        f.arrow((x, 223), (x + 58, 223))
    f.arrow((1385, 286), (1385, 336), (213, 336), (213, 290))
    f.text(799, 326, "repeat", 14, MUTED, "middle")
    f.line(48, 400, 1552, 400)
    f.text(48, 440, "INSIDE STEP 1: SEARCHING FOR ONE MOVE (THE FIRST THREE BOXES RUN 200 TIMES)", 13, MUTED, weight=600)
    f.box(48, 460, 330, 126, "Walk down", "from the current position, follow the\nbest mix of good results so far and\nmoves the network likes", AQUA)
    f.box(438, 460, 330, 126, "Ask the network", "at the first new position: who is\nwinning, and which moves to try?\n50 positions per batch", AQUA)
    f.box(828, 460, 330, 126, "Send the value back up", "every move on the path is updated\neach step up shrinks it by 1%,\nso a sooner win counts more", AQUA)
    f.box(1218, 460, 334, 126, "Play", "the most visited move is played\nthe useful part of the tree is kept\nfor the next move", AQUA)
    for x in (378, 768, 1158):
        f.arrow((x, 523), (x + 58, 523))
    f.text(48, 640, "WHAT THE NETWORK DOES NOT HAVE TO GUESS", 13, MUTED, weight=600)
    notes = [
        ("Finished games", "The real result is used, never the\nnetwork's opinion."),
        ("Proven positions", "When the end of a line is certain, that\ncertainty moves up the tree. A proven\nwin is always played."),
        ("Repeated positions", "Counted as a draw. Before this rule, it\nshuffled until won games were drawn."),
        ("Forced moves", "With one legal move, it plays at once\nand spends no search on it."),
    ]
    for i, (title, body) in enumerate(notes):
        f.text(48 + i * 384, 676, title, 16, weight=600)
        f.text(48 + i * 384, 704, body, 14, MUTED)
    return f


def capabilities():
    f = Figure("capabilities", "What delta-cfr can do",
               "Orange is what you write for a new game. Everything else is included.", 1600, 900)
    rows = [(142, "GAME"), (302, "SOLVER"), (492, "MODEL"), (642, "BACKEND")]
    for y, name in rows:
        f.text(48, y, name, 13, MUTED, weight=600)
    f.box(48, 160, 736, 80, "Rules and encoder", "traits Game, Hidden, Encoder: legal moves, results, network input", ORANGE)
    f.box(808, 160, 744, 80, "Included games", "Kuhn and Leduc poker (hidden cards), checkers and Connect Four (everything visible)", AXIS)
    f.box(48, 320, 356, 100, "Cfr", "exact answers for small games\nthe reference for the others", BLUE)
    f.box(428, 320, 356, 100, "DeepCfr", "hidden cards, too many positions\nfor a table; optional depth limit", BLUE)
    f.box(808, 320, 356, 100, "SelfPlay + SearchPlayer", "everything visible\nlearns alone, searches when playing", BLUE)
    f.box(1188, 320, 364, 100, "DepthLimited", "cuts a big game to a few moves\nwith your value at the edge", BLUE)
    f.box(48, 510, 1504, 80, "GameModel: train, predict, save, load",
          "4 activations, 3 outputs, 3 optimizers; tables, delta numbers and multiplier can each be switched off to compare designs", BLUE)
    f.box(48, 660, 736, 80, "backend-cpu   (feature cpu, on by default)", "all cores; Accelerate on macOS, portable loops elsewhere; the reference for tests", BLUE)
    f.box(808, 660, 744, 80, "backend-gpu   (feature gpu)", "wgpu compute shaders; tested on Apple Metal; tests compare its training with the CPU", BLUE)
    for x in (226, 606, 986):
        f.arrow((x, 240), (x, 318))
    for x in (606, 986):
        f.arrow((x, 420), (x, 508))
    f.arrow((416, 590), (416, 658))
    f.arrow((1180, 590), (1180, 658))
    f.line(48, 790, 1552, 790)
    f.text(48, 824, "WAYS TO MEASURE PROGRESS", 13, MUTED, weight=600)
    for i, (name, body) in enumerate([
        ("Exploitability", "distance from perfect play"), ("FaceOff", "result against an opponent"),
        ("Goals", "how often a goal is reached"), ("Subgames", "mistakes in the next moves"),
        ("elo", "ratings with a 95% range"),
    ]):
        f.text(48 + i * 306, 852, name, 16, weight=600)
        f.text(48 + i * 306, 876, body, 14, MUTED)
    return f


def ratings():
    command = ["cargo", "run", "--release", "--quiet", "--example", "checkers", "rate", "doc/results/checkers.tsv"]
    output = subprocess.run(command, cwd=HERE.parent.parent, check=True, capture_output=True, text=True).stdout
    rows = re.findall(r"^(\S+) +(-?\d+)  \[(-?\d+), (-?\d+)\]$", output, re.M)
    return [(name, int(rating), int(low), int(high)) for name, rating, low, high in rows]


def label(name):
    kind, *setting = re.split(r"-(?=[a-z]\d)|-(?=\d)", name)
    kind = {"simple": "Simple Checkers", "guinn": "GuiNN Checkers"}.get(kind, "This project")
    words = {"d": "depth {}", "t": "{} ms a move", "s": "{} simulations", "i": "iteration {}"}
    return ", ".join([kind] + [words[part[0]].format(part[1:]) for part in setting])


def strength():
    rows = ratings()
    chance = next(row[1] for row in rows if row[0] == "random")
    rows = [row for row in rows if row[0] != "random"]
    f = Figure("strength", "Checkers strength against other programs",
               f"Elo with a 95% range. Simple Checkers at depth 1 is 0, and random play is {chance}. These are not human ratings.",
               1600, 190 + 38 * len(rows))
    f.dot(1200, 53, BLUE)
    f.text(1214, 58, "this project", 14, MUTED)
    f.dot(1340, 53, MUTED)
    f.text(1354, 58, "other programs", 14, MUTED)
    step = 100
    low = min(row[2] for row in rows) // step * step
    high = -(-max(row[3] for row in rows) // step) * step
    x = lambda elo: 400 + (elo - low) / (high - low) * 1060
    bottom = 130 + 38 * len(rows)
    for tick in range(low, high + 1, step):
        f.line(x(tick), 118, x(tick), bottom, AXIS if tick == 0 else HAIR)
        f.text(x(tick), bottom + 24, str(tick), 14, MUTED, "middle")
    for i, (name, rating, bad, good) in enumerate(rows):
        y, color = 142 + 38 * i, BLUE if name.startswith("net") else MUTED
        f.text(376, y + 5, label(name), 15, INK, "end", 600 if color == BLUE else 400)
        f.line(x(bad), y, x(good), y, color, 2)
        f.dot(x(rating), y, color, 7)
        f.text(x(good) + 12, y + 5, str(rating), 14, MUTED)
    return f


FIGURES = [network, self_play, capabilities, strength]

if __name__ == "__main__":
    for figure in FIGURES:
        figure().save()
