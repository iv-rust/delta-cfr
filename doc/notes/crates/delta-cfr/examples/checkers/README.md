# The checkers example

Trains a checkers network, plays it against other programs, and turns the results into ratings.

| File | Job |
|---|---|
| [main.rs](src:crates/delta-cfr/examples/checkers/main.rs) | commands, and the network's shape |
| [train.rs](src:crates/delta-cfr/examples/checkers/train.rs) | self-play settings, saves the weights as it goes |
| [arena.rs](src:crates/delta-cfr/examples/checkers/arena.rs) | matches, the results file, ratings |
| [engine.rs](src:crates/delta-cfr/examples/checkers/engine.rs) | talks to another program |

## How a match works

Every pair of players gets the same openings. There are 216 different positions after three turns, shuffled once with a fixed seed. Each is played twice with the sides swapped.

A game is drawn when a position occurs three times, or after 80 turns without a capture or a man moving.

Each finished pair of games is one line in the results file: `first, second, opening, points`, separated by tabs. Running the same match again skips the lines already there, so a stopped match continues, and asking for more openings adds to it.

> [!WARNING]
> Results are matched by player **name** only. If you change a player's weights or limit, give it a new name, or old and new results will be mixed.

## Talking to an engine

An engine is a program that reads lines and answers on its output:

```seq One turn
participant a as Arena
participant e as Engine
a -> e: new
a -> e: black white kings player limit
e --> a: black white kings
```

- The boards are 32-bit masks in hexadecimal. Bit 0 is player 0's first square, and the numbering never turns around. Inside this project the board does turn around, so `board` converts it.
- `player` is 0 or 1, the side to move.
- `limit` is `d9` for depth 9, or `t1000` for 1000 ms.
- The answer is the board after the **whole** turn, including every jump.

> [!INVARIANT]
> The answer is a board, not a move. `path_to` searches our own legal moves for one that leads to that board. If there is none, the match stops with an error, so a difference in the rules cannot go unnoticed.

## The two engines

[tools/engines](src:tools/engines/build.sh) downloads GuiNN Checkers and Simple Checkers at fixed versions and builds them without their Windows interface.

Changes that matter for strength: GuiNN runs without its opening book, with a 64 MB table and a 4-piece endgame database, and without x86 vector code. It is therefore not at its best. A rating here belongs to this setup, not to the engine as its author ships it.
