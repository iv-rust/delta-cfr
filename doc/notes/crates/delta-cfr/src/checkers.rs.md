# checkers.rs

American checkers. Jumps are forced, men only move and jump forward, and a player with no moves loses. The code is in [checkers.rs](src:crates/delta-cfr/src/checkers.rs).

## Board

The 32 dark squares are stored as bits, four per row, counted **from the mover's side**. The mover's men start on 0 to 11 and always move towards 31.

```
row 7   28 29 30 31   a man is crowned here
row 6   24 25 26 27
row 5   20 21 22 23   the opponent starts on rows 5 to 7
row 4   16 17 18 19
row 3   12 13 14 15
row 2    8  9 10 11
row 1    4  5  6  7
row 0    0  1  2  3   the mover starts on rows 0 to 2
```

Odd rows are shifted one column to the right. `neighbor` handles that by working in 8 x 8 columns.

`pass_turn` swaps the two sides and reverses the bits. Reversing 32 bits maps square `n` to `31 - n`, which is the board turned by 180 degrees. The network therefore always sees the game from the same side, and needs no input for whose turn it is.

> [!INVARIANT]
> `CheckersMove` is also in the mover's view. A move only makes sense together with the state it came from.

## Multiple jumps

Each jump is its own action. After a jump that can continue, `jumping` holds the piece's square, the turn stays with the same player, and only that piece may move. This keeps the move list at 32 squares x 4 directions = 128 slots.

A man that reaches the last row is crowned and its turn ends, even if it could jump again as a king.

## Draws

`quiet` counts turns since the last jump or move by a man. At 80 (40 for each player) the game is a draw. This also guarantees that every game ends, which search and self-play need. 

`repetition_key` packs the board and the mover into one number, so that [search](search.rs.md) and self-play can spot a repeated position and count it as a draw. `turn` itself does not know about repetition, because a state holds no history. A program that plays real games has to count the three repeats itself, as [arena.rs](src:crates/delta-cfr/examples/checkers/arena.rs) does.

The tests compare the number of possible move sequences with the published counts, up to 8 turns.
