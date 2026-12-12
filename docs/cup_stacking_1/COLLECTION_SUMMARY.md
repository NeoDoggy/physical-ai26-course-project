# cup_stacking_1: collection summary

Task: `HCIS-CupStacking-SingleArm-v0`, pick up the blue cup and place it on the pink cup.
Collected with the scripted state machine, 4 parallel envs, recorded with `--use_lerobot_recorder`.
Only successful episodes are saved. `episode_table.csv` lists every episode with its cells.

## Cells

Each factor's box is split into a 3x3 grid (the same boxes as evaluation and `my_specs/*.ttl`):

- Blue cup start: x 8.80-9.00 (left/mid/right), y 6.38-6.58 (front/middle/back, back = near the wall)
- Pink cup start: x 9.00-9.20, y 6.38-6.58
- Light (`rect_light`): intensity 2500-8000 (dim/mid/bright), colour temperature 3000-6500 K (warm/neutral/cool)

Specs need at least 2 episodes per cell and at least 10 per wording form (name / colour).

## Counts

Total: **68 episodes**. `check_dataset.py`: 0 BAD episodes, 0 short cells. `store.py verify`: coverage spec met.

Blue cup start

| | left | mid | right |
|---|---|---|---|
| **back** | 6 | 6 | 6 |
| **middle** | 4 | 9 | 7 |
| **front** | 7 | 13 | 10 |

Pink cup start

| | left | mid | right |
|---|---|---|---|
| **back** | 8 | 7 | 7 |
| **middle** | 8 | 7 | 7 |
| **front** | 9 | 8 | 7 |

Light (rows: colour temperature, columns: intensity)

| | dim | mid | bright |
|---|---|---|---|
| **cool** | 6 | 9 | 7 |
| **neutral** | 9 | 9 | 7 |
| **warm** | 8 | 6 | 7 |

Wording: color (blue/pink object): 37, name (blue/pink cup): 31


## Runs

| Episodes | Run | Script | Notes |
|---|---|---|---|
| 0-42 | Round 1 | `scripts/datagen/generate.py --num_demos 80` | Random starts; 43 successes from 80 attempts |
| 43-53 | Top-up | `generate.py --resume --num_demos 60` | Random starts; 11 from 20 |
| 54-61 | Targeted fill | `scripts/datagen/generate_fill2.py` | Each reset picks blue, pink and light cells weighted by how far each cell is below 7 |
| 62-64 | Corner fill, fix 1 | `scripts/datagen/generate_fix.py` | Blue cup only in the back-left cell; longer move/approach phases |
| 65-67 | Corner fill, fix 2 | `scripts/datagen/generate_fix2.py` | As fix 1, plus a longer carry phase and gripper opens before lifting away |

## Why the back-left blue cell needed a fix

The state machine moves on fixed timers. From the back-left corner the arm travels farthest, so it was
still catching up when the gripper closed (fingers landed on the rim and pushed the cup), and later the cup
was lowered before it was centred over the pink cup. The original timings gave 0 successes in that cell
over ~50 attempts. `generate_fix.py` / `generate_fix2.py` lengthen those phases (state machine steps
`[240, 140, 30, 100, 180, 40, 110]` instead of `[160, 80, 20, 100, 120, 40, 80]`) and open the gripper in
place before lifting. Episodes 62+ are therefore a little longer than earlier ones.
