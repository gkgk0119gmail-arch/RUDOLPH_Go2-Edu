# Low-level walker v8: stairs and ramps (simulation only, 2026-12-18/19)

Nothing here has been on the robot. Tables: `sim/results/hipan_low/v8/summary.txt` (`sim/scripts/summarize_v8.py`), raw json beside it
and in `sim/results/hipan_low/stairs/`. Student tests: fixed 20 ms control delay, simulated weak RL foot sensor, ~96 robots per case.

| Model | What it is | Use |
|---|---|---|
| `v8dc` | blind, same C++ interface as v7c; `deploy/weights/hipan_low_student_v8dc.bin` | candidate for the robot: ramps, descents, steps up to 0.10 m |
| `v8c` | blind, distilled before the delay fix; bins exported | better speed / turn tracking than v8dc, weaker on stairs and ramps |
| `v8dp` | also reads a local height map; `sim/weights/go2_hipan_low_student_v8dp.pt` | climbing stairs; needs a new node input, not exported |

Teacher chain: v7 -> V8 (stairs + ramps) -> V8b (velocity x2, wider height kernel on courses) -> V8d (0-40 ms control delay).
* V8b was meant to speed up descents and did not; it did remove most descent falls.
* V8d: with 20 ms delay teacher v8b climbed 0.18 m risers 48 % (90 % without); v8d 84 %. It descends even slower.

## Commands the planner must give
* Stairs: body height 0.34 m, roll 0. Climb at 0.5 m/s. Descend at 0.8 m/s: the walker creeps down at 0.1-0.25 m/s and at a
  0.5 m/s command v8d / v8dp hardly progress on risers >= 0.14 m.
* Approach head-on. Only straight walking from the centre of a flight was tested.

## Height-map input of v8dp (`sim/go2_lab/local_map.py`)
288 floats = 144 heights + 144 validity flags. Grid in the robot's yaw frame, gravity aligned: x -0.5..1.0 m (16), y -0.4..0.4 m (9),
0.1 m cells, flattened [y, x] (x fastest). Height = ground z - base z [m], clipped to +-1; unknown cell = height 0, flag 0.
10 Hz. Trained with errors: xy +-4 cm, yaw +-3 deg, height bias +-3 cm, cell noise +-2 cm, 5 cm quantisation (half the robots),
8 % unknown cells, range 0.5-1.05 m ahead, 40-160 ms late, 5 % of the robots without a map.
Other inputs: the 62-entry proprioceptive history, unchanged.

## Limits
* Test steps are open pyramids with ~10 steps: no side walls, rails, open risers or turns on a landing.
* Push and reversal tests gave 0 falls for every model, so they do not separate the candidates.
