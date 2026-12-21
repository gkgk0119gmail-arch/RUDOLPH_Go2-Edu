# Low-level walker v8: stairs and ramps (simulation only, 2026-12-18/19)

Nothing here has been on the robot. Tables: `sim/results/hipan_low/v8/summary.txt` (`sim/scripts/summarize_v8.py`), raw json beside it
and in `sim/results/hipan_low/stairs/`. Student tests: fixed 20 ms control delay, simulated weak RL foot sensor, ~96 robots per case.

| Model | What it is | Use |
|---|---|---|
| `v13c` | blind, same C++ interface as v7c; `deploy/weights/hipan_low_student_v13c.bin` | next to try on the robot, flat floor first (2026-12-20); not yet walked |
| `v11c` | blind, same C++ interface; `deploy/weights/hipan_low_student_v11c.bin` | replaced by v13c |
| `v8dc` | blind, same C++ interface; `deploy/weights/hipan_low_student_v8dc.bin` | walked on the robot 2026-12-19; fell when stopped on a ~16 cm step |
| `v8c` | blind, distilled before the delay fix; bins exported | better speed / turn tracking than v8dc, weaker on stairs and ramps |
| `v13p` | also reads a local height map; `deploy/weights/hipan_low_student_v13p.bin` (C++ = torch to 1e-6), reads `/hipan/local_map` | climbing stairs; replaces v8dp; not yet on the robot |
| `v8dp` | also reads a local height map; `sim/weights/go2_hipan_low_student_v8dp.pt` | climbing stairs; exported (`hipan_low_student_v8dp.bin`, C++ = torch to 1e-6), reads `/hipan/local_map` |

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

## Feeding v8dp from the robot's sensors (2026-12-19, simulation only)
`deploy/local_height.py` = rolling 5 cm column grid in the odometry frame, XT16 + D435i points; `local_height_node.py` publishes
`/hipan/local_map` (10 Hz, ~20 ms per frame on the desktop, NX not measured). The exploration voxel map or the LiDAR alone are not
enough: on a kinematic stair walk (`sim/voxel3d/near_stairs.py`) they know 41-76 % of the cells, LiDAR + depth 88-100 %
(with the occlusion fill), > 5 cm off in 6-23 % (training noise: 9 %).
Physics test: `eval_stairs_hipan_low.py --near_map both --approach` (sensors ray-cast, deployed map code, assumed pose drift 1 %/m and
0.6 cm / 0.3 deg jitter; robot's own legs not modelled), 0.34 m, rl_weak, 20 ms, 96 robots per case, finished / fell:

| | up 0.14 | up 0.16 | up 0.18 | down 0.14 | down 0.16 | down 0.18 |
|---|---|---|---|---|---|---|
| sensor map | 94 / 0 | 73 / 5 | 70 / 15 | 100 / 0 | 99 / 1 | 72 / 28 |
| training noise map | 79 / 14 | 72 / 12 | 56 / 34 | 95 / 2 | 72 / 4 | 45 / 6 |

Without the 1.55 m approach (start at the landing, nothing seen yet; `near_*.json`, 64 robots) descents fall 11 / 38 / 47 % at
0.14 / 0.16 / 0.18 m: `stair_cmd.py` therefore waits until 70 % of the cells 0.3-1.0 m ahead are known. Use it up to 0.16 m risers.

Run (walker with the v8dp weights): `local_height_node.py`, `voxel_node.py --h_up 0.16 --max_slope 25 --live`, `run_hipan_nav.py --planner
--stairs`. Without a fresh map (0.35 s) the C++ node walks on with an empty map and warns; stair_cmd stops.

## Limits
* Test steps are open pyramids with ~10 steps: no side walls, rails, open risers or turns on a landing.
* Push and reversal tests gave 0 falls for every model, so they do not separate the candidates.

## First walk on the robot, 2026-12-19
`v8dc` 160 s, then `v7c` 135 s, body height 0.30 m, remote control, no LiDAR mounted. Speeds from `deploy/analyze_walk_log.py`.

| Measured / commanded | v8dc | v7c |
|---|---|---|
| forward | 81 % (25 s) | 77 % (1.4 s) |
| backward | 74 % (1.8 s) | 78 % (2.5 s) |
| turn left | 86 % (5.0 s) | 93 % (3.9 s) |
| turn right | 74 % (7.5 s) | 94 % (4.0 s) |

v7c stayed on flat floor. v8dc was driven onto a staircase (first riser ~16 cm): FL stood on the step as the stick was
released, came off again and stayed up; the robot stood on three feet for 0.7 s and rolled over to the right (tilt stop).

Stop test on stairs, simulation (`sim/scripts/eval_stop_stairs_hipan_low.py`, `sim/results/hipan_low/stop/`, ~64 robots per cell,
stick on and off at random, 0.16 m risers), rolled over / held a foot up >= 0.5 s:

| | up | down |
|---|---|---|
| v7c | 17 % / 48 % | 79 % / 28 % |
| v8c | 6 % / 52 % | 6 % / 48 % |
| v8dc | 9 % / 20 % | 5 % / 28 % |
| teacher v8d | 0 % / 32 % | 0 % / 14 % |

The teacher holds feet up too: V8 hardly ever commanded a stop on stairs and charged joint motion during a stop even with a
foot in the air. `HipanLowV9EnvCfg` changes that (and doubles the yaw tracking weight); training started the same evening.
No walker on stairs until one passes this test, v7c least of all.

### v9: not adopted (2026-12-19, night)
Same stop test with ~256 robots per cell, random stick, rolled over / held a foot up:

| riser | v8dc up | v9c up | v8dc down | v9c down |
|---|---|---|---|---|
| 0.14 m | 1.9 % / 14 % | 3.9 % / 7 % | 0 % / 26 % | 0 % / 40 % |
| 0.16 m | 7.5 % / 20 % | 6.7 % / 15 % | 1.6 % / 34 % | 2.3 % / 41 % |
| 0.18 m | 8.7 % / 32 % | 9.9 % / 22 % | 4.2 % / 26 % | 5.8 % / 45 % |

- Falls did not change; feet are held up less going up and more going down.
- Flat floor, measured / commanded (v8dc -> v9c): turn left 86 -> 94 %, right 82 -> 85 %, forward 85 -> 80 %, **side 83 -> 64 %**.
  The teacher has it already (side 80 -> 70 %).
- Causes: stop-and-go robots cover less ground, so the terrain curriculum sent them to lower steps (level 3.8 -> 3.1) and stops on
  0.16 m were rare; the doubled yaw weight took over from side walking.
- `HipanLowV10EnvCfg`: from teacher v8d again, uniform terrain levels, foot-held penalty x3, linear velocity weight 0.4 -> 0.6.

### v10 and v11 (2026-12-20)
v11 = v10 + 800 iterations with yaw weight 0.4 -> 0.3 and linear velocity weight 0.6 -> 0.8. Simulation, students, 20 ms delay.

| | v7c | v8dc | v10c | v11c |
|---|---|---|---|---|
| stop test, rolled over going up (2048 robots, 0.10-0.18 m) | 15.3 % | 3.0 % | 2.5 % | **0.9 %** |
| stop test, rolled over going down | 70.1 % | 1.3 % | **0.3 %** | 0.5 % |
| forward, measured / commanded | 93 % | 85 % | 90 % | **96 %** |
| side | 82 % | **83 %** | 69 % | 75 % |
| turn left / right | 91 / 92 % | 86 / 81 % | 86 / 85 % | 91 / 76 % |
| falls walking forward on rough floor | 23 % | 14 % | **7 %** | 11 % |
| climb 0.14 m steps | 0 % | 11 % | **54 %** | 42 % |
| descend 0.16 m steps | 19 % | 57 % | 57 % | **93 %** |

A foot is still held up in about a third of the stops going down, without rolling over. Side walking is below v8dc in both, and left
and right turns keep drifting apart because nothing ties them together.

v12 (`Go2-HiPAN-Low-V12`): v11 + left-right mirror loss in PPO and mirrored samples in the distillation (`sim/go2_lab/mirror.py`).
`sim/scripts/check_mirror.py` on teacher v11: action error 0.16 with the mirror, 5.14 without it, and larger than 0.16 whenever any one
of its 13 parts is left out.

### v12: symmetric, but not adopted (2026-12-20)
Simulation, students, 20 ms delay, same tests as above (stop test 2048 robots per direction).

| | v8dc | v11c | v12c |
|---|---|---|---|
| stop test, rolled over going up / down | 3.0 / 1.3 % | **0.9 / 0.5 %** | 3.2 / 0.6 % |
| forward | 85 % | **96 %** | 92 % |
| side | **83 %** | 75 % | 80 % |
| turn left / right | 86 / 81 % | 91 / 76 % | 83 / 80 % |
| climb 0.14 m / descend 0.16 m steps | 11 / 57 % | 42 / **93 %** | 47 / 85 % |

The mirror loss did its job (left-right gap 15 -> 3 points), but the stops going up are back at the v8dc level. **v11c stays the
best on stops; neither reaches v8dc sideways, so v7c stays the default on the remote.**

Where the two faults come from:
- Speed: the teacher. Measured / commanded, clean contacts, teacher -> student: v11 side 77 -> 76 %, turns 90 / 79 -> 91 / 76 %;
  v12 side 82 -> 80 %, turns 77 / 83 -> 83 / 80 %. The kernel is too wide (scale 0.15): 20 % too slow sideways costs 2 % of the reward.
- Stops: mostly the distillation. Rolled over going up, teacher (512 robots) -> student (2048): v10 0 -> 2.5 %, v12 0.6 -> 3.2 %;
  v11 0.4 -> 0.9 % is the exception.

v13 (`Go2-HiPAN-Low-V13`, from teacher v12): a second, narrow velocity / yaw kernel off the stair and ramp columns; distillation with
`--stop_weight 3` (stopped robots count 4x) and 2500 instead of 1500 iterations.

### v13: the one to try on the robot (2026-12-20)
Simulation, student, 20 ms delay, same tests (stop test 2048 robots per direction, 0.10-0.18 m steps).

| | v7c | v8dc | v11c | v12c | v13c |
|---|---|---|---|---|---|
| stop test, rolled over going up | 15.3 % | 3.0 % | 0.9 % | 3.2 % | **0.6 %** |
| stop test, rolled over going down | 70.1 % | 1.3 % | **0.5 %** | 0.6 % | **0.5 %** |
| forward | 93 % | 85 % | **96 %** | 92 % | 89 % |
| side | 82 % | **83 %** | 75 % | 80 % | 82 % |
| turn left / right | **91 / 92 %** | 86 / 81 % | 91 / 76 % | 83 / 80 % | 88 / 85 % |
| falls walking forward on rough floor | 23 % | 14 % | 11 % | 10 % | **8 %** |
| climb 0.14 / 0.16 m steps | 0 / 0 % | 11 / 2 % | 42 / 14 % | 47 / 19 % | **50 / 27 %** |
| descend 0.16 m steps | 19 % | 57 % | **93 %** | 85 % | 85 % |
| ramp up 25 / 30 deg | 2 / 0 % | 91 / 7 % | 84 / 49 % | 97 / 43 % | **100 / 72 %** |

At body height 0.12 m, where v8dc and v11c hardly turned (left 42 / 30 %), v13c turns at 76 / 80 %.
Against the rule set before the run (stops clearly better than v8dc, side and turns no worse): passed, side being equal within
about a point. Two things are weaker than another walker: forward 89 % (v11c 96 %), and 11 % falls going down 0.18 m steps
(v11c 2 %). A foot is still held up after a fifth of the stops going down. The narrow kernels did not raise the teacher
itself much (side 82 -> 81 %, turns 77 / 83 -> 81 / 89 %).

It cannot climb building stairs (0.16 m: 27 %). Order on the robot: flat, ramp up to 20 deg, one step of 0.10 m or less. The
remote keeps v7c until v13c has walked on the flat.

### v13p: the stair walker with a height map (2026-12-20)
Student of teacher v13 with the height-map input, started from v8dp (`KIND=p` in `sim/scripts/queue_hipan_low_v9.sh`; no mirroring, the
map input has no mirrored version). Teacher v13 climbs 0.16 / 0.18 m steps 100 / 99 % (v8d: 91 / 84 %).
Sensor-made map (simulated XT16 + D435i through the deployed map code), 1.55 m approach, 0.34 m, up 0.5 / down 0.8 m/s, 20 ms,
96 robots per case, finished / fell:

| | up 0.14 | up 0.16 | up 0.18 | down 0.14 | down 0.16 | down 0.18 | ramp up / down 25 deg |
|---|---|---|---|---|---|---|---|
| v8dp | 94 / 0 | 73 / 5 | 70 / 15 | 100 / 0 | 99 / 1 | 72 / 28 | 95 / 1, 99 / 0 |
| **v13p** | 100 / 0 | **98 / 1** | **94 / 2** | 99 / 1 | 100 / 0 | 84 / 16 | 100 / 0, 100 / 0 |

With the training noise map: up 0.18 m 56 -> 80 %, down 0.18 m 45 -> 98 %. Stop test (512 robots per direction), rolled over up / down:
v8dp 1.6 / 1.2 %, v13p 0.8 / 0.8 %. Flat floor: forward 89 %, side 75 % (v8dp 78 %), turns 82 / 87 %, no falls; rough floor forward
7 % falls (v8dp 14 %). Push and reversal: 0 falls.

Descending 0.18 m steps still falls in 16 %, so the limit stays at 0.16 m risers. The near map has not been seen on the real robot
and the robot's own legs are not in the simulated depth image.

### v13c on the robot, 2026-12-21
Remote, 272 s of walking (`deploy/analyze_walk_log.py`): flat floor and ramps fine (user). Forward 86 % of the command, turns
69 / 82 % (left / right). Then a building staircase, ~16.5 cm risers, narrow with walls: the walker did not go straight up or down
but turned diagonally across the flight (stair sections show pitch -20 to -31 deg for 3-4 s), and on the way down a diagonal /
side step met the wall; one foot on the ground, roll 24 -> 56 deg, motors cut, rolled over (no damage reported).
To do in training: stairs between walls (flight barely wider than the robot), and a reward for keeping the heading along the flight.
Until then: flat-floor exploration with v13c, no stairs.

### v14: stairs head-on, also between walls (2026-12-21, training)
New test, `scripts/eval_stairs_hipan_low.py --corridor --yaw0 15`: straight flights between two walls
(`sim/go2_lab/stair_corridor.py`), 9 steps + landing, tread 0.28 m, risers 0.14 / 0.16 / 0.18 m, widths 0.9 / 1.2 m, start
heading random within +-15 deg, 0.5 m/s straight, 20 ms. Mean over the 6 cases per direction:

| | up: finished / fell | down: finished / fell | turned > 20 deg off the flight, up / down | trunk < 0.25 m from a wall, up / down |
|---|---|---|---|---|
| teacher v13 | 7 / 92 % | 61 / 39 % | 91 / 91 % | 75 / 63 % |
| v13c | 7 / 93 % | 1 / 99 % | 41 / 99 % | 39 / 36 % |
| v13c, start heading exactly along the flight | 6 / 94 % | 1 / 99 % | 35 / 99 % | 32 / 17 % |
| **teacher v14** | **93 / 7 %** | **98 / 2 %** | **2 / 5 %** | 14 / 14 % |

This is the robot's fault from 12-21 in simulation: going down, every v13c robot turns more than 20 deg off the flight. On the
open pyramids it does not show as a failure: with the same +-15 deg start, v13c still "descends" 0.14 / 0.16 m 97 / 93 %, but its
mean heading error is 107-109 deg (it turns away, often round to another face of the pyramid). Nothing in the training asked for
the flight's direction, and the teacher has never seen a wall in its height map.

`HipanLowV14EnvCfg` (`Go2-HiPAN-Low-V14`, from teacher v13, mirror loss kept):
- terrain: 4 of 20 columns are walled straight flights, 0.75-1.4 m wide, tread 0.26-0.31 m, risers 0.06-0.20 m, half going
  up (start at the bottom landing), half down (start on the top landing); start on the corridor's axis facing along it
  +-20 deg. Open pyramid stairs 6 -> 4 columns; flat, rough, holes, ramps unchanged.
- commands on stairs: 85 % (corridors 95 %) walk along the body axis, 70 % of those exactly straight (vy = wz = 0), as the
  remote or the stair planner give them; stop-and-go stays.
- reward `stair_heading` (0.6): exp(-e^2 / 0.1), e = heading error to the flight's axis (corridor: its length; pyramid: the
  face the robot is on; facing up or down both count), only while the command is exactly straight. Penalty `stair_lateral`
  (-2.0): squared sideways speed error on stairs. Hitting a wall with a leg already ends in the -10 collision term.
- 1500 iterations, then student v14c (from v13c, `--mirror --stop_weight 3`, 2500 iterations) and map student v14p (from
  v13p); the queue also runs the corridor test for the teacher and both students. `scripts/check_v14_task.py` checks that
  the corridor columns are found and start on the axis.

Teacher v14 (2026-12-21 17:44, 1500 iterations from v13; 2048 robots after the first 100 iterations because another user's
training took 13 GB of the card): table above, mean heading error 3-4 deg (v13: 13-17 deg); at 0.18 m risers up / down
85-88 / 94 %. Stop test (512 per direction, 20 ms), rolled over up / down 0.8 / 0.6 % (v13 0.2 / 0 %), a foot held up after
the stop 1.4 / 17.8 % (v13 4.1 / 19.5 %). Students v14c / v14p distilling (queue `sim/logs/queue_v14_all.sh` on the 5090).

### v14c: the blind student (2026-12-21 19:28)
Distilled from teacher v14, started from v13c, `--mirror --stop_weight 3`, 2500 iterations, 3072 robots. Simulation, 20 ms,
weak rear-left contact as in the queue evals; v13c from the same queue tests.

| | v13c | v14c |
|---|---|---|
| walled flights, start +-15 deg: up finished / fell | 7 / 93 % | **56 / 44 %** |
| walled flights, start +-15 deg: down finished / fell | 1 / 99 % | **98 / 2 %** |
| turned > 20 deg off the flight, up / down | 41 / 99 % | **10 / 18 %** |
| walled flights, straight start: up / down finished | 6 / 1 % | 56 / 98 % (heading error ~5 deg) |
| open stairs climb 0.14 / 0.16 / 0.18 m | 50 / 27 / 4 % | **80 / 48 / 15 %** |
| open stairs descend 0.16 / 0.18 m | 85 / 83 % | **98 / 97 %** |
| ramp up 30 deg | **72 %** | 54 % |
| forward / side, measured / commanded | **89 / 83 %** | 85 / 79 % |
| turn left / right | **85 / 84 %** | 75 / 74 % |
| stop test, rolled over up / down (512 per direction) | **0.8 / 0.4 %** | 4.5 / 1.4 % |
| rough floor forward falls, push, reversal | 8 %, 0, 0 | 8 %, 0, 0 |

Going down between walls is fixed and climbing more than doubled, but the turns are 10 points lower and stops going up
roll over more. The turns come from the teacher: v14 at 0.12 m body height turns 51 / 56 % (v13 76 / 79 %), at 0.20-0.36 m
about as before. Climbing blind is still the weak part (teacher 93 %, student 56 % between walls); the map student v14p is
distilling. Not adopted for the robot yet; v15 (turn practice + yaw weights x1.5, from v14) is training.
