# Where the code comes from

| here | from | state |
|---|---|---|
| `dsrl_rescue/{config,delay,tube,kernel,filter,sim,env}.py`, `scripts/{check,study,calibrate}.py` | kimjw624/PS2-RL, branch `feat/rescue-unified` (4cd28f4), `ps2rl/rescue/` | renamed; the escape direction of the recovery law is new here (see below) |
| `dsrl_rescue/{model,fast,nominal}.py` | the same, `ps2rl/online/` | shortened to what the filter uses |
| `dsrl_rescue/deploy/` | the same, `ps2rl/deploy/`; `frames`, `thrust`, `stamp_guard` from the bridge below | the classes of the landing, slow-track and cylinder tasks merged into one |
| `ros2/dsrl_rescue_bridge/` | saluv1/dual_stage_rl, branch `feat/rescue-unified` (6968e40), `SITL_src/ps2rl_px4_bridge` | three node classes merged into one single-threaded node |
| `dsrl_rescue/data/hover_td3_w128/` | PS2-RL, `checkpoints/cyl_online/td3_w128_seed0` | unchanged |
| `dsrl_rescue/data/hover_tarot650/`, `dsrl_rescue/data/task_tarot650/` | trained here | new |
| `training/phase1_jax/` | PS2-RL | unchanged subset; `train.sh` and `tarot650.json` are from here |

PS2-RL is Copyright (c) 2026 Azizan Lab, Massachusetts Institute of Technology, MIT licence. The first version of the
bridge in dual_stage_rl, with the frame conversion and the thrust calibration used here, is by its owner, saluv1. That repository has no
licence file; the `package.xml` of its bridge says MIT.

The left-out parts of the original repositories (landing, slow track, STRIKE filter, the BCBF-QP, their studies and
documents) are not needed here. Right after the split, before the changes below, this controller sent bit-for-bit the
commands of PS2-RL 4cd28f4 (three rehearsed missions, 1,548 commands).

## Changes since the split

Numbers 1, 2 and 4 came out of the first flights with the real PX4.

1. **Escape direction** (`kernel.py`, `stopping_margin` and `reflex`). The recovery law pushed away from the *nearest*
   tree and the *nearest* threat. Halfway between two trees "nearest" changed at every step, the body-rate command
   flipped at 12 Hz, and an escape went nowhere. Now every tree within reach pushes, and the direction is a weighted mean
   over the threats. The certificate does not depend on this law and is the same.
2. **Changing between position and body-rate control** (`flight.py`, phase `SWITCH`). PX4 applies such a change up to
   0.5 s late and keeps the last setpoint of the old kind until then. After an abort that was a body-rate command. Around
   both changes the node now sends both kinds of setpoint for the same hover. The older bridge has this gap too.
3. **Speed.** The policy network runs in single precision, the predictor is compiled, and the tracking command of the
   stored plan is only computed when it is needed. A control step takes about 40 % less time; commands differ by less than
   1e-6 and the closed-loop results are the same.
4. **Time stamps** (`stamp_guard.py`). PX4's time sync can move its stamps by a few tenths of a second at once (+0.36 s every
   20 s with the built-in simulator). The guard of the older bridge lets everything under one second pass as real time.
   Now such a leap is absorbed as well. It did not occur in the vehicle flights of 2026-11-21.
