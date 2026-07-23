# OnRobot 3FG15 — calibrated URDF + verified MuJoCo model + real-robot sync

A working, tested description of the **OnRobot 3FG15 three-finger gripper** that
you can actually simulate and keep in sync with the real device:

- **`3fg15ros2.urdf`** — the calibrated gripper URDF (with `<mimic>` finger
  coupling) and its meshes. Joint limits calibrated against the real pendant's
  inscribed-circle readings.
- **`ur5e_3fg15_mjcf/`** — a UR5e arm (from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)) with
  the 3FG15 on its flange as one self-contained MuJoCo model, hardened over
  four adversarial build/verify rounds. It *actually grasps* — 103 automated
  checks, mutation-tested. Read
  [its README](ur5e_3fg15_mjcf/README.md) before trusting any number, and
  [HANDOFF.md](ur5e_3fg15_mjcf/HANDOFF.md) for project history.
- **`sim/grip_width.py`** — the piece that ties sim to reality: converts the
  pendant's grip **diameter in mm** (what `grip 30`, `grip 40`, `release 60`
  mean on the real gripper) to the model's finger **joint angle**, and back.
- **`real_robot/gripper.py`** — drive the real 3FG15 from Python on a UR arm,
  working around the fact that the OnRobot URCap's `tfg_*` functions are not
  callable over the URScript socket.

![3FG15 model](docs/3fg15_iso.png)

## Why this exists

Getting the 3FG15 into a simulator has three traps that each cost days:

1. **MuJoCo's URDF importer silently drops `<mimic>`** — import the URDF and
   the three fingers decouple. Here the coupling is rebuilt with equality
   constraints (soft — see the gotcha below).
2. **Never collide the finger mesh as a single convex hull.** The finger is a
   hook; its hull invents a 48° facet that ejects every object (0/118 grasps).
   This model ships a CoACD convex decomposition instead.
3. **MuJoCo's default `impratio=1` violates Coulomb friction** — grasped
   objects creep out and drop within minutes. This model ships
   `impratio=100` + elliptic friction cone, matching Menagerie manipulation
   practice.

All three are already fixed and regression-guarded by `ur5e_3fg15_mjcf/verify.py`.

## Quickstart (simulation)

```bash
pip install mujoco pillow            # tested on mujoco 3.9.0, Python 3.10

# interactive viewer
python -m mujoco.viewer --mjcf=ur5e_3fg15_mjcf/scene.xml

# full verification suite (~2 min) — expect "103 passed, 0 failed, 0 skipped"
cd ur5e_3fg15_mjcf && python verify.py

# render the gripper at a commanded diameter (headless-safe, EGL)
python sim/render_grip.py --grip 40
```

Gripper control in MuJoCo: `ctrl[6]` drives the fingers, **0 = fully open,
−2.792527 rad = fully closed** (negative closes). `ctrl[0..5]` are the six arm
joints (Menagerie's actuators, `home` keyframe included).

### ⚠ The one gotcha everyone hits

The finger coupling is a **soft equality constraint**, not a kinematic mimic.
Writing `qpos[finger1]` and calling `mj_forward` does **not** move fingers 2
and 3 (tip error up to ~96 mm). Either **step the sim** with `ctrl[6]` set, or
write all three finger `qpos` yourself. Details:
[ur5e_3fg15_mjcf/README.md](ur5e_3fg15_mjcf/README.md).

### Smooth finger motion (animation)

`render_grip.py` jumps straight to the settled pose. For motion that looks
physical, `sim/gripper_motion.py` ramps the gripper `ctrl` target along a
quintic S-curve and steps the sim, so a raw bang-bang command doesn't snap the
`kp=20` servo:

```bash
python sim/render_grip.py --grip 40 --animate      # writes grip40mm_anim.gif
```

```python
import mujoco
from sim.gripper_motion import move_gripper, move_to_diameter

model = mujoco.MjModel.from_xml_path("ur5e_3fg15_mjcf/scene.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

move_gripper(model, data, -2.6210)     # smooth close to q1 = -2.6210 rad
move_to_diameter(model, data, 60)      # ...then open to a 60 mm pendant diameter
```

Both ramp `ctrl` and step the sim (never `qpos` + `mj_forward`), and take
`on_frame`/`duration`/`settle` for rendering and timing. The interactive viewer
(`python -m mujoco.viewer --mjcf=ur5e_3fg15_mjcf/scene.xml`) likewise shows
physically smooth motion when you drag the gripper control.

## Real robot ↔ sim sync (`grip 30`, `grip 40`, `release 60`)

The real gripper is commanded in **pendant inner-circle diameter (mm)**; the
model is commanded in **joint angle (rad)**. `sim/grip_width.py` maps between
them using a table derived from the calibrated URDF geometry itself:

| real command | pendant diameter | `base_to_finger1` (rad) |
|---|---|---|
| fully open | ~139–141 mm | 0.0000 |
| `release 60` | 60 mm | **−2.2812** |
| `grip 50` | 50 mm | **−2.4484** |
| `grip 40` | 40 mm | **−2.6210** |
| `grip 30` | 30 mm | **−2.7925** (clamped at the joint limit, ~31 mm — the model has no fingertip silicone) |

```python
from sim.grip_width import diameter_to_q1, q1_to_diameter

q1 = diameter_to_q1(40)        # -2.6210  — set ctrl[6] to this in MuJoCo
mm = q1_to_diameter(-2.2812)   # ~60.0
```

Pendant readings depend on finger mounting position and fingertip type; this
table matches the configuration the URDF was calibrated against. Re-derive it
for yours with `tools/calibrate_limits.py`.

### Driving the real gripper from Python

The OnRobot URCap's script functions (`tfg_grip`, `get_tfg_Diameter`, …) only
exist inside the Polyscope program scope — you **cannot** call them over the
URScript socket (30002). The workaround that works: one tiny `.urp` program on
the teach pendant per action (a single *3FG Grip* node at 30/40/50 mm, a
*3FG Release* node at 60 mm), triggered from Python via the Dashboard Server
(29999). Full pendant setup steps are in the docstring of
[real_robot/gripper.py](real_robot/gripper.py).

```bash
UR_ROBOT_IP=192.168.1.100 python real_robot/gripper.py grip 40
UR_ROBOT_IP=192.168.1.100 python real_robot/gripper.py release 60
```

```python
from real_robot.gripper import grip, release
grip(40)      # real fingers close to 40 mm...
q1 = diameter_to_q1(40)   # ...and this is where the sim fingers now belong
```

Two hard-won pendant gotchas, so you don't rediscover them:
- Set each wrapper program's Robot Program to **run once, not loop** —
  Polyscope's default loop re-fires the gripper action forever (the driver
  force-stops after a timeout as a fallback).
- The robot must be in **Remote Control** mode for Dashboard `load`/`play`.

### Reading feedback (did the grip actually grab something?)

The 3FG15 has **no force sensor** — grip force is a setpoint (10–240 N in
the grip node), never a measurement. But the URCap does expose the measured
finger diameter (`tfg_Diameter`) and two booleans (`tfg_Grip_detected`,
`tfg_Force_Grip_detected` = target force reached), which together make a
solid automatic grasp-success signal. They're program-scope-only like
everything `tfg_*`, so [real_robot/gripper_feedback.py](real_robot/gripper_feedback.py)
gets them out the same way: a `read_gripper.urp` wrapper on the pendant sends
them to a TCP listener on your PC (pendant setup in the docstring — three
lines of URScript, no motion, no gripper action).

```python
from gripper import grip
from gripper_feedback import read_gripper_state
grip(40)
fb = read_gripper_state()   # {'diameter_mm': 39.4, 'grip_detected': True, ...}
if not fb["grip_detected"]:
    print("air grip — nothing between the fingers")
```

## Using the URDF elsewhere (ROS, Isaac, Drake, …)

`3fg15ros2.urdf` + `meshes/` is self-contained. Attach `tool_mount` to your
robot's flange (`tool0` on a UR) with an identity fixed joint. Notes:

- Meshes are authored in **millimetres** with `scale="0.001 0.001 0.001"`.
- Fingers 2 and 3 `<mimic>` finger 1 with multiplier **+1** — if your importer
  drops or inverts mimic (MuJoCo drops it; some others invert), the three-fold
  symmetry breaks visibly. `tools/test_mimic_sign.py` checks it.
- Joint range `[−2.792527, 0]`, **negative closes**.
- For collision use in any hull-based engine, decompose the finger mesh
  (see trap #2 above) — the ready-made CoACD parts are in
  `ur5e_3fg15_mjcf/assets/`.

## Honest limits (read before RL)

From the [measured envelope](ur5e_3fg15_mjcf/README.md#the-honest-envelope--read-this-before-using-the-model):
fit for **0.1–3 kg objects, 30–60 mm, episodes ≲ 300 s**. Payload ceiling is
~7.5 kg marginal — the 3FG15's rated 15 kg does **not** reproduce in sim.
Static grasps always creep out *eventually* (MuJoCo's contact model, not a
bug). Grip forces are uncalibrated (`kp=20` is invented) and can exceed the
real device's 240 N spec. Retention is trajectory-dependent — characterize it
on *your* motion profile before training.

## Using this repo with an AI assistant

This repo is written to be agent-friendly. If you use Claude Code, Cursor,
Copilot Workspace or similar:

1. Clone the repo and open it in your agent — a [CLAUDE.md](CLAUDE.md)
   briefing is included, so the agent picks up the sign conventions, the
   soft-mimic gotcha and the verification rules automatically. (For non-Claude
   tools, point the agent at `CLAUDE.md` and `ur5e_3fg15_mjcf/README.md`.)
2. Ask for what you want in plain language, e.g.:
   - *"Attach this 3FG15 URDF to my Franka/UR10e URDF and check the mimic
     survives my toolchain."*
   - *"Write a gymnasium environment around `ur5e_3fg15_mjcf/scene.xml` that
     picks a 40 mm cylinder."*
   - *"Port `real_robot/gripper.py` to my robot at 10.0.0.5 and add a
     `grip_35.urp` entry."*
3. **Make the agent run `ur5e_3fg15_mjcf/verify.py` after any model edit.**
   It was purpose-built to catch the failure modes that slip through (wrong
   mimic sign, moved flange, hulled fingers, reverted impratio, …) and must
   report `103 passed, 0 failed, 0 skipped`, exit 0.

No AI? Everything above is also a plain manual: viewer + `verify.py` for sim,
the `gripper.py` docstring for the pendant setup, and the two model READMEs
for every convention and measured number.

## Repo layout

```
3fg15ros2.urdf          calibrated 3FG15 URDF — source of truth
meshes/                 gripper STLs (mm units)
ur5e_3fg15_mjcf/        UR5e + 3FG15 MuJoCo model, verify.py, its own README + HANDOFF
sim/                    grip_width.py (mm <-> rad sync), render_grip.py
real_robot/             gripper.py (.urp/Dashboard driver), ur_dashboard.py
tools/                  calibrate_limits.py, render_urdf.py, test_mimic_sign.py, inspect_finger.py
docs/                   renders and calibration plots
```

## License & provenance

- Code, URDF and gripper meshes: **MIT** ([LICENSE](LICENSE)). The gripper
  geometry was modeled after the OnRobot 3FG15; "OnRobot" and "3FG15" are
  trademarks of OnRobot A/S, which is not affiliated with this project.
- UR5e arm model and meshes: from MuJoCo Menagerie
  (`universal_robots_ur5e`, commit `71f066a`), BSD-3-Clause —
  [ur5e_3fg15_mjcf/LICENSE-menagerie-ur5e](ur5e_3fg15_mjcf/LICENSE-menagerie-ur5e).

If this saved you the days it cost us, a star is appreciated.
