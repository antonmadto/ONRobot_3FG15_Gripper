# Agent briefing — OnRobot 3FG15 URDF/MJCF repo

Calibrated 3FG15 gripper URDF + verified UR5e+3FG15 MuJoCo model + real-robot
driver. Full conventions and measured numbers: `ur5e_3fg15_mjcf/README.md`
(read it before editing the model); project history: `ur5e_3fg15_mjcf/HANDOFF.md`.

## Hard rules

- **After ANY edit to `ur5e_3fg15_mjcf/*.xml` or `assets/`, run
  `cd ur5e_3fg15_mjcf && python verify.py`.** It must print
  `103 passed, 0 failed, 0 skipped` and exit 0. It is mutation-tested and
  exists precisely because this model looked correct while being unable to
  grasp, twice.
- `3fg15ros2.urdf` is the calibrated source of truth — treat as read-only.
  `verify.py` re-derives every gripper parameter from it at run time.
- Do not "fix" the `-pi/2` X-rotations in the mounting chain, the negative
  joint range, or the `+1` mimic multiplier. All are verified correct.

## Conventions that bite

- Gripper joint: `0 = fully open`, `-2.792527 rad = fully closed`.
  **Negative closes.** `ctrl[6]` drives it; `ctrl[0..5]` are the arm.
- The finger coupling (URDF `<mimic>`) is a **soft equality constraint** in
  MuJoCo. `qpos[finger1] + mj_forward` does NOT move fingers 2/3 (up to
  ~96 mm tip error). Step the sim, or write all three `qpos`.
- Smooth finger motion = `sim/gripper_motion.py` (quintic `ctrl` ramp +
  stepping); never `qpos + mj_forward`.
- Real-gripper commands are in **pendant inner-circle diameter (mm)**;
  `sim/grip_width.py: diameter_to_q1()` converts (grip 40 → −2.6210 rad,
  release 60 → −2.2812; grip 30 clamps to the −2.7925 limit ≈ 31 mm).
- Meshes are in **millimetres**, `scale=0.001` everywhere.
- Never collide the finger mesh as one convex hull (hook geometry — a hull
  ejects every object). Use the CoACD parts in `ur5e_3fg15_mjcf/assets/`.
- Keep `<option impratio="100" cone="elliptic">` — grasps drop without it.
- Adding a free object grows `nq`: the `home` keyframe zero-pads, teleporting
  the object to the origin with a zero quaternion. Set its qpos explicitly
  after `mj_resetDataKeyframe`.

## Model fitness envelope

0.1–3 kg, 30–60 mm objects, episodes ≲ 300 s sim time. ~7.5 kg ceiling
(not the rated 15 kg). Grip force uncalibrated (`kp=20` invented). Long
static holds always creep out — MuJoCo contact compliance, not a bug.

## Real robot

`real_robot/gripper.py` triggers per-diameter `.urp` wrapper programs via the
Dashboard Server (29999) because URCap `tfg_*` functions are unreachable over
URScript (30002). Wrapper programs must be set to loop **once**; robot must be
in Remote Control mode. Never put arm motion in a wrapper program.
