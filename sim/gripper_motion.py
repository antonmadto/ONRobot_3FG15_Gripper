"""Smooth, bounded 3FG15 finger motion for the MuJoCo sim.

Why this module exists: writing the whole grip target into the gripper
actuator's `ctrl` in one shot is a *bang-bang* command — a step input the
`kp=20` position servo then chases as fast as its `forcerange` allows. The
fingers snap, and a saved frame looks like it teleported. Here the `ctrl`
*target* is walked from its current value to the goal along a quintic S-curve
(zero velocity AND acceleration at both ends), one `mj_step` at a time, so the
commanded trajectory — and therefore the finger motion — is smooth and bounded.

The one rule this module never breaks (see CLAUDE.md / the model README, "The
soft-constraint gotcha"): move the fingers ONLY by writing the gripper
actuator's `ctrl` and calling `mj_step`. NEVER `qpos` + `mj_forward` — the
URDF `<mimic>` coupling is a *soft equality constraint* in MuJoCo, so a bare
`mj_forward` leaves fingers 2 and 3 up to ~96 mm behind finger 1. Stepping the
sim lets the constraint solver drag all three fingers together.

Sign convention: 0 = fully open, -2.792527 rad = fully closed; negative closes.
The gripper actuator is `ctrl` index 6, but this module looks it up by the name
"gripper" via `mujoco.mj_name2id` rather than hardcoding the index.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grip_width import diameter_to_q1  # noqa: E402

import mujoco  # noqa: E402

_FINGER_JOINTS = ("base_to_finger1", "base_to_finger2", "base_to_finger3")


def quintic(tau: float) -> float:
    """Quintic smoothstep S(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5.

    Clamped to the [0, 1] domain. S(0)=0, S(1)=1, with zero first AND second
    derivative at both ends, so a ctrl target ramped through it starts and
    stops with no velocity or acceleration jump.
    """
    if tau <= 0.0:
        return 0.0
    if tau >= 1.0:
        return 1.0
    return 10.0 * tau ** 3 - 15.0 * tau ** 4 + 6.0 * tau ** 5


def move_gripper(model, data, target_q1, duration=1.5, settle=0.5,
                 on_frame=None, frame_dt=1.0 / 30.0):
    """Ramp the gripper `ctrl` target to `target_q1` along a quintic S-curve.

    Moves the fingers the correct way: writes the "gripper" actuator's `ctrl`
    (index 6) and steps the sim, never `qpos` + `mj_forward`.

    Starts from the actuator's CURRENT `ctrl` value, clamps `target_q1` to the
    actuator ctrlrange, walks the target over `duration` seconds of sim time
    (one `mj_step` per `model.opt.timestep`), then holds at the target for
    `settle` extra seconds so the fingers settle.

    If `on_frame` is given it is called `on_frame(model, data)` at most once
    per `frame_dt` seconds of SIM time, always including one call at t=0 and
    one at the very end.

    Returns a small stats dict:
        final_finger1_q     : base_to_finger1 qpos after settling (rad)
        max_ctrl_step       : max abs change in ctrl between successive steps
        max_mimic_residual  : max abs |q2-q1|/|q3-q1| seen while stepping (rad)
        frames              : number of on_frame calls emitted
    """
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    if aid < 0:
        raise ValueError('no actuator named "gripper" in the model')

    lo, hi = model.actuator_ctrlrange[aid]
    target = min(hi, max(lo, float(target_q1)))

    start = float(data.ctrl[aid])
    dt = model.opt.timestep

    f1_adr = model.joint(_FINGER_JOINTS[0]).qposadr[0]
    f2_adr = model.joint(_FINGER_JOINTS[1]).qposadr[0]
    f3_adr = model.joint(_FINGER_JOINTS[2]).qposadr[0]

    # Frame emission, throttled to one call per frame_dt of sim time.
    sim_time = 0.0
    next_frame = 0.0
    frames = 0
    last_emit = None

    def emit():
        nonlocal frames, last_emit
        on_frame(model, data)
        frames += 1
        last_emit = sim_time

    if on_frame is not None:
        emit()  # t=0 frame
        next_frame = frame_dt

    # Per-step diagnostics.
    max_ctrl_step = 0.0
    max_mimic_residual = 0.0
    prev_ctrl = start

    def record_step():
        nonlocal sim_time, next_frame, max_mimic_residual
        sim_time += dt
        q1 = data.qpos[f1_adr]
        r2 = abs(data.qpos[f2_adr] - q1)
        r3 = abs(data.qpos[f3_adr] - q1)
        if r2 > max_mimic_residual:
            max_mimic_residual = r2
        if r3 > max_mimic_residual:
            max_mimic_residual = r3
        if on_frame is not None and sim_time >= next_frame - 1e-9:
            emit()
            next_frame += frame_dt

    # Ramp phase: quintic S-curve on the ctrl target.
    n_ramp = int(round(duration / dt)) if duration > 0 else 0
    for i in range(1, n_ramp + 1):
        tau = (i * dt) / duration
        new_ctrl = start + (target - start) * quintic(tau)
        step = abs(new_ctrl - prev_ctrl)
        if step > max_ctrl_step:
            max_ctrl_step = step
        prev_ctrl = new_ctrl
        data.ctrl[aid] = new_ctrl
        mujoco.mj_step(model, data)
        record_step()

    # Settle phase: hold the final target so the fingers stop moving.
    data.ctrl[aid] = target
    n_settle = int(round(settle / dt)) if settle > 0 else 0
    for _ in range(n_settle):
        mujoco.mj_step(model, data)
        record_step()

    # Guarantee a frame at the very end.
    if on_frame is not None and (last_emit is None or sim_time - last_emit > 1e-9):
        emit()

    return {
        "final_finger1_q": float(data.qpos[f1_adr]),
        "max_ctrl_step": float(max_ctrl_step),
        "max_mimic_residual": float(max_mimic_residual),
        "frames": frames,
    }


def move_to_diameter(model, data, diameter_mm, **kwargs):
    """Smoothly move the fingers to a pendant inner-circle diameter (mm).

    Converts `diameter_mm` with `grip_width.diameter_to_q1` and delegates to
    `move_gripper` (which does the quintic ctrl ramp + stepping). All
    `move_gripper` keyword args (duration, settle, on_frame, frame_dt) pass
    through. Returns the same stats dict.
    """
    return move_gripper(model, data, diameter_to_q1(diameter_mm), **kwargs)


def _main() -> int:
    import argparse

    scene = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "ur5e_3fg15_mjcf", "scene.xml")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grip", type=float, default=40.0, metavar="MM",
                    help="close to this pendant diameter first (mm)")
    ap.add_argument("--release", type=float, default=60.0, metavar="MM",
                    help="then open back to this pendant diameter (mm)")
    ap.add_argument("--duration", type=float, default=1.5,
                    help="seconds of sim time for each quintic ramp")
    ap.add_argument("--settle", type=float, default=0.5,
                    help="seconds of extra settling after each ramp")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(os.path.abspath(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

    print(f"grip -> {args.grip:g} mm (q1 = {diameter_to_q1(args.grip):+.4f} rad)")
    stats = move_to_diameter(model, data, args.grip,
                             duration=args.duration, settle=args.settle)
    print("  ", stats)

    print(f"release -> {args.release:g} mm "
          f"(q1 = {diameter_to_q1(args.release):+.4f} rad)")
    stats = move_to_diameter(model, data, args.release,
                             duration=args.duration, settle=args.settle)
    print("  ", stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
