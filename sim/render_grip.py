"""Render the UR5e + 3FG15 at a commanded grip diameter — sim mirror of the
real gripper commands.

    python sim/render_grip.py --grip 40      # fingers at pendant "grip 40"
    python sim/render_grip.py --grip 60      # ... "release 60"
    python sim/render_grip.py --q1 -1.5      # or drive the joint directly
    python sim/render_grip.py --grip 40 --animate   # smooth GIF instead of PNG

Renders offscreen (EGL on headless boxes) and writes grip_<...>.png next to
this script. With --animate it ramps the fingers smoothly (see
sim/gripper_motion.py) and writes grip_<...>_anim.gif instead. Needs:
pip install mujoco pillow.

The fingers are put in place the CORRECT way for this model: the commanded
angle is written into ctrl[6] and the sim is stepped until settled, so the
soft equality constraints (the URDF <mimic> conversion) place fingers 2 and 3.
Writing qpos + mj_forward alone would leave them behind — see
ur5e_3fg15_mjcf/README.md, "The soft-constraint gotcha".
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grip_width import diameter_to_q1, q1_to_diameter  # noqa: E402

import mujoco  # noqa: E402

SCENE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "ur5e_3fg15_mjcf", "scene.xml")


def _render_animation(model, data, q1, tag, args) -> int:
    """Ramp the fingers smoothly to q1 and write an animated GIF.

    Reuses the same offscreen renderer/camera as the still path so the frames
    match the PNGs, and drives the motion the correct way (ctrl + mj_step) via
    gripper_motion.move_gripper.
    """
    from gripper_motion import move_gripper

    frames = []
    with mujoco.Renderer(model, height=960, width=1280) as r:
        def on_frame(_model, d):
            r.update_scene(d)
            frames.append(r.render())

        move_gripper(model, data, q1, duration=args.duration,
                     on_frame=on_frame, frame_dt=1.0 / args.fps)

    q_fingers = [data.qpos[model.joint(n).qposadr[0]]
                 for n in ("base_to_finger1", "base_to_finger2", "base_to_finger3")]
    print("settled finger angles:",
          " ".join(f"{q:+.4f}" for q in q_fingers), "rad")

    if args.out:
        gif = os.path.splitext(args.out)[0] + "_anim.gif"
    else:
        gif = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           f"{tag}_anim.gif")
    try:
        from PIL import Image
        imgs = [Image.fromarray(f) for f in frames]
        imgs[0].save(gif, save_all=True, append_images=imgs[1:],
                     duration=int(1000 / args.fps), loop=0)
        print(f"wrote {gif} ({len(frames)} frames)")
    except ImportError:
        print("PIL not installed — skipping GIF (pip install pillow)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--grip", type=float, metavar="MM",
                   help="pendant inner-circle diameter in mm (like 'grip 40')")
    g.add_argument("--q1", type=float, metavar="RAD",
                   help="base_to_finger1 angle directly (0=open, -2.7925=closed)")
    ap.add_argument("--settle", type=float, default=3.0,
                    help="seconds of sim time to let the fingers settle")
    ap.add_argument("--out", default=None, help="output PNG path")
    ap.add_argument("--animate", action="store_true",
                    help="ramp the fingers smoothly and write an animated GIF")
    ap.add_argument("--fps", type=int, default=30,
                    help="frames per second for the --animate GIF")
    ap.add_argument("--duration", type=float, default=1.5,
                    help="seconds of sim time for the --animate quintic ramp")
    args = ap.parse_args()

    if args.grip is not None:
        q1 = diameter_to_q1(args.grip)
        tag = f"grip{args.grip:g}mm"
        print(f"grip {args.grip:g} mm -> q1 = {q1:+.4f} rad")
    else:
        q1 = args.q1
        tag = f"q1_{q1:+.3f}".replace(".", "p")
        print(f"q1 = {q1:+.4f} rad (~{q1_to_diameter(q1):.1f} mm pendant diameter)")

    model = mujoco.MjModel.from_xml_path(os.path.abspath(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)

    if args.animate:
        return _render_animation(model, data, q1, tag, args)

    data.ctrl[6] = q1
    steps = int(args.settle / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)

    q_fingers = [data.qpos[model.joint(n).qposadr[0]]
                 for n in ("base_to_finger1", "base_to_finger2", "base_to_finger3")]
    print("settled finger angles:",
          " ".join(f"{q:+.4f}" for q in q_fingers), "rad")

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   f"{tag}.png")
    with mujoco.Renderer(model, height=960, width=1280) as r:
        r.update_scene(data)
        rgb = r.render()
    try:
        from PIL import Image
        Image.fromarray(rgb).save(out)
        print(f"wrote {out}")
    except ImportError:
        print("PIL not installed — skipping PNG (pip install pillow)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
