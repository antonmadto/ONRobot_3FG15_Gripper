"""Find joint-angle limits matching the pendant's inscribed-circle readings.

Pendant convention: the inscribed circle is measured at the fingertip's inner
gripping face (the widest gap between fingertip inner surfaces). To replicate:

  1. For a given q1, take all finger_link1 vertices in the fingertip Z band
     (above the joint/bearing area).
  2. Bin by Z into thin slices; in each slice, compute r_min = min radial
     distance from the gripper central axis (tool_mount +Z).
  3. The pendant diameter = 2 * max(r_min over slices) -- "the widest gap
     between fingertip inner surfaces".

Targets: 139 mm at fully open, 19 mm at fully closed.

Outputs the q1 values that hit those targets and writes a diameter(q1) plot.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yourdfpy

URDF = Path(__file__).parent / "3fg15ros2.urdf"
TARGET_OPEN_MM = 139.0
TARGET_CLOSED_MM = 19.0

# Fingertip band, in tool_mount Z (m). The joint/bearing area is at Z~[0.111, 0.123];
# the fingertip body sits above ~0.130.
Z_TIP_MIN = 0.130
Z_TIP_MAX = 0.170
N_Z_SLICES = 12


def pendant_diameter_mm(robot: yourdfpy.URDF, q1: float) -> float:
    robot.update_cfg({"base_to_finger1": q1})
    scene = robot.scene
    # Use finger_link1 only; 3-fold symmetry means the other two give the same number.
    for node in scene.graph.nodes_geometry:
        T, geom_name = scene.graph[node]
        if not geom_name.startswith("finger_link1"):
            continue
        geom = scene.geometry[geom_name]
        verts = np.asarray(geom.vertices)
        verts_h = np.hstack([verts, np.ones((len(verts), 1))])
        verts_w = (T @ verts_h.T).T[:, :3]
        z = verts_w[:, 2]
        r = np.sqrt(verts_w[:, 0] ** 2 + verts_w[:, 1] ** 2)
        edges = np.linspace(Z_TIP_MIN, Z_TIP_MAX, N_Z_SLICES + 1)
        slice_r_mins = []
        for i in range(N_Z_SLICES):
            m = (z >= edges[i]) & (z < edges[i + 1])
            if m.sum() < 5:
                continue
            slice_r_mins.append(float(r[m].min()))
        if not slice_r_mins:
            return 0.0
        # "Widest gap" -> max r_min across the fingertip Z slices.
        return 2.0 * max(slice_r_mins) * 1000.0
    return 0.0


def find_crossings(qs, ds, target):
    diffs = np.asarray(ds) - target
    out = []
    for i in range(len(diffs) - 1):
        if diffs[i] * diffs[i + 1] <= 0 and diffs[i] != diffs[i + 1]:
            t = diffs[i] / (diffs[i] - diffs[i + 1])
            out.append(qs[i] + t * (qs[i + 1] - qs[i]))
    return out


def main():
    robot = yourdfpy.URDF.load(
        str(URDF),
        build_scene_graph=True,
        load_meshes=True,
        build_collision_scene_graph=False,
        load_collision_meshes=False,
        mesh_dir=str(URDF.parent),
    )

    qs = np.linspace(np.deg2rad(20), -np.pi - np.deg2rad(10), 801)
    ds = np.array([pendant_diameter_mm(robot, float(q)) for q in qs])

    # Print landmark values
    print(f"{'q1 (deg)':>10s}  {'q1 (rad)':>10s}  {'diameter (mm)':>14s}")
    for q_deg in [10, 5, 0, -15, -30, -45, -60, -90, -120, -150, -160, -170, -180]:
        q = np.deg2rad(q_deg)
        d = pendant_diameter_mm(robot, float(q))
        print(f"{q_deg:>10.1f}  {q:>10.4f}  {d:>14.3f}")

    open_cross = find_crossings(qs, ds, TARGET_OPEN_MM)
    close_cross = find_crossings(qs, ds, TARGET_CLOSED_MM)
    print(f"\nq1 where diameter == {TARGET_OPEN_MM} mm (OPEN):")
    for q in open_cross:
        print(f"  q1 = {q:+.4f} rad = {np.degrees(q):+.2f} deg")
    print(f"\nq1 where diameter == {TARGET_CLOSED_MM} mm (CLOSED):")
    for q in close_cross:
        print(f"  q1 = {q:+.4f} rad = {np.degrees(q):+.2f} deg")

    # Pick the operating range: the OPEN crossing closest to q=0, and the CLOSED
    # crossing inside the [open, fully-curled] sweep (typically the first close
    # crossing as we go more negative from open).
    def closest(cands, target):
        if not cands:
            return None
        return min(cands, key=lambda c: abs(c - target))

    q_open = closest(open_cross, 0.0)
    q_close = closest(close_cross, q_open if q_open is not None else 0.0)
    print(f"\nSuggested operating range:")
    print(f"  open  q1 = {q_open:+.4f} rad  ({np.degrees(q_open):+.2f} deg)" if q_open else "  open  -- not found")
    print(f"  close q1 = {q_close:+.4f} rad  ({np.degrees(q_close):+.2f} deg)" if q_close else "  close -- not found")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(np.degrees(qs), ds, "k-", lw=1.5)
    ax.axhline(TARGET_OPEN_MM, color="C0", ls="--", label=f"OPEN {TARGET_OPEN_MM} mm")
    ax.axhline(TARGET_CLOSED_MM, color="C3", ls="--", label=f"CLOSED {TARGET_CLOSED_MM} mm")
    for q in open_cross:
        ax.axvline(np.degrees(q), color="C0", ls=":", alpha=0.6)
    for q in close_cross:
        ax.axvline(np.degrees(q), color="C3", ls=":", alpha=0.6)
    if q_open is not None:
        ax.annotate(
            f"q1 = {np.degrees(q_open):+.2f} deg",
            (np.degrees(q_open), TARGET_OPEN_MM),
            xytext=(8, 8),
            textcoords="offset points",
            color="C0",
            fontsize=10,
            fontweight="bold",
        )
    if q_close is not None:
        ax.annotate(
            f"q1 = {np.degrees(q_close):+.2f} deg",
            (np.degrees(q_close), TARGET_CLOSED_MM),
            xytext=(8, -16),
            textcoords="offset points",
            color="C3",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xlabel("base_to_finger1 (deg)")
    ax.set_ylabel("pendant inscribed-circle diameter (mm)")
    ax.set_title("3FG15 pendant diameter vs joint angle")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = Path(__file__).parent / "3fg15_inscribed.png"
    fig.savefig(out, dpi=110)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
