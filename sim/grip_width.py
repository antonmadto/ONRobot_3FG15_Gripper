"""Pendant grip-diameter <-> finger joint angle mapping for the OnRobot 3FG15.

The 3FG15 pendant (and the URCap's grip/release commands) talk in *inscribed
inner-circle diameter* in mm — the widest cylinder that fits between the
fingertips' inner gripping faces. The URDF/MJCF models talk in the
`base_to_finger1` joint angle (0 = fully open, -2.792527 rad = fully closed;
NEGATIVE closes). This module converts between the two so a real command like

    grip 40        (close on a 40 mm object)
    release 60     (open to 60 mm)

can be mirrored exactly in simulation:

    q1 = diameter_to_q1(40.0)   # -> -2.6210 rad
    q1 = diameter_to_q1(60.0)   # -> -2.2812 rad

The table below was generated from the calibrated URDF geometry itself
(finger_link1-v1.stl swept through the joint, pendant convention: max over
fingertip Z-slices of the min radial distance to the tool axis — see
tools/calibrate_limits.py). It is monotone, so plain interpolation works.

Landmarks (model-derived):

    diameter    q1 (rad)     q1 (deg)
    141.5 mm     0.0000        0.0     (model fully open)
     60 mm      -2.2812     -130.7
     50 mm      -2.4484     -140.3
     40 mm      -2.6210     -150.2
     31 mm      -2.7925     -160.0    (URDF joint limit = model fully closed)

Caveats:
  * A commanded `grip 30` maps to -2.815 rad, slightly PAST the URDF limit;
    diameter_to_q1() clamps it to -2.792527 (~31 mm). The ~1 mm discrepancy
    is real: the model has no fingertip silicone.
  * Real pendant readings depend on the finger mounting position (1/2/3) and
    fingertip type. This table matches the configuration the URDF was
    calibrated against (fully open reads ~139-141 mm). Expect ~1-2 mm offsets
    on other configurations; re-run tools/calibrate_limits.py to recalibrate.
  * In MuJoCo, write the angle to ALL THREE finger joints (or drive ctrl[6]
    and step): the mimic coupling is a soft equality constraint, and
    mj_forward alone does NOT drag fingers 2 and 3 along. See
    ur5e_3fg15_mjcf/README.md, "The soft-constraint gotcha".
"""

from __future__ import annotations

import bisect

Q1_OPEN = 0.0
Q1_CLOSED = -2.792527  # URDF joint limit

# Monotone table: q1 descending from open toward closed, model-derived.
_TABLE_Q1 = [
    +0.0009, -0.0770, -0.1549, -0.2328, -0.3107, -0.3886, -0.4664, -0.5489,
    -0.6268, -0.7047, -0.7826, -0.8604, -0.9383, -1.0162, -1.0987, -1.1766,
    -1.2545, -1.3323, -1.4102, -1.4881, -1.5706, -1.6485, -1.7263, -1.8042,
    -1.8821, -1.9600, -2.0379, -2.1204, -2.1982, -2.2761, -2.3540, -2.4319,
    -2.5098, -2.5877, -2.6701, -2.7480, -2.8259, -2.9038, -2.9817, -3.0596,
    -3.1420,
]
_TABLE_D_MM = [
    141.50, 141.39, 141.07, 140.53, 139.78, 138.81, 137.62, 136.14, 134.52,
    132.70, 130.68, 128.47, 126.05, 123.44, 120.48, 117.49, 114.33, 111.01,
    107.52, 103.87, 99.85, 95.90, 91.83, 87.63, 83.33, 78.93, 74.43, 69.59,
    64.97, 60.30, 55.63, 50.98, 46.38, 41.88, 37.29, 33.22, 29.50, 26.29,
    23.76, 22.12, 21.50,
]


def _interp(x: float, xs: list[float], ys: list[float]) -> float:
    """Linear interpolation over ascending xs, clamped at the ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x)
    t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + t * (ys[i] - ys[i - 1])


# Ascending copies for interpolation.
_D_ASC = list(reversed(_TABLE_D_MM))
_Q_FOR_D_ASC = list(reversed(_TABLE_Q1))


def diameter_to_q1(diameter_mm: float) -> float:
    """Pendant inner-circle diameter (mm) -> base_to_finger1 angle (rad).

    Clamped to the URDF joint range [-2.792527, 0]. `grip 30` therefore
    returns the closed limit (~31 mm in the model).
    """
    q1 = _interp(float(diameter_mm), _D_ASC, _Q_FOR_D_ASC)
    return min(Q1_OPEN, max(Q1_CLOSED, q1))


def q1_to_diameter(q1: float) -> float:
    """base_to_finger1 angle (rad) -> pendant inner-circle diameter (mm)."""
    return _interp(float(q1), _TABLE_Q1[::-1], _TABLE_D_MM[::-1])


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("usage: python grip_width.py <diameter_mm>")
        print("       prints the base_to_finger1 joint angle for the sim")
        raise SystemExit(2)
    d = float(sys.argv[1])
    q1 = diameter_to_q1(d)
    print(f"pendant diameter {d:g} mm  ->  q1 = {q1:+.4f} rad "
          f"({q1 * 57.29577951308232:+.1f} deg)")
    print(f"model check: q1_to_diameter({q1:+.4f}) = {q1_to_diameter(q1):.1f} mm")
