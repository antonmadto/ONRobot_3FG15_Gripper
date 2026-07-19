# Handoff — UR5e + 3FG15 simulation project

*Written 2026-07-15 on the lab PC (Windows 11, the machine with Fusion 360 and the
OneDrive `2025 KFUPM` folder). This document is for continuing the work on another
PC. The **model itself** is documented in [README.md](README.md) — read that first
for anything about joints, actuators, collision geometry, or the performance
envelope. This file covers everything *around* the model: setup, project history,
the Fusion side, and what is still open.*

---

## 1. What to copy to the new PC

Copy the **whole parent folder** `gripper/3fg15ros2/`, not just this directory:

```
3fg15ros2/
├── 3fg15ros2.urdf          ← calibrated 3FG15 URDF — SOURCE OF TRUTH, read-only
├── meshes/                 ← base_linkg-v1.stl, finger_link1-v1.stl (mm units)
└── ur5e_3fg15_mjcf/        ← THE DELIVERABLE (this folder, fully self-contained)
```

The MJCF folder alone is enough to *load and simulate* (all asset paths are
relative, verified portable). But `verify.py`'s URDF companion checks re-derive
every gripper parameter from `../3fg15ros2.urdf` at run time — without it they
SKIP loudly and the run exits non-zero. If you must lay the tree out differently,
set the env var `URDF_3FG15` to the URDF's full path.

If the new PC syncs the same OneDrive account, everything is already there.

## 2. Environment setup on the new PC

Used here: **Python 3.10.11**, **mujoco 3.9.0** (pip). Nothing else is required
to simulate.

```
pip install mujoco==3.9.0
cd ur5e_3fg15_mjcf
python -m mujoco.viewer --mjcf=scene.xml     # interactive viewer
python verify.py                             # full check suite, ~2 min
```

`verify.py` must print `103 passed, 0 failed, 0 SKIPPED` and exit 0. Run it
**first thing** on the new machine — it pins the arm against Menagerie values,
re-derives the gripper from the URDF, and runs real grasp/retention tests, so it
doubles as an environment sanity check. A pass on the new PC means the transfer
is good.

Optional, only if you regenerate collision geometry: `pip install coacd trimesh`.
The 44 collision STLs in `assets/` were made with CoACD (finger: threshold 0.08,
seed 0, resolution 2000, 8 parts; base: threshold 0.08, resolution 800, 36 parts).

## 3. State of the deliverable

**Working and verified.** Elliptic friction cone, `impratio=100`, CoACD
decomposed collision geometry. Envelope (measured, adversarially reproduced):

- **Fit for: 0.1–3 kg objects, 30–60 mm, episodes ≲ 300 s.** 18/18 pick-and-place
  and 18/18 600-s holds inside that envelope.
- 7.5 kg is marginal (≈3/6 static, 6/12 trajectory). The 3FG15's rated 15 kg does
  **not** reproduce in sim.
- Retention is trajectory-dependent: gentle tool-down moves at 89 % joint-speed
  limit are fine; wide fast tilted swings drop everything, in every config.
- Grasp creep is never exactly zero (MuJoCo compliant contact) — indefinite
  static holds always fail eventually. This is MuJoCo's floor, not a bug.

Details, tables and drop times: README § "The honest envelope".

### Two traps that cost days — do not rediscover them

1. **Never collide the finger mesh as one convex hull.** MuJoCo convexifies
   collision meshes; the 3FG15 finger is a hook, so its hull bridges shank→pad
   with a ~48° facet. The finger joint axis is parallel to the tool axis, so the
   resulting axial contact force exerts zero torque about the finger joint —
   fingers never stall and objects are *ejected* (0/118 grasps, even with gravity
   off). That is why `assets/` has 8 decomposition parts per finger.
2. **MuJoCo's default `impratio=1` violates Coulomb friction** (a μ=1.0 box on an
   inclined plane slides at 18.8° instead of 45°). Grasped objects creep out at
   constant velocity and drop within minutes. Keep `impratio="100"
   cone="elliptic"` in the `<option>` — elliptic is universal Menagerie practice
   for manipulation.

### API gotcha for RL / IK code

The finger coupling (mimic) is equality-constraint based and **soft**: writing
`qpos[finger1]` + `mj_forward` does *not* move fingers 2/3 (errors up to ~96 mm
at the tip). Set all three qpos, or step the sim. `ctrl[6]` drives the gripper:
0 = open, −2.792527 = closed. `ctrl[0..5]` are the arm (Menagerie's actuators).

## 4. Known open items (deliberately not yet fixed)

Found by the final verification round, left open pending a decision:

1. **README's envelope lacks a dynamics dimension.** The 37/48 pick-and-place
   headline is one (gentle) trajectory. Across harsher realistic trajectories
   retention averages ~58 %, and one wide/fast/tilted trajectory scores 0/48.
   If you do RL, characterize retention vs. your own motion profile first.
2. **Object friction is inert.** `priority="1"` on the gripper pad geoms makes
   the pad's μ=1.0 authoritative for *every* contact — a greased (μ=0.05) and a
   rubber (μ=1.0) object grip identically. Fine for rigid pick-and-place; wrong
   if your task varies object friction. Fix would be removing `priority` and
   re-tuning `solimp` mixing — needs re-verification if done.
3. **Minor README overstatements:** 7.5 kg static hold is 3/6 (not 4/6 — box30
   also drops at 557 s); the 15 kg row reproduces as 0–2/6 depending on rig; the
   "chaos band" is *pessimistic* (nothing is truly ejected in some re-runs).
4. `noslip_iterations` was never systematically explored as an alternative creep
   remedy (an earlier round rejected it because it also stiffens the finger
   joint's frictionloss and made the servo erratic — but it was not re-tested
   after the cone change).

## 5. The Fusion 360 / ACDC4Robot side (context, this PC only)

The original plan was exporting the `UR7e v2` Fusion design via the ACDC4Robot
add-in (user's fork: github.com/antonmadto/Fusion360). That path *works now* but
was superseded by the Menagerie arm, which has correct masses. Facts you need if
you resume it:

- **UR7e = UR5e.** UR renamed the robot; same hardware, same DH. The Fusion
  design's six arm joints are **as-built joints** (`allAsBuiltJoints`), which
  stock ACDC4Robot never reads.
- **Never let the add-in switch the design to Direct mode** (stock versions do
  this at the top of `run()`): converting a parametric design with as-built
  joints direct→parametric or parametric→direct **destroys the six arm joints**.
  If it happens: close the document *without saving* and reopen from the cloud.
- The **App-Store copy** of the add-in on this PC
  (`%APPDATA%\Autodesk\ApplicationPlugins\ACDC4Robot.bundle\`) was patched to:
  not force Direct mode, read as-built joints (joint.py/link.py/acdc4robot.py/
  mjcf.py/sdf.py), and keep occurrence numbers in names (utils.py) so repeated
  components (the three fingers) get unique link names. The **GitHub-fork copy**
  (`%APPDATA%\Autodesk\Autodesk Fusion 360\API\AddIns\ACDC4Robot\`) only received
  the utils.py naming patch — **the as-built-joint patches are not in the fork /
  not pushed to GitHub yet.** Port them from the .bundle copy if you want them.
- Last successful Fusion export: `Documents\2025 KFUPM\UR7e\` (UR7e.urdf + STLs).
  Valid tree, but: chain is **rooted at the tool flange** (the six arm joints were
  defined child↔parent swapped in CAD), masses total **91 kg** (Fusion default
  steel; real robot+gripper ≈ 22 kg), all arm joints `continuous` with dummy
  effort/velocity, finger joint origins carry a spurious ~1.2 m offset. Usable
  only after fixing joint selection order + materials + limits in the design.
  `gripper\UR7e\` is an older broken export (arm joints missing); ignore it.

## 6. Verification provenance (why you can trust the numbers)

The model went through four build/verify rounds with independent adversarial
agents (~30 agents total, each writing its own probe scripts rather than trusting
`verify.py`):

- R1 built it; looked perfect; gripper actually could not grasp (0/118).
- R2 root-caused the convex-hull ejection and fixed it with CoACD. Confirmed by
  4 independent attackers (contact normals 0.73 axial → ~0.01; fingers stall,
  monotonic in object size).
- R3 found the impratio creep, shipped `impratio=100`; validated as *honest
  physics* by a gripper-free inclined-plane test, not as a tuned fudge.
- R4 A/B'd friction cones on realistic pick-and-place (elliptic 37/48 vs
  pyramidal 17/48), shipped elliptic, and hardened `verify.py` to a **25/25
  mutation score** (broken variants of the model — inverted mimic, moved flange,
  hulled fingers, reverted impratio, resized arm links… — all make it fail).

So: if you change anything, **run `verify.py`**; it was specifically built to
catch the failure modes that slipped through the first time. Its one blind spot
class: it certifies geometry/physics, not task-level retention on *your*
trajectories (see open item 1).

## 7. Suggested first steps on the new PC

1. Copy `3fg15ros2/` → run `python verify.py` → expect 103/0 and exit 0.
2. Open `scene.xml` in the viewer; drive `ctrl[6]` to −2.79 and back.
3. Before RL: script *your* pick-and-place motion profile and measure retention
   on it (open item 1). Decide whether object-friction realism matters for your
   task (open item 2).
4. If you also want the CAD-accurate arm from Fusion: port the .bundle add-in
   patches to the GitHub fork first, then fix the six joints' selection order and
   assign real materials in the design before re-exporting.
