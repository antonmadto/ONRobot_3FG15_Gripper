# UR5e + OnRobot 3FG15 — MuJoCo (MJCF) model

A Universal Robots UR5e arm with an OnRobot 3FG15 three-finger gripper mounted on
its tool flange, as a single self-contained MuJoCo model.

> **Start here if you are going to use this for RL:** the model is fit for
> **episodes up to roughly 300 s of simulated time**, holding **0.1–3 kg** objects
> of **30–60 mm**. Beyond that, every static grasp eventually fails — MuJoCo's
> contact constraint is compliant, so creep is never exactly zero. The payload
> ceiling is ~7.5 kg (marginal), **not** the 3FG15's rated 15 kg. Full measured
> numbers, including which object sizes eject and when things drop, are in
> [the honest envelope](#the-honest-envelope--read-this-before-using-the-model).

| File | What it is |
| --- | --- |
| `ur5e_3fg15.xml` | The combined robot model (arm + gripper). Relative asset paths only. |
| `scene.xml` | `ur5e_3fg15.xml` plus floor, light and skybox — **load this to view**. |
| `assets/` | 20 `.obj` (arm, from Menagerie) + 2 `.stl` (gripper, verbatim from `../meshes/`) + 44 `.stl` collision parts generated from those 2 (see [Collision geometry](#collision-geometry)). |
| `verify.py` | Verification script — arm fidelity vs upstream, URDF companion checks, real grasp tests held to equilibrium, and a realistic pick-and-place. Re-runnable, ~1m50s (the 300 s holds dominate). |
| `view_home.png`, `view_gripper_open.png`, `view_gripper_closed.png`, `view_grasp.png` | Reference renders. |
| `LICENSE-menagerie-ur5e` | Upstream licence for the arm model/meshes. |

## Provenance

**Arm** — [`mujoco_menagerie`](https://github.com/google-deepmind/mujoco_menagerie),
`universal_robots_ur5e/`, commit **`71f066ad0be9cd271f7ed58c030243ef157af9f4`**.
Bodies, inertials, collision geoms, actuators, defaults and the `home` keyframe are
kept **verbatim** from upstream. The only edits are the gripper subtree inserted
into `wrist_3_link` and the extra gripper actuator / keyframe entries.

> The UR5e is sometimes called a **UR7e** — same robot, renamed by UR when a
> software update raised the payload to 7.5 kg. This model is that robot.

**Gripper** — hand-converted from `../3fg15ros2.urdf` (the calibrated source of
truth) with meshes from `../meshes/`. The URDF was **not** run through MuJoCo's
URDF importer: the importer silently drops `<mimic>`, so the four bodies were
transcribed by hand and the coupling rebuilt with equality constraints. Every
link origin, mass, full inertia tensor, joint limit, damping and joint friction
is copied from the URDF unchanged.

**URDF companion checks (§7 of `verify.py`).** `verify.py` parses
`../3fg15ros2.urdf` **at test time** and re-derives, from the URDF itself rather
than from anything typed into the MJCF: every gripper mass, every inertial
origin, every **full inertia tensor**, every joint origin (xyz *and* rpy), axis,
range, damping, frictionloss, the `<mimic>` multiplier/offset, the `effort` →
`forcerange` mapping, and the declared mesh scale. It asserts **0 mismatches**.

Current result: masses and inertial origins exact to `0.0e+00`; inertia tensors
to max `3.71e-11`. The tensors are compared as **full 3×3 matrices**,
reconstructed from the compiled model's `body_iquat`/`body_inertia` — which
sidesteps the `ixy,iyz,ixz` (URDF) vs `ixy,ixz,iyz` (MuJoCo `fullinertia`)
**ordering trap** by building each matrix by *name* rather than by position.

> Two earlier revisions of this README were both wrong about this section, in
> opposite directions: one claimed these checks existed when they did not, and
> the correction then said re-deriving them "remains open work". They exist now,
> and they run on every invocation. If the URDF is unreadable at test time the
> section **skips loudly** (a `[SKIP]` line, a summary entry, and a **non-zero
> exit**) rather than passing silently — set `URDF_3FG15` to point at it.
>
> **Round 3's version of this claim was itself half-true**, which is the third
> way this section has been wrong. The `[SKIP]` line was printed, but the run
> still ended in `All checks passed` and **exit 0**, so in every automated
> context — the only context that matters for a claim like this — the skip was
> invisible. Verified in round 4: relocating the model away from the URDF now
> produces 6 `[SKIP]`s and **exit 1**.

The two source gripper meshes in `assets/` are **sha256-identical** to
`../meshes/`. They are authored in **millimetres** and every mesh — including the
generated collision parts — carries `scale="0.001 0.001 0.001"`, matching the URDF.

## Mounting

```
wrist_3_link
  └─ site attachment_site      pos "0 0.1 0"  quat "-1 1 0 0"
  └─ body tool_mount           pos "0 0.1 0"  quat "-1 1 0 0"   (identity to the site)
       └─ body base_link       quat "1 -1 0 0"   == URDF rpy (-pi/2, 0, 0)
            ├─ finger_link1
            ├─ finger_link2
            └─ finger_link3
```

The **-pi/2 rotation about X** between `tool_mount` and `base_link` is what aligns
the gripper's finger-reach direction (`base_link` **-Y**) with the flange **+Z**.
Verified numerically against the compiled model, and re-derived through the arm's
own kinematics rather than from the numbers typed in the XML:
`base_link` lands on the point 100 mm along `wrist_3_link`'s +Y to within 1e-9 m,
and the compiled `site -> base_link` rotation equals `rpy(-pi/2,0,0)` to
`||ΔR||_F = 4e-15`. Do not "fix" it.

## Joints

| # | Joint | Range (rad) | Notes |
| --- | --- | --- | --- |
| 0–5 | the six UR5e joints | Menagerie's | arm |
| 6 | `base_to_finger1` | −2.792527 … 0 | gripper, **driven** |
| 7 | `base_to_finger2` | −2.792527 … 0 | gripper, **follows** finger1 |
| 8 | `base_to_finger3` | −2.792527 … 0 | gripper, **follows** finger1 |

All three finger joints rotate about their local Z with `damping=0.1` and
`frictionloss=0.01` (the URDF's `<dynamics friction>`), as in the URDF.

## Actuators (7 total)

| # | Actuator | Joint | ctrlrange | Type |
| --- | --- | --- | --- | --- |
| 0–5 | the six arm actuators | the six arm joints | Menagerie's | `general` (unchanged) |
| 6 | `gripper` | `base_to_finger1` | −2.792527 … 0 | `position`, `kp=20`, `kv=1`, `forcerange=±20` |

`forcerange ±20` is the only actuator number that comes from the URDF (its
`effort="20"`). **`kp=20` and `kv=1` are inventions of this model** — the URDF
contains no actuator and no gains. They are *not* calibrated against the real
3FG15; see [Uncalibrated inventions](#uncalibrated-inventions-and-known-limits).
Fingers 2 and 3 are **not** actuated — the equality constraints drag them along.

### Sign convention — important

```
base_to_finger1 =  0        ->  fully OPEN
base_to_finger1 = -2.792527 ->  fully CLOSED
```

**Negative closes.** Measured on the compiled model, the true **inscribed
aperture** — the diameter of the largest cylinder that fits between the finger
pads, i.e. twice the distance from the tool axis to the nearest finger collision
material in the pad band — goes:

| `base_to_finger1` | inscribed aperture |
| --- | --- |
| 0 (open) | **134.75 mm** |
| −1.047 | 115.56 mm |
| −2.094 | 64.37 mm |
| −2.792527 (hard closed) | **24.28 mm** |

(The same measurement on the *true* mesh gives **135.500 → 25.033 mm**; the
collision decomposition is a uniform ~0.375 mm-per-side conservative, see below.
`verify.py` re-derives the true-mesh figures from `../meshes/finger_link1-v1.stl`
at test time and asserts both **magnitudes**, not merely that the aperture is
monotonic — an earlier suite asserted only monotonicity, so a mesh `scale` of
0.0011 silently moved the open aperture to 142.22 mm and still passed.)

> **This is an aperture. The fingertip-to-fingertip chord is not.** An earlier
> revision of this README quoted a "136.15 mm → 52.71 mm aperture"; that was the
> mean pairwise distance between the three fingertip *sites* — a chord across the
> fingertips, which is neither the grip diameter nor a quantity the gripper's
> specification talks about.

> **No aperture test can detect a q sign flip.** The aperture is **even in q** —
> measured: `r(+0.5) = 65.145 mm` vs `r(−0.5) = 65.150 mm`, `r(+2.0) = 34.925` vs
> `34.932` (worst difference 7.5e-3 mm, i.e. mesh-vertex resolution). The hub sits
> 30 mm off the tool axis and the finger's inner face is very nearly symmetric
> about the centre–hub plane, so rotating either way closes the gripper equally.
> What actually pins the convention is (a) the joint **range** `[-2.792527, 0]`,
> which makes only negative q reachable, and (b) the signed direction the fingers
> sweep (`verify.py` probes this: the fingertip sweep is ±17.782° for q = ∓0.5 —
> genuinely asymmetric, unlike the aperture).

## The `<mimic>` conversion

The URDF couples the fingers with `<mimic joint="base_to_finger1" multiplier="1.0"
offset="0.0"/>` on fingers 2 and 3. The **+1 multiplier is correct and
load-bearing.** MuJoCo has no `mimic`, so this becomes:

```xml
<equality>
  <joint joint1="base_to_finger2" joint2="base_to_finger1" polycoef="0 1 0 0 0"/>
  <joint joint1="base_to_finger3" joint2="base_to_finger1" polycoef="0 1 0 0 0"/>
</equality>
```

`polycoef = (a0 a1 a2 a3 a4)` enforces `joint1 = a0 + a1*y + a2*y² + …` with
`y = joint2`, so `0 1 0 0 0` is exactly `multiplier=+1, offset=0`. A `-1`
multiplier breaks the three-fold symmetry outright, and `verify.py` catches it
**four independent ways**: the polycoef read straight out of `eq_data`; the URDF
companion check (which compares against the URDF's *own* `multiplier="1.0"`
rather than a hard-coded `+1`); the stepped tracking residual `|q2−q1|`; and the
stepped fingertip-azimuth spacing.

> **The old behavioural mimic check was tautological, and is gone.** It called a
> helper that hand-wrote *all three* finger `qpos` and then called `mj_forward` —
> but `mj_forward` does not project `qpos` onto equality constraints (this
> README's own gotcha, below, and `verify.py`'s first mimic assertion, prove it).
> So the helper could only ever read back the numbers it had just written; it
> could not detect a wrong multiplier at all. The replacement drives **only the
> one actuated joint** and **steps the sim**, so fingers 2 and 3 arrive wherever
> the equality constraints actually put them. Nothing writes their `qpos`.

### ⚠ The soft-constraint gotcha

These are **soft** constraints, solved during `mj_step`. Writing
`data.qpos[finger1]` and calling `mj_forward` **does not drag fingers 2 and 3
along** — `mj_forward` does not project `qpos` onto equality constraints. The
error is not small. Measured across the joint range, fingers 2/3 are left at
whatever they were, giving:

* worst fingertip **position** error: **95.7 mm**
* worst finger **orientation** error: **160.0°**

Either step the sim (residual while stepping ≈ 1.6e-2 rad transient during a ramp,
≤ 1e-3 rad settled), or set all three `qpos` entries yourself. `verify.py` asserts
this failure mode explicitly so it stays documented rather than surprising.

> A related trap: the `home` keyframe defines only the robot's 9 `qpos`. If you add
> a free-floating object, `nq` grows and **MuJoCo zero-pads the keyframe**, teleporting
> your object to the world origin with a zero quaternion. Set its `qpos` explicitly
> after `mj_resetDataKeyframe`.

## Collision geometry

MuJoCo collides the **convex hull** of a mesh. For this gripper that is fatal if
applied to a whole finger, because the 3FG15 finger is a **hook**: a slim shank at
r ≈ 8 mm near the hub and the actual gripping pad far out at r ≈ 67.75 mm, held at
constant radius over y = −140…−170 mm (a genuinely radial gripping face). Hulling
the finger whole bridges shank to pad with a single straight facet at **47.7° to
the tool axis**, which:

* swallowed up to **37.9 mm** of grasp radius (at y = −134 mm the true surface is at
  r = 68.20 mm, the hull's at 30.29 mm; over the flat pad face at y = −141 mm it is
  67.75 mm true vs 37.81 mm hulled);
* turned the grip normal from radial into **axial**. Measured on the pre-fix model
  over 98 object–finger contacts: mean `|n·axis| = 0.732`, mean `|n·radial| = 0.681`.

> **Round 4 note — the decisive difference is *not* that the normal is axial.**
> The shipped model produces axial contacts too (see
> [the cone section](#cone-elliptic-round-4--this-replaced-round-3s-pyramidal)); the
> real 3FG15 is a hook and objects are *meant* to seat into it. What makes R1's
> axial contacts pathological is that they sit on a surface **the finger does not
> have**. Measured: R1's contacts land **17.3 mm** (force-weighted) from the
> nearest real triangle of `finger_link1-v1.stl`; the shipped model's land
> **0.162 mm** out — closer to real material than even the pyramidal cone's
> (0.272 mm). Structurally, and with no simulation involved: **44.2%** of the R1
> hull's reachable surface is more than 5 mm from any real material (max
> 23.3 mm), versus **0.0%** for the shipped 8-part cover (max 4.577 mm, and only
> **1.664 mm** inside the gripping-pad band).*

That is fatal specifically because the finger joint axis is **parallel to the tool
axis**, so an axial contact force exerts exactly zero torque about the finger joint
and cannot resist closing. The fingers plowed straight through objects to full
closure while dumping axial force into them. Measured on the pre-fix model: **0 of
10 objects retained**, with `q1` pinned at −2.7918 for *every* object size — no
stall, no dependence on the object at all.

**Both** gripper links therefore use a **convex decomposition** (CoACD) instead of a
single hull. Visual geoms (group 2) remain the true meshes throughout.

| | true mesh | single hull | **decomposition used** | old collider |
| --- | --- | --- | --- | --- |
| `finger_link1` | 12.42 cm³ | 52.68 cm³ (**4.241×**) | **8 parts, 16.71 cm³ (1.345×)** | the single hull |
| `base_link` | 494.70 cm³ | 754.80 cm³ (1.526×) | **36 parts, 557.73 cm³ (1.127×)** | cylinder, 1133.0 cm³ (**2.290×**) |

Both decompositions are verified **strict covers** of their source mesh, and
`verify.py` re-checks this on every run: every one of the 7006 / 23571 source
vertices lies inside some part (worst gap 2.7e-4 mm). The cover test is
two-sided — a companion gate asserts the parts are not *inflated* either
(`≤ 1.45×` the source volume). The finger decomposition tracks the true gripping
surface to within **0.375 mm per side** at every joint angle (uniformly
*conservative* — the collider is a hair fatter than the real finger, never
thinner). The parts are authored in the same millimetres as
the source STL and carry the same `scale`, so **each collision geom keeps exactly
the `pos`/`quat` of its visual counterpart** — the URDF origins are untouched.

### Why `base_link` is no longer a cylinder

The previous revision replaced the base mesh with a cylinder (r = 56 mm, length
115 mm) and justified it thus: *"The mesh's convex hull would swallow the whole
volume between the fingers, making grasping impossible."*

**That rationale is factually inverted.** Measured:

* `base_link`'s mesh **and** its convex hull both end at **y = −112.05 mm**. The
  fingers span **y = −111 … −169.45 mm**. The volume "between the fingers" is at
  y < −112, where the base has **no geometry of any kind**. No base collider —
  mesh, hull or cylinder — can reach the grasp region, so the hull cannot swallow it.
* Far from being smaller, the cylinder was **1.501× the hull's volume** and
  **2.290× the mesh's** — it was the *most* intrusive of the three options, not
  the least.
* What the hull actually got wrong was the base's **narrow waist** (the mesh is
  r = 35.5 mm over y = −80…−20 mm); the hull fills that to ~55 mm and the cylinder
  to 56 mm. That region is up near the flange and never touches a grasped object,
  but it does decide whether the gripper can reach into tight spaces.

The 36-part decomposition preserves the waist and is the most faithful option
(1.127× vs 1.526× hull vs 2.290× cylinder). Consistent with the analysis above,
swapping the base cylinder for the decomposition changed the grasp results by
**exactly nothing** — the base collider never touches a grasped object.

### Why there is no finger–finger `<exclude>`

The previous revision excluded finger–finger contacts, reasoning that the fingers'
hulls "would fight the equality constraints near full closure". That was an
artefact of the fat hulls. With the real geometry, measured over the full closing
sweep:

* true mesh-to-mesh clearance **never drops below 3.06 mm** (≈8 mm for most of the
  sweep; 3.06 mm only at hard closure);
* with the exclusion removed, peak finger–finger contact force is **0.000 N**, `q1`
  still reaches the −2.792527 limit, and the mimic residual is unchanged.

The exclusion was inert, so it is **gone** — keeping it would silently hide genuine
interpenetration if the geometry ever changed.

## Solver settings for grasping (`impratio`)

`<option impratio="100">` and the pads' `condim="4"` / `solimp="0.95 0.99 0.001"`
/ `priority="1"` are **required for grasps to hold**, and are not cosmetic.

MuJoCo's friction constraints are *soft*. A contact the solver considers **stuck**
still leaks tangential velocity `v = R*f`, where the regularisation `R` shrinks as
`impratio` grows. At MuJoCo's default `impratio=1` a held object creeps out at a
**constant** velocity — never decelerating — while every contact sits at only ~6%
of its friction cone, i.e. nominally stuck rather than sliding. Measured creep on
a 1 kg cylinder in a static hold with the arm pinned:

| impratio | 1 | 5 | 10 | 30 | 100 |
|---|---|---|---|---|---|
| creep (mm/s) | 0.732 | 0.1463 | 0.0732 | 0.0244 | 0.0072 |
| creep x impratio | 0.73 | 0.73 | 0.73 | 0.73 | 0.72 |

An exact inverse law, and **independent of the friction coefficient** (identical
creep at mu = 1.0/1.5/2.0). That is why this is fixed in the *solver*, not by
inventing sticky pads: raising mu was measured to **hurt**, not help. Solver
iterations make no difference (identical to 4 dp at 100/200/400), so it is not
masking a convergence failure.

`impratio>1` is universal Menagerie practice for manipulation (robotiq_2f85,
shadow_hand, wonik_allegro, aloha, tidybot use 10; leap_hand uses 100).

## Cone: `elliptic` (round 4 — this replaced round 3's `pyramidal`)

The model uses `cone="elliptic"`, matching every CPU manipulation model in
Menagerie. **Round 3 shipped the default pyramidal cone and justified it with two
claims that were both false. They are corrected here rather than quietly
deleted, because the wrong version of this table was the model's headline
argument for a whole round.**

**False claim 1 — the numbers.** Round 3's README said elliptic takes
`mean |n·axis| 0.002 → 0.49` with `contacts 3 → 15`, and printed `0.4922` in a
table as a *mean*. Re-measured over 12 objects at 1 kg at the shipped seeding:

| | round 3 claimed | actually measured |
|---|---|---|
| elliptic suite **mean** `\|n·axis\|` | 0.49 | **0.2168** |
| elliptic **worst object** | (quoted as the mean) | 0.6836 (cyl40) |
| objects breaking the `<0.05` gate | implied suite-wide | **6 of 12** — every sphere, plus box30 and cyl60, stay at 0.003–0.035 |
| contact count | "3 → 15" | pyramidal 3–15, elliptic 3–25, *by object*; the two numbers were from different objects |

**False claim 2 — the precedent.** Round 3 cited `anymal_c_mjx.xml` and
`go2_mjx.xml` as precedent for pyramidal + `impratio=100`. Both are **MJX/GPU**
configs with `iterations=1`. Read first-hand from upstream `mujoco_menagerie`
(`raw.githubusercontent.com`, round 4):

| upstream file | `cone` | `impratio` | `iterations` |
|---|---|---|---|
| `robotiq_2f85/2f85.xml` | elliptic | 10 | default |
| `robotiq_2f85_v4/2f85.xml` | elliptic | 10 | default |
| `shadow_hand/{left,right}_hand.xml` | elliptic | 10 | default |
| `wonik_allegro/{left,right}_hand.xml` | elliptic | 10 | default |
| `aloha/aloha.xml` | elliptic | 10 | default |
| `leap_hand/{left,right}_hand.xml` | elliptic | **100** | default |
| `anybotics_anymal_c/anymal_c.xml` (**CPU**) | **elliptic** | **100** | default |
| `anybotics_anymal_c/anymal_c_mjx.xml` *(round 3's citation)* | pyramidal | 100 | **1** |
| `unitree_go2/go2.xml` (**CPU**) | **elliptic** | **100** | default |
| `unitree_go2/go2_mjx.xml` *(round 3's citation)* | pyramidal | 100 | **1** |

Round 3 cited the two GPU files and not their CPU siblings sitting in the same
directories — and **those siblings use `elliptic` + `impratio=100`, which is
exactly what this model now ships**. The only Menagerie models using a pyramidal
cone with `impratio=100` are MJX configs tuned for a single solver iteration.
`leap_hand` is the direct manipulation precedent for elliptic + `impratio=100`.

The decision does not rest on precedent either way — it rests on the measured
outcomes below. But the precedent, read properly, points the same way.

**And the invariant was never the goal.** Round 2's "grip normals must be radial
(`|n·axis| < 0.05`)" was a *proxy* for *"the finger is not ejecting the object"*.
The real 3FG15 is a **hook/claw**: objects are *meant* to seat into it and gain
form closure — that is what the shape is for, and it is why the real device holds
15 kg on only ~240 N of grip. So `|n·axis| > 0` is not automatically a
regression, and the proxy must not outrank the outcome. Judged on outcomes,
pyramidal loses on every one that matters:

| metric (measured, round 4) | pyramidal@100 | **elliptic@100** | elliptic@10 |
|---|---|---|---|
| **realistic 3-leg pick-and-place, 12 objects x 4 masses** | 17/48 | **37/48** | 36/48 |
| — of which boxes | 5/16 | **14/16** | 13/16 |
| — at 0.1 / 1.0 / 3.0 / 7.5 kg | 9 / 6 / 1 / 1 | **11 / 10 / 10 / 6** | 11 / 10 / 10 / 5 |
| **static hold to failure, 1 kg, 6 objects, 1800 s cap** | 5 of 6 drop (324–1514 s) | **5 of 6 held to 1800 s** | 6 of 6 drop (159–972 s) |
| **cylinder diameter x closure-ramp grid (96 cells)** | 14 eject | **3 eject** | 3 eject |
| — chaotic (ramp-dependent) diameters | 7 of 16 | **2 of 16** | 2 of 16 |
| retained after close+lift, 12 objects | 12/12 | 12/12 | — |

`elliptic@10` is the exact Menagerie precedent and was tested as a third arm. It
matches elliptic@100 on formation and on the trajectory, but is **markedly worse
on the static hold** (6/6 drop vs 1/6) — the `impratio=100` finding from round 3
survives the cone change and is independent of it.

### Elliptic is *not* round 1's pathology returning

Round 1's fingers also produced axial contacts (`|n·axis| ~ 0.73`) and that model
could not grasp at all. Both configurations have `|n·axis| > 0`, so the two must
be told apart by something other than the proxy. They are physically opposite,
and four independent measurements say so.

**1. Where the contact actually sits.** MuJoCo collides a mesh's *convex hull*,
and hulling the hook whole invents a facet bridging the shank to the pad. A
contact can only land on the collider's surface, so the honest question is: how
far is that surface from real material on `finger_link1-v1.stl`? Measured by
mapping every contact back into the source STL's own frame (force-weighted over
12 objects at 1 kg):

| | force-weighted distance from the nearest **real** triangle | retained |
|---|---|---|
| R1 whole-hull + elliptic | **17.306 mm** (max 19.187) — a surface that does not exist | 6/12 |
| decomposition + pyramidal | 0.272 mm | 12/12 |
| **decomposition + elliptic (shipped)** | **0.162 mm** (max 0.447) | **12/12** |

Elliptic's axial contacts sit *closer* to real material than pyramidal's own
contacts do. They are on the hook's genuine inner face — this is case (ii), form
closure, not case (i), ejection off an invented bridge.

**2. The same thing, without any simulation.** Sampling the collider's reachable
outer surface and measuring its distance to the source STL is a property of the
geometry alone:

| collider | max off real material | median | >5 mm off |
|---|---|---|---|
| R1 whole hull (1228 facets, 52.68 cm³ vs the mesh's 12.42 cm³) | **23.317 mm** | 3.797 mm | **44.2%** |
| shipped 8-part CoACD cover | 4.577 mm | 0.430 mm | **0.0%** |
| — restricted to the gripping-pad band | **1.664 mm** | 0.390 mm | 0.0% |

R1's collider is *fictional over 44% of its surface*. The shipped one is never
more than 1.7 mm off inside the band where grasping actually happens. (The
shipped cover's 4.577 mm worst case is at the finger **root**, ~120 mm along the
tool axis, not on the pad.)

**3. The fingers still stall, and R1's do not.** With the R1 hull, `q_stall` is
`-2.3189` for *every* object from box30 to sph50 — identical to 4 decimal places,
because the fingers are jamming on each other's fictional hulls, not on the
object. Objects are *launched*: final displacement 0.88–2.04 **metres**. With the
shipped decomposition + elliptic, stall varies with object size and every object
is retained.

**4. Stall is still monotonic in object size** — for boxes and spheres, on a fine
sweep (30→58 mm in 4 mm steps), under elliptic exactly as under pyramidal.
*Cylinders are the honest exception, under **both** cones* — see the limits
section.

## The honest envelope — read this before using the model

Slip is measured in the gripper frame. The home pose points the tool **straight
down**, so gravity acts **along the tool axis**: the pure pull-out direction.
That is the worst case, and it is what every number below is measured in.

### The one sentence that matters for RL

**This model is fit for episodes up to roughly 300 seconds of simulated time.**
Inside that window a 0.1–3 kg object of 30–60 mm is held reliably (18/18 on a
realistic pick-and-place; 7/7 through a 1800 s static hold at 0.2 kg). Beyond it,
every static grasp eventually fails — not because the gripper is wrong but
because **MuJoCo's contact constraint is compliant, so creep is never exactly
zero**. If your episodes are minutes long, this model is fine. If you are
building something that must hold a part still for an hour, no `impratio` will
give you that, and you should not believe any model that claims it.

### Realistic pick-and-place (the headline metric)

3 legs, home → A → B → home, quintic time-scaled, duration 2.31 s. The leg times
are calibrated against the **achieved** peak joint velocity, not the commanded
one — the PD actuators lag the reference, so commanding 89% only achieves ~72%.
Measured free-space: peak |qvel| **2.791 rad/s = 89% of the real UR5e's 180 °/s
limit**, peak tool linear acceleration **6.9 m/s²**. Carrying a payload the tool
acceleration rises with mass (the object's reaction perturbs the arm): 6.9 m/s²
at 0.1–1 kg, 7.0–12.2 at 3 kg, **up to 20.5 m/s² at 7.5 kg**. Success = still in
the fingers **and** < 20 mm slip at the end. 12 objects (box/cyl/sph, 30–60 mm) ×
4 masses:

| | 0.1 kg | 1.0 kg | 3.0 kg | 7.5 kg | total |
|---|---|---|---|---|---|
| **elliptic@100 (shipped)** | 11/12 | 10/12 | 10/12 | 6/12 | **37/48** |
| pyramidal@100 (round 3) | 9/12 | 6/12 | 1/12 | 1/12 | 17/48 |
| elliptic@10 | 11/12 | 10/12 | 10/12 | 5/12 | 36/48 |

The 11 shipped-model failures are concentrated: **cyl30 fails at every mass** and
cyl40 at 1–3 kg (both are 70 mm-tall cylinders that seat on the finger root, see
below); the rest are the 7.5 kg row.

### Static hold — time to drop

Arm pinned, gravity only. "Drop" = lost all finger contact.

| mass | pyramidal@100 | **elliptic@100 (shipped)** |
|---|---|---|
| 0.1 kg | 4/6 held to 600 s; sph40 **281 s**, sph50 **575 s** | **6/6 held to 600 s** (creep 0.0001–0.0046 mm/s) |
| 1.0 kg | 3/6; box40 **514 s**, sph40 **324 s**, sph50 **331 s** | **6/6 held to 600 s** (0.0020–0.0102 mm/s) |
| 1.0 kg, 1800 s cap | 1/6; drops at **324–1514 s** | **5/6**; sph40 drops at **1588 s** |
| 3.0 kg | 1/6; drops at **20–528 s** | **6/6 held to 600 s** (0.0059–0.0234 mm/s) |
| 7.5 kg | **0/6**; drops at **3–229 s** | 4/6; sph40 **359 s**, sph50 **508 s** |
| 15 kg | 0/6; drops at **0–94 s** | 2/6; drops at **0–263 s** |

Under `verify.py`'s own protocol (close, lift 0.35 rad, hold) at 0.2 kg with a
1800 s cap, the shipped model holds **7/7** (final displacement 3.3–17.6 mm)
where the round-3 pyramidal cone holds **1/7**, dropping the rest at **282–946 s**.

### Payload ceiling

- **7.5 kg** (the UR7e's rating): **6/12 on the trajectory**, 9/12 still in
  contact; **4/6 on a 600 s static hold**. Usable but marginal.
- **15 kg** (the 3FG15's datasheet rating): **2/12 on the trajectory**, 2/6 on a
  static hold. **This model does not reproduce the 3FG15's rated payload.** Round
  3's README inferred a "breakaway at 143.0 N ≈ 14.6 kg, close to the real
  3FG15's 15 kg rating" from a quasi-static pull ramp (5 N/s, gravity off). That
  inference does not survive a dynamic test and should not be relied on.
- Re-measured on cyl40 with the same quasi-static ramp, the two cones tell
  opposite stories about their own honesty:

  | | quasi-static breakaway | implied payload | actual dynamic ceiling |
  |---|---|---|---|
  | pyramidal@100 | 122.6 N | 12.5 kg | drops 7.5 kg in **3–229 s** — the ramp **over-promises by ~2×** |
  | **elliptic@100 (shipped)** | 65.2 N | **6.7 kg** | 7.5 kg marginal, 15 kg fails — **the ramp agrees** |

  A slow pull ramp lets the grasp re-seat continuously, so it measures the
  friction cone at a frozen configuration rather than a payload. It flattered the
  pyramidal cone precisely because that cone's failure mode is *time-dependent
  creep*, which a quasi-static test cannot see. On the shipped model the
  quasi-static and dynamic pictures now agree, which is the more trustworthy
  state of affairs even though the number is smaller.
- Note that 3–15 kg inside a 30–60 mm shape is **density-absurd** (7.5 kg in a
  30 mm sphere is ~530,000 kg/m³, ~500× osmium). Those rows are solver stress
  tests, not scenarios.

### The chaos band — grasp formation is not perfectly smooth

Cylinder diameter 30–60 mm in 2 mm steps × 6 closure-ramp times (0.3–3.0 s), 96
cells, "eject" = not gripped after closure:

| | cells ejecting | diameters ejecting at ≥1 ramp | ramp-dependent diameters |
|---|---|---|---|
| pyramidal@100 | 14/96 (14.6%) | 40, 42, 44, 46, 48, 50, 52 | 7 of 16 |
| **elliptic@100 (shipped)** | **3/96 (3.1%)** | **44, 48** | **2 of 16** |
| elliptic@10 | 3/96 (3.1%) | 44, 50 | 2 of 16 |

Elliptic shrinks the band ~5× but **does not eliminate it**. On the shipped
model, a 44 mm cylinder ejects at a 3.0 s closure ramp but grips at every faster
ramp, and a 48 mm one ejects at 1.8 s and 3.0 s. **A slower closure can eject
where a faster one holds** — there is no monotone ramp→outcome rule. No diameter
ejects at *every* ramp. If you sweep object size in an RL curriculum, expect
isolated holes rather than a clean threshold.

### Cylinders are the awkward family

Stall angle is monotonic in object size for **boxes and spheres** (verified on a
fine 30→58 mm sweep, under both cones). It is **not** monotonic for cylinders
under **either** cone:

```
cyl + pyramidal  30:-2.368  34:-2.278  38:-2.526  ...   <- breaks at 34->38
cyl + elliptic   ... 38:-2.212  42:-2.118  46:-2.499    <- breaks at 42->46
```

This is geometric, not a cone artefact: every test cylinder is **70 mm tall
regardless of diameter**, so it always protrudes ~35 mm up into the gripper's
throat (to ~120 mm along the tool axis, above the 140–170 mm gripping-pad band)
and can catch on the finger root. `verify.py` used to assert `cyl40 < cyl60` and
pass; that two-point sample was passing by luck of where it landed, not because
the property held. It now asserts monotonicity only for boxes and spheres, where
it is real.

### Creep never reaches zero, and its trend is not a clean classifier

MuJoCo's friction constraint is compliant: `v = R*f`, and `R -> 0` only as
`impratio -> infinity`. At `impratio=100` the shipped model's terminal creep is
**0.0005–0.0090 mm/s** at 0.2 kg — 2–32 mm/hour. That is why long holds
eventually fail, and why the 300 s figure above is a real boundary rather than a
formality.

Two honest caveats that took a round to find:

1. **The grasp SETTLES, over ~100–200 s.** With elliptic the object seats into
   the hook and *then* stops. Creep on cyl40, fitted in successive windows:

   | window (s) | 40–60 | 100–150 | 250–300 | 450–500 | 550–600 |
   |---|---|---|---|---|---|
   | **elliptic** | 0.2668 | 0.0092 | 0.0017 | 0.0017 | 0.0017 |
   | pyramidal | 0.0026 | 0.0050 | 0.0103 | 0.0128 | 0.0117 |

   Judging at 60 s — as round 3's suite did — reads elliptic's one-time re-seat
   as a leak and passes pyramidal's real leak because it has not got going yet.
   **It gets both models exactly backwards.** The hold is now 300 s.

2. **"Creep must decay" is not a valid gate**, tempting though it is. Measured
   with standard errors on the fits (se = 0.0001–0.03 mm/s, so the trend really
   is resolvable), the *shipped* model has 2 of 7 objects whose creep grows
   significantly — box30 0.0071→0.0090 and sph40 0.0014→0.0033 mm/s — and both
   still hold past 1800 s. A decay gate would fail the model it certifies, over
   9 µm/s. Creep here is small and slightly non-monotone; the honest gate is the
   **outcome at a stated horizon**, which is what `verify.py` now uses.

## Deviations from the URDF

The URDF is reproduced exactly in every number it actually specifies. The
following are things the URDF does **not** specify, or cannot express — this is the
complete list, not a selection:

| # | Deviation | Why |
| --- | --- | --- |
| 1 | `finger_link1` collision = 8-part convex decomposition, not the raw mesh | MuJoCo hulls meshes; the hull destroys the grasp (above) |
| 2 | `base_link` collision = 36-part convex decomposition, not the raw mesh | same; also replaces a wrong cylinder |
| 3 | `<mimic>` → `<equality><joint polycoef>` | MuJoCo has no `mimic`. **Soft**, not rigid (see gotcha) |
| 4 | `armature="0.001"` on the finger joints | **Invented.** The URDF has no armature. Aids solver conditioning |
| 5 | `kp=20`, `kv=1` on the gripper actuator | **Invented.** The URDF has no actuator or gains |
| 6 | `friction="1.0 0.005 0.0001"` on gripper collision geoms | **Invented.** A URDF has no contact-friction concept (its `<dynamics friction>` is *joint* friction and *is* transcribed, as `frictionloss`). Sliding 1.0; torsional/rolling are MuJoCo's defaults |
| 7 | URDF `velocity="3.14"` rad/s is **not enforced** | MuJoCo has no per-joint velocity limit. Measured: a step command to full close peaks at **37.9 rad/s — 12.1× over the URDF limit**. `verify.py` §7 reports this as a `NOTE` (a permanent limitation, not a skipped check) rather than asserting it |
| 8 | `maxhullvert="64"` on collision meshes | Performance; caps hull vertices |
| 9 | `<option integrator="implicitfast" impratio="100">`, pad `condim=4` / `priority=1` / `solimp="0.95 0.99 0.001"` | MuJoCo solver choices with no URDF counterpart. **Required for grasps to hold** — see [Solver settings](#solver-settings-for-grasping-impratio) |
| 10 | Materials, `fingertip*` sites, the `home` keyframe | Presentation / convenience; no URDF counterpart |
| 11 | Mount onto Menagerie's `attachment_site` | The URDF only says "attach `tool_mount` to the flange" |

## Uncalibrated inventions and known limits

Read this before trusting any force number out of this model.

* **`kp=20` / `kv=1` are uncalibrated guesses.** They, not the URDF, set the grip
  force in practice: a `position` actuator delivers `kp*(ctrl − q)`, and it only
  reaches the URDF's ±20 N·m ceiling once the tracking error hits 1.0 rad.
* **The model can grip far harder than the real gripper.** Measured total normal
  force with `ctrl` held at the closed limit: 144.6 N on a 40 mm cylinder, 309.1 N
  on a 60 mm disc, and **~800 N on a 110 mm disc**, where the actuator saturates at
  the URDF's ±20 N·m. OnRobot's published grip force for the 3FG15 is **10–240 N**,
  so this model over-grips by roughly **1.3× on mid-size objects and up to ~3.3× at
  saturation**. *(The 240 N figure is OnRobot's published spec; it could not be
  re-verified from this machine — no network access. The measured model-side numbers
  above are all reproducible with `verify.py`.)*
* **`armature=0.001` is invented** and has no physical basis in the URDF.
* **The 3.14 rad/s velocity limit is not enforced** (12.1× over, measured).

> **The inventions are now *pinned*, not *validated*.** `verify.py` §9d asserts
> `kp=20`, `kv=1` and `armature=0.001` explicitly, labelled as inventions. This
> does **not** make them correct — there is no ground truth to check them
> against, and none of them is calibrated. It only means a change to them has to
> be a deliberate edit rather than a silent drift, and that this list stays the
> complete inventory. A mutant that changes `kp` is caught as *"you changed an
> invented number"*, never as *"that number is wrong"* — the suite cannot tell
> you the latter, and does not pretend to.
* **Arm mass is 20.994900 kg — Menagerie's figure, not UR's.** UR's datasheet says
  **20.6 kg**. The ~0.39 kg gap is inherited from upstream Menagerie, not introduced
  here; it is left alone deliberately so the arm stays bit-identical to upstream.
* **Minimum graspable size ≈ 24–25 mm — for objects that cannot cock.** At hard
  closure the inscribed aperture is **24.28 mm on the collider** (25.03 mm on the
  true mesh; the collider is a uniformly ~0.375 mm/side conservative cover). The
  collider figure is the one the simulation acts on. Smaller objects are not
  *pinched* — the fingers run to their joint limit. `verify.py` keeps a 20 mm
  **sphere** as the negative control. It used to keep a 20 mm **cube**, which is
  wrong: a cube's face diagonal is 28.28 mm and its space diagonal 34.64 mm, both
  larger than the aperture, so a cube that cocks **jams and is legitimately
  retained**. Measured on the shipped model, box20 rotates **22.0°** during
  closure and is then held (3 contacts, 2.3 mm slip, 2.5 N). That is real
  physics, but it made the control measure *"did the cube happen to cock"*.
  Under round 3's pyramidal cone the cube happened to fall out, which is why this
  was never noticed. A sphere presents the same width in every orientation;
  sph20 drops under both cones with Fmax = 0.0 N, and so do 22 and 23 mm spheres,
  so the control is not sitting on a boundary either. **Practical consequence:
  non-convex or elongated objects below 25 mm may still be retained by jamming.**
* **Object length matters, not just diameter.** The throat narrows toward the hub
  (r ≈ 45 mm at y = −121 mm), so a long large-diameter object can foul the finger
  shanks even though its diameter fits the pads. A 100 mm × 70 mm cylinder starts
  *interpenetrating* the open fingers; a 100 mm × 30 mm disc grips fine.
* **CoACD is not bit-deterministic.** Re-running the decomposition with identical
  settings gave 32 vs 36 base parts across runs. The parts committed to `assets/`
  are the ones the model and all numbers here refer to; regenerating them may shift
  the last digits. `verify.py` pins the part **count** (8 / 36), so a regenerated
  decomposition will fail the suite and must be re-baselined deliberately.
* **Creep is not zero and cannot be.** MuJoCo's compliant contact gives `v = R*f`,
  which vanishes only as `impratio → ∞`. `verify.py` gates the terminal creep
  *rate* at 0.02 mm/s rather than at 0; the shipped model sits at
  0.0005–0.0090 mm/s at 0.2 kg. **A held object still leaves eventually.** This
  is a property of the contact model, not a bug, but it means **long static holds
  are not physical** in this model — see
  [the honest envelope](#the-honest-envelope--read-this-before-using-the-model)
  for the measured time-to-drop at each mass, and note the model's fitness
  boundary is **~300 s of simulated time**.
* **`verify.py`'s arm pin is against Menagerie, not against UR.** §4 proves the
  arm is bit-identical to upstream `71f066ad`. It does **not** prove the arm is
  right — if upstream is wrong about the UR5e, this model is wrong in exactly the
  same way, and the 20.9949 vs 20.6 kg mass gap above is a known instance of that.
* **The grasp suite uses 0.2 kg objects.** The retention numbers in §10 are at
  that mass. §10b (pick-and-place) additionally runs 0.1 / 1.0 / 3.0 kg. The
  7.5 kg and 15 kg figures in
  [the honest envelope](#the-honest-envelope--read-this-before-using-the-model)
  come from a separate rig and are **not** re-run by `verify.py`.
* **The payload ceiling is ~7.5 kg, marginally — not the 3FG15's rated 15 kg.**
  Round 3's README inferred "breakaway at 143.0 N ≈ 14.6 kg, close to the real
  3FG15's 15 kg rating" from a quasi-static pull ramp. **That inference does not
  survive a dynamic test**: at 15 kg the shipped model succeeds on 2/12 of the
  pick-and-place matrix and 2/6 of a 600 s static hold. The quasi-static
  breakaway number is a property of the friction cone at a frozen configuration,
  not a payload rating, and it should not be quoted as one. On the shipped model
  the same ramp gives **65.2 N ≈ 6.7 kg** on cyl40 — which *does* agree with the
  dynamic ceiling. See
  [payload ceiling](#payload-ceiling).
* **Grasp formation has a small chaotic band.** 3/96 cells of a cylinder
  diameter × closure-ramp grid eject on the shipped model, and a *slower* closure
  can eject where a faster one holds. See
  [the chaos band](#the-chaos-band--grasp-formation-is-not-perfectly-smooth).

## Viewing

```bash
python -m mujoco.viewer --mjcf=scene.xml
```

The `home` keyframe puts the arm at Menagerie's home pose with the gripper open
(`qpos` has 9 entries, `ctrl` has 7).

## Verification

```bash
python verify.py
```

Exits 0 only if everything passes **and nothing was skipped**. Currently
**103 pass / 0 fail / 0 skip / 1 documented limitation** on mujoco 3.9.0 /
Python 3.10.11.

> **A skip is not a pass — and now it does not read like one.** Round 3's suite
> printed `All checks passed` and exited **0** while silently skipping **six
> check groups** (every URDF companion check and both strict-cover checks)
> whenever `verify.py` was run away from the read-only URDF tree. That is the
> most load-bearing half of the suite, switched off by moving a file, with a
> green result. Skips are now listed in the summary and force a **non-zero
> exit**. They are also kept distinct from **NOTES** — permanent facts about what
> MuJoCo cannot express, such as the unenforceable joint velocity limit — which
> are informational and do not fail the run. Conflating the two is why the old
> single `WARNINGS` list could not be made to fail without failing every run.

| § | Check | Result |
| --- | --- | --- |
| 1 | `scene.xml` loads; no absolute paths; **both XMLs parse with `xml.etree`**; no `_refute*` debris | pass |
| 2 | `nq / nv / nu / neq` | `9 / 9 / 7 / 2` |
| 3 | Total mass | **22.490443 kg** (arm 20.994900 + gripper 1.495543) |
| **4** | **Arm bodies / joints / actuators vs upstream `71f066ad`** | **0 mismatches** |
| **4** | **All 20 arm meshes sha256-identical to upstream** | **20 / 20** |
| **4** | **Every arm geom pinned: meshes by identity+order, all 9 COLLISION primitives by exact type/size/pos/quat** *(was per-body count only: 4 capsule mutants passed)* | **0 mismatches** |
| 5 | Mimic: `eq_data` polycoef exactly `(0 1 0 0 0)`, active, `mjEQ_JOINT` | pass |
| 5 | Mimic, **stepped**: `\|q2−q1\|` after driving only finger1 | 1.5e-05 rad |
| 5 | Mimic, **stepped**: fingertips 120° apart at 4 commanded angles | max dev 0.015° |
| 5 | `mj_forward` alone leaves the mimic unapplied | asserted (documents the gotcha) |
| 6 | Mount re-derived from `wrist_3_link`'s frame; rotation == `rpy(-pi/2,0,0)` | < 1e-9 m, `‖ΔR‖_F` = 3.9e-16 |
| **7** | **URDF companion: masses / inertial origins** | **0 mismatches, exact `0.0e+00`** |
| **7** | **URDF companion: full inertia tensors (ordering trap)** | **0 mismatches, max `3.71e-11`** |
| **7** | **URDF companion: joint origin / axis / range / damping / frictionloss** | **0 mismatches** |
| **7** | **URDF companion: `effort=20` → actuator `forcerange ±20`** | pass |
| **7** | **URDF companion: `<mimic>` multiplier/offset re-derived from the URDF** | pass |
| 8 | 2000 steps under gravity | no NaN, `max\|qvel\|` = 0.0000, arm drift 0.0118 rad |
| **9** | **Every 3FG15 mesh compiled at exactly `scale=0.001`** (volume invariant) | 46 / 46 exact |
| **9** | **CoACD decompositions are strict covers of the source STLs** | 0 / 7006 and 0 / 23571 verts outside |
| **9** | **Decompositions not inflated** | finger 1.345×, base 1.127× (gate 1.45×) |
| **9** | **Aperture MAGNITUDE vs the true mesh** | **135.500 mm open / 25.033 mm closed** |
| 9 | Collision aperture tracks the true mesh | +0.755 / +0.749 mm (conservative, gate `[0, 1.5]`) |
| 9 | Aperture monotonic; even in q; fingertip sweep asymmetric (±17.782°) | pass |
| **9d** | **`impratio=100`, `cone="elliptic"`, pad `condim=4` / `priority=1` / friction / solimp / solref** | pass |
| **9d** | **Gravity pinned to `(0,0,−9.81)`** *(was unpinned: `−9.0` passed the whole suite)* | pass |
| **9d** | **Solver pinned (Newton, 100 iters, tol 1e-8)** | pass |
| **9e** | **`maxhullvert=64` checked on the COMPILED hull via `mesh_graph`** *(was unpinned: deleting it changed grip force −52% and passed)* | 44/44 hulls ≤ 64 verts; 40/40 at the cap |
| **9d** | **Inventions pinned (`kp=20`, `kv=1`, `armature=0.001`)** | pass |
| **10** | **Grasp: objects retained through a 300 s hold at equilibrium** | **7 / 7** graspable |
| **10** | **Grasp: terminal creep ≈ 0 with contacts still present** | worst **0.0090 mm/s** (gate 0.02) |
| **10** | **Grasp: 20 mm SPHERE negative control, two-sided** | drops *while* 7/7 hold; `F` 0.0 N vs 115 N |
| 10 | Grasp: fingers stall, monotonically in **box and sphere** size | pass (cylinders excluded — non-monotone under *both* cones, see envelope) |
| **10b** | **Realistic pick-and-place at 89% of the UR5e joint-velocity limit** | **18 / 18** *(round 3's pyramidal cone: 8/18)* |
| 11 | Offscreen renders | 4 PNGs written |

### The retention test judges at equilibrium, not on a snapshot

The **old** retention test held for **1.0 s** and passed anything under 20 mm.
That certifies objects that are *actively sliding out*: at `impratio=1` the boxes
sat at 13–17 mm after 1 s — inside the threshold — while still moving at a
constant 0.65–6.6 mm/s, and were on the floor by 30 s. A displacement bound
alone **cannot distinguish "held" from "leaving slowly"**.

The test now holds for **300 s** and additionally requires the terminal creep
**velocity**, fitted over the last 50 s, to be ≈ 0.

> **60 s was not long enough, and round 4 found it was reading both models
> backwards.** With `cone="elliptic"` the grasp *settles*: the object seats into
> the hook over ~100–200 s and then stops. A 60 s window catches that one-time
> re-seat (0.2668 mm/s on cyl40) and calls it a leak, while passing the pyramidal
> cone's *genuine* leak (0.0026 mm/s) because it has not accelerated yet. Over
> 1800 s the outcome is unambiguous: elliptic holds 7/7, pyramidal drops 6/7 at
> 282–946 s. See [the honest envelope](#the-honest-envelope--read-this-before-using-the-model).

> **What the creep gate does *not* do.** A terminal-creep bound loose enough to
> admit the shipped model's worst object (box30, 0.0090 mm/s) also admits round
> 3's pyramidal cone (best objects 0.0067–0.0103 mm/s). Creep magnitude is simply
> **not** the discriminator between those two, and no honest single number makes
> it one. What separates them is **time to drop** and the **§10b pick-and-place**,
> which is where the cone decision was actually made and is therefore where the
> cone is guarded. A "creep must decay" gate was tried and **rejected**: measured
> with standard errors on the fits, the shipped model itself has 2 of 7 objects
> whose creep grows significantly (box30 0.0071→0.0090, sph40 0.0014→0.0033 mm/s)
> and both hold past 1800 s. That gate would fail the model it certifies over
> 9 µm/s.

> **The contact requirement is not redundant.** An object that has *already left*
> and is lying on the floor also has creep ≈ 0, so a bare creep bound passes
> vacuously on exactly the models it exists to condemn. Measured on the
> `impratio=1` model: box30/40/60 report creep = `0.0000 mm/s` — because they had
> landed. "Static" only means anything while the object is **still in the
> fingers**, so `nf_end > 0` is asserted alongside it.

`CREEP_TOL = 0.02 mm/s` is set from the measured separation, not picked round:
held objects terminate at 0.0005–0.0090 mm/s, while the `impratio=1` objects still
in the fingers creep at 0.27–0.55 mm/s — a 30–100× margin.

### The negative control is two-sided, and must be a SPHERE

"The 20 mm object is not retained" is **vacuous on its own** — a model that grips
*nothing* passes it, including every model this suite exists to condemn. It is
therefore paired with two further assertions: that the **same model** holds 7/7
graspable objects (so the drop is *discrimination*, not general failure), and
that the control fails for the **right reason** — below the 24.28 mm mechanical
minimum (collider; 25.03 mm on the true mesh), the fingers run to their joint
limit, grip force stays at 0.0 N against 115 N for the weakest real grasp, and it
leaves entirely.

> **Round 4 had to replace the control, and the reason is instructive.** It used
> to be a 20 mm **cube**. A cube's face diagonal is 28.28 mm and its space
> diagonal 34.64 mm — **both larger than the 24.28 mm aperture** — so a cube that
> cocks *jams* and is legitimately retained. On the shipped model box20 rotates
> **22.0°** during closure and is then held (3 contacts, 2.3 mm slip, 2.5 N).
> That is real physics; it just makes the cube a *broken control*, because its
> outcome measures whether it happened to cock. Under round 3's pyramidal cone it
> happened to fall out, which is the only reason the suite ever passed with it.
> A **sphere** presents the same width in every orientation and cannot cock:
> sph20 drops under *both* cones with `Fmax = 0.0 N`, and so do 22 mm and 23 mm
> spheres, so the control is not perched on a boundary either. `verify.py` now
> asserts the control's *premise* explicitly (`20 < 24.28 < 28.28`), so swapping
> the sphere back for a cube fails loudly.

### Mutation testing

Every check above was validated by **building the broken model and confirming
`verify.py` exits 1**. Round 3's suite caught 39 of 45 mutants; **round 4 closed
all six survivors** (see the second table).

| Mutant | Caught by |
| --- | --- |
| `wrist_1_link pos 0 0 0.392 → 0 0 0.400` | §4 arm bodies (**only** check that fires — precise) |
| arm actuator `gainprm 2000 → 1500` | §4 arm actuators (+ 19 downstream) |
| finger collision mesh `scale 0.001 → 0.0011` | §9 mesh scale, aperture magnitude ×2, cover-gap ×2 |
| gripper `forcerange ±20 → ±200` | §7 URDF companion `effort` (**only** check that fires) |
| mimic multiplier `+1 → −1` | §5 eq_data, §5 stepped ×2, §7 URDF companion (+ 19 more) |
| gripper moved 50 mm off the flange | §6 flange re-derivation ×2 |
| mount rotated 90° | §6 rotation + reach, §7 joint origin |
| pad meshes shrunk 10× | §9 scale, aperture ×4 (+ 23 more) |
| all 24 pad geoms deleted | §9 geom count, aperture ×4 (+ 23 more) |
| **`impratio=100 → 1` (round-3 fix reverted)** | **§10 retention 0/7 + all 7 creep gates**, and §9d directly |
| **inertia ordering trap** (`ixy ixz iyz` pasted as the URDF's `ixy iyz ixz`) | §7 URDF companion full tensor (**only** check that fires) |
| `kp 20 → 200` (an *invented* value) | §9d invention pin (+ 6 downstream) |

**The six mutants round 3 MISSED, and what now catches them:**

| Mutant | Why it survived round 3 | Caught by (round 4) |
| --- | --- | --- |
| **N7** `maxhullvert="64"` deleted from all 44 collision meshes — **changed grip force up to −52%** | The STLs on disk are untouched, and an absent attribute reads as "default". Every check looked at the source mesh, never at the hull MuJoCo built | **§9e** reads the **compiled hull** out of `mesh_graph`: with the cap all 44 hulls are ≤ 64 verts and the 40 whose source exceeds 64 sit *exactly at* 64; without it they jump to the full source count, **up to 1943** |
| **N8/N37/N38/N39** arm collision **capsule size/pos** (e.g. forearm radius `0.038 → 0.019`) | §4 pinned only the **per-body geom count**, which a resize/move leaves identical | **§4** now pins every arm geom: meshes by identity+order, and all **9 collision primitives** by exact type/size/pos/quat |
| **N26** gravity `−9.81 → −9.0` | Every grasp check is *relative*; uniformly weaker gravity just makes holding easier | **§9d** pins `gravity == (0,0,−9.81)` (and the solver settings) |
| **N2** model that will not compile | `verify.py` **tracebacked**. Exit code was non-zero, so CI went red — but it printed no `[FAIL]`, skipped the summary, and read as *"the harness is broken"*, not *"the model is broken"* | **§1** catches any compile exception and **fails cleanly** with a summary |
| **silent skip** — run `verify.py` away from the read-only URDF | Six check groups skipped; the suite still printed **`All checks passed`** and exited **0** | Skips are listed in the summary and force a **non-zero exit**, and are kept distinct from NOTES |

The `impratio=1` row is the important one: the equilibrium retention test
condemns it **on its own**, independently of the direct `impratio == 100`
assertion — 0/7 retained, with the objects on the floor caught by the contact
requirement. Under the *old* 1.0 s test this same model returned **45 pass /
0 fail / exit 0**.

For reference, the round-1 pre-decomposition model: **0 / 10 retained**, `q1`
pinned at −2.7918 for every object size (no stall, no dependence on object size
at all), grip normals mean `|n·axis| = 0.732`.

> **On "radial" normals — round 3's note here was right, and round 4 promoted it
> from a footnote to the design.** Round 3 already observed that a long object's
> end rim touches the finger **shank** up in the throat (decomposition parts
> `col3`/`col4`, near the hub), "which has real axial-facing surfaces… correct
> geometry, not a regression". Round 4's forensics land on exactly those parts:
> the `|n·axis| = 1.000` contacts under elliptic sit on `3fg15_f1_col4` at
> ~120 mm along the tool axis — the finger root — and on `col0`/`col3` at
> 130–132 mm, all within **0.012–1.213 mm** of real material on the source STL.
> Round 3 had the right explanation for these contacts and still gated them out
> with `|n·axis| < 0.05`; the gate is now gone and the geometry check that
> actually distinguishes real material from an invented hull facet (§9b strict
> cover) does the work. See [the cone section](#cone-elliptic-round-4--this-replaced-round-3s-pyramidal).
