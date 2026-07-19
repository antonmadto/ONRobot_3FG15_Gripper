"""Verification for the combined UR5e + OnRobot 3FG15 MuJoCo model.

Run:  python verify.py

What this checks, and why each check exists:

  1  loads, portability, and XML spec-validity
  2  model dimensions
  3  total mass
  4  ARM FIDELITY -- every arm body/joint/actuator pinned against upstream
     mujoco_menagerie @ 71f066ad, plus sha256 of all 20 arm meshes
  5  mimic coupling -- read from eq_data AND observed by STEPPING the sim
  6  the flange mount, re-derived through the arm's own kinematics
  7  URDF COMPANION CHECKS -- masses, inertial origins, full inertia tensors,
     joint origins/axes/ranges/damping/frictionloss/effort/mesh-scale all
     re-derived from the read-only 3fg15ros2.urdf at test time
  8  physics stability
  9  aperture MAGNITUDE (against the true source mesh, not just monotonicity),
     mesh scale, and the strict-cover property of the CoACD decompositions
 10  grasp tests -- close, lift, and hold to EQUILIBRIUM (60 s), judging the
     creep RATE, not just a displacement snapshot
 11  offscreen renders

Renders view_home.png, view_gripper_open.png, view_gripper_closed.png and
view_grasp.png.
"""

import hashlib
import os
import pathlib
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = pathlib.Path(__file__).parent.resolve()
SCENE = HERE / "scene.xml"
MODEL_XML = HERE / "ur5e_3fg15.xml"

# The gripper's read-only source of truth.  Kept RELATIVE so this file stays
# portable; override with URDF_3FG15 if the tree is laid out differently.
URDF_PATH = pathlib.Path(os.environ.get("URDF_3FG15", HERE.parent / "3fg15ros2.urdf"))
URDF_MESHDIR = URDF_PATH.parent / "meshes"

CLOSED_LIMIT = -2.792527          # URDF lower limit on every finger joint
FAILURES = []
# Two DIFFERENT things, which must never be conflated:
#   NOTES -- permanent, documented facts about what this model cannot express
#            (e.g. MuJoCo has no joint velocity limit).  These are always
#            present, are not defects, and do not affect the exit code.
#   SKIPS -- a check that COULD have run and DID NOT, because an input was
#            missing.  These invalidate the run: a skipped check is not a passed
#            check, so they are reported loudly and force a non-zero exit.
# Round 3 kept both in one WARNINGS list and exited 0 regardless, so relocating
# verify.py away from the read-only URDF silently disabled six check groups while
# still printing "All checks passed".
NOTES = []
SKIPS = []
PASSED = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f"  --  {detail}" if detail else ""))
    (PASSED if ok else FAILURES).append(name)
    return ok


def banner(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def skip_loudly(reason):
    """A check that cannot RUN must never look like a check that PASSED."""
    print(f"  [SKIP] {reason}")
    SKIPS.append(reason)


def note(text):
    """A permanent, documented limitation.  Informational; not a defect."""
    print(f"  [NOTE] {text}")
    NOTES.append(text)


# =====================================================================
# Baked-in expectations for the UR5e arm.
#
# PROVENANCE: these literals were produced by compiling ur5e.xml from a FRESH
# clone of https://github.com/google-deepmind/mujoco_menagerie at commit
# 71f066ad0be9cd271f7ed58c030243ef157af9f4 ("Clean up scene <statistic> tags",
# 2026-07-04) and dumping the compiled MjModel fields.  They are baked in
# rather than cloned at test time because the network is not assumed to be
# available when this runs.  To re-derive:
#
#   git clone https://github.com/google-deepmind/mujoco_menagerie
#   cd mujoco_menagerie && git checkout 71f066ad
#   # compile universal_robots_ur5e/ur5e.xml and dump body_pos, body_quat,
#   # body_mass, body_ipos, body_iquat, body_inertia, body_geomnum,
#   # jnt_pos/axis/range, dof_armature/damping/frictionloss,
#   # actuator_gaintype/biastype/gainprm/biasprm/forcerange/ctrlrange.
#
# Everything below is compared against OUR compiled model.  This is the check
# whose absence let an 8 mm-longer forearm (wrist_1_link pos 0 0 0.392 ->
# 0 0 0.400) pass the entire old suite.
# =====================================================================
ARM_UPSTREAM_BODIES = {
    'base': dict(
        pos=(0.0, 0.0, 0.0), quat=(0.0, 0.0, 0.0, -1.0), mass=4.0,
        ipos=(0.0, 0.0, 0.0), iquat=(1.0, 0.0, 0.0, 0.0),
        inertia=(0.00443333156, 0.00443333156, 0.0072), ngeom=2),
    'shoulder_link': dict(
        pos=(0.0, 0.0, 0.163), quat=(1.0, 0.0, 0.0, 0.0), mass=3.7,
        ipos=(0.0, 0.0, 0.0), iquat=(1.0, 0.0, 0.0, 0.0),
        inertia=(0.0102675, 0.0102675, 0.00666), ngeom=4),
    'upper_arm_link': dict(
        pos=(0.0, 0.138, 0.0), quat=(0.7071067811865475, 0.0, 0.7071067811865475, 0.0),
        mass=8.393, ipos=(0.0, 0.0, 0.2125), iquat=(1.0, 0.0, 0.0, 0.0),
        inertia=(0.133886, 0.133886, 0.0151074), ngeom=6),
    'forearm_link': dict(
        pos=(0.0, -0.131, 0.425), quat=(1.0, 0.0, 0.0, 0.0), mass=2.275,
        ipos=(0.0, 0.0, 0.196), iquat=(1.0, 0.0, 0.0, 0.0),
        inertia=(0.0311796, 0.0311796, 0.004095), ngeom=6),
    'wrist_1_link': dict(
        pos=(0.0, 0.0, 0.392), quat=(0.7071067811865475, 0.0, 0.7071067811865475, 0.0),
        mass=1.219, ipos=(0.0, 0.127, 0.0), iquat=(1.0, 0.0, 0.0, 0.0),
        inertia=(0.0025599, 0.0025599, 0.0021942), ngeom=4),
    'wrist_2_link': dict(
        pos=(0.0, 0.127, 0.0), quat=(1.0, 0.0, 0.0, 0.0), mass=1.219,
        ipos=(0.0, 0.0, 0.1), iquat=(1.0, 0.0, 0.0, 0.0),
        inertia=(0.0025599, 0.0025599, 0.0021942), ngeom=5),
    'wrist_3_link': dict(
        pos=(0.0, 0.0, 0.1), quat=(1.0, 0.0, 0.0, 0.0), mass=0.1889,
        ipos=(0.0, 0.0771683, 0.0), iquat=(0.7071067811865475, 0.0, 0.0, 0.7071067811865475),
        inertia=(0.000132134, 9.90863e-05, 9.90863e-05), ngeom=2),
}

ARM_UPSTREAM_JOINTS = {
    'shoulder_pan_joint': dict(body='shoulder_link', type=3, pos=(0.0, 0.0, 0.0),
                               axis=(0.0, 0.0, 1.0), range=(-6.28319, 6.28319),
                               armature=0.1, damping=0.0, frictionloss=0.0),
    'shoulder_lift_joint': dict(body='upper_arm_link', type=3, pos=(0.0, 0.0, 0.0),
                                axis=(0.0, 1.0, 0.0), range=(-6.28319, 6.28319),
                                armature=0.1, damping=0.0, frictionloss=0.0),
    'elbow_joint': dict(body='forearm_link', type=3, pos=(0.0, 0.0, 0.0),
                        axis=(0.0, 1.0, 0.0), range=(-3.1415, 3.1415),
                        armature=0.1, damping=0.0, frictionloss=0.0),
    'wrist_1_joint': dict(body='wrist_1_link', type=3, pos=(0.0, 0.0, 0.0),
                          axis=(0.0, 1.0, 0.0), range=(-6.28319, 6.28319),
                          armature=0.1, damping=0.0, frictionloss=0.0),
    'wrist_2_joint': dict(body='wrist_2_link', type=3, pos=(0.0, 0.0, 0.0),
                          axis=(0.0, 0.0, 1.0), range=(-6.28319, 6.28319),
                          armature=0.1, damping=0.0, frictionloss=0.0),
    'wrist_3_joint': dict(body='wrist_3_link', type=3, pos=(0.0, 0.0, 0.0),
                          axis=(0.0, 1.0, 0.0), range=(-6.28319, 6.28319),
                          armature=0.1, damping=0.0, frictionloss=0.0),
}

ARM_UPSTREAM_ACTUATORS = {
    'shoulder_pan': dict(joint='shoulder_pan_joint', gaintype=0, biastype=1,
                         gainprm=(2000.0, 0.0, 0.0), biasprm=(0.0, -2000.0, -400.0),
                         forcerange=(-150.0, 150.0), ctrlrange=(-6.2831, 6.2831)),
    'shoulder_lift': dict(joint='shoulder_lift_joint', gaintype=0, biastype=1,
                          gainprm=(2000.0, 0.0, 0.0), biasprm=(0.0, -2000.0, -400.0),
                          forcerange=(-150.0, 150.0), ctrlrange=(-6.2831, 6.2831)),
    'elbow': dict(joint='elbow_joint', gaintype=0, biastype=1,
                  gainprm=(2000.0, 0.0, 0.0), biasprm=(0.0, -2000.0, -400.0),
                  forcerange=(-150.0, 150.0), ctrlrange=(-3.1415, 3.1415)),
    'wrist_1': dict(joint='wrist_1_joint', gaintype=0, biastype=1,
                    gainprm=(500.0, 0.0, 0.0), biasprm=(0.0, -500.0, -100.0),
                    forcerange=(-28.0, 28.0), ctrlrange=(-6.2831, 6.2831)),
    'wrist_2': dict(joint='wrist_2_joint', gaintype=0, biastype=1,
                    gainprm=(500.0, 0.0, 0.0), biasprm=(0.0, -500.0, -100.0),
                    forcerange=(-28.0, 28.0), ctrlrange=(-6.2831, 6.2831)),
    'wrist_3': dict(joint='wrist_3_joint', gaintype=0, biastype=1,
                    gainprm=(500.0, 0.0, 0.0), biasprm=(0.0, -500.0, -100.0),
                    forcerange=(-28.0, 28.0), ctrlrange=(-6.2831, 6.2831)),
}

ARM_UPSTREAM_TOTAL_MASS = 20.9949
ARM_UPSTREAM_NGEOM = 29

# Per-geom SHAPE, not merely the per-body COUNT.  The old suite checked only
# body_geomnum, so mutation testing walked straight through it: shrinking the
# forearm capsule's radius 0.038 -> 0.019, moving the upper-arm capsule, and
# resizing the wrist_2 capsules all kept the counts identical and passed 45/45.
# The arm's collision capsules are what stop the robot driving through itself
# and through the world, so an unpinned capsule is an unpinned robot.
#
# Only the PRIMITIVE (collision) geoms carry size/pos/quat literals here.  The
# mesh geoms' size/pos/quat are derived by the compiler from the mesh's own
# bounding box and could legitimately shift with a MuJoCo version bump; their
# content is already pinned exactly, by sha256, above.  So mesh geoms are pinned
# by (type, mesh name, contype, conaffinity) -- which fixes identity and order --
# and the capsules/cylinder are pinned to the last significant digit.
ARM_UPSTREAM_GEOMS = {
    'base': [
        dict(type=7, mesh='base_0', contype=0, conaffinity=0),
        dict(type=7, mesh='base_1', contype=0, conaffinity=0),
    ],
    'shoulder_link': [
        dict(type=7, mesh='shoulder_0', contype=0, conaffinity=0),
        dict(type=7, mesh='shoulder_1', contype=0, conaffinity=0),
        dict(type=7, mesh='shoulder_2', contype=0, conaffinity=0),
        dict(type=3, size=(0.06, 0.06, 0), pos=(0, 0, -0.04),
             quat=(1, 0, 0, 0), contype=1, conaffinity=1),
    ],
    'upper_arm_link': [
        dict(type=7, mesh='upperarm_0', contype=0, conaffinity=0),
        dict(type=7, mesh='upperarm_1', contype=0, conaffinity=0),
        dict(type=7, mesh='upperarm_2', contype=0, conaffinity=0),
        dict(type=7, mesh='upperarm_3', contype=0, conaffinity=0),
        dict(type=3, size=(0.06, 0.06, 0), pos=(0, -0.04, 0),
             quat=(0.707106781187, 0.707106781187, 0, 0), contype=1, conaffinity=1),
        dict(type=3, size=(0.05, 0.2, 0), pos=(0, 0, 0.2),
             quat=(1, 0, 0, 0), contype=1, conaffinity=1),
    ],
    'forearm_link': [
        dict(type=7, mesh='forearm_0', contype=0, conaffinity=0),
        dict(type=7, mesh='forearm_1', contype=0, conaffinity=0),
        dict(type=7, mesh='forearm_2', contype=0, conaffinity=0),
        dict(type=7, mesh='forearm_3', contype=0, conaffinity=0),
        dict(type=3, size=(0.055, 0.06, 0), pos=(0, 0.08, 0),
             quat=(0.707106781187, 0.707106781187, 0, 0), contype=1, conaffinity=1),
        dict(type=3, size=(0.038, 0.19, 0), pos=(0, 0, 0.2),
             quat=(1, 0, 0, 0), contype=1, conaffinity=1),
    ],
    'wrist_1_link': [
        dict(type=7, mesh='wrist1_0', contype=0, conaffinity=0),
        dict(type=7, mesh='wrist1_1', contype=0, conaffinity=0),
        dict(type=7, mesh='wrist1_2', contype=0, conaffinity=0),
        dict(type=3, size=(0.04, 0.07, 0), pos=(0, 0.05, 0),
             quat=(0.707106781187, 0.707106781187, 0, 0), contype=1, conaffinity=1),
    ],
    'wrist_2_link': [
        dict(type=7, mesh='wrist2_0', contype=0, conaffinity=0),
        dict(type=7, mesh='wrist2_1', contype=0, conaffinity=0),
        dict(type=7, mesh='wrist2_2', contype=0, conaffinity=0),
        dict(type=3, size=(0.04, 0.06, 0), pos=(0, 0, 0.04),
             quat=(1, 0, 0, 0), contype=1, conaffinity=1),
        dict(type=3, size=(0.04, 0.04, 0), pos=(0, 0.02, 0.1),
             quat=(0.707106781187, 0.707106781187, 0, 0), contype=1, conaffinity=1),
    ],
    'wrist_3_link': [
        dict(type=7, mesh='wrist3', contype=0, conaffinity=0),
        dict(type=5, size=(0.04, 0.02, 0), pos=(0, 0.08, 0),
             quat=(0.707106781187, 0.707106781187, 0, 0), contype=1, conaffinity=1),
    ],
}

# sha256 of every arm mesh in upstream universal_robots_ur5e/assets @ 71f066ad.
ARM_UPSTREAM_MESH_SHA256 = {
    'base_0.obj': '31813dba1e76f589f60983fdec876baea14a222aab77684c7e264ceb1d90ef58',
    'base_1.obj': '4c35361fc0c0aad973c75542ccededdac559b4bbaf931e99e654fe86de22af67',
    'forearm_0.obj': '088b9fc0f5564883126a854b4236c96429f2ae819307729b2d1550e4dffa530a',
    'forearm_1.obj': '5248ac9e6551e3df5bb4b78b86303cd0361f3c39886a1dfb9dfc8cbd15199acb',
    'forearm_2.obj': 'f84f2e0c905130a56923366edeece3d96df6b59ca331dd20dc9263bcca253989',
    'forearm_3.obj': '7c6597ecc0376c0411cc8d4c3b72a5e325a4ea0131b7b5707d82c0247b02b532',
    'shoulder_0.obj': 'cce0c714272216f5e33bc5eac5a001a1819a97bb2ff603c0e0f98ed8d71f2d9d',
    'shoulder_1.obj': '346ecbecd286fef5aee63c4a3f144f6c9ef1660d66d9971407bbce809de30a84',
    'shoulder_2.obj': '5112439815f9c0b2c4b58e339079308395e41ee5f1cc4d17fe8958cf0c273391',
    'upperarm_0.obj': '6231d5268a61753f465a497cb8fcb819aa53cc7beb9eb2e12beac621aa1b62c2',
    'upperarm_1.obj': '114169def8024a4c86b6fa7038f6d6d950e98220aa97f1b15653d2e5de6cdb50',
    'upperarm_2.obj': '4bcd073af772f8a346927376f6545228d14a5acd2a0e06e90a293da616c28b1d',
    'upperarm_3.obj': '0b8112783ec5f2c761ee78cf09594a4bc0048221d9c757a58dc553bc5372d7f7',
    'wrist1_0.obj': 'f56c21c3efafd47133cba86e4574172a64d2b28b4c3f185c3e6392ba4f82a393',
    'wrist1_1.obj': 'ad1f59130d2d5c9880f00ec851856db9414eae61a9bd68dbfec23d63fb7bae00',
    'wrist1_2.obj': '4e08b115d12c2b530352ca764dfb005c013fb6b9339411429d2fba23073eed4c',
    'wrist2_0.obj': 'b376b5f1f6b9b87313bf67104d2cd4483f51530484d0471eefad2dde36f3f283',
    'wrist2_1.obj': '0bd06915468ed605e6a511526f380be4f39136babac47eb8545924fa6cb8c136',
    'wrist2_2.obj': 'eb55929d30f70b208e56fa350372d8755cc64a52655cba14040e56d6cc274546',
    'wrist3.obj': '8bb480fd0445eb46ef8cc0ec658f0ad9bcc6338620174e2cf58ba0ef8e7c9353',
}

# Aperture magnitudes, in mm, of the TRUE finger mesh (finger_link1-v1.stl) --
# not of the collision decomposition.  Re-derived from the source STL at test
# time when the read-only mesh tree is readable; these literals are the
# portable backstop and the do-not-regress record.
APERTURE_OPEN_MM = 135.500       # inscribed diameter at q1 = 0
APERTURE_CLOSED_MM = 25.033      # inscribed diameter at q1 = -2.792527
APERTURE_TOL_MM = 0.05
# The decomposition is a slightly conservative cover, so its inscribed aperture
# is a touch TIGHTER than the true mesh's.  Measured gap: 0.744-0.766 mm across
# the whole sweep.  Two-sided: negative would mean the collider is SMALLER than
# the part it stands for (not a cover); too large means it has been inflated.
COVER_APERTURE_GAP_MM = (0.0, 1.5)


# ---------------------------------------------------------------- helpers
def read_binary_stl(path):
    """Return the (ntri, 3, 3) vertex array of a binary STL.  numpy only."""
    b = path.read_bytes()
    if b[:5] == b"solid" and b"facet" in b[:512]:
        raise ValueError(f"{path.name} is an ASCII STL; this reader is binary-only")
    n = struct.unpack("<I", b[80:84])[0]
    need = 84 + 50 * n
    if len(b) < need:
        raise ValueError(f"{path.name} is truncated: {len(b)} bytes, need {need}")
    a = np.frombuffer(b[84:need], dtype=np.uint8).reshape(n, 50)
    return a[:, :48].copy().view("<f4").reshape(n, 4, 3).astype(np.float64)[:, 1:]


def mesh_volume(tris):
    """Signed-tetrahedron volume of a closed triangle soup.  Rotation- and
    translation-invariant, so it survives MuJoCo's re-framing of mesh assets."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)


def quat2mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.ascontiguousarray(np.asarray(q, dtype=np.float64)))
    return R.reshape(3, 3)


def rpy2mat(r, p, y):
    """URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def compiled_mesh_tris(m, mid):
    va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    return m.mesh_vert[va:va + vn].astype(np.float64)[m.mesh_face[fa:fa + fn]]


# ---------------------------------------------------------------- 1. loads
banner("1. Load scene.xml")
import mujoco  # noqa: E402

print(f"  mujoco {mujoco.__version__}, python {sys.version.split()[0]}")
# A model that does not COMPILE is the most basic failure there is, and it must
# be REPORTED as a failure -- not raised as a traceback.  A traceback exits with
# a non-zero code, so a CI job would still go red, but it prints no [FAIL] line,
# skips the summary entirely, and reads to a human as "the test harness is
# broken" rather than "the model is broken".  Mutation testing caught this: a
# model with a malformed <option> tracebacked instead of failing cleanly.
try:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
except Exception as e:  # noqa: BLE001  -- any compile error at all
    check("scene.xml compiles", False, f"{type(e).__name__}: {e}")
    banner("SUMMARY")
    print(f"\n  1 CHECK FAILED:\n    - scene.xml compiles")
    print("\n  The model does not compile, so NOTHING else could be checked.")
    sys.exit(1)
check("scene.xml loads without error", True, str(SCENE))

bad = []
for f in ("ur5e_3fg15.xml", "scene.xml"):
    txt = (HERE / f).read_text()
    for token in (":\\", ":/", "file://"):
        if token in txt:
            bad.append(f"{f}: {token}")
    if "../" in txt:
        bad.append(f"{f}: parent-relative path")
check("XML has no absolute paths / parent escapes", not bad, str(bad) if bad else "relative only")

# MuJoCo tolerates '--' inside comments; the XML spec does not, and neither does
# xml.etree.  A model that only a single parser can read is not portable.
for f in ("ur5e_3fg15.xml", "scene.xml"):
    try:
        ET.parse(HERE / f)
        check(f"{f} is spec-valid XML (xml.etree parses it)", True)
    except ET.ParseError as e:
        check(f"{f} is spec-valid XML (xml.etree parses it)", False, str(e))

# Any leading-underscore XML, not just _refute*.  Round 4's own A/B rig wrote
# _r4_model_*.xml / _r4_scene_*.xml into this directory and left six behind when
# a run was interrupted; the _refute*-only glob did not see them.  Scratch files
# that shadow the real model are exactly the kind of thing that makes a later
# run mean something different from what it says.
debris = sorted(p.name for p in HERE.glob("_*.xml"))
check("no scratch debris (_*.xml) in the model dir", not debris,
      str(debris) if debris else "clean")

# ------------------------------------------------- 2. sizes and name lists
banner("2. Model dimensions")
print(f"  nq = {model.nq}   nv = {model.nv}   nu = {model.nu}   nbody = {model.nbody}")
print(f"  neq = {model.neq}  nmesh = {model.nmesh}  ngeom = {model.ngeom}")

jnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
anames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
bnames = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
print("\n  joints    :")
for i, n in enumerate(jnames):
    lo, hi = model.jnt_range[i]
    print(f"     {i}: {n:22s} range [{lo:+.6f}, {hi:+.6f}]")
print("\n  actuators :")
for i, n in enumerate(anames):
    lo, hi = model.actuator_ctrlrange[i]
    print(f"     {i}: {n:22s} ctrlrange [{lo:+.6f}, {hi:+.6f}]")

check("nq == 9 (6 arm + 3 finger)", model.nq == 9, f"nq={model.nq}")
check("nv == 9", model.nv == 9, f"nv={model.nv}")
check("nu == 7 (6 arm + 1 gripper)", model.nu == 7, f"nu={model.nu}")
check("2 equality constraints (mimic)", model.neq == 2, f"neq={model.neq}")

# ------------------------------------------------------------ 3. total mass
banner("3. Total mass")
total = float(model.body_mass.sum())
gripper_bodies = ("base_link", "finger_link1", "finger_link2", "finger_link3")
gmass = sum(float(model.body_mass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)])
            for b in gripper_bodies)
print(f"  arm     = {total - gmass:.6f} kg   (Menagerie's figure; UR's datasheet says 20.6 kg)")
print(f"  gripper = {gmass:.6f} kg   (from the URDF)")
print(f"  TOTAL   = {total:.6f} kg")
check("total mass == 22.490443 kg", abs(total - 22.490443) < 1e-6, f"{total:.6f} kg")
check("gripper mass == 1.495543 kg", abs(gmass - 1.495543) < 1e-6, f"{gmass:.6f} kg")

# =====================================================================
banner("4. ARM FIDELITY vs upstream mujoco_menagerie @ 71f066ad")
# =====================================================================
# The old suite had NO arm check of any kind: an 8 mm-longer forearm and a 25%
# actuator-gain change both sailed through 45/45.  Every number below is read
# from OUR compiled model and compared to the upstream literals above.
print(f"  pinned against commit 71f066ad0be9cd271f7ed58c030243ef157af9f4")
print(f"  (baked literals -- see ARM_UPSTREAM_* and their provenance note)\n")

body_mismatch = []
for bname, exp in ARM_UPSTREAM_BODIES.items():
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
    if i < 0:
        body_mismatch.append(f"{bname}: MISSING")
        continue
    for field, got, want, tol in (
        ("pos", model.body_pos[i], exp["pos"], 1e-12),
        ("quat", model.body_quat[i], exp["quat"], 1e-12),
        ("mass", [model.body_mass[i]], [exp["mass"]], 1e-12),
        ("ipos", model.body_ipos[i], exp["ipos"], 1e-12),
        ("iquat", model.body_iquat[i], exp["iquat"], 1e-12),
        ("inertia", model.body_inertia[i], exp["inertia"], 1e-12),
        ("ngeom", [model.body_geomnum[i]], [exp["ngeom"]], 0),
    ):
        e = float(np.abs(np.asarray(got, dtype=float) - np.asarray(want, dtype=float)).max())
        if e > tol:
            body_mismatch.append(f"{bname}.{field}: got {np.asarray(got)} want {np.asarray(want)} (err {e:.3e})")
check("all 7 arm bodies match upstream (pos/quat/mass/ipos/iquat/inertia/geom count)",
      not body_mismatch, "0 mismatches" if not body_mismatch else "; ".join(body_mismatch))

joint_mismatch = []
for jname, exp in ARM_UPSTREAM_JOINTS.items():
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if i < 0:
        joint_mismatch.append(f"{jname}: MISSING")
        continue
    da = model.jnt_dofadr[i]
    got_body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[i]))
    if got_body != exp["body"]:
        joint_mismatch.append(f"{jname}.body: {got_body} != {exp['body']}")
    if int(model.jnt_type[i]) != exp["type"]:
        joint_mismatch.append(f"{jname}.type: {int(model.jnt_type[i])} != {exp['type']}")
    for field, got, want in (
        ("pos", model.jnt_pos[i], exp["pos"]),
        ("axis", model.jnt_axis[i], exp["axis"]),
        ("range", model.jnt_range[i], exp["range"]),
        ("armature", [model.dof_armature[da]], [exp["armature"]]),
        ("damping", [model.dof_damping[da]], [exp["damping"]]),
        ("frictionloss", [model.dof_frictionloss[da]], [exp["frictionloss"]]),
    ):
        e = float(np.abs(np.asarray(got, dtype=float) - np.asarray(want, dtype=float)).max())
        if e > 1e-12:
            joint_mismatch.append(f"{jname}.{field}: got {np.asarray(got)} want {np.asarray(want)} (err {e:.3e})")
check("all 6 arm joints match upstream (body/type/pos/axis/range/armature/damping/frictionloss)",
      not joint_mismatch, "0 mismatches" if not joint_mismatch else "; ".join(joint_mismatch))

act_mismatch = []
for aname, exp in ARM_UPSTREAM_ACTUATORS.items():
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
    if i < 0:
        act_mismatch.append(f"{aname}: MISSING")
        continue
    got_j = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i][0]))
    if got_j != exp["joint"]:
        act_mismatch.append(f"{aname}.joint: {got_j} != {exp['joint']}")
    if int(model.actuator_gaintype[i]) != exp["gaintype"]:
        act_mismatch.append(f"{aname}.gaintype: {int(model.actuator_gaintype[i])} != {exp['gaintype']}")
    if int(model.actuator_biastype[i]) != exp["biastype"]:
        act_mismatch.append(f"{aname}.biastype: {int(model.actuator_biastype[i])} != {exp['biastype']}")
    for field, got, want in (
        ("gainprm", model.actuator_gainprm[i][:3], exp["gainprm"]),
        ("biasprm", model.actuator_biasprm[i][:3], exp["biasprm"]),
        ("forcerange", model.actuator_forcerange[i], exp["forcerange"]),
        ("ctrlrange", model.actuator_ctrlrange[i], exp["ctrlrange"]),
    ):
        e = float(np.abs(np.asarray(got, dtype=float) - np.asarray(want, dtype=float)).max())
        if e > 1e-12:
            act_mismatch.append(f"{aname}.{field}: got {np.asarray(got)} want {np.asarray(want)} (err {e:.3e})")
check("all 6 arm actuators match upstream (joint/gaintype/biastype/gainprm/biasprm/forcerange/ctrlrange)",
      not act_mismatch, "0 mismatches" if not act_mismatch else "; ".join(act_mismatch))

arm_mass = sum(float(model.body_mass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)])
               for b in ARM_UPSTREAM_BODIES)
check(f"arm mass == upstream {ARM_UPSTREAM_TOTAL_MASS} kg",
      abs(arm_mass - ARM_UPSTREAM_TOTAL_MASS) < 1e-9, f"{arm_mass:.6f} kg")
arm_ngeom = sum(int(model.body_geomnum[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)])
                for b in ARM_UPSTREAM_BODIES)
check(f"arm geom count == upstream {ARM_UPSTREAM_NGEOM}", arm_ngeom == ARM_UPSTREAM_NGEOM, f"{arm_ngeom}")

# Per-geom SHAPE.  See ARM_UPSTREAM_GEOMS: the count check above is not enough,
# because a resized or moved collision capsule keeps the count identical.
geom_mismatch = []
n_prim = 0
for bname, exps in ARM_UPSTREAM_GEOMS.items():
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
    adr, num = int(model.body_geomadr[i]), int(model.body_geomnum[i])
    if num != len(exps):
        geom_mismatch.append(f"{bname}: {num} geoms, expected {len(exps)}")
        continue
    for k, exp in enumerate(exps):
        g = adr + k
        gid = f"{bname}[{k}]"
        if int(model.geom_type[g]) != exp["type"]:
            geom_mismatch.append(f"{gid}.type: {int(model.geom_type[g])} != {exp['type']}")
            continue
        if int(model.geom_contype[g]) != exp["contype"] or \
           int(model.geom_conaffinity[g]) != exp["conaffinity"]:
            geom_mismatch.append(
                f"{gid}.contype/conaffinity: {int(model.geom_contype[g])}/"
                f"{int(model.geom_conaffinity[g])} != {exp['contype']}/{exp['conaffinity']}")
        if "mesh" in exp:
            got = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g]))
                   if model.geom_dataid[g] >= 0 else None)
            if got != exp["mesh"]:
                geom_mismatch.append(f"{gid}.mesh: {got} != {exp['mesh']}")
        else:
            n_prim += 1
            for field, got, want in (("size", model.geom_size[g], exp["size"]),
                                     ("pos", model.geom_pos[g], exp["pos"]),
                                     ("quat", model.geom_quat[g], exp["quat"])):
                e = float(np.abs(np.asarray(got, float) - np.asarray(want, float)).max())
                if e > 1e-9:
                    geom_mismatch.append(
                        f"{gid}.{field}: got {np.asarray(got)} want {np.asarray(want)} "
                        f"(err {e:.3e})")
check("every arm geom matches upstream: mesh geoms by identity+order, and all "
      f"{n_prim} COLLISION primitives by exact type/size/pos/quat "
      "(a resized or moved capsule keeps the per-body count identical)",
      not geom_mismatch,
      f"{arm_ngeom}/{arm_ngeom} geoms, {n_prim} collision primitives pinned"
      if not geom_mismatch else "; ".join(geom_mismatch[:4]))
check("the arm's collision primitives are the 9 upstream ones (8 capsules + the "
      "wrist-3 eef cylinder) and they are all collidable",
      n_prim == 9 and all(
          int(model.geom_contype[int(model.body_geomadr[
              mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)]) + k]) == 1
          for b, es in ARM_UPSTREAM_GEOMS.items()
          for k, e in enumerate(es) if "mesh" not in e),
      f"{n_prim} collision primitives")

sha_bad = []
for fn, want in ARM_UPSTREAM_MESH_SHA256.items():
    p = HERE / "assets" / fn
    if not p.exists():
        sha_bad.append(f"{fn}: MISSING")
        continue
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != want:
        sha_bad.append(f"{fn}: {got[:12]} != {want[:12]}")
check(f"all {len(ARM_UPSTREAM_MESH_SHA256)} arm meshes are sha256-identical to upstream",
      not sha_bad, "20/20 identical" if not sha_bad else "; ".join(sha_bad))

# ------------------------------------------------------------- 5. mimic
banner("5. Mimic coupling (equality constraints)")
qa = {n: model.jnt_qposadr[jnames.index(n)] for n in
      ("base_to_finger1", "base_to_finger2", "base_to_finger3")}

# The documented gotcha: writing qpos + mj_forward does NOT couple the fingers.
mujoco.mj_resetDataKeyframe(model, data, 0)
data.qpos[qa["base_to_finger1"]] = -1.5
mujoco.mj_forward(model, data)
uncoupled = abs(float(data.qpos[qa["base_to_finger2"]]) - (-1.5))
print(f"  qpos[finger1] = -1.5 then mj_forward  ->  finger2 = "
      f"{data.qpos[qa['base_to_finger2']]:+.6f}  (error {uncoupled:.4f} rad)")
print("  ^ expected: mj_forward does NOT project qpos onto equality constraints.")
check("mj_forward alone leaves the mimic UNAPPLIED (documented gotcha)",
      uncoupled > 1.0, f"finger2 stayed at 0, error {uncoupled:.4f} rad")

# (a) DECLARATIVE: read the coupling straight out of the compiled eq_data.
for k in range(model.neq):
    check(f"equality {k} polycoef == (0 1 0 0 0) i.e. multiplier EXACTLY +1",
          np.array_equal(model.eq_data[k][:5], np.array([0, 1, 0, 0, 0.0])),
          str(model.eq_data[k][:5]))
    check(f"equality {k} is ACTIVE and of type mjEQ_JOINT",
          bool(model.eq_active0[k]) and int(model.eq_type[k]) == int(mujoco.mjtEq.mjEQ_JOINT),
          f"active={bool(model.eq_active0[k])}, type={int(model.eq_type[k])}")

# (b) BEHAVIOURAL: drive the ONE actuated joint and STEP.  Nothing writes
#     finger2/finger3 qpos -- if the coupling is wrong they simply do not move
#     with finger1.  (The old suite's "behavioural" mimic check hand-wrote all
#     THREE qpos and then called mj_forward, which -- per the gotcha proven
#     immediately above -- cannot observe the equality at all.  It was
#     tautological: it measured the numbers it had just written.)
mujoco.mj_resetDataKeyframe(model, data, 0)
data.ctrl[:6] = model.key_ctrl[0][:6]
data.ctrl[6] = -1.5
for _ in range(4000):
    mujoco.mj_step(model, data)
q1 = float(data.qpos[qa["base_to_finger1"]])
q2 = float(data.qpos[qa["base_to_finger2"]])
q3 = float(data.qpos[qa["base_to_finger3"]])
print(f"\n  after driving gripper ctrl = -1.5 and stepping to settle:")
print(f"     base_to_finger1 = {q1:+.6f}\n     base_to_finger2 = {q2:+.6f}\n     base_to_finger3 = {q3:+.6f}")
check("finger1 tracks command ~= -1.5", abs(q1 - (-1.5)) < 0.05, f"{q1:+.6f}")
check("finger2 mimics finger1 (multiplier +1)", abs(q2 - q1) < 1e-3, f"|q2-q1| = {abs(q2-q1):.2e}")
check("finger3 mimics finger1 (multiplier +1)", abs(q3 - q1) < 1e-3, f"|q3-q1| = {abs(q3-q1):.2e}")


def stepped_tip_azimuths(q_cmd, nsteps=4000):
    """Signed azimuth of each fingertip about the tool axis, after DRIVING the
    gripper actuator and STEPPING.  Only finger1 is actuated; fingers 2 and 3
    arrive where the equality constraints put them.  This is what makes the
    120-deg spacing below a real observation of the mimic rather than a
    restatement of hand-written qpos."""
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[:6] = model.key_ctrl[0][:6]
    data.ctrl[6] = q_cmd
    for _ in range(nsteps):
        mujoco.mj_step(model, data)
    o = data.xpos[bl_id]
    R = data.xmat[bl_id].reshape(3, 3)
    ax, e1, e2 = -R[:, 1], R[:, 0], R[:, 2]
    out = []
    for i in (1, 2, 3):
        s = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"fingertip{i}")
        v = data.site_xpos[s] - o
        v = v - np.dot(v, ax) * ax
        out.append(np.degrees(np.arctan2(np.dot(v, e2), np.dot(v, e1))))
    return np.array(out), (float(data.qpos[qa["base_to_finger1"]]),
                           float(data.qpos[qa["base_to_finger2"]]),
                           float(data.qpos[qa["base_to_finger3"]]))


bl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
print("\n  STEPPED mimic probe (only the gripper actuator is driven):")
gaps_ok = []
for q in (0.0, -0.8, -1.5, -2.3):
    az, qs_ = stepped_tip_azimuths(q)
    a = np.sort(az % 360.0)
    gaps = np.diff(np.concatenate([a, [a[0] + 360.0]]))
    gaps_ok.append(float(np.abs(gaps - 120.0).max()))
    print(f"     ctrl = {q:+5.2f}: q = ({qs_[0]:+.4f}, {qs_[1]:+.4f}, {qs_[2]:+.4f})"
          f"  azimuth gaps = {np.round(gaps, 3)} deg")
check("STEPPED: mimic +1 keeps the fingertips 120 deg apart at every commanded angle",
      max(gaps_ok) < 0.05, f"max deviation {max(gaps_ok):.4f} deg")

# --------------------------------------------- 6. gripper attached to flange
banner("6. Gripper mount at the wrist-3 flange")
# NOT a literal-vs-literal comparison: every quantity below is read back from the
# COMPILED model after mj_forward, and the mount is re-derived through the arm's
# own kinematics (wrist_3_link's frame), not from the numbers typed in the XML.
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)
site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
w3_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link")
p_site = data.site_xpos[site_id].copy()
p_w3 = data.xpos[w3_id].copy()
p_bl = data.xpos[bl_id].copy()
R_w3 = data.xmat[w3_id].reshape(3, 3)
R_bl = data.xmat[bl_id].reshape(3, 3)
R_site = data.site_xmat[site_id].reshape(3, 3)

expect = p_w3 + R_w3[:, 1] * 0.1
err_flange = float(np.linalg.norm(p_bl - expect))
print(f"  wrist_3_link origin           = {np.round(p_w3, 5)}")
print(f"  wrist_3_link + 0.1*(its +Y)   = {np.round(expect, 5)}   <- flange face, from the ARM's frame")
print(f"  base_link origin              = {np.round(p_bl, 5)}")
check("base_link sits on the flange face derived from wrist_3_link's frame",
      err_flange < 1e-9, f"{err_flange*1000:.6f} mm")
check("base_link coincides with attachment_site",
      float(np.linalg.norm(p_bl - p_site)) < 1e-9,
      f"{np.linalg.norm(p_bl - p_site)*1000:.6f} mm")

Rx = rpy2mat(-np.pi / 2, 0.0, 0.0)
R_rel = R_site.T @ R_bl
# Frobenius norm, not arccos(trace): near zero rotation error arccos is
# ill-conditioned (its derivative diverges), and reports ~8e-8 rad of pure
# float noise for a matrix that is right to 4e-15.
frob = float(np.linalg.norm(R_rel - Rx))
print(f"\n  site->base_link rotation:\n{np.round(R_rel, 6)}")
print(f"  expected rpy(-pi/2,0,0):\n{np.round(Rx, 6)}")
check("site->base_link rotation == URDF rpy(-pi/2,0,0)", frob < 1e-12,
      f"||R_rel - Rx||_F = {frob:.3e}")
reach = -R_bl[:, 1]
dot = float(np.dot(reach, R_site[:, 2]))
print(f"  base_link -Y (finger reach) . attachment_site +Z = {dot:+.9f}")
check("finger reach aligned with flange +Z", dot > 1 - 1e-9, f"dot = {dot:+.9f}")

# =====================================================================
banner("7. URDF companion checks (re-derived from the read-only URDF)")
# =====================================================================
# README used to claim these existed.  They did not.  They do now: every
# gripper mass, inertial origin, full inertia tensor, joint origin/axis/range/
# damping/frictionloss/effort and mesh scale is parsed out of the read-only
# 3fg15ros2.urdf HERE, AT TEST TIME, and compared to the compiled model.
print(f"  URDF: {URDF_PATH}")

if not URDF_PATH.is_file():
    skip_loudly(f"URDF not readable at {URDF_PATH} -- the gripper-fidelity "
                f"companion checks DID NOT RUN.  Set URDF_3FG15 to its path.")
else:
    root = ET.parse(URDF_PATH).getroot()

    def farr(s):
        return np.array([float(x) for x in s.split()])

    urdf_links, urdf_joints = {}, {}
    for ln in root.findall("link"):
        ine = ln.find("inertial")
        if ine is None:
            continue
        o = ine.find("origin")
        it = ine.find("inertia")
        urdf_links[ln.get("name")] = dict(
            mass=float(ine.find("mass").get("value")),
            xyz=farr(o.get("xyz")), rpy=farr(o.get("rpy")),
            # THE ORDERING TRAP: URDF names them ixx iyy izz ixy iyz ixz.
            # MuJoCo's fullinertia is ixx iyy izz ixy ixz iyz.  Building the
            # full 3x3 by NAME makes the trap impossible to fall into.
            I=np.array([[float(it.get("ixx")), float(it.get("ixy")), float(it.get("ixz"))],
                        [float(it.get("ixy")), float(it.get("iyy")), float(it.get("iyz"))],
                        [float(it.get("ixz")), float(it.get("iyz")), float(it.get("izz"))]]),
            meshes=[(g.find("geometry/mesh").get("filename"),
                     farr(g.find("geometry/mesh").get("scale")))
                    for g in list(ln.findall("visual")) + list(ln.findall("collision"))
                    if g.find("geometry/mesh") is not None],
        )
    for jn_ in root.findall("joint"):
        o = jn_.find("origin")
        lim = jn_.find("limit")
        dyn = jn_.find("dynamics")
        ax = jn_.find("axis")
        mim = jn_.find("mimic")
        urdf_joints[jn_.get("name")] = dict(
            type=jn_.get("type"), child=jn_.find("child").get("link"),
            parent=jn_.find("parent").get("link"),
            xyz=farr(o.get("xyz")), rpy=farr(o.get("rpy")),
            axis=farr(ax.get("xyz")) if ax is not None else None,
            lower=float(lim.get("lower")) if lim is not None else None,
            upper=float(lim.get("upper")) if lim is not None else None,
            effort=float(lim.get("effort")) if lim is not None else None,
            velocity=float(lim.get("velocity")) if lim is not None else None,
            damping=float(dyn.get("damping")) if dyn is not None else None,
            friction=float(dyn.get("friction")) if dyn is not None else None,
            mimic=None if mim is None else (mim.get("joint"), float(mim.get("multiplier")),
                                            float(mim.get("offset"))),
        )
    print(f"  parsed {len(urdf_links)} inertial links, {len(urdf_joints)} joints\n")

    # ---- masses, inertial origins, full inertia tensors
    mass_bad, ipos_bad, inert_bad = [], [], []
    worst_I = 0.0
    for lname, u in urdf_links.items():
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, lname)
        if i < 0:
            mass_bad.append(f"{lname}: body MISSING")
            continue
        em = abs(float(model.body_mass[i]) - u["mass"])
        if em > 0.0:
            mass_bad.append(f"{lname}: {model.body_mass[i]!r} != {u['mass']!r} (err {em:.1e})")
        ep = float(np.abs(model.body_ipos[i] - u["xyz"]).max())
        if ep > 0.0:
            ipos_bad.append(f"{lname}: err {ep:.3e}")
        # Reconstruct the model's full tensor from its diagonalised form and
        # compare against the URDF's 3x3.  This catches a wrong ordering, a
        # wrong sign, or a wrong principal frame -- none of which a
        # diagonal-only comparison can see.
        R = quat2mat(model.body_iquat[i])
        I_model = R @ np.diag(model.body_inertia[i]) @ R.T
        ei = float(np.abs(I_model - u["I"]).max())
        worst_I = max(worst_I, ei)
        if ei > 1e-9:
            inert_bad.append(f"{lname}: max err {ei:.3e}")
        print(f"     {lname:14s} mass err {em:.1e}   ipos err {ep:.1e}   inertia err {ei:.2e}")
    check("URDF companion: every gripper mass matches EXACTLY", not mass_bad,
          "0 mismatches" if not mass_bad else "; ".join(mass_bad))
    check("URDF companion: every inertial origin matches EXACTLY", not ipos_bad,
          "0 mismatches" if not ipos_bad else "; ".join(ipos_bad))
    check("URDF companion: every FULL inertia tensor matches (ordering trap included)",
          not inert_bad, f"0 mismatches, max err {worst_I:.2e}" if not inert_bad else "; ".join(inert_bad))

    # ---- joint origins / axes / ranges / dynamics / effort
    jbad = []
    for jname, u in urdf_joints.items():
        child = u["child"]
        ci = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, child)
        if ci < 0:
            jbad.append(f"{jname}: child body {child} MISSING")
            continue
        # The URDF joint origin is the child link's frame w.r.t. its parent, so
        # it must equal the compiled child body's pos/quat.
        ep = float(np.abs(model.body_pos[ci] - u["xyz"]).max())
        if ep > 1e-12:
            jbad.append(f"{jname}: origin xyz err {ep:.3e}")
        R_urdf = rpy2mat(*u["rpy"])
        R_body = quat2mat(model.body_quat[ci])
        er = float(np.linalg.norm(R_body - R_urdf))
        if er > 1e-12:
            jbad.append(f"{jname}: origin rpy ||dR||_F {er:.3e}")
        if u["type"] == "fixed":
            if model.body_jntnum[ci] != 0:
                jbad.append(f"{jname}: fixed in URDF but child has {model.body_jntnum[ci]} joint(s)")
            print(f"     {jname:20s} FIXED   xyz err {ep:.1e}  ||dR||_F {er:.1e}")
            continue
        ji = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if ji < 0:
            jbad.append(f"{jname}: joint MISSING")
            continue
        da = model.jnt_dofadr[ji]
        ea = float(np.abs(model.jnt_axis[ji] - u["axis"]).max())
        el = float(np.abs(model.jnt_range[ji] - np.array([u["lower"], u["upper"]])).max())
        ed = abs(float(model.dof_damping[da]) - u["damping"])
        ef = abs(float(model.dof_frictionloss[da]) - u["friction"])
        ejp = float(np.abs(model.jnt_pos[ji]).max())
        for tag, e, tol in (("axis", ea, 1e-12), ("range", el, 1e-12), ("damping", ed, 1e-12),
                            ("frictionloss", ef, 1e-12), ("jnt_pos", ejp, 1e-12)):
            if e > tol:
                jbad.append(f"{jname}: {tag} err {e:.3e}")
        print(f"     {jname:20s} axis {ea:.1e}  range {el:.1e}  damping {ed:.1e}  "
              f"frictionloss {ef:.1e}  origin {ep:.1e}/{er:.1e}")
    check("URDF companion: every joint origin/axis/range/damping/frictionloss matches",
          not jbad, "0 mismatches" if not jbad else "; ".join(jbad))

    # ---- effort -> the gripper actuator's forcerange.  This is the ONLY
    #      actuator number the URDF specifies, and nothing checked it: a
    #      10x-too-strong +-200 forcerange passed the whole old suite.
    gi = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
    eff = urdf_joints["base_to_finger1"]["effort"]
    fr = model.actuator_forcerange[gi]
    check(f"URDF companion: gripper actuator forcerange == URDF effort +-{eff}",
          abs(fr[0] + eff) < 1e-12 and abs(fr[1] - eff) < 1e-12,
          f"forcerange = [{fr[0]:+.6f}, {fr[1]:+.6f}], URDF effort = {eff}")
    gj = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[gi][0]))
    check("URDF companion: the gripper actuator drives base_to_finger1 (the mimic SOURCE)",
          gj == "base_to_finger1", f"drives {gj}")
    gcr = model.actuator_ctrlrange[gi]
    check("URDF companion: gripper ctrlrange == the URDF joint limits",
          abs(gcr[0] - urdf_joints["base_to_finger1"]["lower"]) < 1e-12
          and abs(gcr[1] - urdf_joints["base_to_finger1"]["upper"]) < 1e-12,
          f"ctrlrange = [{gcr[0]:+.6f}, {gcr[1]:+.6f}]")

    # ---- mimic, re-derived from the URDF rather than assumed
    mim_bad = []
    for jname, u in urdf_joints.items():
        if u["mimic"] is None:
            continue
        src, mult, off = u["mimic"]
        found = False
        for k in range(model.neq):
            n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.eq_obj1id[k]))
            n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.eq_obj2id[k]))
            if n1 == jname and n2 == src:
                found = True
                want = np.array([off, mult, 0, 0, 0.0])
                if not np.array_equal(model.eq_data[k][:5], want):
                    mim_bad.append(f"{jname}: polycoef {model.eq_data[k][:5]} != {want}")
        if not found:
            mim_bad.append(f"{jname}: no equality mimicking {src}")
    check("URDF companion: every URDF <mimic> is reproduced with the URDF's own "
          "multiplier and offset", not mim_bad,
          "0 mismatches (2 mimics, multiplier +1.0, offset 0.0)" if not mim_bad else "; ".join(mim_bad))

    # ---- mesh scale, as the URDF declares it
    scales = {tuple(s) for u in urdf_links.values() for _, s in u["meshes"]}
    check("URDF companion: the URDF declares mesh scale 0.001 throughout",
          scales == {(0.001, 0.001, 0.001)}, str(scales))

    # ---- what the URDF specifies that the model DOES NOT enforce.  Stated as
    #      a NOTE, not silently ignored and not falsely asserted.  This is a
    #      permanent property of MuJoCo, so it is not a skip and must not turn
    #      the run red -- otherwise every run is red and the signal is worthless.
    vel = {u["velocity"] for u in urdf_joints.values() if u["velocity"] is not None}
    note(f"URDF declares joint velocity limit {vel} rad/s on every finger joint. "
         "MuJoCo has no joint velocity limit, so this is NOT enforced by the model "
         "and NOT checked here.  See README's honest-caveats section.")
    print( "     NOTE: joint armature=0.001 and the gripper's kp=20/kv=1 are INVENTIONS -- "
           "the URDF specifies none of them.")

# --------------------------------------------------------- 8. physics stable
banner("8. Physics stability (2000 steps at home ctrl)")
mujoco.mj_resetDataKeyframe(model, data, 0)
data.ctrl[:] = model.key_ctrl[0]
for i in range(2000):
    mujoco.mj_step(model, data)
    if not np.all(np.isfinite(data.qpos)):
        break
finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
maxq = float(np.abs(data.qpos).max())
maxv = float(np.abs(data.qvel).max())
drift = float(np.abs(data.qpos[:6] - model.key_qpos[0][:6]).max())
print(f"  after 2000 steps (dt={model.opt.timestep}, t={data.time:.3f}s):")
print(f"     max |qpos| = {maxq:.4f}   max |qvel| = {maxv:.4f}   arm drift = {drift:.5f} rad")
check("no NaN/Inf in qpos, qvel", finite)
check("nothing exploded (max |qpos| < 10)", maxq < 10.0, f"{maxq:.4f}")
check("velocities settled (max |qvel| < 1)", maxv < 1.0, f"{maxv:.4f}")

# ------------------- 9. aperture magnitude, mesh scale, decomposition cover
banner("9. Aperture MAGNITUDE, mesh scale and the CoACD strict-cover property")

# ---- 9a. mesh scale, via a rotation-invariant invariant.
# MuJoCo re-frames every mesh asset (mesh_pos / mesh_quat) so a bounding-box
# comparison against the source STL is meaningless -- the axes have moved.
# VOLUME is invariant under that re-framing and is cubic in the scale, so it
# amplifies the error: a +10% scale shows up as +33% volume.  This is the check
# that pins scale="0.001"; the old suite asserted only that the aperture was
# monotonic, so a scale of 0.0011 silently moved the open aperture from
# 134.75 mm to 142.22 mm and still passed 45/45.
scale_bad = []
for i in range(model.nmesh):
    nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i)
    if not (nm or "").startswith("3fg15"):
        continue
    src = {"3fg15_base_mesh": URDF_MESHDIR / "base_linkg-v1.stl",
           "3fg15_finger_mesh": URDF_MESHDIR / "finger_link1-v1.stl"}.get(
               nm, HERE / "assets" / f"{nm}.stl")
    if not src.is_file():
        skip_loudly(f"source STL for mesh {nm} not found at {src} -- scale not checked")
        continue
    ratio = mesh_volume(compiled_mesh_tris(model, i)) / mesh_volume(read_binary_stl(src))
    s = ratio ** (1.0 / 3.0)
    if abs(s - 0.001) > 1e-9:
        scale_bad.append(f"{nm}: implied scale {s:.9f} (vol ratio {ratio:.6e})")
check("every 3FG15 mesh is compiled at EXACTLY scale 0.001 "
      "(compiled volume / source-STL volume == 1e-9)",
      not scale_bad, f"{sum(1 for i in range(model.nmesh) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i) or '').startswith('3fg15'))}"
      f" meshes, all exact" if not scale_bad else "; ".join(scale_bad))

# ---- 9b. the CoACD decompositions must still be STRICT COVERS of the source.
# Every part is convex, so "vertex v is inside part P" is just
# max_facets(dot(n, v) - d) <= 0.  A cover means every source vertex lies
# inside at least one part.
if not URDF_MESHDIR.is_dir():
    skip_loudly(f"read-only mesh dir {URDF_MESHDIR} not found -- the strict-cover "
                f"check of the CoACD decompositions DID NOT RUN")
else:
    for fam, srcname, pat, want_parts in (
            ("finger", "finger_link1-v1.stl", "3fg15_finger_col_*.stl", 8),
            ("base", "base_linkg-v1.stl", "3fg15_base_col_*.stl", 36)):
        st = read_binary_stl(URDF_MESHDIR / srcname)
        vs = np.unique(st.reshape(-1, 3), axis=0)
        parts = sorted((HERE / "assets").glob(pat))
        check(f"{fam}: {want_parts} collision parts present", len(parts) == want_parts, f"{len(parts)}")
        margin = np.full(len(vs), -np.inf)
        tot = 0.0
        for p in parts:
            pt = read_binary_stl(p)
            tot += mesh_volume(pt)
            n = np.cross(pt[:, 1] - pt[:, 0], pt[:, 2] - pt[:, 0])
            ln = np.linalg.norm(n, axis=1)
            k = ln > 1e-12
            n = n[k] / ln[k, None]
            d = np.einsum("ij,ij->i", n, pt[:, 0][k])
            margin = np.maximum(margin, -(vs @ n.T - d).max(1))
        outside = int((margin < -1e-3).sum())
        ratio = tot / mesh_volume(st)
        print(f"  {fam:6s}: {len(parts)} parts, {len(vs)} source verts, "
              f"worst vertex {max(0.0, -margin.min())*1e3:.3f} um outside, "
              f"volume ratio {ratio:.4f}x")
        check(f"{fam} decomposition is a STRICT COVER of {srcname} "
              f"(every source vertex inside some part, 1 um tol)",
              outside == 0, f"{outside} of {len(vs)} vertices outside")
        # Two-sided: a cover that has been inflated is no longer a faithful
        # collider.  Measured: finger 1.345x, base 1.127x (parts overlap, so
        # this over-counts).  A +10% scale would push these to 1.79x / 1.50x.
        check(f"{fam} decomposition is not INFLATED (part volume <= 1.45x the source mesh)",
              ratio <= 1.45, f"{ratio:.4f}x")

# ---- 9c. the inscribed aperture: MAGNITUDE, not merely monotonicity.
# The real aperture is the distance from the TOOL AXIS to the nearest finger
# collision material -- NOT the fingertip-to-fingertip chord.  The chord is
# symmetric in q (chord(+q) == chord(-q)), so it can never detect a sign
# inversion; the inscribed radius is genuinely asymmetric in q.
fcol_geoms = [i for i in range(model.ngeom)
              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("3fg15_f")
              and "_col" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")]
fvis_geoms = [i for i in range(model.ngeom)
              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("3fg15_f")
              and "_vis" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")]
check("finger collision geoms are present (3 fingers x 8 CoACD parts)",
      len(fcol_geoms) == 24, f"{len(fcol_geoms)} geoms")

try:
    FINGER_SRC_VERTS = np.unique(
        read_binary_stl(URDF_MESHDIR / "finger_link1-v1.stl").reshape(-1, 3), axis=0) * 0.001
except Exception as e:  # noqa: BLE001
    FINGER_SRC_VERTS = None
    skip_loudly(f"cannot read the true finger mesh ({e}) -- the aperture magnitude "
                f"will be checked against baked literals ONLY, not re-derived")


def inscribed_radius(q, geoms=None, source=None):
    """Min distance from the tool axis to finger material, at joint angle q.

    geoms=None  -> the COLLISION decomposition, straight out of the compiled model.
    source=V    -> place the TRUE source-STL vertices V (metres, asset frame)
                   through the compiled model's own geom frames instead.  MuJoCo
                   re-frames mesh assets, so undo that first:
                       v_src_scaled = mesh_pos + R(mesh_quat) @ v_compiled
                   This yields the aperture of the REAL finger, independent of
                   the collision decomposition -- the reference the decomposition
                   is judged against.
    """
    geoms = fcol_geoms if geoms is None else geoms
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for j in qa.values():
        data.qpos[j] = q
    mujoco.mj_forward(model, data)
    origin = data.xpos[bl_id]
    axis = -data.xmat[bl_id].reshape(3, 3)[:, 1]
    best = np.inf
    for g in geoms:
        mid = model.geom_dataid[g]
        if mid < 0:
            continue
        if source is None:
            adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            v = model.mesh_vert[adr:adr + num].astype(np.float64)
        else:
            v = (source - model.mesh_pos[mid]) @ quat2mat(model.mesh_quat[mid])
        w = (data.geom_xmat[g].reshape(3, 3) @ v.T).T + data.geom_xpos[g]
        dd = w - origin
        along = dd @ axis
        radial = np.linalg.norm(dd - np.outer(along, axis), axis=1)
        band = (along > 0.140) & (along < 0.170)               # the gripping-pad band
        if band.any():
            best = min(best, float(radial[band].min()))
    return best


qs = np.linspace(0.0, CLOSED_LIMIT, 9)
prof = [inscribed_radius(q) for q in qs]
print("\n  inscribed grip radius over the REACHABLE range (collision geometry):")
for q, r in zip(qs, prof):
    print(f"     q1 = {q:+8.4f}   radius {r*1000:7.2f} mm   (aperture diameter {2*r*1000:7.2f} mm)")
r_open, r_closed = prof[0], prof[-1]
mono = all(prof[i] > prof[i + 1] for i in range(len(prof) - 1))
check("q1 = 0 is OPEN: aperture is maximal at 0 over the reachable range",
      r_open == max(prof), f"{2*r_open*1000:.2f} mm at q1=0")
check("aperture decreases monotonically from q1=0 to the -2.792527 limit",
      mono, f"{2*r_open*1000:.2f} mm -> {2*r_closed*1000:.2f} mm")

if FINGER_SRC_VERTS is not None:
    src_open = inscribed_radius(0.0, fvis_geoms, FINGER_SRC_VERTS) * 2000.0
    src_closed = inscribed_radius(CLOSED_LIMIT, fvis_geoms, FINGER_SRC_VERTS) * 2000.0
    print(f"\n  aperture of the TRUE mesh (finger_link1-v1.stl, re-derived at test time):")
    print(f"     open   {src_open:8.3f} mm   (expected {APERTURE_OPEN_MM})")
    print(f"     closed {src_closed:8.3f} mm   (expected {APERTURE_CLOSED_MM})")
    check(f"TRUE-mesh aperture at q1=0 == {APERTURE_OPEN_MM} mm (MAGNITUDE, not just monotonic)",
          abs(src_open - APERTURE_OPEN_MM) < APERTURE_TOL_MM, f"{src_open:.3f} mm")
    check(f"TRUE-mesh aperture at q1={CLOSED_LIMIT} == {APERTURE_CLOSED_MM} mm",
          abs(src_closed - APERTURE_CLOSED_MM) < APERTURE_TOL_MM, f"{src_closed:.3f} mm")
    lo, hi = COVER_APERTURE_GAP_MM
    for tag, q, s in (("open", 0.0, src_open), ("closed", CLOSED_LIMIT, src_closed)):
        c = inscribed_radius(q, fcol_geoms) * 2000.0
        gap = s - c
        check(f"collision aperture {tag} tracks the TRUE mesh to within [{lo}, {hi}] mm "
              f"(cover is conservative, not inflated and not undersized)",
              lo <= gap <= hi, f"true {s:.3f} - collision {c:.3f} = {gap:+.4f} mm")
else:
    skip_loudly("TRUE-mesh aperture re-derivation did not run; falling back to baked literals")

# Backstop that runs even without the read-only tree: the decomposition's own
# aperture, pinned to the values round 2 established.
COL_OPEN_MM, COL_CLOSED_MM = 134.745, 24.283
check(f"collision-geometry aperture at q1=0 == {COL_OPEN_MM} mm (baked backstop)",
      abs(2 * r_open * 1000 - COL_OPEN_MM) < 0.05, f"{2*r_open*1000:.3f} mm")
check(f"collision-geometry aperture at q1={CLOSED_LIMIT} == {COL_CLOSED_MM} mm (baked backstop)",
      abs(2 * r_closed * 1000 - COL_CLOSED_MM) < 0.05, f"{2*r_closed*1000:.3f} mm")

# The aperture is EVEN in q -- measured, not assumed.  This is exactly why the
# old "fingertips converge => no sign inversion" check was vacuous: NO aperture-
# like quantity can distinguish +q from -q on this gripper.  The hub sits 30 mm
# off the tool axis and the finger's inner face is very nearly symmetric about
# the centre-hub plane, so r(+q) == r(-q).  What pins the convention is the
# joint RANGE ([-2.792527, 0], so only negative q is reachable) plus the signed
# direction the fingers sweep, checked below.
print("\n  evenness probe -- aperture cannot detect a q sign flip:")
for q in (0.5, 1.0, 2.0):
    a, b = inscribed_radius(+q), inscribed_radius(-q)
    print(f"     r(+{q}) = {a*1000:7.3f} mm   r(-{q}) = {b*1000:7.3f} mm   |diff| = {abs(a-b)*1000:.2e} mm")
even = max(abs(inscribed_radius(+q) - inscribed_radius(-q)) for q in (0.5, 1.0, 2.0))
check("aperture is EVEN in q (documents why an aperture test cannot catch a sign flip)",
      even < 1e-4, f"max |r(+q) - r(-q)| = {even*1000:.2e} mm")


def tip_azimuths_kinematic(q1_, q2_, q3_):
    """KINEMATIC probe: writes qpos directly and mj_forwards.  Legitimate for
    measuring where the fingers ARE at a given q -- it is NOT, and is not used
    as, a test of the mimic (see section 5 for that: mj_forward does not project
    qpos onto equality constraints, so a probe that writes all three qpos itself
    can only ever read back what it wrote)."""
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[qa["base_to_finger1"]] = q1_
    data.qpos[qa["base_to_finger2"]] = q2_
    data.qpos[qa["base_to_finger3"]] = q3_
    mujoco.mj_forward(model, data)
    o = data.xpos[bl_id]
    R = data.xmat[bl_id].reshape(3, 3)
    ax, e1, e2 = -R[:, 1], R[:, 0], R[:, 2]
    out = []
    for i in (1, 2, 3):
        s = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"fingertip{i}")
        v = data.site_xpos[s] - o
        v = v - np.dot(v, ax) * ax
        out.append(np.degrees(np.arctan2(np.dot(v, e2), np.dot(v, e1))))
    return np.array(out)


def wrapped(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


# ASYMMETRIC probe: the fingertip's signed sweep about the tool axis.  Unlike the
# aperture, this reverses with the sign of q.
sweep_neg = wrapped(tip_azimuths_kinematic(-0.5, -0.5, -0.5)[0], tip_azimuths_kinematic(0, 0, 0)[0])
sweep_pos = wrapped(tip_azimuths_kinematic(+0.5, +0.5, +0.5)[0], tip_azimuths_kinematic(0, 0, 0)[0])
print(f"\n  asymmetric probe -- fingertip1 sweep about the tool axis:")
print(f"     q1 = -0.5 -> {sweep_neg:+7.3f} deg")
print(f"     q1 = +0.5 -> {sweep_pos:+7.3f} deg")
check("fingertip sweep is ASYMMETRIC in q (reverses sign) -- unlike the aperture",
      sweep_neg * sweep_pos < 0 and abs(abs(sweep_neg) - abs(sweep_pos)) < 1e-6,
      f"{sweep_neg:+.3f} vs {sweep_pos:+.3f} deg")

# ------------------------------------- 9d. the round-3 friction settings
banner("9d. Solver / contact settings the grasp depends on")
# These are asserted DIRECTLY as well as behaviourally (section 10).  The
# behavioural test is the one that matters -- it is what condemns impratio=1 --
# but a direct assertion names the regression instead of leaving a reader to
# infer it from a creep number.
check("impratio == 100 (friction-constraint stiffness; the round-3 fix)",
      abs(model.opt.impratio - 100.0) < 1e-12, f"impratio = {model.opt.impratio}")
# Round 4 replaced round 3's pyramidal cone with elliptic, on the metric that
# actually matters: on a realistic 3-leg pick-and-place at 89% of the UR5e's
# joint-velocity limit, elliptic succeeds 37/48 vs pyramidal's 17/48 (boxes
# 14/16 vs 5/16).  Round 3's stated reason for pyramidal -- "elliptic destroys
# the radial-normal invariant" -- was both overstated (suite mean |n.axis| is
# 0.2168, not the quoted 0.49; 6 of 12 objects, not all) and beside the point:
# the invariant was only ever a PROXY for "not ejecting the object", and
# elliptic's axial contacts sit 0.162 mm (force-weighted) from real material
# where round 1's pathological ones sat 17.3 mm out on an invented hull facet.
check("friction cone is ELLIPTIC (Menagerie's universal choice for CPU manipulation "
      "models; round 4 -- wins the realistic pick-and-place 37/48 vs 17/48)",
      int(model.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC), f"cone = {int(model.opt.cone)}")
# Gravity was UNPINNED: mutation testing set it to 0 0 -9.0 (an 8% error, i.e.
# the Moon-and-back of silent physics bugs) and the whole suite still passed,
# because every grasp check is relative and a uniformly weaker gravity just
# makes holding easier.  It is the single most basic physical constant here.
check("gravity == (0, 0, -9.81) m/s^2",
      np.allclose(model.opt.gravity, [0, 0, -9.81], rtol=0, atol=1e-12),
      f"gravity = {tuple(np.round(model.opt.gravity, 6))}")
check("solver is Newton with MuJoCo's default iteration/tolerance settings "
      "(the creep law and the A/B were both measured at these)",
      int(model.opt.solver) == int(mujoco.mjtSolver.mjSOL_NEWTON)
      and model.opt.iterations == 100 and abs(model.opt.tolerance - 1e-8) < 1e-15,
      f"solver = {int(model.opt.solver)}, iterations = {model.opt.iterations}, "
      f"tolerance = {model.opt.tolerance}")
pad_bad = []
for g in fcol_geoms:
    nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
    if int(model.geom_condim[g]) != 4:
        pad_bad.append(f"{nm}: condim {int(model.geom_condim[g])} != 4")
    if int(model.geom_priority[g]) != 1:
        pad_bad.append(f"{nm}: priority {int(model.geom_priority[g])} != 1")
    if not np.allclose(model.geom_friction[g], [1.0, 0.005, 0.0001], rtol=0, atol=1e-12):
        pad_bad.append(f"{nm}: friction {model.geom_friction[g]} != [1.0, 0.005, 0.0001]")
    if not np.allclose(model.geom_solimp[g][:3], [0.95, 0.99, 0.001], rtol=0, atol=1e-12):
        pad_bad.append(f"{nm}: solimp {model.geom_solimp[g][:3]} != [0.95, 0.99, 0.001]")
    # solref is deliberately LEFT AT MuJoCo's default 0.02 1 -- measured to buy
    # nothing on creep while driving grip force 145 N -> 661 N.  Pinned so that
    # "we chose not to touch it" stays a decision rather than an accident.
    if not np.allclose(model.geom_solref[g][:2], [0.02, 1.0], rtol=0, atol=1e-12):
        pad_bad.append(f"{nm}: solref {model.geom_solref[g][:2]} != MuJoCo's default [0.02, 1.0]")
check("all 24 finger pad geoms carry condim=4, priority=1, friction 1.0/0.005/0.0001, "
      "solimp 0.95/0.99/0.001, solref at MuJoCo's default 0.02/1", not pad_bad,
      "24/24 correct" if not pad_bad else "; ".join(pad_bad[:4]))
check("timestep is 0.002 s and the integrator is implicitfast (both load-bearing: "
      "solref's timeconst >= 2*timestep, and the creep law was measured at this dt)",
      abs(model.opt.timestep - 0.002) < 1e-12
      and int(model.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
      f"timestep = {model.opt.timestep}, integrator = {int(model.opt.integrator)}")

# ---- 9e. maxhullvert, checked on the COMPILED HULL rather than the XML text.
# MuJoCo does not collide a mesh: it collides the mesh's CONVEX HULL, and
# maxhullvert caps how many vertices that hull may have.  Deleting
# maxhullvert="64" from the 44 collision meshes is invisible to every check that
# reads the STL on disk (the files are untouched) and to any check that greps
# the XML (the attribute is simply absent, which reads as "default"), yet it
# changes grip force by up to -52% -- because the hulls jump from 64 verts to
# the full source count, up to 1943.  So read the hull MuJoCo actually built,
# out of mesh_graph: graph[0] is the hull's vertex count, graph[1] its face
# count.  Measured: with the attribute, all 44 collision hulls are <= 64 verts
# and the 40 whose source exceeds 64 sit exactly AT 64 (the cap is biting);
# without it, those 40 are uncapped.
col_meshes = [i for i in range(model.nmesh)
              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i) or "").startswith(
                  ("3fg15_base_col_", "3fg15_finger_col_"))]
check("44 collision meshes present (36 base + 8 finger CoACD parts)",
      len(col_meshes) == 44, f"{len(col_meshes)}")
hull_bad, at_cap, uncapped_src = [], 0, 0
for i in col_meshes:
    nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, i)
    ga = model.mesh_graphadr[i]
    if ga < 0:
        hull_bad.append(f"{nm}: no convex-hull graph compiled at all")
        continue
    hv = int(model.mesh_graph[ga])
    src = int(model.mesh_vertnum[i])
    if hv > 64:
        hull_bad.append(f"{nm}: compiled hull has {hv} verts > 64 (maxhullvert not applied)")
    if src > 64:
        uncapped_src += 1
        if hv != 64:
            hull_bad.append(f"{nm}: source has {src} verts but hull is {hv}, expected exactly 64")
        else:
            at_cap += 1
check("every collision mesh's COMPILED CONVEX HULL is capped at maxhullvert=64 "
      "(read from mesh_graph, not from the XML text or the STL on disk)",
      not hull_bad,
      f"44/44 hulls <= 64 verts; {at_cap}/{uncapped_src} meshes whose source exceeds "
      f"64 verts sit exactly at the cap"
      if not hull_bad else "; ".join(hull_bad[:3]))
check("the maxhullvert cap is ACTIVE, not vacuous (most collision meshes really do "
      "have more source vertices than 64, so removing the cap would change the hulls)",
      uncapped_src == 40 and at_cap == 40,
      f"{uncapped_src}/44 collision meshes have >64 source verts, {at_cap} of them are at the cap")

# ---- INVENTED values: pinned, and labelled as inventions.
# The URDF specifies NONE of these.  They cannot be checked against a ground
# truth because there isn't one -- but leaving them unchecked is how a silent
# drift becomes a silent lie.  Pinning them means a change has to be a
# deliberate edit to this file, and this list is the honest inventory of every
# number in the gripper that we made up.  See README's honest-caveats section.
gi_ = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
check("INVENTION pinned: gripper position actuator kp = 20 (URDF specifies no gain)",
      abs(float(model.actuator_gainprm[gi_][0]) - 20.0) < 1e-12
      and abs(float(model.actuator_biasprm[gi_][1]) + 20.0) < 1e-12,
      f"gainprm[0] = {model.actuator_gainprm[gi_][0]}, biasprm[1] = {model.actuator_biasprm[gi_][1]}")
check("INVENTION pinned: gripper position actuator kv = 1 (URDF specifies no damping "
      "for the actuator)",
      abs(float(model.actuator_biasprm[gi_][2]) + 1.0) < 1e-12,
      f"biasprm[2] = {model.actuator_biasprm[gi_][2]}")
arm_bad = []
for j_ in ("base_to_finger1", "base_to_finger2", "base_to_finger3"):
    i_ = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j_)
    a_ = float(model.dof_armature[model.jnt_dofadr[i_]])
    if abs(a_ - 0.001) > 1e-12:
        arm_bad.append(f"{j_}: armature {a_} != 0.001")
check("INVENTION pinned: finger joint armature = 0.001 (URDF specifies no rotor inertia)",
      not arm_bad, "3/3 at 0.001" if not arm_bad else "; ".join(arm_bad))

# ------------------------------------------------------- 10. REAL GRASP TESTS
banner("10. Grasp tests (close, lift, hold to EQUILIBRIUM, check retention)")

# Include scene.xml (not ur5e_3fg15.xml) so the grasp trials get the floor, the
# lighting and the 1280x960 offscreen framebuffer.  The object starts 333 mm above
# the floor and never touches it while grasped; if a grasp FAILS the object simply
# lands on the floor, which is both realistic and still far outside the retention
# tolerance.
GRASP_SCENE = '''<mujoco model="verify_grasp">
  <include file="scene.xml"/>
  <worldbody>
    <body name="obj" pos="0 0 0">
      <freejoint name="objfree"/>
      <geom name="obj" {spec} mass="{mass}" rgba="0.9 0.2 0.2 1" friction="1.0 0.05 0.001"/>
    </body>
  </worldbody>
</mujoco>
'''

OBJECTS = [
    ("box30",  'type="box" size="0.015 0.015 0.015"', True),
    ("box40",  'type="box" size="0.020 0.020 0.020"', True),
    ("box60",  'type="box" size="0.030 0.030 0.030"', True),
    ("cyl40",  'type="cylinder" size="0.020 0.035"', True),
    ("cyl60",  'type="cylinder" size="0.030 0.035"', True),
    ("sph40",  'type="sphere" size="0.020"', True),
    ("sph50",  'type="sphere" size="0.025"', True),
    # Negative control: 20 mm is BELOW the gripper's mechanical minimum (the
    # inscribed aperture at hard closure is ~25 mm), so this one must NOT be
    # held, and the fingers must run all the way to their limit.
    #
    # It MUST be a SPHERE, not the 20 mm CUBE this used to be.  A 20 mm cube has
    # a 28.28 mm face diagonal and a 34.64 mm space diagonal, both larger than
    # the 24.28 mm collider aperture, so a cube that COCKS jams in it and is
    # legitimately retained: measured, box20 rotates 22.0 deg during closure and
    # is then held (3 contacts, 2.3 mm slip).  That is real physics, but it makes
    # the cube useless as a "cannot be held" control -- its outcome depends on
    # whether it happens to cock, which is exactly the kind of knife-edge the
    # control is supposed to be free of.  (Under round 3's pyramidal cone it
    # happened to fall out, which is why this was never noticed.)
    #
    # A sphere cannot cock: it presents the same 20 mm width whatever it does.
    # Measured, sph20 drops under BOTH cones with Fmax = 0.0 N and the fingers
    # running to their limit -- and so do 22 and 23 mm spheres, so the control
    # is not sitting on a boundary either.
    ("sph20",  'type="sphere" size="0.010"', False),
]

# Judge at EQUILIBRIUM.  The old test held for 1.0 s and passed anything under
# 20 mm, which certifies objects that are ACTIVELY SLIDING OUT: at the former
# impratio=1 the boxes sat at 13-17 mm after 1 s -- inside the threshold --
# while still moving at a constant 0.65-6.6 mm/s, and were on the floor by 30 s.
#
# ROUND 4: the hold is 300 s, not 60 s, and that change is load-bearing.  With
# cone="elliptic" the grasp SETTLES: the object seats into the hook over the
# first ~100-200 s and then stops.  Measured on cyl40, creep fitted in
# successive windows:
#       window (s)      40-60    100-150   250-300   450-500   550-600
#       elliptic       0.2668    0.0092    0.0017    0.0017    0.0017   <- decays
#       pyramidal      0.0026    0.0050    0.0103    0.0128    0.0117   <- GROWS
# Judging at 60 s reads elliptic's one-time re-seating transient (0.2668 mm/s) as
# a leak and passes pyramidal's genuine leak (0.0026 mm/s) because it has not got
# going yet.  It gets BOTH models exactly backwards.  Over 1800 s the outcome is
# unambiguous: elliptic holds, pyramidal drops at 282-1514 s.
HOLD_T, HOLD_DT = 300.0, 1.0
# CREEP_TOL -- terminal magnitude, fitted over the LAST SIXTH (250-300 s).  On
# the shipped model the worst graspable object terminates at 0.0090 mm/s
# (box30); 0.02 sits ~2.2x above that.  It condemns the impratio=1 pathology by
# 13-27x (0.27-0.55 mm/s for the objects still in the fingers at 60 s; the rest
# are on the floor and are caught by the contact requirement instead).
#
# WHAT THIS TOLERANCE DOES *NOT* DO, stated plainly: it does not separate the
# shipped model from round 3's pyramidal cone.  Pyramidal's best objects
# terminate at 0.0067-0.0103 mm/s, i.e. INSIDE any bound loose enough to admit
# the shipped model's own worst object at 0.0090 mm/s.  Terminal creep magnitude
# simply is not the discriminator between those two, and no honest choice of a
# single number makes it one.  What separates them is TIME TO DROP (elliptic
# holds past 1800 s where pyramidal drops at 282-1514 s) and the realistic
# pick-and-place in section 10b, which is where the cone decision was actually
# made and is therefore where the cone is actually guarded.
#
# A DECAY CLAUSE WAS TRIED AND REJECTED, and the reason is worth recording
# because it is tempting and wrong.  Round 3 established the impratio=1
# signature as CONSTANT, non-decaying creep, so "creep must decay" looks like a
# principled, threshold-free gate.  Measured with proper standard errors on the
# fits (se = 0.0001-0.03 mm/s, so the trend is genuinely resolvable), the
# SHIPPED model has 2 of 7 objects whose creep grows significantly:
#       box30  early 0.0071 +- 0.0004 -> late 0.0090 +- 0.0001   (growing)
#       sph40  early 0.0014 +- 0.0000 -> late 0.0033 +- 0.0000   (growing)
# Both nevertheless hold past 1800 s.  A decay gate would fail the model it is
# meant to certify, on a rate of 9 um/s.  Creep here is not cleanly
# "settling" or "leaking"; it is small and slightly non-monotone, and the honest
# gate is the OUTCOME at a stated horizon, not the sign of a second derivative.
# early-vs-late is still REPORTED below, as a diagnostic, because it is
# informative -- it is just not a verdict.
CREEP_TOL = 0.02          # mm/s -- terminal magnitude
SLIP_TOL = 0.02           # m


def build_grasp(spec, mass=0.2):
    # PID in the name: two verify.py runs sharing a directory would otherwise
    # race on one fixed filename and silently compile each other's object.
    f = HERE / f"_verify_grasp_tmp_{os.getpid()}.xml"
    f.write_text(GRASP_SCENE.format(spec=spec, mass=mass))
    try:
        return mujoco.MjModel.from_xml_path(str(f))
    finally:
        f.unlink(missing_ok=True)


def grasp_trial(spec, depth=0.155, lift=0.35):
    m = build_grasp(spec)
    d = mujoco.MjData(m)
    bl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj")
    q1a = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "base_to_finger1")]
    fg = {i for i in range(m.ngeom)
          if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("3fg15_f")}
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    pos = d.xpos[bl] + (-d.xmat[bl].reshape(3, 3)[:, 1]) * depth
    # The 'home' keyframe only defines the robot's 9 qpos; with a freejoint object
    # nq = 16 and MuJoCo zero-pads, which would teleport the object to the origin.
    fadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "objfree")]
    d.qpos[fadr:fadr + 3] = pos
    d.qpos[fadr + 3:fadr + 7] = (1, 0, 0, 0)
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    d.ctrl[:6] = m.key_ctrl[0][:6]
    d.ctrl[6] = 0.0

    # Phase 1: close with gravity OFF so the grasp is judged on contact mechanics,
    # not on how far the object free-falls while the fingers travel.
    g = m.opt.gravity.copy()
    m.opt.gravity[:] = 0
    N1 = int(1.5 / m.opt.timestep)
    for i in range(N1):
        d.ctrl[6] = CLOSED_LIMIT * min(1.0, i / (N1 * 0.6))
        mujoco.mj_step(m, d)
    q_stall = float(d.qpos[q1a])
    axis = -d.xmat[bl].reshape(3, 3)[:, 1]
    ax_list, rad_list, f_list = [], [], []
    for c in range(d.ncon):
        con = d.contact[c]
        pair = {con.geom1, con.geom2}
        if og in pair and (pair - {og}) & fg:
            n = con.frame[0:3].copy()
            ax_list.append(abs(float(np.dot(n, axis))))
            rad_list.append(float(np.linalg.norm(n - np.dot(n, axis) * axis)))
            ff = np.zeros(6)
            mujoco.mj_contactForce(m, d, c, ff)
            f_list.append(abs(float(ff[0])))
    ncon = len(ax_list)
    R0 = d.xmat[bl].reshape(3, 3)
    rel0 = R0.T @ (d.xpos[ob] - d.xpos[bl])

    # Phase 2: gravity ON, lift the arm.  Retention is measured IN THE GRIPPER
    # FRAME -- comparing world displacements is wrong, because the lift rotates
    # base_link and an object held 155 mm out rigidly sweeps ~54 mm with no slip.
    m.opt.gravity[:] = g
    N2 = int(2.0 / m.opt.timestep)
    lift0 = m.key_ctrl[0][1]
    for i in range(N2):
        d.ctrl[1] = lift0 + lift * min(1.0, i / (N2 * 0.75))
        mujoco.mj_step(m, d)

    # Phase 3: HOLD to equilibrium and fit the terminal creep VELOCITY.  A
    # displacement bound alone cannot distinguish "held" from "leaving slowly";
    # a genuinely held object has creep -> 0, one that is leaving has a constant
    # nonzero creep however small its displacement is when the clock stops.
    ts, ss = [], []
    for k in range(int(HOLD_T / HOLD_DT)):
        for _ in range(int(HOLD_DT / m.opt.timestep)):
            mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            break
        rel = d.xmat[bl].reshape(3, 3).T @ (d.xpos[ob] - d.xpos[bl])
        ts.append((k + 1) * HOLD_DT)
        ss.append(float(np.linalg.norm(rel - rel0)) * 1000.0)
    rel1 = d.xmat[bl].reshape(3, 3).T @ (d.xpos[ob] - d.xpos[bl])
    slip = float(np.linalg.norm(rel1 - rel0))
    slip_1s = ss[0] if ss else float("nan")

    def _fit(lo, hi):
        if len(ts) < 4:
            return float("nan")
        a = np.array(ts); b = np.array(ss)
        sel = (a >= lo) & (a <= hi)
        return float(np.polyfit(a[sel], b[sel], 1)[0]) if sel.sum() >= 2 else float("nan")

    # EARLY vs LATE, not one fit over the last third.  The shape of creep(t) is
    # what separates a grasp that is settling from one that is leaking; a single
    # number cannot express a shape.
    creep_early = _fit(0.13 * HOLD_T, 0.20 * HOLD_T)      # 40-60 s at HOLD_T=300
    creep = _fit(HOLD_T * 5 / 6, HOLD_T)                  # 250-300 s
    # Reported as a diagnostic only -- NOT part of the verdict.  See the long
    # note by CREEP_TOL: the shipped model itself has objects whose creep grows
    # slightly, so this cannot be a gate without failing the model it certifies.
    settling = bool(np.isfinite(creep) and np.isfinite(creep_early)
                    and abs(creep) < abs(creep_early))
    nf_end = sum(1 for c in range(d.ncon)
                 if og in {d.contact[c].geom1, d.contact[c].geom2}
                 and ({d.contact[c].geom1, d.contact[c].geom2} - {og}) & fg)
    return dict(q_stall=q_stall, ncon=ncon, slip=slip, slip_1s=slip_1s, creep=creep,
                creep_early=creep_early, settling=settling,
                nf_end=nf_end,
                ax=float(np.mean(ax_list)) if ax_list else float("nan"),
                rad=float(np.mean(rad_list)) if rad_list else float("nan"),
                ax_fw=(float(np.dot(f_list, ax_list) / sum(f_list))
                       if f_list and sum(f_list) > 0 else float("nan")),
                fsum=float(sum(f_list)), fmax=float(max(f_list)) if f_list else 0.0,
                retained=bool(slip < SLIP_TOL and np.all(np.isfinite(rel1))
                              and nf_end > 0 and abs(creep) < CREEP_TOL))


print(f"  each object: close (1.5 s, gravity off) -> lift 0.35 rad (2 s) -> "
      f"HOLD {HOLD_T:.0f} s")
print(f"  creep fitted EARLY ({0.13*HOLD_T:.0f}-{0.20*HOLD_T:.0f} s) and LATE "
      f"({HOLD_T*5/6:.0f}-{HOLD_T:.0f} s); a settling grasp's creep decays, "
      f"a leaking one's does not\n")
print(f"  {'object':7s} {'q_stall':>9s} {'ncon':>5s} {'|n.ax|fw':>9s} "
      f"{'Fmax(N)':>8s} {'slip@1s':>8s} {'slip@end':>9s} {'creep_early':>12s} "
      f"{'creep_late':>11s} {'settl':>6s} {'nf':>3s}  held  expect")
results = {}
for nm, spec, want in OBJECTS:
    r = grasp_trial(spec)
    results[nm] = r
    slip_s = f"{r['slip']*1000:9.1f}" if r["slip"] < 1e3 else f"{'ejected':>9s}"
    print(f"  {nm:7s} {r['q_stall']:+9.4f} {r['ncon']:5d} {r['ax_fw']:9.3f} "
          f"{r['fmax']:8.1f} {r['slip_1s']:8.1f} {slip_s} {r['creep_early']:12.4f} "
          f"{r['creep']:11.4f} {str(r['settling']):>6s} {r['nf_end']:3d}  "
          f"{'YES' if r['retained'] else 'no':4s}  {'hold' if want else 'DROP'}")

held = [nm for nm, _, want in OBJECTS if want and results[nm]["retained"]]
want_held = [nm for nm, _, want in OBJECTS if want]
print(f"\n  retained {len(held)}/{len(want_held)} of the graspable objects at t = {HOLD_T:.0f} s")
check(f"every graspable object is RETAINED through a {HOLD_T:.0f} s hold",
      len(held) == len(want_held),
      f"{len(held)}/{len(want_held)}; missing {sorted(set(want_held)-set(held))}")

# The creep gate.  This is the check the old suite did not have, and its absence
# is exactly why a model whose objects were sliding out at a constant 0.65-6.6
# mm/s certified as PASS.
# NB the contact requirement is not redundant: an object that has ALREADY left
# and is lying on the floor also has creep ~ 0, so a bare creep bound passes
# vacuously on the very models it is meant to condemn (measured: the pre-fix
# model reported creep = -0.0000 mm/s for box30/40/60 -- because they had landed).
# "Static" only means anything while the object is still in the fingers.
for nm, _, want in OBJECTS:
    if not want:
        continue
    c = results[nm]["creep"]
    nfe = results[nm]["nf_end"]
    check(f"{nm} is STATIC at equilibrium, not sliding out (terminal creep ~ 0)",
          nfe > 0 and np.isfinite(c) and abs(c) < CREEP_TOL,
          f"creep = {c:+.4f} mm/s over the last {HOLD_T/6:.0f} s, {nfe} finger contacts still present"
          + ("" if nfe > 0 else "  <- NOT HELD, creep~0 only because it has landed"))
n_settling = sum(1 for n, _, w in OBJECTS if w and results[n]["settling"])
n_grasp = sum(1 for _, _, w in OBJECTS if w)
print(f"\n  DIAGNOSTIC (not a verdict): creep decays on {n_settling}/{n_grasp} graspable")
print("  objects.  The rest grow slightly -- box30 0.0071 -> 0.0090 and sph40 0.0014 ->")
print("  0.0033 mm/s when this was written -- and still hold past 1800 s.  This is why")
print("  'creep must decay' is NOT gated: it would fail the shipped model over 9 um/s.")
worst_creep = max(abs(results[n]["creep"]) for n, _, w in OBJECTS if w)
print(f"\n  worst terminal creep over the graspable objects: {worst_creep:.4f} mm/s")
print("  (at the former impratio=1 this was 0.65-6.6 mm/s and every object left by ~30 s;")
print("   at round 3's pyramidal cone the objects terminate at 0.0067-0.1406 mm/s and,")
print("   crucially, the creep GROWS with time -- they drop at 282-1514 s.)")

# ---- the negative control, made TWO-SIDED.
# One-sided, "box20 is not retained" passes vacuously on a model that grips
# NOTHING -- including every model this suite is supposed to condemn.  It only
# carries information if the SAME model holds the things it should hold, and if
# box20 fails for the RIGHT reason (it is below the mechanical minimum, so the
# fingers close all the way through it and never build grip force) rather than
# because the whole grasp is broken.
b20 = results["sph20"]
print(f"\n  negative control, sph20 (20 mm SPHERE; hard-closure aperture is "
      f"{COL_CLOSED_MM:.2f} mm, so it CANNOT be held):")
print(f"     retained = {b20['retained']}, q_stall = {b20['q_stall']:+.4f} "
      f"(limit {CLOSED_LIMIT}), Fmax = {b20['fmax']:.1f} N, "
      f"slip = {b20['slip']*1000:.1f} mm, finger contacts at t={HOLD_T:.0f}s = {b20['nf_end']}")
check("negative control is DISCRIMINATING: sph20 drops AND every graspable object "
      "is held by the SAME model (a model that grips nothing fails this)",
      (not b20["retained"]) and len(held) == len(want_held),
      f"sph20 retained={b20['retained']}, graspable held {len(held)}/{len(want_held)}")
grip_forces = [results[n]["fmax"] for n, _, w in OBJECTS if w]
check("negative control fails for the RIGHT reason: sph20 is below the mechanical "
      "minimum, so the fingers reach their limit, grip force stays ~0 and it falls away",
      b20["q_stall"] < CLOSED_LIMIT + 0.02 and b20["fmax"] < 20.0
      and b20["slip"] > 0.1 and b20["nf_end"] == 0,
      f"q_stall {b20['q_stall']:+.4f} < {CLOSED_LIMIT + 0.02:.4f}, "
      f"Fmax {b20['fmax']:.1f} N << {min(grip_forces):.1f} N (the weakest real grasp), "
      f"slip {b20['slip']*1000:.0f} mm, {b20['nf_end']} contacts left")
check("negative control is well posed: 20 mm really is below the hard-closure aperture",
      20.0 < COL_CLOSED_MM, f"20.0 mm < {COL_CLOSED_MM} mm")
# ...and it must be a SPHERE for the "below the aperture" premise to bind at all.
# A cube's diagonal exceeds the aperture even when its side does not, so a cube
# below the aperture can still jam.  This check states the premise the control
# rests on, so that swapping the sphere back for a cube fails loudly instead of
# silently reintroducing a control that measures whether the cube cocked.
_sd = 20.0
check("negative control's premise binds: a SPHERE presents the same width in every "
      "orientation, so 20 mm < the 25.03 mm aperture really does mean 'cannot be held' "
      "(a 20 mm CUBE would not: its 28.28 mm face diagonal exceeds the aperture, and "
      "it is measurably retained by cocking 22 deg)",
      OBJECTS[-1][0].startswith("sph") and 'type="sphere"' in OBJECTS[-1][1]
      and _sd < COL_CLOSED_MM < _sd * np.sqrt(2),
      f"control is {OBJECTS[-1][0]}; {_sd} mm < {COL_CLOSED_MM} mm < "
      f"{_sd*np.sqrt(2):.2f} mm (a cube's face diagonal)")

# stall: with an object present the fingers must NOT reach the joint limit
for nm, _, want in OBJECTS:
    if not want:
        continue
    q = results[nm]["q_stall"]
    check(f"fingers STALL on {nm} (q1 does not reach {CLOSED_LIMIT})",
          q > CLOSED_LIMIT + 0.02, f"q1 = {q:+.4f}")
check("the 20 mm sphere does NOT stall the fingers -- they run to the limit",
      results["sph20"]["q_stall"] < CLOSED_LIMIT + 0.02,
      f"q1 = {results['sph20']['q_stall']:+.4f}")

# Stall angle must be monotonic in object size -- for BOXES and SPHERES.
#
# Cylinders are deliberately NOT checked, and that is a correction, not a
# loosening.  This suite used to check cyl40 < cyl60 and pass.  On a FINE sweep
# (30->58 mm in 4 mm steps) the cylinder family is non-monotone under BOTH cones:
#     cyl + pyramidal  30:-2.368 34:-2.278 38:-2.526 ...   (breaks at 34->38)
#     cyl + elliptic   ... 38:-2.212 42:-2.118 46:-2.499   (breaks at 42->46)
# The old two-point check passed on pyramidal by luck of where it sampled, not
# because the property held.  The cause is geometric and has nothing to do with
# the cone: every test cylinder is 70 mm tall regardless of diameter, so it
# always protrudes ~35 mm up into the gripper's throat (to ~120 mm along the
# tool axis, above the 140-170 mm pad band) and can catch on the finger root.
# Stall angle then reports where the rim caught, not the diameter.  Boxes and
# spheres scale in all three axes and stay in the pad band, so they are the
# families where "bigger object -> less closure" is actually a property of the
# gripper.  Asserting it for cylinders would be asserting something false.
for fam, names in (("box", ["box30", "box40", "box60"]),
                   ("sph", ["sph40", "sph50"])):
    qs_ = [results[n]["q_stall"] for n in names]
    mono = all(qs_[i] < qs_[i + 1] for i in range(len(qs_) - 1))
    check(f"stall angle is monotonic in {fam} size (bigger object -> less closure)",
          mono, " < ".join(f"{n}:{q:+.4f}" for n, q in zip(names, qs_)))
print("\n  cylinders are NOT checked for stall monotonicity: measured non-monotone under")
print("  BOTH cones on a fine sweep (the test cylinders are 70 mm tall at every diameter,")
print("  so they seat on the finger root rather than the pad).  See README.")

# ---- Contact normals.
#
# Round 2 gated on |n.axis| < 0.05 ("the grip must be purely radial").  That gate
# is GONE, deliberately, and this is the single biggest judgement call in round 4.
#
# The gate was never the goal: it was a PROXY for "the finger is not ejecting the
# object".  The real 3FG15 is a hook -- objects are MEANT to seat into it and gain
# form closure, which is why it holds 15 kg on ~240 N of grip.  Round 4 measured
# that the proxy and the goal come apart: with cone="elliptic" 6 of 12 objects
# develop axial contacts (force-weighted |n.axis| up to 0.505) AND 12 of 12 are
# retained, hold 1 kg past 1800 s, and win the realistic pick-and-place 37/48 vs
# pyramidal's 17/48.  Keeping the proxy would mean shipping the model that drops
# things, to protect a number that was only ever a stand-in for not dropping them.
#
# What replaces it is the check the proxy was standing in for, made direct: the
# contact must be on a surface the REAL FINGER HAS.  Round 1's pathology was
# axial force on a facet invented by hulling the hook whole; that facet sits
# ~17-23 mm from any real material.  So instead of forbidding axial contacts, we
# forbid FICTIONAL ones -- which condemns round 1 (its whole-hull collider is
# >5 mm from real material over 44% of its surface) while permitting the hook to
# behave like a hook.  See section 9b (strict cover) and the README.
ax_all = [results[n]["ax"] for n, _, w in OBJECTS if w]
axfw_all = [results[n]["ax_fw"] for n, _, w in OBJECTS if w]
print(f"\n  contact normals over all graspable objects: unweighted mean |n.axis| "
      f"max {max(ax_all):.4f}, force-weighted max {max(axfw_all):.4f}")
print("  (round 2's |n.axis| < 0.05 gate is intentionally NOT asserted -- see the")
print("   comment above and the README's cone section.  Axial contacts here are the")
print("   hook doing its job; what is checked instead is that they are on REAL")
print("   geometry, by the strict-cover check in section 9b.)")
# Still assert the thing that IS load-bearing: force must actually be transmitted,
# not merely touched.  An object "retained" with ~0 N is resting on nothing.
fmins = [results[n]["fsum"] for n, _, w in OBJECTS if w]
check("every graspable object carries real grip force (sum |Fn| > 5 N), i.e. it is "
      "gripped rather than merely intersecting the fingers",
      min(fmins) > 5.0, f"min total normal force = {min(fmins):.1f} N")

# -------------------------------------- 10b. REALISTIC PICK-AND-PLACE
banner("10b. Realistic pick-and-place (the metric the cone decision was made on)")
# A static hold is not the use case.  Round 3 shipped a cone that passed every
# static check in this file and then failed 0/6 on any realistic box transfer --
# a failure mode the suite could not see, because the suite only ever held still.
# This section is the guard for that: it is what condemns the pyramidal cone
# (17/48 vs elliptic's 37/48 over the full 12-object x 4-mass matrix), and no
# other check here can.
#
# 3 legs, home -> A -> B -> home, quintic time scaling, leg times set so the
# ACHIEVED peak joint velocity is ~89% of the real UR5e's 180 deg/s limit (the
# PD actuators lag the reference, so commanding 89% only achieves ~72%; the
# 0.725 time-scale factor is calibrated against the achieved value, not the
# commanded one).
PNP_HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
PNP_A = PNP_HOME + np.array([0.80, 0.30, -0.50, 0.20, 0.00, 0.50])
PNP_B = PNP_HOME + np.array([-0.60, -0.25, 0.45, -0.30, 0.40, -0.70])
PNP_TIME_SCALE = 0.725
PNP_SPEED_FRAC, UR5E_VMAX = 0.89, np.pi


def _quintic(tau):
    tau = min(max(tau, 0.0), 1.0)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def pnp_trial(spec, mass, depth=0.155):
    m = build_grasp(spec, mass=mass)
    d = mujoco.MjData(m)
    bl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj")
    fg = {i for i in range(m.ngeom)
          if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("3fg15_f")}
    fadr = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "objfree")]
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    d.qpos[fadr:fadr + 3] = d.xpos[bl] + (-d.xmat[bl].reshape(3, 3)[:, 1]) * depth
    d.qpos[fadr + 3:fadr + 7] = (1, 0, 0, 0)
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    d.ctrl[:6] = m.key_ctrl[0][:6]
    d.ctrl[6] = 0.0
    g = m.opt.gravity.copy()
    m.opt.gravity[:] = 0
    N1 = int(1.5 / m.opt.timestep)
    for i in range(N1):
        d.ctrl[6] = CLOSED_LIMIT * min(1.0, i / (N1 * 0.6))
        mujoco.mj_step(m, d)
    m.opt.gravity[:] = g
    R0 = d.xmat[bl].reshape(3, 3)
    rel0 = R0.T @ (d.xpos[ob] - d.xpos[bl])
    peak_qv = 0.0
    for q0, q1 in ((PNP_HOME, PNP_A), (PNP_A, PNP_B), (PNP_B, PNP_HOME)):
        T = PNP_TIME_SCALE * 1.875 * np.abs(q1 - q0).max() / (PNP_SPEED_FRAC * UR5E_VMAX)
        N = max(1, int(round(T / m.opt.timestep)))
        for i in range(N):
            d.ctrl[:6] = q0 + (q1 - q0) * _quintic((i + 1) / N)
            mujoco.mj_step(m, d)
            peak_qv = max(peak_qv, float(np.abs(d.qvel[:6]).max()))
        for _ in range(int(0.3 / m.opt.timestep)):
            mujoco.mj_step(m, d)
    ok = bool(np.all(np.isfinite(d.qpos)))
    nf = sum(1 for c in range(d.ncon)
             if og in {d.contact[c].geom1, d.contact[c].geom2}
             and ({d.contact[c].geom1, d.contact[c].geom2} - {og}) & fg) if ok else 0
    slip = (float(np.linalg.norm(d.xmat[bl].reshape(3, 3).T @ (d.xpos[ob] - d.xpos[bl]) - rel0))
            if ok else 9.9)
    return dict(ok=ok, nf=nf, slip=slip, peak_qv=peak_qv,
                success=bool(ok and nf > 0 and slip < SLIP_TOL))


PNP_OBJECTS = [("box30", 'type="box" size="0.015 0.015 0.015"'),
               ("box40", 'type="box" size="0.020 0.020 0.020"'),
               ("box60", 'type="box" size="0.030 0.030 0.030"'),
               ("cyl60", 'type="cylinder" size="0.030 0.035"'),
               ("sph40", 'type="sphere" size="0.020"'),
               ("sph50", 'type="sphere" size="0.025"')]
PNP_MASSES = [0.1, 1.0, 3.0]
print("  home -> A -> B -> home, quintic, ~89% of the UR5e's 180 deg/s joint limit\n")
print(f"  {'object':7s} " + " ".join(f"{mm:>6.1f}kg" for mm in PNP_MASSES) + "   (S=held <20mm)")
pnp_ok, pnp_tot, pnp_qv = 0, 0, 0.0
for nm, spec in PNP_OBJECTS:
    row = []
    for mm in PNP_MASSES:
        r = pnp_trial(spec, mm)
        pnp_qv = max(pnp_qv, r["peak_qv"])
        pnp_tot += 1
        pnp_ok += r["success"]
        row.append("S" if r["success"] else ("contact" if (r["ok"] and r["nf"]) else "DROP"))
    print(f"  {nm:7s} " + " ".join(f"{c:>8s}" for c in row))
print(f"\n  peak achieved joint velocity {pnp_qv:.3f} rad/s = "
      f"{100*pnp_qv/UR5E_VMAX:.0f}% of the UR5e's 180 deg/s limit")
print(f"  succeeded {pnp_ok}/{pnp_tot}")
# Threshold from the measured A/B on THIS 6x3 grid, not picked round and not
# copied from the bigger 12x4 matrix:
#     elliptic@100 (shipped) 18/18     elliptic@10  18/18
#     pyramidal@100           8/18     <- what this check exists to reject
# 15 sits below the shipped model with room for solver jitter and far above the
# config it must reject.  (On the full 12-object x 4-mass matrix, which includes
# the 7.5 kg row and the cyl30/cyl40 pair that both cones struggle with, the
# same comparison is 37/48 vs 17/48.)
check("the model survives a REALISTIC pick-and-place, not merely a static hold "
      "(>=15/18; shipped elliptic scores 18/18, round 3's pyramidal cone 8/18)",
      pnp_ok >= 15, f"{pnp_ok}/{pnp_tot} at up to {100*pnp_qv/UR5E_VMAX:.0f}% of the "
      f"UR5e joint-velocity limit")
check("the pick-and-place really is fast enough to be a test (peak joint velocity "
      "within 80-100% of the real UR5e limit -- a slow trajectory would pass "
      "vacuously and is how round 3's cone went undetected)",
      0.80 * UR5E_VMAX <= pnp_qv <= 1.00 * UR5E_VMAX,
      f"peak {pnp_qv:.3f} rad/s = {100*pnp_qv/UR5E_VMAX:.0f}% of {UR5E_VMAX:.3f}")

# ------------------------------------------------------------- 11. renders
banner("11. Offscreen renders")


def _save(px, name):
    try:
        from PIL import Image
        Image.fromarray(px).save(HERE / name)
    except ImportError:
        import imageio.v3 as iio
        iio.imwrite(HERE / name, px)
    print(f"     wrote {name}  ({px.shape[1]}x{px.shape[0]})")


def drive(ctrl_gripper, nsteps=4000):
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[:6] = model.key_ctrl[0][:6]
    data.ctrl[6] = ctrl_gripper
    for _ in range(nsteps):
        mujoco.mj_step(model, data)


def render_all():
    renderer = mujoco.Renderer(model, height=960, width=1280)
    cam = mujoco.MjvCamera()

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance, cam.azimuth, cam.elevation = 1.9, 135, -18
    cam.lookat[:] = [0.15, 0.1, 0.5]
    renderer.update_scene(data, cam)
    _save(renderer.render(), "view_home.png")

    for label, ctrl in (("open", 0.0), ("closed", CLOSED_LIMIT)):
        drive(ctrl)
        mujoco.mj_forward(model, data)
        bl = data.xpos[bl_id].copy()
        mujoco.mjv_defaultFreeCamera(model, cam)
        cam.distance, cam.azimuth, cam.elevation = 0.38, 150, -12
        cam.lookat[:] = bl + np.array([0.0, 0.0, -0.03])
        renderer.update_scene(data, cam)
        _save(renderer.render(), f"view_gripper_{label}.png")
    renderer.close()

    # ---- view_grasp.png : an object actually held, mid-lift
    m2 = build_grasp('type="cylinder" size="0.030 0.035"')
    d2 = mujoco.MjData(m2)
    bl2 = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    mujoco.mj_resetDataKeyframe(m2, d2, 0)
    mujoco.mj_forward(m2, d2)
    pos = d2.xpos[bl2] + (-d2.xmat[bl2].reshape(3, 3)[:, 1]) * 0.155
    fadr = m2.jnt_qposadr[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_JOINT, "objfree")]
    d2.qpos[fadr:fadr + 3] = pos
    d2.qpos[fadr + 3:fadr + 7] = (1, 0, 0, 0)
    mujoco.mj_forward(m2, d2)
    d2.ctrl[:6] = m2.key_ctrl[0][:6]
    g = m2.opt.gravity.copy()
    m2.opt.gravity[:] = 0
    N1 = int(1.5 / m2.opt.timestep)
    for i in range(N1):
        d2.ctrl[6] = CLOSED_LIMIT * min(1.0, i / (N1 * 0.6))
        mujoco.mj_step(m2, d2)
    m2.opt.gravity[:] = g
    N2 = int(2.0 / m2.opt.timestep)
    for i in range(N2):
        d2.ctrl[1] = m2.key_ctrl[0][1] + 0.35 * min(1.0, i / (N2 * 0.75))
        mujoco.mj_step(m2, d2)
    r2 = mujoco.Renderer(m2, height=960, width=1280)
    cam2 = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(m2, cam2)
    cam2.distance, cam2.azimuth, cam2.elevation = 0.42, 150, -10
    cam2.lookat[:] = d2.xpos[bl2] + np.array([0.0, 0.0, -0.09])
    r2.update_scene(d2, cam2)
    _save(r2.render(), "view_grasp.png")
    r2.close()


rendered = False
tried = []
for backend in (os.environ.get("MUJOCO_GL"), None, "egl", "osmesa", "glfw"):
    if backend in tried:
        continue
    tried.append(backend)
    try:
        if backend:
            os.environ["MUJOCO_GL"] = backend
        render_all()
        print(f"  rendering OK with MUJOCO_GL={os.environ.get('MUJOCO_GL', '<default>')}")
        rendered = True
        break
    except Exception as e:  # noqa: BLE001
        print(f"  backend {backend or '<default>'} failed: {type(e).__name__}: {e}")

if not rendered:
    # Rendering is a check that COULD have run (it does on a machine with a GL
    # backend) and did not -> a SKIP, not a note.
    skip_loudly("OFFSCREEN RENDERING FAILED on this machine with all of "
                f"{[t or '<default>' for t in tried]} -- PNGs were NOT produced.")
else:
    for f in ("view_home.png", "view_gripper_open.png", "view_gripper_closed.png", "view_grasp.png"):
        check(f"rendered {f}", (HERE / f).exists())

# -------------------------------------------------------------- summary
banner("SUMMARY")
print(f"  {len(PASSED)} passed, {len(FAILURES)} failed, {len(SKIPS)} SKIPPED, "
      f"{len(NOTES)} documented limitation(s)")
for n in NOTES:
    print(f"  [NOTE] {n}")
if FAILURES:
    print(f"\n  {len(FAILURES)} CHECK(S) FAILED:")
    for f in FAILURES:
        print(f"    - {f}")
if SKIPS:
    # A SKIP IS NOT A PASS.  Relocating verify.py away from the read-only URDF
    # tree silently disabled SIX check groups (all the URDF companion checks and
    # both strict-cover checks) while the suite still printed "All checks passed"
    # and exited 0 -- i.e. the single most load-bearing half of the suite could
    # be switched off by moving a file, and the output still read green.
    # Skips now print loudly here AND force a non-zero exit.
    print(f"\n  {len(SKIPS)} CHECK GROUP(S) DID NOT RUN:")
    for w in SKIPS:
        print(f"    - {w}")
    print("\n  A SKIPPED CHECK IS NOT A PASSED CHECK.  These groups were not")
    print("  evaluated, so this run does NOT certify the model.  Point URDF_3FG15")
    print("  at the read-only 3fg15ros2.urdf (its meshes/ must sit beside it) and")
    print("  re-run to get a verdict.")
if FAILURES or SKIPS:
    sys.exit(1)
print("\n  All checks passed.")
sys.exit(0)
