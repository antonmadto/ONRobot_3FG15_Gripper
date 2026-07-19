"""OnRobot 3FG15 control on a real UR arm via Polyscope wrapper programs.

THE PROBLEM this solves: the OnRobot URCap's `tfg_*` script functions
(grip_external, get_tfg_Diameter, ...) are NOT accessible from URScript
injected over the secondary interface (port 30002) — they only exist inside
the Polyscope program scope. So you cannot just send "tfg_grip(...)" from
Python.

THE WORKAROUND: create one tiny `.urp` program on the teach pendant per
gripper action, each containing a single 3FG command node, and trigger them
from Python through the Dashboard Server (port 29999):

    load grip_40.urp
    play
    ...poll programState until STOPPED...

One-time setup on the teach pendant (PolyScope, with the OnRobot URCap
installed):

  1. New Program -> add a single "3FG Grip" node.
     Set: grip type = external (outside grip), inner-circle diameter = 40 mm,
     force as you like. Save as `grip_40.urp`.
  2. Repeat for each diameter you need: grip_30.urp, grip_50.urp, ... and a
     release program (3FG Release / Move-to node, e.g. 60 mm) as
     `release_60.urp`.
  3. IMPORTANT: in each program, set the Robot Program to run ONCE, not loop
     forever (Program tree root -> uncheck "Loop forever" / set "Program loops
     once"). Otherwise Polyscope re-fires the action forever and this driver
     has to force-stop it (it will, after `timeout_s`, but once-loop is clean).
  4. Robot must be in Remote Control mode for the Dashboard to load/play
     programs (Settings -> System -> Remote Control on e-Series).

Then from Python:

    from gripper import grip, release
    grip(40)        # runs grip_40.urp
    release(60)     # runs release_60.urp

or from a shell:

    UR_ROBOT_IP=192.168.1.100 python gripper.py grip 40
    UR_ROBOT_IP=192.168.1.100 python gripper.py release 60

Mirror the same command in simulation with sim/grip_width.py:
`diameter_to_q1(40)` gives the finger joint angle the MuJoCo/URDF model
should be at once the real move finishes. A typical 3FG15 action completes
in ~1.5 s.

SAFETY: playing a .urp runs whatever is in it. Keep these wrapper programs to
a single gripper node — never save one that also moves the arm.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

try:
    from .ur_dashboard import DashboardClient
except ImportError:  # running as a script, not a package
    from ur_dashboard import DashboardClient

ROBOT_IP_DEFAULT = os.environ.get("UR_ROBOT_IP", "192.168.1.100")

# Diameter (mm) -> .urp file name on the pendant. Add entries here when you
# create more wrapper programs.
GRIP_PROGRAMS = {
    30: "grip_30.urp",
    40: "grip_40.urp",
    50: "grip_50.urp",
}
RELEASE_PROGRAMS = {
    60: "release_60.urp",
}

# Max time we wait for a "once"-loop program to finish on its own.
DEFAULT_ACTION_TIMEOUT_S = 6.0
POLL_PERIOD_S = 0.2


@dataclass
class GripperCommandResult:
    program: str
    play_reply: str
    duration_s: float
    final_state: str  # programState after stop


def _run_program(host: str, program: str, timeout_s: float) -> GripperCommandResult:
    """Load + play + poll until STOPPED (or timeout). Assumes loop=once."""
    dc = DashboardClient(host)
    dc.connect()
    try:
        load_reply = dc.send(f"load {program}")
        if "Loading program" not in load_reply:
            raise RuntimeError(f"load failed: {load_reply!r}")
        play_reply = dc.send("play")
        if "Starting program" not in play_reply:
            raise RuntimeError(f"play failed: {play_reply!r}")
        t0 = time.time()
        final = "PLAYING"
        while time.time() - t0 < timeout_s:
            time.sleep(POLL_PERIOD_S)
            state = dc.send("programState")
            if "STOPPED" in state:
                final = state
                break
        else:
            # Timeout — force stop in case loop=once wasn't actually set.
            try:
                dc.send("stop")
            except ConnectionResetError:
                pass
            final = "TIMEOUT_STOPPED"
        duration = time.time() - t0
    finally:
        try:
            dc.close()
        except Exception:
            pass

    return GripperCommandResult(program=program, play_reply=play_reply,
                                duration_s=duration, final_state=final)


def grip(
    diameter_mm: int = 30,
    *,
    robot_ip: str = ROBOT_IP_DEFAULT,
    timeout_s: float = DEFAULT_ACTION_TIMEOUT_S,
) -> GripperCommandResult:
    """Close fingers on an object. `diameter_mm` must have a matching .urp."""
    if diameter_mm not in GRIP_PROGRAMS:
        raise KeyError(
            f"no grip program for diameter={diameter_mm}mm. "
            f"Available: {sorted(GRIP_PROGRAMS)}. "
            f"Create a .urp on the pendant and add it to GRIP_PROGRAMS."
        )
    return _run_program(robot_ip, GRIP_PROGRAMS[diameter_mm], timeout_s)


def release(
    diameter_mm: int = 60,
    *,
    robot_ip: str = ROBOT_IP_DEFAULT,
    timeout_s: float = DEFAULT_ACTION_TIMEOUT_S,
) -> GripperCommandResult:
    """Open fingers. `diameter_mm` must have a matching .urp."""
    if diameter_mm not in RELEASE_PROGRAMS:
        raise KeyError(
            f"no release program for diameter={diameter_mm}mm. "
            f"Available: {sorted(RELEASE_PROGRAMS)}. "
            f"Create a .urp on the pendant and add it to RELEASE_PROGRAMS."
        )
    return _run_program(robot_ip, RELEASE_PROGRAMS[diameter_mm], timeout_s)


def _cli() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("grip", "release"):
        print("usage: UR_ROBOT_IP=<ip> python gripper.py grip|release <diameter_mm>")
        return 2
    action, d = sys.argv[1], int(sys.argv[2])
    fn = grip if action == "grip" else release
    res = fn(d)
    print(f"{res.program}: {res.final_state} in {res.duration_s:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
