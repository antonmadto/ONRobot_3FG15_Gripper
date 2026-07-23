"""Read 3FG15 feedback (measured diameter + grip flags) back into Python.

WHAT YOU CAN AND CANNOT GET: the 3FG15 has **no force sensor** — grip force
is a commanded setpoint (10-240 N, set inside each grip node) that the device
regulates internally; no measured force exists anywhere in the system. What
the OnRobot URCap does expose, as program-scope feedback variables:

    tfg_Diameter             measured width between the fingers [mm]
    tfg_Grip_detected        True if the gripper detected a workpiece
    tfg_Force_Grip_detected  True if the grip reached the TARGET force

Together these answer "did we actually grab something?" — a practical
grasp-success signal (measured diameter far from target + grip_detected
False = an air grip).

Like the tfg_* commands (see gripper.py), these variables are unreachable
over the URScript socket. Same workaround: a tiny wrapper program on the
pendant ships them to a TCP listener on your PC, triggered via the Dashboard
Server.

ONE-TIME PENDANT SETUP — create `read_gripper.urp`:

  1. New Program -> a single Script node (Advanced -> Script) with:

        socket_open("<YOUR_PC_IP>", 30010, "pc")
        socket_send_line(str_cat(tfg_Diameter, str_cat(";", str_cat(tfg_Grip_detected, str_cat(";", tfg_Force_Grip_detected)))), "pc")
        socket_close("pc")

     <YOUR_PC_IP> = the address of the machine running this module, as seen
     from the robot. If it is a DHCP lease, remember to update the .urp when
     it changes (symptom: TimeoutError "nothing connected to port 30010").
  2. Save as `read_gripper.urp`; set the Robot Program to run ONCE (no loop).
  3. Robot in Remote Control mode (required for Dashboard load/play).

The program contains NO motion and NO gripper action — it only reads the
URCap's live variables. Safe to run at any time.

Usage:

    UR_ROBOT_IP=192.168.1.100 python gripper_feedback.py
    # {"diameter_mm": 39.4, "grip_detected": true, "force_grip_detected":
    #  true, "raw": "39.4;True;True", "duration_s": 2.1, ...}

    from gripper import grip
    from gripper_feedback import read_gripper_state
    grip(40)
    fb = read_gripper_state()
    if not fb["grip_detected"]:
        print("air grip — nothing between the fingers")

Failure modes are exceptions:
    RuntimeError  — Dashboard load/play failed (program missing on the
                    pendant, robot not in Remote Control, ...)
    TimeoutError  — program ran but nothing reached the listener (wrong PC
                    IP in the .urp, firewall, different LAN, ...)
"""

from __future__ import annotations

import socket
import time

try:
    from .gripper import ROBOT_IP_DEFAULT, _run_program
except ImportError:  # running as a script, not a package
    from gripper import ROBOT_IP_DEFAULT, _run_program

READ_PROGRAM = "read_gripper.urp"
LISTEN_PORT = 30010          # must match the socket_open() line in the .urp
ACCEPT_TIMEOUT_S = 8.0       # after the program reports STOPPED
PROGRAM_TIMEOUT_S = 6.0


def _parse_bool(tok: str) -> bool:
    t = tok.strip().lower()
    if t in ("true", "1"):
        return True
    if t in ("false", "0"):
        return False
    raise ValueError(f"unparseable boolean from URScript: {tok!r}")


def parse_report(line: str) -> dict:
    """Parse 'diameter;grip_detected;force_grip_detected' from the .urp."""
    parts = line.strip().split(";")
    if len(parts) != 3:
        raise ValueError(f"expected 3 ';'-separated fields, got {line!r}")
    return {
        "diameter_mm": float(parts[0]),
        "grip_detected": _parse_bool(parts[1]),
        "force_grip_detected": _parse_bool(parts[2]),
        "raw": line.strip(),
    }


def read_gripper_state(
    robot_ip: str = ROBOT_IP_DEFAULT,
    *,
    listen_port: int = LISTEN_PORT,
    timeout_s: float = ACCEPT_TIMEOUT_S,
) -> dict:
    """Trigger read_gripper.urp and return the gripper's feedback variables.

    Listens BEFORE triggering (the .urp connects mid-program; the pending
    connection queues in the listen backlog while the Dashboard poll runs).
    """
    t0 = time.time()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind(("0.0.0.0", listen_port))
        srv.listen(1)

        result = _run_program(robot_ip, READ_PROGRAM, PROGRAM_TIMEOUT_S)

        srv.settimeout(timeout_s)
        try:
            conn, _addr = srv.accept()
        except socket.timeout:
            raise TimeoutError(
                f"{READ_PROGRAM} finished ({result.final_state}) but nothing "
                f"connected to port {listen_port} within {timeout_s}s -- "
                f"check the PC IP inside the .urp"
            ) from None
        with conn:
            conn.settimeout(timeout_s)
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = conn.recv(256)
                if not chunk:
                    break
                buf += chunk
    finally:
        srv.close()

    fb = parse_report(buf.decode("utf-8", errors="replace"))
    fb["duration_s"] = round(time.time() - t0, 2)
    fb["program_state"] = result.final_state
    return fb


if __name__ == "__main__":
    import json
    import sys

    ip = sys.argv[1] if len(sys.argv) > 1 else ROBOT_IP_DEFAULT
    print(json.dumps(read_gripper_state(ip), indent=2))
