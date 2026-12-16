"""Find the follower arm, the leader arm and the depth camera, and read them. Nothing is enabled or moved.

  .venv-robot/Scripts/python.exe tools/real_robot/check_devices.py

Follower: Seeed reBot Arm B601-DM (Damiao motors 1..7) behind the Damiao USB-to-CAN board (USB 2E88:4603).
Leader:   Star Arm 102 (Fashion Star servos 0..6) behind a CH340 serial adapter (USB 1A86:7523).
Camera:   Intel RealSense D405.
Only identity/register reads, status requests and servo pings are sent.
"""
import time

from serial.tools import list_ports

FOLLOWER_USB, LEADER_USB = (0x2E88, 0x4603), (0x1A86, 0x7523)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
DM_MODEL = {1: "4340P", 2: "4340P", 3: "4340P", 4: "4310", 5: "4310", 6: "4310", 7: "4310"}


def port_of(usb):
    hits = [p.device for p in list_ports.comports() if (p.vid, p.pid) == usb]
    return hits[0] if hits else None


def check_leader(port):
    from motorbridge_smart_servo import FashionStarServo
    n = 0
    with FashionStarServo(port, baudrate=1_000_000) as bus:
        for i, name in enumerate(JOINTS):
            if bus.ping(i):
                n += 1
                print(f"  servo {i} {name:14s} {bus.read_raw_angle(i, multi_turn=True):9.2f} deg")
            else:
                print(f"  servo {i} {name:14s} no answer")
    return n


def check_follower(port):
    from motorbridge import Controller
    n = 0
    import rebot_dm_common
    ctrl = rebot_dm_common.open_follower_bus(port)   # waits if Windows still holds the port
    try:
        for mid, name in zip(range(1, 8), JOINTS):
            motor = ctrl.add_damiao_motor(mid, 0x10 + mid, DM_MODEL[mid])
            try:
                esc, mst = motor.get_register_u32(8, 200), motor.get_register_u32(7, 200)
                n += 1
                line = f"  motor {mid} {name:14s} DM-{DM_MODEL[mid]:5s} can_id=0x{esc:02X} master_id=0x{mst:02X}"
                motor.request_feedback()
                st = None
                for _ in range(25):
                    ctrl.poll_feedback_once()
                    st = motor.get_state()
                    if st is not None:
                        break
                    time.sleep(0.008)
                if st is not None:
                    line += f"  pos={st.pos:+.3f} rad  status={st.status_code}"
                print(line)
            except Exception:
                print(f"  motor {mid} {name:14s} no answer")
            finally:
                motor.close()
    finally:
        ctrl.close_bus()      # not ctrl.close(): the library's free call hangs on most runs on this PC
    return n


def check_camera():
    import pyrealsense2 as rs
    devs = list(rs.context().query_devices())
    for d in devs:
        g = lambda k: d.get_info(getattr(rs.camera_info, k))
        print(f"  {g('name')}  serial {g('serial_number')}  firmware {g('firmware_version')}  USB {g('usb_type_descriptor')}")
    return len(devs)


fp, lp = port_of(FOLLOWER_USB), port_of(LEADER_USB)
print(f"follower adapter: {fp or 'NOT FOUND'}")
nf = check_follower(fp) if fp else 0
print(f"leader adapter: {lp or 'NOT FOUND'}")
nl = check_leader(lp) if lp else 0
print("camera:")
nc = check_camera()
print(f"\nSUMMARY follower motors {nf}/7, leader servos {nl}/7, cameras {nc}")

# end the program at once: a normal exit hangs on most runs after the CAN adapter was opened (see
# run_and_exit in rebot_dm_common.py). Everything is already closed here.
import os
import sys
sys.stdout.flush()
os._exit(0)
