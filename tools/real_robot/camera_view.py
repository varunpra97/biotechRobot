"""Live window for the wrist camera (Intel RealSense D405): colour on the left, depth on the right.

    python tools\\real_robot\\camera_view.py                 # window until Esc, q or the window is closed
    python tools\\real_robot\\camera_view.py --seconds 5 --snapshot out.png   # no window needed: check and save

teleop.py starts this as its own program, so the camera never slows the leader-follower loop.
Depth colours: near is red, far is blue, between --near and --far metres (the D405 measures about
0.07 to 0.5 m); black means no depth there. The distance under the mouse pointer is printed on the image.
The camera needs a USB 3 port on the PC itself and a USB 3 cable. On a USB 2 link it only gives
640x480 at 15 frames a second, and on the hub the arms use it failed to start at all (2026-12-14).
"""
import argparse
import sys
import threading
import time

import numpy as np

MODES = [(848, 480, 30), (640, 480, 30), (640, 480, 15), (424, 240, 30), (424, 240, 15)]
WIN = "Wrist camera D405   colour | depth   (Esc or q closes)"


def say(text):
    print(f"camera: {text}", flush=True)


def start_camera(rs, want=None):
    """Start colour + depth in the best mode the link allows. Returns (pipeline, mode, depth_scale, info) or None."""
    devs = list(rs.context().query_devices())
    if not devs:
        return None
    dev = devs[0]
    info = (f"{dev.get_info(rs.camera_info.name)} serial {dev.get_info(rs.camera_info.serial_number)} "
            f"on USB {dev.get_info(rs.camera_info.usb_type_descriptor)}")
    for w, h, fps in ([want] if want else MODES):
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(dev.get_info(rs.camera_info.serial_number))
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        try:
            if not cfg.can_resolve(rs.pipeline_wrapper(pipe)):
                continue
            prof = pipe.start(cfg)
        except Exception:
            continue
        try:
            pipe.wait_for_frames(4000)                 # a mode the link cannot carry starts but gives nothing
        except Exception:
            try:
                pipe.stop()
            except Exception:
                pass
            continue
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        return pipe, (w, h, fps), scale, info
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--near", type=float, default=0.07, help="depth shown as red, metres")
    p.add_argument("--far", type=float, default=0.50, help="depth shown as blue, metres")
    p.add_argument("--mode", default="", help="force a mode, for example 640x480x30; default is the best the link allows")
    p.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this many seconds; 0 = until closed")
    p.add_argument("--snapshot", default="", help="save the last picture shown to this file when stopping")
    p.add_argument("--no-window", action="store_true", help="do not open a window (for a check with --seconds)")
    p.add_argument("--child", action="store_true", help="started by teleop.py: close when that program ends")
    a = p.parse_args()

    import cv2
    import pyrealsense2 as rs

    stop = threading.Event()
    if a.child:                                        # the starter holds our input open; when it ends, so do we
        def watch_parent():
            try:
                sys.stdin.buffer.read()
            except Exception:
                pass
            stop.set()
        threading.Thread(target=watch_parent, daemon=True).start()

    want = None
    if a.mode:
        try:
            want = tuple(int(x) for x in a.mode.lower().split("x"))
            assert len(want) == 3
        except Exception:
            sys.exit("camera: --mode must look like 640x480x30")

    mouse = [-1, -1]

    def on_mouse(_event, x, y, _flags, _param):
        mouse[:] = [x, y]

    window = not a.no_window
    if window:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, on_mouse)

    cam = None
    align = rs.align(rs.stream.color)
    t_begin = time.perf_counter()
    t_fps, n_fps, fps_now = t_begin, 0, 0.0
    last_try, told_missing, shown, frames = 0.0, False, None, 0
    t_first = t_last = None
    span = max(1e-3, a.far - a.near)
    try:
        while not stop.is_set():
            now = time.perf_counter()
            if a.seconds > 0.0 and now - t_begin >= a.seconds:
                break
            if cam is None:
                if now - last_try >= 2.0:
                    last_try = now
                    cam = start_camera(rs, want)
                    if cam is None:
                        if not told_missing:
                            say("no RealSense camera answering. Plug the D405 into a USB 3 port on the PC; "
                                "this window starts by itself when it appears.")
                            told_missing = True
                    else:
                        w, h, fps = cam[1]
                        say(f"{cam[3]}, showing {w}x{h} at {fps} frames a second")
                        told_missing = False
                if cam is None:
                    if window:
                        blank = np.zeros((240, 848, 3), np.uint8)
                        cv2.putText(blank, "waiting for the camera (USB 3 port on the PC)", (30, 125),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.imshow(WIN, blank)
                        k = cv2.waitKey(100) & 0xFF
                        if k in (27, ord("q")) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    else:
                        time.sleep(0.1)
                    continue
            pipe, (w, h, fps), scale, _info = cam
            try:
                fs = align.process(pipe.wait_for_frames(2000))
            except Exception:
                say("the camera stopped sending pictures; trying to start it again")
                try:
                    pipe.stop()
                except Exception:
                    pass
                cam = None
                continue
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if not c or not d:
                continue
            frames += 1
            t_last = now
            if t_first is None:
                t_first = now
            col = np.asanyarray(c.get_data()).copy()
            z = np.asanyarray(d.get_data())
            metres = z.astype(np.float32) * scale
            level = np.clip(1.0 - (metres - a.near) / span, 0.0, 1.0)     # near = 1 = red, far = 0 = blue
            dep = cv2.applyColorMap((255.0 * level).astype(np.uint8), cv2.COLORMAP_TURBO)
            dep[z == 0] = 0
            n_fps += 1
            if now - t_fps >= 1.0:
                fps_now, n_fps, t_fps = n_fps / (now - t_fps), 0, now
            mx, my = mouse
            if 0 <= my < h and mx >= 0:
                px = mx % w
                zm = float(metres[my, px])
                for img in (col, dep):
                    cv2.drawMarker(img, (px, my), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
                text = f"{zm * 100.0:.1f} cm at the pointer" if zm > 0 else "no depth at the pointer"
            else:
                valid = metres[z > 0]
                text = f"middle distance {float(np.median(valid)) * 100.0:.1f} cm" if valid.size else "no depth in view"
            cv2.putText(col, f"colour  {w}x{h}  {fps_now:.0f} fps", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(dep, f"depth  red {a.near * 100:.0f} cm .. blue {a.far * 100:.0f} cm   {text}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            shown = np.hstack([col, dep])
            if window:
                cv2.imshow(WIN, shown)
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord("q")) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if cam is not None:
            try:
                cam[0].stop()
            except Exception:
                pass
        if window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    if a.snapshot and shown is not None:
        cv2.imwrite(a.snapshot, shown)
        say(f"saved {a.snapshot}")
    if a.seconds > 0.0:
        if frames > 1 and t_last > t_first:
            say(f"{frames} pictures, {(frames - 1) / (t_last - t_first):.1f} a second once running")
        else:
            say(f"{frames} pictures" + ("" if frames else ": NO PICTURES"))
    return 0 if (frames or not a.seconds) else 1


if __name__ == "__main__":
    sys.exit(main())
