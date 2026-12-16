"""Read-only: what Windows knows about every USB hub and each of its ports.

  python tools\\real_robot\\usb_hub_info.py              every hub
  python tools\\real_robot\\usb_hub_info.py "<hub id>"   one hub (instance id as Device Manager shows it)

Use it to see which socket the arms' hub is in. The camera needs the hub in a USB 3 socket: in a
USB 2-only socket it shares the hub's USB 2 side with both arm adapters, and opening the leader's port
then hung four times (README, "Known problem").

Only the hub driver is asked (facts it already holds). Nothing is sent to the devices and no serial
port is opened, so this is safe while another script is using the arms.
"""
import ctypes
import struct
import subprocess
import sys
from ctypes import wintypes

HUB_GUID = "{f18a0e88-c30c-11d0-8815-00a0c906bed8}"
IOCTL_NODE_INFO = 0x220408              # hub descriptor, bus- or self-powered
IOCTL_CONN_INFO_EX = 0x220448           # per port: device id, speed, status
IOCTL_CONN_INFO_EX_V2 = 0x22045C        # per port: USB versions supported, USB 3 capable / in use
IOCTL_CONNECTOR_PROPS = 0x220458        # per port: user-connectable, type C, companion port
SPEED = {0: "low, 1.5 Mbit/s", 1: "full, 12 Mbit/s", 2: "high, 480 Mbit/s (USB 2)", 3: "super, 5 Gbit/s (USB 3)"}
STATUS = {0: "empty", 1: "connected", 2: "FAILED ENUMERATION", 3: "GENERAL FAILURE", 4: "OVERCURRENT",
          5: "NOT ENOUGH POWER", 6: "NOT ENOUGH BANDWIDTH", 7: "nested too deeply", 8: "in legacy hub",
          9: "enumerating", 10: "reset"}
KNOWN = {(0x2E88, 0x4603): "follower's CAN adapter", (0x1A86, 0x7523): "leader's CH340 adapter",
         (0x8086, 0x0B5B): "RealSense D405", (0x05E3, 0x0610): "hub, USB 2 half", (0x05E3, 0x0626): "hub, USB 3 half"}


def list_hubs():
    cmd = ("Get-PnpDevice -PresentOnly | Where-Object { $_.Service -in 'USBHUB3','usbhub' } | "
           "ForEach-Object { $_.InstanceId + '|' + $_.FriendlyName }")
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout
    return [tuple(line.strip().split("|", 1)) for line in out.splitlines() if "|" in line]


def main():
    if sys.platform != "win32":
        sys.exit("this script asks the Windows USB hub driver; it only runs on Windows")
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                    ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]

    def ask(handle, code, buf):
        n = wintypes.DWORD(0)
        if not k32.DeviceIoControl(handle, code, buf, len(buf), buf, len(buf), ctypes.byref(n), None):
            raise OSError(ctypes.get_last_error(), ctypes.FormatError(ctypes.get_last_error()).strip())

    hubs = [(i, "") for i in sys.argv[1:]] or list_hubs()
    if not hubs:
        sys.exit("no USB hub found")
    for ident, name in hubs:
        print(f"{name or 'hub'}   {ident}")
        handle = k32.CreateFileW("\\\\.\\" + ident.replace("\\", "#") + "#" + HUB_GUID, 0x40000000, 2, None, 3, 0, None)
        if handle in (None, wintypes.HANDLE(-1).value):
            print(f"  cannot open: {ctypes.FormatError(ctypes.get_last_error()).strip()}\n")
            continue
        try:
            info = ctypes.create_string_buffer(76)
            ask(handle, IOCTL_NODE_INFO, info)
            ports = info.raw[6]
            print(f"  {ports} ports, reports itself as {'bus-powered' if info.raw[75] else 'self-powered'}")
            rows = []
            for port in range(1, ports + 1):
                row = {"port": port, "status": None, "companion": 0}
                conn = ctypes.create_string_buffer(35 + 32 * 30)
                struct.pack_into("<L", conn, 0, port)
                try:
                    ask(handle, IOCTL_CONN_INFO_EX, conn)
                    row["vid"], row["pid"] = struct.unpack_from("<HH", conn.raw, 12)
                    row["status"] = struct.unpack_from("<L", conn.raw, 31)[0]
                    row["speed"] = conn.raw[23]
                except OSError as e:
                    row["error"] = e.strerror
                v2 = ctypes.create_string_buffer(16)
                struct.pack_into("<LLL", v2, 0, port, 16, 4)
                try:
                    ask(handle, IOCTL_CONN_INFO_EX_V2, v2)
                    _, _, row["proto"], row["flags"] = struct.unpack("<LLLL", v2.raw)
                except OSError:
                    pass
                props = ctypes.create_string_buffer(64)
                struct.pack_into("<L", props, 0, port)
                try:
                    ask(handle, IOCTL_CONNECTOR_PROPS, props)
                    _, _, row["bits"], _, row["companion"] = struct.unpack_from("<LLLHH", props.raw, 0)
                except OSError:
                    pass
                rows.append(row)
            by_port = {r["port"]: r for r in rows}
            for r in rows:
                line = f"  port {r['port']:2d}: "
                flags = r.get("flags", 0)
                if "error" in r:
                    line += f"no answer ({r['error']})"
                elif r["status"] == 0:
                    line += "empty"
                else:
                    what = KNOWN.get((r["vid"], r["pid"]))
                    speed = 3 if flags & 1 else r["speed"]      # the older query reports USB 3 links as "high"
                    line += (f"{STATUS.get(r['status'], r['status'])}  {r['vid']:04X}:{r['pid']:04X}"
                             f"{'  (' + what + ')' if what else ''}  link: {SPEED.get(speed, speed)}")
                if "proto" in r:
                    line += f" | socket: {'USB 3' if r['proto'] & 4 else 'USB 2 and older'}"
                if "bits" in r:
                    line += f" | {'type C' if r['bits'] & 8 else 'type A'}" if r["bits"] & 1 else " | inside the PC"
                    if r["companion"]:
                        line += f", same socket as port {r['companion']}"
                # a USB 3 device shows up twice in a USB 3 socket (USB 2 half here, USB 3 half on the companion
                # port). If the companion is missing or empty, the device is held to USB 2.
                partner = by_port.get(r["companion"])
                if r["status"] and flags & 2 and not flags & 1 and not (partner and partner["status"]):
                    line += "\n           ^ this device can run at USB 3 but has only a USB 2 link (USB 2-only socket or cable)"
                print(line)
        except OSError as e:
            print(f"  hub did not answer: {e.strerror}")
        finally:
            k32.CloseHandle(handle)
        print()


if __name__ == "__main__":
    main()
