"""Read-only raw probe for Damiao motors through a Damiao USB-to-CAN serial adapter.

Sends only register reads (CAN id 0x7FF, command 0x33, register 7 = MST_ID). No enable, no motion.
"""
import sys
import time

import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM3"
LAST = int(sys.argv[2]) if len(sys.argv) > 2 else 16


def tx_frame(can_id, data, extended=False):
    f = bytearray(30)
    f[0], f[1], f[2], f[3] = 0x55, 0xAA, 0x1E, 0x03
    f[4:8] = (1).to_bytes(4, "little")
    f[8:12] = (10).to_bytes(4, "little")
    f[12] = 1 if extended else 0
    f[13:17] = can_id.to_bytes(4, "little")
    f[18] = 8
    f[21:29] = bytes(data).ljust(8, b"\0")
    return bytes(f)


s = serial.Serial(PORT, 921600, timeout=0.05)
s.reset_input_buffer()
total = 0
for mid in range(1, LAST + 1):
    s.write(tx_frame(0x7FF, [mid & 0xFF, mid >> 8, 0x33, 7, 0, 0, 0, 0]))
    t0, buf = time.time(), b""
    while time.time() - t0 < 0.15:
        buf += s.read(256)
    total += len(buf)
    if buf:
        print(f"id {mid}: {buf.hex(' ')}")
t0, buf = time.time(), b""
while time.time() - t0 < 1.0:
    buf += s.read(256)
s.close()
print(f"bytes back while probing ids 1..{LAST}: {total}; bytes in a further 1 s of listening: {len(buf)}")
