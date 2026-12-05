"""Print a URDF's links, joints, limits and the size of its chain at zero angles (no simulator needed)."""
import sys
import xml.etree.ElementTree as ET

import numpy as np


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


root = ET.parse(sys.argv[1]).getroot()
T = {}
children = {}
for j in root.findall("joint"):
    o = j.find("origin")
    xyz = [float(v) for v in (o.get("xyz") if o is not None and o.get("xyz") else "0 0 0").split()]
    r = [float(v) for v in (o.get("rpy") if o is not None and o.get("rpy") else "0 0 0").split()]
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = rpy(*r), xyz
    children.setdefault(j.find("parent").get("link"), []).append((j, M))
kids = {j.find("child").get("link") for j in root.findall("joint")}
base = [l.get("name") for l in root.findall("link") if l.get("name") not in kids]
print("links", len(root.findall("link")), "joints", len(root.findall("joint")), "base", base)


def walk(link, M, depth):
    T[link] = M
    for j, Mj in children.get(link, []):
        lim, ax = j.find("limit"), j.find("axis")
        print("  " * depth + f"{j.get('name')} [{j.get('type')}] -> {j.find('child').get('link')}  axis {ax.get('xyz') if ax is not None else ''} "
              f"limit {lim.get('lower') if lim is not None else ''}..{lim.get('upper') if lim is not None else ''} effort {lim.get('effort') if lim is not None else ''} "
              f"vel {lim.get('velocity') if lim is not None else ''}  at {np.round((M @ Mj)[:3, 3] * 1000, 1).tolist()} mm")
        walk(j.find("child").get("link"), M @ Mj, depth + 1)


walk(base[0], np.eye(4), 0)
P = np.array([m[:3, 3] for m in T.values()])
print("link origins span (mm):", np.round((P.max(0) - P.min(0)) * 1000, 1).tolist(), "min", np.round(P.min(0) * 1000, 1).tolist(), "max", np.round(P.max(0) * 1000, 1).tolist())
for l in root.findall("link"):
    m = l.find("inertial/mass")
    g = l.find("visual/geometry/mesh")
    print(l.get("name"), "mass", m.get("value") if m is not None else None, "mesh", g.get("filename") if g is not None else None, "scale", g.get("scale") if g is not None else None)
