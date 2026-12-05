r"""Picture of the left arm's tool with all three end effectors: suction cup, lid hook, screw-cap driver (VTK, off
screen). Drawn from the robot model itself (make_robot_urdf with LAB_CAP_DRIVER=1), with a screw-cap tube under the
socket for scale.

    ..\.venv-cad\Scripts\python.exe fable_lab\scene_v2\cad\render_lid_tool.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import vtk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "robot"))
sys.path.insert(0, str(HERE))
os.environ["LAB_CAP_DRIVER"] = "1"
import layout2 as L  # noqa: E402
import make_robot_urdf as M  # noqa: E402
import params as P  # noqa: E402

OUT = HERE.parent / "previews"


def prim(kind, dims):
    if kind == "box":
        s = vtk.vtkCubeSource()
        s.SetXLength(dims[0]); s.SetYLength(dims[1]); s.SetZLength(dims[2])
        return s, None
    s = vtk.vtkCylinderSource()                     # VTK cylinders lie along y
    s.SetRadius(dims[0]); s.SetHeight(dims[1]); s.SetResolution(48)
    t = vtk.vtkTransform(); t.RotateX(90)
    return s, t


def add(ren, kind, dims, xyz, rgb, opacity=1.0):
    s, pre = prim(kind, dims)
    t = vtk.vtkTransform()
    t.Translate(*xyz)
    if pre is not None:
        t.Concatenate(pre)
    f = vtk.vtkTransformPolyDataFilter(); f.SetTransform(t); f.SetInputConnection(s.GetOutputPort())
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(f.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(*rgb); a.GetProperty().SetOpacity(opacity)
    ren.AddActor(a)


def label(ren, text, at, to):
    ln = vtk.vtkLineSource(); ln.SetPoint1(*at); ln.SetPoint2(*to)
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(ln.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(0.1, 0.1, 0.1); ren.AddActor(a)
    c = vtk.vtkCaptionActor2D() if False else vtk.vtkBillboardTextActor3D()
    c.SetInput(text); c.SetPosition(*at)
    c.GetTextProperty().SetFontSize(22); c.GetTextProperty().SetColor(0.05, 0.05, 0.05); c.GetTextProperty().SetBold(1)
    ren.AddActor(c)


def scene(ren):
    robot = M.build(L.DEFAULT_MOUNT)
    origin = {"L_tool": np.zeros(3)}
    for j in robot.findall("joint"):
        if j.find("parent").get("link") == "L_tool":
            origin[j.find("child").get("link")] = np.array([float(v) for v in j.find("origin").get("xyz").split()])
    for l in robot.findall("link"):
        if l.get("name") not in origin:
            continue
        for v in l.findall("visual"):
            g = v.find("geometry")
            xyz = origin[l.get("name")] + np.array([float(x) for x in v.find("origin").get("xyz").split()])
            rgb = [float(x) for x in v.find("material").find("color").get("rgba").split()[:3]]
            if g.find("box") is not None:
                add(ren, "box", [float(x) for x in g.find("box").get("size").split()], xyz, rgb)
            elif g.find("cylinder") is not None:
                c = g.find("cylinder")
                add(ren, "cyl", (float(c.get("radius")), float(c.get("length"))), xyz, rgb)
    # a screw-cap tube of the same size, 6 mm under the socket's mouth
    top = np.array(L.CAP_POINT) + (0, 0, 0.006 + 0.008)            # top of the cap
    cap_h, body = 0.008, (P.TUBE_LENGTH - 6.0) * 0.001
    add(ren, "cyl", (0.0065, cap_h), top + (0, 0, cap_h / 2 - cap_h + cap_h), (0.95, 0.5, 0.1))
    add(ren, "cyl", (P.TUBE_BODY_OD / 2000, body), top + (0, 0, cap_h + body / 2), (0.8, 0.86, 0.92), 0.6)
    z = L.TOOL_LEN
    label(ren, "suction cup (tool point)", (0.05, 0.03, z + 0.02), (0, 0, z))
    label(ren, "lid hook (snap lids)", (0.05, L.HOOK_Y + 0.01, z + 0.035), L.HOOK_POINT)
    label(ren, "cap driver (screw caps)", (0.05, L.CAP_Y - 0.035, z + 0.03), L.CAP_POINT)
    label(ren, "wrist camera", (0.10, 0.06, 0.045), (0.08, 0.0, 0.07))
    label(ren, "motor", (0.05, L.CAP_Y - 0.05, z - 0.05), (0.0, L.CAP_Y - 0.01, z - 0.045))
    label(ren, "screw-cap tube", (0.05, L.CAP_Y - 0.03, z + 0.07), tuple(top + (0, 0, 0.02)))


def shoot(name, eye, look):
    ren = vtk.vtkRenderer(); ren.SetBackground(0.96, 0.96, 0.97)
    scene(ren)
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetSize(1500, 1100); w.AddRenderer(ren)
    cam = ren.GetActiveCamera(); cam.SetPosition(*eye); cam.SetFocalPoint(*look); cam.SetViewUp(0, 0, -1); cam.SetViewAngle(24)
    ren.ResetCameraClippingRange()
    w.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(w); f.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(str(OUT / name)); wr.SetInputConnection(f.GetOutputPort()); wr.Write()
    print("wrote", OUT / name)


if __name__ == "__main__":
    shoot("lid_tool_three_effectors_quarter.png", (0.62, -0.42, 0.36), (0, -0.01, 0.15))
