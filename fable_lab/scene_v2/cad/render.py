"""Preview pictures of the scene-2 parts, assembled as they will stand on the bench (VTK, off screen, no GPU needed).

Usage (from the repo root):
    ..\\.venv-cad\\Scripts\\python.exe fable_lab\\scene_v2\\cad\\render.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import vtk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B  # noqa: E402
import params as P  # noqa: E402

A = HERE.parent / "assets"
OUT = HERE.parent / "previews"
OUT.mkdir(exist_ok=True)
MM = 0.001


def mat(R=np.eye(3), t=(0, 0, 0)):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


def rot_x(deg, about=(0, 0, 0)):
    a = math.radians(deg)
    R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    c = np.asarray(about, float)
    return mat(R, c - R @ c)


def frame_z(origin, z):
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-9 else np.array([1.0, 0, 0])
    return mat(np.stack([x, np.cross(z, x), z], axis=1), origin)


def actor(name, M, color, ren, opacity=1.0):
    r = vtk.vtkOBJReader()
    r.SetFileName(str(A / f"{name}.obj"))
    n = vtk.vtkPolyDataNormals()
    n.SetInputConnection(r.GetOutputPort())
    n.SetFeatureAngle(40.0)
    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(n.GetOutputPort())
    a = vtk.vtkActor()
    a.SetMapper(m)
    a.GetProperty().SetColor(*color)
    a.GetProperty().SetOpacity(opacity)
    a.GetProperty().SetAmbient(0.35)
    a.GetProperty().SetDiffuse(0.75)
    a.GetProperty().SetSpecular(0.15)
    a.GetProperty().SetSpecularPower(30)
    v = vtk.vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            v.SetElement(i, j, float(M[i, j]))
    a.SetUserMatrix(v)
    ren.AddActor(a)
    return a


def rot_y(deg, about=(0, 0, 0)):
    a = math.radians(deg)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    c = np.asarray(about, float)
    return mat(R, c - R @ c)


def rot_z(deg):
    a = math.radians(deg)
    return mat(np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]))


def tube_with_lid(ren, T, lid_deg=0.0):
    """A tube at pose T (tube frame: z = 0 at the tip), its lid opened by lid_deg about the hinge."""
    actor("tube", T, TUBE, ren)
    hinge = np.array([-P.LID_HINGE_X, 0.0, P.TUBE_LENGTH]) * MM
    actor("tube_lid", T @ rot_y(-lid_deg, hinge), LID, ren)


LID = (0.97, 0.97, 0.99)
WHITE, DARK, STEEL, BLUE, TUBE, RACK = (0.90, 0.91, 0.92), (0.16, 0.16, 0.18), (0.62, 0.64, 0.67), (0.10, 0.30, 0.75), (0.80, 0.86, 0.95), (0.96, 0.96, 0.97)


def centrifuge(ren, T, lid_deg=P.CF_LID_OPEN_DEG, tubes=range(0, 24)):
    actor("cf_housing", T, WHITE, ren)
    actor("cf_bowl", T, DARK, ren)
    actor("cf_knobs", T, BLUE, ren)
    hinge = np.array([0, P.CF_HINGE_Y, P.CF_DECK_H]) * MM
    actor("cf_lid", T @ rot_x(-lid_deg, hinge), WHITE, ren)
    Tr = T @ mat(t=np.array([P.CF_W / 2, P.CF_BOWL_CENTER_Y, P.CF_DECK_H - P.ROTOR_TOP_BELOW_DECK]) * MM)
    actor("cf_rotor", Tr, STEEL, ren)
    f = B.rotor_frame()
    bores = B.rotor_bores()
    for i in tubes:
        e, ax = np.array(bores[i][0]), np.array(bores[i][1])
        a = 2 * math.pi * i / P.ROTOR_N
        x = np.array([-f["c"] * math.cos(a), -f["c"] * math.sin(a), -f["s"]])      # tab toward the hub, hinge outward
        M = mat(np.stack([x, np.cross(ax, x), ax], axis=1), (e - ax * f["depth"]) * MM)
        tube_with_lid(ren, Tr @ M, lid_deg=0.0)


def rack(ren, T, empty=(), opened=()):
    actor("rack", T, RACK, ren)
    tip_z = P.RACK_HEIGHT + P.RACK_TUBE_ABOVE - P.TUBE_LENGTH
    for r in range(P.RACK_N):
        for c in range(P.RACK_N):
            if (r, c) in empty:
                continue
            x, y = B.rack_slot_xy(r, c)
            tube_with_lid(ren, T @ mat(t=np.array([x, y, tip_z]) * MM) @ rot_z(45.0), lid_deg=100.0 if (r, c) in opened else 0.0)


def shoot(name, build, eye, look, up=(0, 0, 1), size=(1280, 960), angle=30.0):
    ren = vtk.vtkRenderer()
    ren.SetBackground(0.72, 0.80, 0.78)
    build(ren)
    plane = vtk.vtkPlaneSource()                       # the bench
    plane.SetOrigin(-1.0, -1.0, 0.0)
    plane.SetPoint1(1.5, -1.0, 0.0)
    plane.SetPoint2(-1.0, 1.5, 0.0)
    pm = vtk.vtkPolyDataMapper()
    pm.SetInputConnection(plane.GetOutputPort())
    pa = vtk.vtkActor()
    pa.SetMapper(pm)
    pa.GetProperty().SetColor(0.80, 0.86, 0.84)
    ren.AddActor(pa)
    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.SetSize(*size)
    win.SetMultiSamples(8)
    win.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*eye)
    cam.SetFocalPoint(*look)
    cam.SetViewUp(*up)
    cam.SetViewAngle(angle)
    ren.ResetCameraClippingRange()
    kit = vtk.vtkLightKit()
    kit.SetKeyLightIntensity(1.0)
    kit.SetKeyToFillRatio(2.0)
    kit.SetKeyToHeadRatio(2.5)
    kit.AddLightsToRenderer(ren)
    win.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(win)
    w2i.Update()
    wr = vtk.vtkPNGWriter()
    wr.SetFileName(str(OUT / f"{name}.png"))
    wr.SetInputConnection(w2i.GetOutputPort())
    wr.Write()
    print("wrote", OUT / f"{name}.png", flush=True)


def main():
    I = np.eye(4)
    c = np.array([P.CF_W / 2, P.CF_BOWL_CENTER_Y, P.CF_DECK_H]) * MM
    shoot("centrifuge_front", lambda r: centrifuge(r, I), eye=(c[0], -0.75, 0.72), look=(c[0], 0.20, 0.20))
    shoot("centrifuge_side", lambda r: centrifuge(r, I, tubes=range(0, 24, 3)), eye=(-0.75, -0.25, 0.62), look=(c[0], 0.22, 0.17))
    shoot("rotor_close", lambda r: centrifuge(r, I, tubes=[0, 1, 2, 6, 12, 13, 18]), eye=(c[0] + 0.05, c[1] - 0.20, c[2] + 0.30),
          look=(c[0], c[1], c[2] - 0.06), angle=38.0)
    Tr = mat(t=(0.0, 0.0, 0.0))
    shoot("rack", lambda r: rack(r, Tr, empty={(0, 0), (0, 1), (3, 4)}, opened={(0, 5), (2, 9)}), eye=(0.22, -0.30, 0.22), look=(0.0, 0.0, 0.02))
    shoot("tube_close", lambda r: (tube_with_lid(r, mat(t=(0.0, 0.0, 0.0))), tube_with_lid(r, mat(t=(0.03, 0.0, 0.0)), lid_deg=100.0)),
          eye=(0.015, -0.11, 0.07), look=(0.015, 0.0, 0.02))
    shoot("rack_top", lambda r: rack(r, Tr, empty={(0, 0), (0, 1), (3, 4)}), eye=(0.0, -0.001, 0.42), look=(0.0, 0.0, 0.0), up=(0, 1, 0))


if __name__ == "__main__":
    main()
