"""Pictures of the LEAP Hand alone, in the palm's frame, open and half closed, with the frame's axes (VTK, off screen).
Red x, green y, blue z; a 1.5 mL tube beside it for scale.
"""
import sys
from pathlib import Path

import numpy as np
import vtk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "robot"))
import hand_kin as HK  # noqa: E402

OUT = HERE.parent / "previews"
COL = {"palm": (0.75, 0.2, 0.2), "mcp": (0.85, 0.8, 0.2), "pip": (0.75, 0.75, 0.75), "dip": (0.3, 0.5, 0.8), "fing": (0.95, 0.95, 0.95), "thum": (0.4, 0.75, 0.4)}


def actor(m, rgb):
    pts = vtk.vtkPoints()
    for v in m.vertices:
        pts.InsertNextPoint(*v)
    cells = vtk.vtkCellArray()
    for f in m.faces:
        cells.InsertNextCell(3)
        for i in f:
            cells.InsertCellPoint(int(i))
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
    n = vtk.vtkPolyDataNormals(); n.SetInputData(pd); n.SetFeatureAngle(40)
    mp = vtk.vtkPolyDataMapper(); mp.SetInputConnection(n.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(mp); a.GetProperty().SetColor(*rgb)
    return a


def line(ren, p, q, rgb):
    s = vtk.vtkLineSource(); s.SetPoint1(*p); s.SetPoint2(*q)
    t = vtk.vtkTubeFilter(); t.SetInputConnection(s.GetOutputPort()); t.SetRadius(0.0015)
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(t.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(*rgb); ren.AddActor(a)


def shoot(name, q, eye, up):
    h = HK.Hand()
    ren = vtk.vtkRenderer(); ren.SetBackground(0.96, 0.96, 0.97)
    for link, m in h.meshes(q):
        ren.AddActor(actor(m, COL.get(link[:4], COL["thum"] if "thumb" in link else (0.8, 0.8, 0.8))))
    for ax, rgb in (((0.06, 0, 0), (1, 0, 0)), ((0, 0.06, 0), (0, 0.7, 0)), ((0, 0, 0.06), (0, 0, 1))):
        line(ren, (0, 0, 0), ax, rgb)
    c = vtk.vtkCylinderSource(); c.SetRadius(0.0054); c.SetHeight(0.039); c.SetResolution(24)   # a tube for scale, along y
    t = vtk.vtkTransform(); t.Translate(0.16, 0.0, -0.02)
    f = vtk.vtkTransformPolyDataFilter(); f.SetTransform(t); f.SetInputConnection(c.GetOutputPort())
    mp = vtk.vtkPolyDataMapper(); mp.SetInputConnection(f.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(mp); a.GetProperty().SetColor(0.3, 0.6, 0.95); ren.AddActor(a)
    w = vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetSize(1100, 850); w.AddRenderer(ren)
    cam = ren.GetActiveCamera(); cam.SetPosition(*eye); cam.SetFocalPoint(0.02, 0.0, -0.01); cam.SetViewUp(*up); cam.SetViewAngle(28)
    ren.ResetCameraClippingRange(); w.Render()
    fl = vtk.vtkWindowToImageFilter(); fl.SetInput(w); fl.Update()
    wr = vtk.vtkPNGWriter(); wr.SetFileName(str(OUT / name)); wr.SetInputConnection(fl.GetOutputPort()); wr.Write()
    print("wrote", OUT / name)


if __name__ == "__main__":
    z = np.zeros(16)
    half = np.array([0.9, 0, 0.6, 0.5] * 3 + [0.8, 0.8, 0.5, 0.5])
    shoot("leap_open_from_plus_z.png", z, (0.02, 0.0, 0.62), (1, 0, 0))
    shoot("leap_half_closed_side.png", half, (0.05, 0.62, 0.05), (0, 0, 1))
    shoot("leap_half_closed_quarter.png", half, (0.40, 0.35, -0.35), (0, 0, -1))
