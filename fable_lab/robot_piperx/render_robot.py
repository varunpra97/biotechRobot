"""Preview pictures of the assembly (VTK, off screen). Run after build_robot.py."""
from pathlib import Path
import vtk
OUT = Path(__file__).resolve().parent / "previews"
def actor(src, color, opacity=1.0):
    m = vtk.vtkPolyDataMapper(); m.SetInputConnection(src.GetOutputPort())
    a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(*color); a.GetProperty().SetOpacity(opacity)
    return a
r = vtk.vtkSTLReader(); r.SetFileName(str(OUT / "assembly.stl"))
n = vtk.vtkPolyDataNormals(); n.SetInputConnection(r.GetOutputPort()); n.SetFeatureAngle(40)
ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1)
ren.AddActor(actor(n, (0.62, 0.70, 0.80)))
def cube(cx, cy, cz, sx, sy, sz, color, op):
    c = vtk.vtkCubeSource(); c.SetCenter(cx, cy, cz); c.SetXLength(sx); c.SetYLength(sy); c.SetZLength(sz)
    ren.AddActor(actor(c, color, op))
cube(0, 290 + 350, 450, 2000, 700, 900, (0.85, 0.80, 0.70), 0.55)      # lab bench, 900 high, front edge at Y = 290
cube(0, 300, -32, 2600, 2000, 4, (0.9, 0.9, 0.9), 1.0)                 # floor
win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.AddRenderer(ren); win.SetSize(1400, 1000)
cam = ren.GetActiveCamera()
for name, pos in {"front_left": (-2300, -2400, 1900), "side": (3200, -300, 1300), "top": (0, 200, 4500)}.items():
    cam.SetFocalPoint(0, 150, 650); cam.SetPosition(*pos); cam.SetViewUp(0, 1, 0) if name == "top" else cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange(); win.Render()
    w = vtk.vtkWindowToImageFilter(); w.SetInput(win); w.Update()
    p = vtk.vtkPNGWriter(); p.SetFileName(str(OUT / f"{name}.png")); p.SetInputConnection(w.GetOutputPort()); p.Write()
    print(OUT / f"{name}.png")
