"""One picture of the whole assembly seen from the bench side (VTK, off screen)."""
from pathlib import Path
import vtk
OUT = Path(__file__).resolve().parent / "previews"
r = vtk.vtkSTLReader(); r.SetFileName(str(OUT / "assembly_mobile.stl"))
n = vtk.vtkPolyDataNormals(); n.SetInputConnection(r.GetOutputPort()); n.SetFeatureAngle(40)
m = vtk.vtkPolyDataMapper(); m.SetInputConnection(n.GetOutputPort())
a = vtk.vtkActor(); a.SetMapper(m); a.GetProperty().SetColor(0.62, 0.70, 0.80)
ren = vtk.vtkRenderer(); ren.SetBackground(1, 1, 1); ren.AddActor(a)
c = vtk.vtkCubeSource(); c.SetCenter(0, 0, -32); c.SetXLength(1800); c.SetYLength(1500); c.SetZLength(4)
fm = vtk.vtkPolyDataMapper(); fm.SetInputConnection(c.GetOutputPort())
f = vtk.vtkActor(); f.SetMapper(fm); f.GetProperty().SetColor(0.88, 0.88, 0.88); ren.AddActor(f)
win = vtk.vtkRenderWindow(); win.SetOffScreenRendering(1); win.AddRenderer(ren); win.SetSize(1500, 1200)
cam = ren.GetActiveCamera(); cam.SetFocalPoint(0, 0, 750); cam.SetPosition(2300, 2700, 1700); cam.SetViewUp(0, 0, 1)
ren.ResetCamera(); cam.Zoom(1.25); ren.ResetCameraClippingRange(); win.Render()
w = vtk.vtkWindowToImageFilter(); w.SetInput(win); w.Update()
p = vtk.vtkPNGWriter(); p.SetFileName(str(OUT / "assembly_mobile.png")); p.SetInputConnection(w.GetOutputPort()); p.Write()
