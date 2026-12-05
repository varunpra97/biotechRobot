r"""Pictures of a lab aisle with a bench on each side, example instruments on the benches, and the two-arm PiPER-X
robot between them: once on the floor rail (build_robot.py), once on the mobile base (build_mobile.py).
Illustration only: the instruments are simple stand-in shapes, not models of real products. VTK, off screen.

    ..\.venv-cad\Scripts\python.exe fable_lab\robot_piperx\render_lab_scene.py        (from biotech-lab-robotics)
"""
import math
import sys
from pathlib import Path

import numpy as np
import vtk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_mobile as M  # noqa: E402
import build_robot as R  # noqa: E402

OUT = HERE / "previews"
BENCH_L, BENCH_D, BENCH_H, EDGE = 2600.0, 700.0, 900.0, 470.0       # bench length, depth, height; front edges at Y = +-EDGE


def poly_actor(src, color, opacity=1.0):
    m = vtk.vtkPolyDataMapper()
    m.SetInputConnection(src.GetOutputPort()) if hasattr(src, "GetOutputPort") else m.SetInputData(src)
    a = vtk.vtkActor()
    a.SetMapper(m)
    p = a.GetProperty()
    p.SetColor(*color), p.SetOpacity(opacity), p.SetAmbient(0.25), p.SetDiffuse(0.75), p.SetSpecular(0.15)
    return a


class Scene:
    def __init__(self):
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(0.97, 0.97, 0.98)

    def box(self, c, s, color, op=1.0):
        b = vtk.vtkCubeSource()
        b.SetCenter(*c), b.SetXLength(s[0]), b.SetYLength(s[1]), b.SetZLength(s[2])
        self.ren.AddActor(poly_actor(b, color, op))

    def cyl(self, c, r, h, color, axis="z"):
        y = vtk.vtkCylinderSource()
        y.SetRadius(r), y.SetHeight(h), y.SetResolution(40)
        t = vtk.vtkTransform()
        t.Translate(*c)
        if axis == "z":
            t.RotateX(90)
        elif axis == "x":
            t.RotateZ(90)
        f = vtk.vtkTransformPolyDataFilter()
        f.SetInputConnection(y.GetOutputPort()), f.SetTransform(t)
        self.ren.AddActor(poly_actor(f, color))

    def label(self, pos, text, size=15):
        a = vtk.vtkBillboardTextActor3D()
        a.SetInput(text), a.SetPosition(*pos)
        tp = a.GetTextProperty()
        tp.SetFontSize(size), tp.SetColor(0.1, 0.1, 0.1), tp.SetJustificationToCentered(), tp.BoldOn()
        tp.SetBackgroundColor(1, 1, 1), tp.SetBackgroundOpacity(0.75)
        self.ren.AddActor(a)

    def cq_assembly(self, A, shift=(0, 0, 0), mirror_y_of=(), mirror_plane_y=0.0):
        """Add every part of a CadQuery assembly with its own colour. Parts named in mirror_y_of are mirrored in Y
        (an arm drawn reaching to the other bench)."""
        for name, sub in A.traverse():
            if sub.obj is None:
                continue
            loc, p = sub.loc, sub.parent
            while p is not None:
                loc, p = p.loc * loc, p.parent
            shape = sub.obj.val() if hasattr(sub.obj, "val") else sub.obj
            verts, tris = shape.moved(loc).tessellate(0.4)
            pts = np.array([v.toTuple() for v in verts])
            flip = any(k in name for k in mirror_y_of)
            if flip:
                pts[:, 1] = 2 * mirror_plane_y - pts[:, 1]
            pts += np.asarray(shift)
            pd, vp, ca = vtk.vtkPolyData(), vtk.vtkPoints(), vtk.vtkCellArray()
            for q in pts:
                vp.InsertNextPoint(*q)
            for t in tris:
                ca.InsertNextCell(3, t[::-1] if flip else t)
            pd.SetPoints(vp), pd.SetPolys(ca)
            nrm = vtk.vtkPolyDataNormals()
            nrm.SetInputData(pd), nrm.SetFeatureAngle(40), nrm.Update()
            c = sub.color.toTuple()[:3] if sub.color else (0.7, 0.7, 0.7)
            self.ren.AddActor(poly_actor(nrm.GetOutput(), c))

    def shot(self, path, pos, focal, zoom=1.0, size=(1800, 1200)):
        win = vtk.vtkRenderWindow()
        win.SetOffScreenRendering(1), win.AddRenderer(self.ren), win.SetSize(*size), win.SetMultiSamples(8)
        cam = self.ren.GetActiveCamera()
        cam.SetFocalPoint(*focal), cam.SetPosition(*pos), cam.SetViewUp(0, 0, 1), cam.SetViewAngle(32)
        self.ren.ResetCameraClippingRange()
        cam.Zoom(zoom)
        win.Render()
        w = vtk.vtkWindowToImageFilter()
        w.SetInput(win), w.Update()
        p = vtk.vtkPNGWriter()
        p.SetFileName(str(path)), p.SetInputConnection(w.GetOutputPort()), p.Write()
        cam.Zoom(1.0 / zoom)
        print(path)


WHITE, GREY, DGREY, BLUE, TEAL, ORANGE, RED, GREEN, AMBER, STEELC = ((.95, .95, .96), (.72, .74, .77), (.25, .27, .30), (.20, .45, .80),
                                                                    (.10, .60, .62), (.95, .55, .15), (.82, .22, .20), (.25, .65, .35),
                                                                    (.85, .65, .20), (.80, .82, .85))


def lab(s: Scene):
    s.box((0, 0, -5), (3400, 3000, 10), (.86, .87, .88))                               # floor
    for sy in (-1, 1):                                                                # the two benches
        y = sy * (EDGE + BENCH_D / 2)
        s.box((0, y, (BENCH_H - 40) / 2), (BENCH_L - 60, BENCH_D - 60, BENCH_H - 40), (.90, .91, .93))
        s.box((0, y, BENCH_H - 20), (BENCH_L, BENCH_D, 40), (.30, .32, .35))
    z = BENCH_H

    def at(side, x, depth):                                                           # a spot on a bench: depth from its front edge
        return x, side * (EDGE + depth)

    # ---- bench A (+Y)
    x, y = at(1, -1000, 330)                                                          # centrifuge
    s.box((x, y, z + 110), (300, 420, 220), WHITE), s.cyl((x, y - 20, z + 235), 125, 30, BLUE), s.box((x, y - 195, z + 60), (120, 20, 50), DGREY)
    s.label((x, y, z + 330), "centrifuge")
    x, y = at(1, -520, 200)                                                           # tube racks
    for dx in (0, 190):
        s.box((x + dx, y, z + 18), (150, 150, 36), ORANGE if dx else TEAL)
        for i in range(5):
            for j in range(5):
                s.cyl((x + dx - 52 + 26 * i, y - 52 + 26 * j, z + 48), 6, 30, WHITE)
    s.label((x + 95, y, z + 150), "tube racks")
    x, y = at(1, 20, 380)                                                             # thermal cycler
    s.box((x, y, z + 90), (260, 380, 180), GREY), s.box((x, y + 30, z + 200), (240, 260, 40), DGREY), s.box((x, y - 170, z + 150), (140, 10, 70), BLUE)
    s.label((x, y, z + 320), "thermal cycler")
    x, y = at(1, 480, 180)                                                            # well plates
    for k in range(3):
        s.box((x, y, z + 8 + 18 * k), (128, 86, 15), WHITE if k % 2 else (.75, .85, .95))
    s.box((x + 170, y, z + 8), (128, 86, 15), (.75, .85, .95))
    s.label((x + 85, y, z + 140), "well plates")
    x, y = at(1, 980, 360)                                                            # plate reader
    s.box((x, y, z + 130), (420, 440, 260), WHITE), s.box((x, y - 225, z + 90), (200, 12, 40), DGREY), s.box((x + 120, y - 222, z + 190), (120, 8, 70), TEAL)
    s.label((x, y, z + 370), "plate reader")
    # ---- bench B (-Y)
    x, y = at(-1, -1000, 330)                                                         # microscope
    s.box((x, y, z + 15), (200, 260, 30), DGREY), s.box((x, y - 90, z + 170), (60, 60, 300), DGREY), s.box((x, y - 20, z + 300), (70, 180, 60), WHITE)
    s.cyl((x, y + 50, z + 250), 18, 70, STEELC), s.cyl((x, y + 60, z + 345), 16, 90, DGREY), s.box((x, y + 40, z + 150), (150, 150, 12), GREY)
    s.label((x, y, z + 460), "microscope")
    x, y = at(-1, -520, 300)                                                          # pipette stand
    s.cyl((x, y, z + 8), 110, 16, DGREY), s.cyl((x, y, z + 160), 12, 300, STEELC), s.cyl((x, y, z + 300), 105, 14, DGREY)
    for k in range(5):
        a = k * 2 * math.pi / 5
        px, py = x + 85 * math.cos(a), y + 85 * math.sin(a)
        s.cyl((px, py, z + 215), 13, 170, (BLUE, RED, GREEN, AMBER, TEAL)[k]), s.cyl((px, py, z + 105), 4, 60, WHITE)
    s.label((x, y, z + 400), "pipettes")
    x, y = at(-1, -40, 260)                                                           # tip boxes
    for dx, c in ((0, GREEN), (150, AMBER), (300, BLUE)):
        s.box((x + dx, y, z + 35), (125, 85, 70), c), s.box((x + dx, y, z + 75), (120, 80, 10), WHITE)
    s.label((x + 150, y, z + 170), "pipette tips")
    x, y = at(-1, 560, 420)                                                           # reagent bottles
    for k, c in enumerate((AMBER, BLUE, GREEN, RED)):
        s.cyl((x + 110 * k, y, z + 90), 42, 180, c), s.cyl((x + 110 * k, y, z + 195), 20, 30, DGREY)
    s.label((x + 165, y, z + 300), "reagent bottles")
    x, y = at(-1, 640, 160)                                                           # vortex mixer
    s.box((x, y, z + 50), (150, 170, 100), BLUE), s.cyl((x, y, z + 115), 40, 30, DGREY)
    s.label((x, y, z + 190), "vortex mixer")
    x, y = at(-1, 1080, 330)                                                          # waste bin
    s.box((x, y, z + 90), (200, 200, 180), RED)
    s.label((x, y, z + 240), "waste")
    s.label((-BENCH_L / 2 + 150, EDGE + BENCH_D + 40, z + 30), "BENCH A", 20), s.label((-BENCH_L / 2 + 150, -EDGE - BENCH_D - 40, z + 30), "BENCH B", 20)


def main():
    views = {"overview": ((3300, -3600, 3300), (0, 0, 700), 1.15), "along_aisle": ((-4300, -300, 2500), (200, 0, 800), 1.25),
             "top": ((0, -1, 6500), (0, 0, 0), 1.55)}
    # ---- robot on the floor rail (arm bases moved onto the aisle's centre line; left arm drawn towards bench B)
    A, info = R.assembly(x_pos=250.0, lift=420.0)
    s = Scene()
    lab(s)
    s.cq_assembly(A, shift=(0, -info["arm_base_y"], 30), mirror_y_of=("piper_x_left",), mirror_plane_y=info["arm_base_y"])
    s.label((250, 0, info["top_z"] + 130), "two PiPER-X arms on a lifting mast on a floor rail", 18)
    for n, (pos, foc, zm) in views.items():
        s.shot(OUT / f"lab_rail_{n}.png", pos, foc, zm)
    # ---- robot on the mobile base (column centred on the base for a 940 mm aisle)
    M.COL_Y = 0.0
    A2, info2 = M.assembly(lift=330.0)
    s2 = Scene()
    lab(s2)
    s2.cq_assembly(A2, shift=(-350.0, 0, 0), mirror_y_of=("piper_x_left",), mirror_plane_y=0.0)
    s2.label((-350, 0, info2["arm_base_height_low"] + 330 + 330), "two PiPER-X arms on a telescopic column on a mobile base", 18)
    for n, (pos, foc, zm) in views.items():
        s2.shot(OUT / f"lab_mobile_{n}.png", pos, foc, zm)


if __name__ == "__main__":
    main()
