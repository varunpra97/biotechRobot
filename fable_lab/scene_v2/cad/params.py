"""Every dimension of the scene-2 models in one place (millimetres, degrees).

Each value is marked:  [stated]     from a manufacturer document (see ../SOURCES.md)
                       [estimated]  scaled from a manufacturer drawing or from the user's photos
                       [design]     chosen here so the parts fit each other and the robot
"""

# ------------------------------------------------------------------ 1.5 mL snap-cap tube (Eppendorf Safe-Lock 1.5 mL)
TUBE_LENGTH = 38.9          # rim top to tip                                    [stated]
TUBE_BODY_OD = 10.8         # below the rim                                     [stated]
TUBE_RIM_OD = 12.4          # the flange the lid closes onto                    [estimated]
TUBE_RIM_H = 2.0            #                                                   [stated]
TUBE_CONE_H = 16.9          # conical lower part incl. the rounded tip          [stated: 38.9 - 2 - 20]
TUBE_CONE_TOP_OD = 10.7     # outside, where the cone starts                    [stated]
TUBE_TIP_OD = 6.0           # outside, where the cone meets the rounded tip     [estimated]
TUBE_MOUTH_ID = 10.4        #                                                   [stated]
TUBE_CONE_TOP_ID = 8.7      #                                                   [stated]
TUBE_INNER_DEPTH = 37.8     #                                                   [stated]

# lid (hinged snap cap). Closed: tube + lid is about 41 mm tall and about 20 mm across hinge to tab [stated];
# open at 90 degrees the lid stands about 20 mm above the rim [stated: 59 - 38.9].
LID_PLATE_OD = 12.6         #                                                   [estimated]
LID_PLATE_H = 2.1           # closed height 41.0 - 38.9                         [stated]
LID_PLUG_OD = 10.3          # the part that goes into the mouth                 [estimated; modelled 0.1 under the mouth]
LID_PLUG_H = 4.0            #                                                   [estimated]
LID_TAB_REACH = 10.8        # tab tip from the tube axis (opposite the hinge)   [design: 20 mm overall width]
LID_TAB_W = 7.0             #                                                   [estimated]
LID_TAB_H = 1.2
LID_HINGE_X = 8.2           # hinge axis from the tube axis, at rim-top height  [design: lid stands 19-20 mm at 90 deg]
LID_HINGE_W = 4.5           # strap width                                       [estimated]

# ------------------------------------------------------------------ dense rack (10 x 10, as in the photo)
RACK_N = 10
RACK_PITCH = 13.3           # 133 mm box / 10 places                            [estimated; no maker states a pitch]
RACK_HOLE_D = 11.3          #                                                   [stated for a 96-place rack]
RACK_HEIGHT = 30.0          #                                                   [design]
RACK_FLOOR = 3.0
RACK_MARGIN = 5.0           # outer wall beyond the last hole edge
RACK_TUBE_ABOVE = 11.9      # how far a seated tube's rim top is above the rack [design: tip rests 3 mm above the bench]

# ------------------------------------------------------------------ work stand: two single-tube nests, body exposed
STAND_PITCH = 36.0          # between the two nests                              [design]
STAND_SIZE = (72.0, 34.0, 34.0)
STAND_TUBE_ABOVE = 12.0     # rim top above the stand: the nest holds 27 mm of the tube, 10 mm of it cylindrical, as the rack does. (Held only by its cone, 15 mm deep, a tube with its lid open fell over as soon as the gripper let go.)   [design]

# ------------------------------------------------------------------ centrifuge (Eppendorf 5425 R class)
CF_W, CF_D, CF_H = 290.0, 480.0, 260.0      # width, depth, height lid closed   [stated]
CF_OPEN_H = 508.0           # height with the lid open                          [stated, snippet]
CF_DECK_H = 215.0           # the surface the lid closes onto                   [estimated from the photo]
CF_BOWL_D = 200.0           # opening of the rotor chamber                      [estimated]
CF_BOWL_CENTER_Y = 175.0    # front face to the rotor axis                      [estimated]
CF_BOWL_DEPTH = 120.0       # deck to chamber floor                             [estimated]
CF_HINGE_Y = 325.0          # hinge line from the front face                    [estimated]
CF_LID_OPEN_DEG = 85.0      # [design: gives 508 mm open height with the 290 mm long lid]
CF_PANEL_H = 95.0           # sloped control panel at the front                 [estimated]
CF_PANEL_DROP = 35.0

# rotor FA-24x2: 24 x 1.5/2.0 mL, fixed angle
ROTOR_N = 24                #                                                   [stated]
ROTOR_ANGLE = 45.0          # bore axis from the vertical                       [stated, snippet]
ROTOR_MAX_R = 84.0          # rotation axis to the tube's tip                   [stated]
ROTOR_BORE_D = 11.0         #                                                   [stated]
ROTOR_TUBE_ABOVE = TUBE_RIM_H   # the tube hangs by its rim on the bore's mouth [design, as in the photo]
ROTOR_TOP_BELOW_DECK = 55.0 # rotor's top rim under the deck                    [estimated from the photo]
ROTOR_OD = 190.0            #                                                   [estimated; must exceed 168]
ROTOR_HUB_D = 36.0
ROTOR_FACE_HALF = 17.0      # half width of the conical face the tubes sit in   [design]

# ------------------------------------------------------------------ slim fingers (see DESIGN.md)
FINGER_LEN = 95.0           # mounting face to tip                              [design]
FINGER_TIP_W = 4.0          # across the closing direction                      [design]
FINGER_TIP_T = 2.5          # along the closing direction                       [design]
FINGER_TIP_LEN = 22.0       # length of the slim part
FINGER_ROOT_W = 18.0
FINGER_PAD_H = 5.0          # gripping pad at the very end of the finger          [design]
FINGER_RELIEF = 3.0         # above the pad the finger stands back this far: room for the rim and lid (0.8-0.9 mm proud of the body) and for an OPEN lid to sit between the fingers
                            # (0.8-0.9 mm proud of the body) do not stop it: first simulated grasp closed on the rim
FINGER_ROOT_T = 8.0
