"""What a driver is told about each task of the two-arm cell-culture scene: the task in words, the robot, the cameras,
and the sizes a lab worker would know from a catalogue. Nothing about where things stand: that is for the cameras.
"""
from __future__ import annotations

TASKS = {
    "incubator": "A small CO2 incubator stands on the bench. Open its outer door wide (at least 75 degrees), then turn the latch knob "
                 "on the inner glass door a quarter turn to release it, then open the glass door (at least 45 degrees). Leave both doors open.",
    "uncap_flask": "A T25 culture flask with medium in it lies on the bench with its screw cap on. Take the cap off: hold the flask with "
                   "one arm and unscrew the cap with the other (counter-clockwise seen from the cap's end, about one full turn), then "
                   "take the cap clear of the neck (at least 25 mm). Do not spill the medium and do not drop the flask.",
    "tilt_flask": "A T25 culture flask with 5 ml of medium lies on the bench with its cap off. The pipette controller, with a 10 ml "
                  "serological pipette already on it, hangs in its stand. Draw the medium out of the flask: one arm tilts the flask so that "
                  "the medium runs to one place, the other holds the controller and puts the pipette's tip through the flask's neck into "
                  "the medium and draws it up (at least 4 ml in the pipette at the end). Do not spill, and do not run the pipette into the "
                  "flask's walls or neck.",
    "attach_pipette": "A 10 ml serological pipette in its paper wrapper is held in a rack by a spring clip; the pipette controller hangs in "
                      "its stand. Get the pipette onto the controller without touching the bare pipette with a gripper or letting it touch "
                      "anything: take the wrapped pipette out of the rack, tear the wrapper's end piece off (it covers the mouthpiece end), "
                      "push the controller's nose over the mouthpiece end until it holds, and pull the wrapper's sleeve off the pipette.",
    "pipette_transfer": "The pipette controller, with a 10 ml serological pipette already on it, hangs in its stand. A media bottle with "
                        "medium in it and an empty open bottle stand on the bench. Move 5 ml (within 0.5 ml) of medium from the media bottle "
                        "into the empty bottle with the pipette: draw up, carry, let out. Do not let any out anywhere else, do not run the "
                        "pipette into a bottle's wall or rim, do not knock a bottle over.",
    "open_tube": "A closed snap-cap tube stands in a small stand on the bench. Open its lid fully (it stays open, at least 90 degrees) while "
                 "the tube stays in its stand: one arm holds the tube down, the other lifts the lid's tab until the lid snaps open.",
}


def task_json(task, L5, PT, P, start_state, depth):
    F, C, B, S, W, K, I = PT.FLASK, PT.CAP, PT.BOTTLE, PT.PIPETTE, PT.WRAP, PT.CTRL, L5.INC
    mm = lambda v: round(v * 1000, 1)
    dims = {"bench_top_height": L5.BENCH_TOP * 1000}
    if task == "incubator":
        dims.update({"outer_door": {"width": mm(I["x1"] - I["x0"]), "hinge": "vertical, at the door's right edge as you face it; it opens toward you",
                                    "handle": "a vertical ROUND bar near the door's left edge", "handle_bar_diameter": mm(I["handle_bar"]),
                                    "handle_bar_length": mm(I["handle_z"][1] - I["handle_z"][0]), "handle_stands_off_the_door": mm(I["handle_standoff"]),
                                    "held_shut_by": "a magnetic catch (a firm pull at the handle frees it)", "opens_at_most_deg": I["door_max_deg"]},
                     "inner_glass_door": {"hinge": "vertical, at its right edge; opens toward you", "set_back_behind_the_outer_door": mm(I["glass_inset"]),
                                          "latch_knob": "a wing knob near the glass door's left edge, standing out toward you", "knob_stands_out": mm(I["knob_len"]),
                                          "knob_wing_length": mm(I["knob_wing"][0]), "knob_wing_thickness": mm(I["knob_wing"][1]),
                                          "knob_turn": "a quarter turn, counter-clockwise as you face it, releases the latch; the knob turns stiffly"}})
    if task in ("uncap_flask", "tilt_flask"):
        dims.update({"flask": {"body_length": mm(F["body_len"]), "width": mm(F["width"]), "height_lying": mm(F["height"]), "shoulder_length": mm(F["shoulder_len"]),
                               "neck_outer_diameter": mm(F["neck_od"]), "neck_inner_diameter": mm(F["neck_id"]), "neck_length": mm(F["neck_len"]),
                               "neck_rises_deg": F["neck_up_deg"], "neck_axis_height_at_shoulder_lying": mm(F["neck_base"][2]), "medium_ml": F["medium_ml"]},
                     "flask_cap": {"outer_diameter": mm(C["od"]), "length": mm(C["len"]), "covers_neck": mm(C["on_neck"]), "turns_to_come_off": 1.0,
                                   "mark": "a dark bar on its end, from the middle to the edge"}})
    if task in ("tilt_flask", "attach_pipette", "pipette_transfer"):
        dims.update({"pipette": {"length": mm(S["len"]), "body_outer_diameter": mm(S["body_od"]), "tip_length": mm(S["tip_len"]), "tip_end_diameter": mm(S["tip_od"]),
                                 "mouthpiece_end_diameter": mm(S["mouth_od"]), "mouthpiece_end_length": mm(S["mouth_len"]), "graduations": "ten rings, one at every whole millilitre from 1 to 10 counted from the tip's end (the tapered tip holds most of the first), thicker at 5 and 10"},
                     "controller": {"nose_length": mm(K["nose_len"]), "nose_widest_diameter": mm(2 * K["nose_r"]), "head_length": mm(K["head_len"]),
                                    "handle_length": mm(K["handle_len"]), "handle_width_thin_side": mm(K["handle_w"]), "handle_width_other_side": mm(K["handle_t"]),
                                    "shape": "a pistol grip: the handle hangs below the back of the head; the nose is at the head's front, pointing down and forward; "
                                             "the pipette runs on from the nose in a straight line",
                                    "pipette_goes_into_nose": [mm(v) for v in L5.NOSE_SEAT], "pump": "worked by the computer with {\"pump_ml\": v}, 2 ml per second",
                                    "stand": "a spring clip; it lets go when the controller is pulled level, straight back (away from the way the nose points)"}})
    if task == "attach_pipette":
        dims.update({"wrapper": {"outer_diameter": mm(W["od"]), "end_piece_length": mm(W["end_top"] - W["sleeve_top"]), "sleeve_length": mm(W["sleeve_top"] + W["below_tip"]),
                                 "end_piece": "covers the mouthpiece end and has a flat lip at its very end; it tears off when pulled along the pipette, away from it",
                                 "sleeve": "slides off the pipette toward its tip, against a little friction"},
                     "rack": "holds the wrapped pipette leaning, tip end down, by a spring clip on its sleeve; the clip lets go when the pipette is pulled toward the bench's front (-y)"})
    if task == "pipette_transfer":
        dims.update({"bottle": {"body_diameter": mm(2 * B["body_r"]), "height": mm(B["body_h"] + B["shoulder_h"] + B["neck_h"]), "neck_inner_diameter": mm(2 * B["neck_ir"]),
                                "neck_outer_diameter": mm(2 * B["neck_or"]), "media_bottle_holds_ml": B["medium_ml"]}})
    if task == "open_tube":
        dims.update({"tube": {"length": P.TUBE_LENGTH, "body_diameter": P.TUBE_BODY_OD, "rim_diameter": P.TUBE_RIM_OD, "rim_thickness": P.TUBE_RIM_H,
                              "lid_above_rim": P.LID_PLATE_H, "lid_plate_diameter": P.LID_PLATE_OD,
                              "lid": "hinged on one side with a tab on the other; lifting the tab with about 20 N unsnaps it, then it springs open and stays"}})
    return {
        "task": TASKS[task],
        "robot": "TWO Seeed Studio reBot Arm B601-RS arms (six joints, 0.75 m reach each) bolted to the bench top FACING EACH OTHER, one program "
                 "driving both. Arm L's first joint axis stands at " + f"x = {L5.ARMS['L']['xy'][0]:.3f}, y = {L5.ARMS['L']['xy'][1]:.3f}" + "; arm R's at "
                 + f"x = {L5.ARMS['R']['xy'][0]:.3f}, y = {L5.ARMS['R']['xy'][1]:.3f}" + ". Each shoulder is only 145 mm above the bench. "
                 "An arm can point its gripper only in the vertical plane that runs OUTWARD from its own axis: straight down, tilted outward, or "
                 "level and pointing away from its axis; not sideways. It can turn that plane any way round (first joint +-2.8 rad from facing the "
                 "other arm) and it can roll the gripper about its own axis freely (+-3 rad). What one arm's tool point reaches, as height above "
                 "the bench: distance from its axis: gripper straight down 30 mm: 0.12-0.42 m, 80 mm: 0.12-0.37, 130 mm: 0.17-0.32, higher: nowhere; "
                 "tilted 30 degrees outward 30-130 mm: 0.12-0.57, 180 mm: 0.17-0.52, 250 mm: 0.22-0.47; tilted 45 degrees outward 30 mm: 0.27-0.67, "
                 "130 mm: 0.17-0.62, 250 mm: 0.17-0.57, 320 mm: 0.22-0.47; level and pointing outward 130 mm: 0.52-0.67, 250 mm: 0.32-0.67, 400 mm: "
                 "0.17-0.67, 480 mm: 0.12-0.62. Joint limits (rad): joint 1 +-2.8, joints 2 and 3 0..3.14, joints 4 and 5 +-1.57, joint 6 +-3.14 (0.1 rad "
                 "is kept clear of each). "
                 "Each gripper: two fingers that close along the tool's y axis, their flat jaw faces meeting on the tool axis; {\"grip_mm\": g} sets "
                 "the distance between the jaw faces, 0 to 100 mm; each finger pushes with up to 60 N. The fingers are POINTED: seen along the "
                 "closing direction a finger is 3.6 mm wide at its very end, 8 mm wide 10 mm back and 16 mm wide 22 mm back; across the closing "
                 "direction it is 3.3 mm thick at its end, 11.5 mm thick 10 mm back and 12.8 mm thick from 22 mm back. The tool point is on the "
                 "gripper's axis between the jaw faces, 5 mm back from the fingers' ends. Behind the fingers (73 to 157 mm back from their ends) "
                 "is the gripper's body, 184 mm long in the closing direction and 82 mm the other way. The wrist camera hangs off the body on the "
                 "tool's -x side: its lens is 108 mm from the tool axis toward -x and 104 mm back from the tool point, so that side needs room. "
                 "A move stops by itself if an arm is pressing on something or cannot continue (joint limit or out of reach); the reply says which. "
                 "A move is refused if it would run a gripper into the bench top, into its own arm or into the other arm. The robot knows nothing "
                 "about the things on the bench: otherwise a move goes where it is told. An arm that is not named in a move holds still, and keeps "
                 "hold of whatever its gripper holds.",
        "cameras": "LW and RW: a RealSense D405 on each gripper's body (the maker's wrist mount), looking along the fingers; the fingertips are in "
                   "the bottom of its picture. Each gives a colour picture (obs_NNNN_LW.png, obs_NNNN_RW.png) and a depth picture lined up with it "
                   "(obs_NNNN_LD.png, obs_NNNN_RD.png). There is no other camera. Each reply's state gives both cameras' poses (x right, y down, z "
                   "forward in the picture), focal length in pixels and picture size.",
        "depth": depth,
        "frames": "Robot frame: x along the bench (arm L toward arm R is +x), y from the bench's front edge into it, z up, metres. Tool axes: z "
                  "from the wrist out through the tool point, y the closing direction.",
        "known_dimensions_mm": dims,
        "start": start_state}
