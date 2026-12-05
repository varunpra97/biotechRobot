# Scene 2: dense rack, deep lidded centrifuge, snap-cap tubes, two-arm mobile robot

Design proposal, 2026-11-10. Status: CAD of the bench items is built; the robot is chosen on paper only; nothing is
in the simulator yet. Sources and prices are in [SOURCES.md](SOURCES.md).

## 1. What is modelled so far (CAD in `assets/`, scripts in `cad/`)

| Part | Key dimensions | Basis |
|---|---|---|
| Tube, 1.5 mL snap-cap | 38.9 mm long, body 10.8 mm, rim 12.4 mm x 2 mm, cone 16.9 mm, mouth 10.4 mm | Eppendorf Safe-Lock drawing; rim diameter scaled from it |
| Tube lid | hinged, 20 mm across hinge to tab when closed, 2.1 mm above the rim, stands 19 mm up when open at 90 degrees | drawing; plate diameter and tab shape estimated |
| Rack | 10 x 10 places, 13.3 mm apart, 141 x 141 x 30 mm, holes 11.3 mm | density of a 100-place box; no maker states a spacing |
| Centrifuge body | 290 x 480 x 260 mm closed, 508 mm with the lid open, lid hinged at the back | Eppendorf 5425 R manual |
| Rotor chamber | opening 200 mm, rotor top 55 mm below the deck | estimated from the photo; not published |
| Rotor | 24 places, 45 degrees, tube tips at 84 mm radius, bores 11 mm | manual; outer shape estimated |
| Slim fingertip | 95 mm long, tip 4 x 2.5 mm over the last 22 mm | first draft, see section 3 |

Pictures: `previews/`.

## 2. What the real geometry forces

These follow from the dimensions above, not from a simulation.

1. **In a full rack nothing fits between tubes.** Rims are 0.9 mm apart and bodies 2.5 mm apart. The closed lid with
   its hinge is 20 mm long, more than the 13.3 mm spacing, so every lid overhangs a neighbour. No finger of any robot
   can reach a tube's body in a full rack; the only free surface is the top of the lid.
2. **In the rotor only the lid is exposed.** The tube hangs by its rim on the bore's mouth. Neighbouring lids are
   about 2 mm apart around the ring. The rotor's top is 55 mm down inside the chamber, and the open lid of the
   centrifuge stands 290 mm tall right behind it.
3. **The snap lid needs real force.** Published opening forces are 18 to 33 N; closing 35 to 80 N. A 1 g tube has
   to be held against that, so one hand must hold the tube while another works the lid. The two published robots
   that open these lids both use two arms.
4. **A mobile base stops within 5 to 10 mm, the task needs about 0.3 mm.** Lab mobile robots fix this at each bench
   with a marker seen by a wrist camera, or by touching a reference block, or both.

## 3. How two arms do each job

Left arm = "lid and pipette" arm, right arm = "tube" arm. Each arm keeps its own tool (user decision, 2026-11-10): the jobs are shared out by which arm carries which tool, so no tool changer is needed as long as the left wrist can carry the lid tool and the pipette together. A tool changer stays an option if a third separate tool turns out to be necessary.

| Job | Left arm | Right arm |
|---|---|---|
| Take a tube out of the full rack | small suction cup on the lid top lifts the tube about 25 mm | slim two-finger gripper takes the now exposed body under the rim; suction lets go |
| Open the lid | hooked fingertip lifts the tab, then pushes the lid fully back | holds the tube by the body under the rim |
| Pipette into / out of the tube | holds the electronic pipette (docked tool, not grasped) | holds the tube, or sets it in a single-tube stand |
| Close the lid | presses the lid down with a flat pad (35 to 80 N, close to the wrist) | holds the tube; the fingers under the rim take the force |
| Load the centrifuge | - | lowers the tube into the bore at 45 degrees, lets go with the rim about 6 mm above its seat, taps the lid to seat it |
| Unload the centrifuge | suction cup on the lid pulls the tube about 25 mm out along the bore | takes the body under the rim, as at the rack |
| Put a tube back in the rack | - | lowers it into its hole from above, lets go with the rim about 6 mm above its seat |

Tools (the tube gripper on the right wrist; the lid tool and the pipette side by side on the left wrist):
- **Tube gripper**: a small electric parallel gripper with two slim fingers (draft in `assets/finger.*`), fingertips
  4 mm wide and 2.5 mm thick with a shallow notch for the 10.8 mm body, long enough that the gripper body stays above
  the centrifuge deck while the tips are 55 mm down in the chamber.
- **Lid tool**: a suction cup about 8 mm across beside a small hook and a flat press pad, on one bracket.
- **Pipette tool**: the electronic pipette on a bracket.

Not proven, to be tested in simulation before any purchase: suction lifting a tube that sticks in the rotor after a
spin; the hook opening every lid without tipping the tube in the fingers; closing force within the arm's limits.

## 4. The robot: what can actually be bought

Asked for: two arms on one vertical base, on a mobile base that moves along the floor.

| Option | What it is | Fit to the brief | Arm precision | Price | Main doubt |
|---|---|---|---|---|---|
| A. RealMan dual-arm lifting platform | two 6- or 7-joint arms (610 mm reach, 5 kg) on ONE column with 900 mm lift, on a wheeled base | exact | +-0.05 mm | EUR 96k incl. VAT at a German reseller, ships in about 3 weeks | wrist flange and tool-changer fit not verified; only the arms have public simulation models; 610 mm reach is short for the far side of the centrifuge |
| B. MYBOTSHOP MMP DAR | two UFACTORY 850 arms (850 mm, 5 kg) on a Ridgeback omnidirectional base | two arms and a mobile base, but two separate lift plates instead of one column | +-0.02 mm | on request; estimated EUR 110-160k | price unknown; arm-to-arm accuracy across the two lift plates not stated |
| C. Built from catalogue parts | two UFACTORY 850 arms on one lifting column on a floor rail beside the bench (or on a wheeled base) | exact layout; a rail instead of free driving | +-0.02 mm | estimated USD 35-60k with grippers and frame | nobody sells it assembled; the column's rating for two arms must be confirmed with its maker |
| D. Franka Mobile FR3 Duo | two FR3 arms (855 mm, 3 kg) on an omnidirectional base | no lift | +-0.1 mm | on request | listed as prototype / early access |
| E. Rainbow Robotics RB-Y1 | two 7-joint arms on a jointed torso on a wheeled base | torso instead of a column | +-0.05 mm (arm only) | about USD 65-95k (2024 pre-order) | 600 mm reach; wrist flange not found |

Tool changer for any of them: TripleA WINGMAN (mechanical, no air, EUR 2.6k per kit) fits the standard 50 mm flange;
its use on the Franka or RealMan wrist is not documented. Small gripper for the slim fingers: Robotiq Hand-E
(USD 4.7-7.3k) or DH-Robotics PGE-50-26 (USD 1.6k).

### Cheaper arms (asked for after the first proposal)

Arms under the UFACTORY 850's USD 8,999 that still meet the job's needs (maker-stated +-0.1 mm or better, about
600 mm reach, about 1.5 kg payload, sold with a visible price):

| Arm | Price each | Reach / payload / repeatability | Mass | Doubt |
|---|---|---|---|---|
| Fairino FR5 | USD 6,999 | 922 mm / 5 kg / +-0.02 mm | 22 kg | not in the simulator's asset library; flange standard to confirm; 44 kg of arms on the column |
| Fairino FR3 | USD 6,099 (EUR 4,599 net) | 622 mm / 3 kg / +-0.02 mm | 15 kg | as FR5; short reach for the far side of the centrifuge chamber |
| UFACTORY xArm 6 | about USD 8,400 | 700 mm / 5 kg / +-0.1 mm | 12 kg | only about USD 500 cheaper than the 850, and less precise |
| AgileX PiPER | USD 2,499 | 626 mm / 1.5 kg / +-0.1 mm | 4 kg | rejected: tool changer plus gripper use up to 84% of its payload; no independent accuracy data |

Rejected as too coarse, too short or too weak: Trossen WidowX AI, igus ReBeL, Lebai LM3, Annin AR4, myCobot 320,
UFACTORY Lite 6, Dobot Magician E6, JAKA MiniCobo (details in SOURCES.md).

**Recommendation: two Fairino FR5 arms on one lifting column, on a rail beside the bench (or a wheeled base if the
robot must drive freely).**
- Two FR5: USD 13,998. Two FR3: USD 12,198. The extra USD 1,800 buys 300 mm of reach, which the deep centrifuge
  needs: its chamber centre is 175 mm behind its front face and the rotor is 55 mm down inside it.
- With column, rail, two tool changers, grippers and frame the whole robot is estimated at USD 30-45k, against
  EUR 96k for the RealMan platform that is sold assembled. Nobody sells this combination assembled.
- The simulator has no ready model of the Fairino arms. The maker publishes a robot description in its
  `frcobot_ros2` repository on GitHub, which would have to be downloaded and converted.
- To confirm before buying: which repeatability the quoted variant has (+-0.02 or +-0.05 mm), the wrist flange
  drawing, whether the listed price includes import duty, and the column maker's rating for two 22 kg arms.

## 5. What this means for the existing work

- The tube, rack, rotor and robot all change, so the controllers, the trained networks and the scripted experts of
  the current scene do not carry over. They stay valid for the current scene, which other sessions keep using.
- The new scene is built as a second, selectable scene. The lab tool in `fable_lab` switches to it once the new
  skills run; until then it keeps running the current scene.

## 6. Order of work proposed

1. You choose the robot (section 4) and confirm the tube and rack (section 1).
2. Simulator scene: bench items with physics (tube seats in rack and rotor, lid hinge with a snap), the chosen
   robot with column and base, the three tools.
3. Reach check: every rack position and every rotor bore reachable by the right arm without touching the chamber
   wall or the open lid. This decides finger length and where the robot stands.
4. Skills in this order: rack pick with hand-over, rotor load, rotor unload, lid open, lid close, pipetting.
5. The lab tool runs a whole protocol in the new scene.

## 7. Status after the first simulator build (2026-11-10)

Chosen by the user: two Fairino FR5 arms. Their description was fetched from the maker's GitHub repository
(FAIR-INNOVATION/frcobot_ros2, commit eb6d7ce of 2026-10-30; one URDF and seven meshes, 2.9 MB) into
`cad_source/fairino/`, outside this repository, because the maker declares no licence.

Built (`robot/`, `sim/`, `layout2.py`):
- `robot/fr5_kin.py`: FR5 forward kinematics, Jacobian and a numerical inverse (this is inverse kinematics; so far
  it is used only to decide where the robot stands and to pose it for pictures).
- `robot/make_robot_urdf.py`: one robot model: rail, carriage, lifting column, cross beam, two FR5 arms, a tube
  gripper with two slim fingers on the right wrist, the lid tool (suction cup, hook, press pad) on the left.
  16 moving joints. Tools are fixed to the wrists; tool changing is not modelled yet.
- `sim/scene2.py`: the scene in the simulator. Pictures in `previews/sim/`.

Measured:
- **Reach into the centrifuge** (`robot/reach_check.py`, 12 of the 24 rotor positions sampled, 100 combinations of
  mounting, rail position and lift height): every mounting reaches the same 7 of 12. The 5 on the robot's side of
  the rotor cannot be reached, because the tool has to come in from the far side, where the open lid stands.
  Consequence: the robot has to turn the rotor (it spins freely by hand) to load or unload that half.
  Mounting chosen: arms upright on the cross beam, 0.44 m apart.
- **Reach over the rack and the work stand**: both arms reach all 9 sampled rack places and the stand at every one
  of 15 rail positions and lift heights tried.
- **Tubes seat in the simulator**: a free tube released 3 mm above its seat came to rest 0.4 mm from its seat in
  the rack (leaning 1.6 degrees) and 0.3 mm from its seat in a rotor bore (at 45.0 degrees).
- **Both arms at one rotor position: NOT shown to work.** Joint angles exist for each arm separately, but the
  check does not test one arm against the other, and in the pose first pictured both tools came in along the same
  bore axis and passed through each other. How the two tools share the space above one rotor position (for the
  hand-over when unloading) is an open design point.

The reach check is geometric: joint limits plus spheres along the arm against simple obstacle shapes. It does not
check the path between poses, or one arm against the other.

Not done yet:
- No skill runs in this scene: nothing is picked, loaded, opened or pipetted yet, and the lab tool still runs the
  old scene.
- The lid's snap is a weak spring, not a snap; the free tube's lid stood 2.6 mm ajar after settling.
- The rotor is fixed; turning it is not modelled. The centrifuge lid is fixed open.
- Suction is not modelled. No pipette, tips, tray or tool dock in this scene yet.
- The arms' joint drives are placeholders (largest joint error while holding the pose: 0.02 rad).

## 8. First skill in the new scene: load a tube into the rotor (2026-11-10)

`sim/load_rotor.py`: the right arm takes a closed tube from the work stand, carries it to the centrifuge, lowers
it into rotor position 0 along the 45 degree bore, lets go with the rim 6.5 mm above its seat, and withdraws.

Result of the run that passed (one run, one fixed start, nothing randomised): after release the tube slid home by
its own weight and stayed there when the fingers withdrew: tip 0.25 mm from its seat, axis 0.11 degrees from the
bore's. Video: `data/scene_v2/load_rotor/load_rotor.mp4` (outside the repository).

What it took:
1. First run failed. Flat fingers closed on the rim and lid edge, which stand 0.8-0.9 mm proud of the body; the
   tube swung in the grip and ended lying on the rotor. Fix: each fingertip now has a 5 mm gripping pad at its end
   and stands back 1.5 mm above it, so the pads hold the body right under the rim (`cad/build.py: finger`).
2. Second run loaded the tube, then a step that pressed the lid with the closed fingers threw the 1 g tube out of
   the bore. That step is removed.

Open points from this skill:
- Motion is inverse kinematics all the way, including the last centimetres into the bore.
- The tube still pivots in the pads while carried: 11 degrees off the bore's axis above the bore, 1.9 degrees at
  release (the bore straightened it). The pads are flat; a V-groove is the usual remedy and is not modelled.
- Whether a real tube slides home by itself in an 11.0 mm bore is not something this simulation can settle; the
  friction between tube and rotor is a guessed value.
- Tools: by the user's decision each arm keeps its own tool, so the tool changer is no longer part of the plan.

## 9. Fable in the control loop in the new scene (2026-11-10)

Inputs, as the user set them: pictures from the camera on each arm's end effector, pictures from one fixed
third-person camera, and the robot's own state (joint angles, rail and lift, finger travel, and the tool and
camera poses that follow from them). No object positions. Fable chooses a target coordinate for a tool point; the
arm gets there by inverse kinematics along a straight line, as an arm's own controller does.
Also given to Fable: equipment dimensions (tube, rotor) and where each camera sits on its wrist.

- `sim/loop2_server.py`: holds the scene and waits for commands; the stand's position and the rotor's angle are
  drawn at random per seed and written only to a private file for scoring.
- `sim/loop2_client.py`: sends a command; helpers to enlarge part of a picture, to triangulate a point seen in two
  pictures, and to project a point into a picture.

First episode (seed 1), driven by Fable in this session from the pictures alone: take the closed tube from the work
stand and load it into an empty rotor position.
- Result from the private score: success. Tube tip 0.25 mm from its seat, axis 0.06 degrees from the bore's.
  14 commands, 54 s of simulated motion. Video: `data/scene_v2/loop/ep_s1/third_person.mp4`.
- How it went: found the tube by triangulating its lid from the third-person and right-wrist pictures (rays met
  within 0.4 mm; true position was 1.5 mm away); grasped under the rim; used the left arm's camera from two
  positions to triangulate the rotor's hub and four lids, fitted the rotor's axis and angle (51.5 degrees against
  the true 51.9), chose an empty position on the far side; carried the tube there tilted to 45 degrees; corrected
  2.4 mm sideways from the wrist picture and the finger readings; advanced in steps of 5 to 12 mm while watching
  the tube enter the bore; released with about 10 mm of body still showing; the tube slid home.
- What this does not show: one episode only; the thinking between commands took minutes of real time; the height
  of the rotor face from the pictures was uncertain by several millimetres, which was absorbed by going in step
  by step with the wrist camera.
- Model weakness found: the gripper's two fingers are independent force-limited slides, so the held tube shifted
  1.75 mm sideways when the hand tilted. A real parallel gripper's fingers are geared together. To fix.

### Correction to section 9 (same day): the first in-the-loop episode does not count

The user saw the arms collide in the video. Checked from the recorded joint angles with a sphere model of both
arms: from command 7 on (carrying the tube to the centrifuge) the right arm's forearm overlapped the left arm's
upper arm by up to 79 mm. The simulator let the arms pass through each other, so the tube was loaded by a motion
that is not physically possible. The episode is not a success.

Changes:
- The third-person camera now faces the robot from beyond the bench, to one side, so the whole robot, both end
  effectors, the bench items and the inside of the centrifuge are in one picture (confirmed by the user).
- `robot/clearance.py`: gap between the two arms, and between each arm and the robot's own column and cross beam,
  from joint angles only. `sim/loop2_server.py` stops a move before the arms come within 20 mm of each other or an
  arm touches the robot's own frame, stops when an arm is pressing on something (a joint falling behind its
  command), reports the gap after every command, and no longer scores an episode as a success if the arms ever
  overlapped.

### Second in-the-loop episode (seed 3), with the guards and the new third-person view: not completed

- No arm overlap this time: the idle arm was parked in front of the bench and the robot slid along the rail so
  the gripper arm faced the centrifuge. Smallest gap between the arms in the episode: 201 mm.
- The tube was found (rays met within 0.1 mm), gripped centred and lifted.
- The contact stop worked: carrying the tube toward the rotor, the right arm's elbow came down onto the front of
  the centrifuge; the move stopped ("pressing on something") and the third-person picture showed the elbow on the
  housing. Raising the lifting column cleared it.
- The episode then stalled: the right arm's second joint was at its limit (-264.8 of -265 degrees). The arm had
  been started in a folded-over configuration and the server only follows the neighbouring joint solution, so it
  could not finish turning the tube to the bore's angle. The tube was not loaded.

To fix before the next episode: start the arms in a configuration with room on every joint; give Fable a command
to change an arm's configuration in free space; pace turns by angular speed (a fast turn also tripped the contact
stop once, by lagging); let the contact stop wait for the arm to settle before deciding.
