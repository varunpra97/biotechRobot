# Sources for the scene-2 design

Web research done 2026-11-10 by helper agents. "S" = stated on a manufacturer or reseller page, "E" = estimated or
third-party. Prices are reseller snapshots. Nothing was downloaded into the project.

## 1. Arms, tool changers, grippers, lid opening (single-arm search)

### Arms
| Arm | Reach / payload / repeatability | Flange | Price | In Isaac Sim assets |
|---|---|---|---|---|
| Franka Research 3 | 855 mm / 3 kg / < +-0.1 mm (S) | DIN ISO 9409-1-A50 (S) | on request; about EUR 25k / USD 27-30k (E) | yes (FR3, Panda) |
| UR3e | 500 mm / 3 kg / +-0.03 mm (S) | ISO 9409-1-50-4-M6 (S) | USD 30,852 at Vention (S) | yes |
| UR5e | 850 mm / 5 kg / +-0.03 mm (S) | ISO 9409-1-50-4-M6 (S) | USD 34,527 at Vention (S) | yes |
| UFACTORY xArm 6 | 700 mm / 5 kg / +-0.1 mm (S) | ISO 9409-1-50-4-M6 (S) | USD 8,399-8,594 (S) | yes |
| UFACTORY xArm 7 | 700 mm / 3.5 kg / +-0.1 mm (S) | same (E) | USD 9,999-10,194 (S) | yes |
| UFACTORY 850 | 850 mm / 5 kg / +-0.02 mm (S) | same (E) | USD 8,999, 2-3 month lead (S) | yes |
| Kinova Gen3 7-DoF | 902 mm / 4 kg (S) / +-0.1 mm (E) | own interface (E) | EUR 31.6-34.2k for the 6-DoF (S) | yes (7-DoF) |
| Dobot CR5A | 900 mm / 5 kg / +-0.02 mm (S) | not confirmed | USD 20.3-35.3k (S) | not listed |

### Tool changers
| Product | How it locks | Payload / mass | Electrical pass-through | Price |
|---|---|---|---|---|
| TripleA WINGMAN | automatic, purely mechanical (robot motion at a holder; no air, no power) (S) | 33 kg / 260 g, 30 mm high (S) | 8-pin M8 module (S) | EUR 2,603 two-way automatic kit (S) |
| Nordbo NTC-E10 | automatic, electromagnetic 24 V, no air (S) | 10 kg / 531 g; 5 Nm static moment (S) | optional 8-pin (S) | not found |
| ATI QC-11 | pneumatic (S) | 16 kg / 245 g (S) | add-on modules (S) | not found |
| OnRobot Quick Changer, SmartShift Light | manual only (S) | | | USD 1,243 / EUR 650 (S) |

WINGMAN on a Franka flange is not documented; only the bolt pattern matches.

### Small electric grippers that take custom fingertips
| Gripper | Stroke / force / mass | Price |
|---|---|---|
| Franka Hand | 80 mm / 70 N continuous / 730 g; fingers exchangeable (S) | with the arm |
| Robotiq Hand-E | 50 mm / 20-185 N / 1 kg; custom tips on 2 screws + dowel (S) | USD 4,675-7,250 (S) |
| OnRobot 2FG7 | 38 mm / 20-140 N / 1.1 kg (S) | EUR 4,078 (S) |
| Schunk EGK 25 | 26.5 mm per jaw / 20-50 N / 0.62 kg (S) | EUR 2,200-2,600 (S) |
| DH-Robotics PGE-50-26 | 26 mm / 8-50 N / 0.42 kg (S) | USD 1,560 (S) |

### Opening and closing snap-cap (flip-lid) tubes
- Hamilton FlipTube + FlipTube Tool: the only commercial product found; needs Hamilton's own tubes (S).
- Yaskawa CSDA10F dual-arm lab robot: opening/closing Eppendorf tubes is a stored motion. Patents US 9004560 / 9446525:
  one hand holds the tube, the other tilts the lid about its hinge, then pushes the lid's inner face to open fully;
  closing is a press on the cap (S).
- Jinno & Nonoyama, ROBOMECH Journal 2025: two-arm capper/decapper; one arm hooks and lifts the cap tab while the
  second presses the cap top so it does not pop and scatter droplets; worked on 15 tube types from 10 makers (S).
- Zwirnmann et al. 2023 (Franka + Franka Hand): 3D-printed fingers with cut-outs for top and side grasps of 1.5 mL
  tubes; snap caps left to bench fixtures (S).
- Forces: opening 18-33 N brand means for 1.5 mL tubes (Berger & Garvin, OH&S 2010); closing actuator sized at
  34.5 N by Jinno (covers 10 of 15 types), manual device peaks near 80 N. No Safe-Lock-specific figure found.

Links: franka.de/franka-hand; universal-robots.com datasheets; ufactory.cc; wiredworkers.io (WINGMAN);
robotiq.com Hand-E product sheet; hamiltoncompany.com fliptubes;
link.springer.com/article/10.1186/s40648-025-00306-5; link.springer.com/article/10.1186/s40648-024-00281-3;
arxiv.org/html/2302.03644v2; ohsonline.com/Articles/2010/07/01/Microcentrifuge-Tube-Ergonomics.aspx;
docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_robots_manipulator.html

## 2. Dimensions of the centrifuge, tubes, racks and the Franka Hand (dimension search)

### Eppendorf Centrifuge 5425 R and rotor FA-24x2 (operating manual, sections 9.3 and 10.1)
| Item | Value | Status |
|---|---|---|
| Width x depth x height, lid closed | 290 x 480 x 260 mm | stated |
| Height with the lid open | 508 mm | stated (search snippet only) |
| Weight without rotor / rotor weight | 21.0 kg / 797.5 g | stated |
| Clearance needed around the device | 300 mm | stated |
| Max radius at the 1.5/2 mL position | 84 mm | stated |
| Rotor bore diameter | 11 mm | stated |
| Rotor angle | 45 degrees | stated (reseller listing snippet) |
| Rotor outer diameter and height, depth below the deck, chamber opening, lid opening angle | not published | estimated from the photo |

### Eppendorf snap-cap tubes (technical data drawings), mm
| Dimension | Safe-Lock 1.5 mL | Safe-Lock 2.0 mL | Status |
|---|---|---|---|
| Body length, rim top to tip | 38.9 | 40 | stated |
| Inner depth | 37.8 | 39.1 | stated |
| Rim (flange) thickness | 2 | 2 | stated |
| Straight section below the rim | 20 | 32.3 | stated |
| Cone / round-bottom length | 16.9 | 5.7 | derived |
| Mouth inner diameter | 10.4 | 10.4 | stated |
| Body outer diameter below the rim | 10.8 | 10.8 | stated |
| Outer / inner diameter at the cone start | 10.7 / 8.7 | 10.5 / 8.8 | stated |
| Height x width, lid closed | about 41 x 20 | about 42 x 20 | stated |
| Height x width, lid open 90 degrees | about 59 x 19 | about 60 x 19 | stated |
| Rim edge to lid end, lid flat open | 37.2 | 37.2 | stated |
| Rim outer diameter | about 12.4 | | estimated (scaled from the drawing) |
| Lid plug diameter | about 10.7 | | estimated (scaled) |
| Cone outer diameter above the rounded tip | about 6 | | estimated (scaled) |
The lid plate's outer diameter is not dimensioned on the drawings.

### Dense racks for 1.5/2 mL tubes (no maker states the pitch; pitch = footprint / hole count)
| Format | Footprint x height, mm | Hole | Pitch |
|---|---|---|---|
| 80-place, 5 x 16 (Heathrow) | 225 x 67 x 28 (stated) | 11 mm (stated) | at most 14.0 x 13.4 (estimated) |
| 96-place, 8 x 12 (Bel-Art) | 213 x 114 x 27 (stated) | not stated | at most 17.8 x 14.3 (estimated) |
| 100-place storage box, 10 x 10 | 133 x 133 x 52 (stated) | 12.7 mm cell (stated) | at most 13.3 (estimated) |
| Opentrons 24-tube rack | 127.75 x 85.5 x 79.85 (stated) | | 19.89 x 19.28 (stated) |
The closed lid plus hinge spans 20-21 mm, so at 13-14 mm pitch lids overhang the neighbouring positions.

### Franka Hand (product manual R50010 v1.2)
Fingertips are user-exchangeable; the manual covers designing your own fingers. Finger-to-hand interface: 4x M4x12
screws. Stock finger 18 mm wide, stock fingertip pad 18 x 18 mm, 11 mm thick. Travel 80 mm, continuous grasping force
30-70 N, weight 730 g, outer size 63 x 205 x 127 mm. No arm or gripper was found that ships with fingers narrow
enough for a 13-14 mm pitch: the usual practice is custom fingertips on a parallel gripper.

Links: eppendorf.com operating manual Centrifuge 5425 R (product-media/doc/en/924635);
eppendorf.com technical data Eppendorf Tubes snap caps (product-media/doc/en/17238493);
heathrowscientific.com/microtube-racks-80-well; belart.com/96-well-microcentrifuge-tube-racks.html;
franka.de product manual Franka Hand R50010 1.2

## 3. Two arms on one vertical base on a mobile base (dual-arm search)

No integrated product meets every requirement. S = stated, E = estimated / aggregator figure.

| Robot | Arms: joints / reach / payload / repeatability | Lift | Base | Wrist | Price | Simulation model |
|---|---|---|---|---|---|---|
| RealMan dual-arm lifting platform (RMC-DA) | 6 (RM65) or 7 (RM75) / 610 mm / 5 kg / +-0.05 mm (S) | ONE column, 900 mm stroke (S) | AGV chassis, about 640 x 450 mm (E) | own gripper; flange not verified | EUR 95,999.95 incl. VAT, ships in about 3 weeks from Germany (S) | arm URDFs only (ros2_rm_robot); no platform model |
| MYBOTSHOP MMP DAR | 2x UFACTORY 850: 6 / 850 mm / 5 kg / +-0.02 mm (S) | two independent Z plates 0-500 mm, not one column (S) | Clearpath Ridgeback, omnidirectional, 100 kg (S) | ISO 9409 (S) | on request; EUR 110-160k (E) | URDF; Ridgeback, uf850 are Isaac Sim assets (S) |
| Rainbow Robotics RB-Y1 | 7 / 600 mm / 3 kg / +-0.05 mm (S, arm only) | 6-joint torso, > 50 cm (E) | differential or mecanum, 600 x 690 mm (S) | flange not found | 2024 pre-order about USD 65k research / 95k commercial (E); now on request | URDF + MJCF + vendor Isaac USD (S) |
| Franka FR3 Duo / Mobile FR3 Duo | 7 / 855 mm / 3 kg / +-0.1 mm (S) | none | Duo: fixed dual mount; Mobile: omni base 800 x 580 mm, 100 kg (S) | ISO 9409-1-A50 (S) | on request; listed as prototype / early access (S) | FR3 is an Isaac Sim asset |
| PAL TIAGo Pro | 7 / 960 mm / 3 kg / not published (elastic actuators) | 35 cm (S) | mecanum 50 x 72 cm (S) | ISO 9409-1 (S) | about USD 90k (E) | ROS description packages |
| Galaxea R1 Pro | 7 / about 620 mm / 3.5 kg / +-0.5 mm (E): too coarse | torso | omni | own gripper | about USD 70k (E) | URDF |
| AgileX Cobot Magic | 6 / 626 mm / 1.5 kg / +-0.1 mm (S) | none | Tracer base | own gripper | USD 30,110 (S) | PiPER arm model |
| Trossen Mobile AI | 6 / 700 mm / 1.5 kg / about 1 mm (E): too coarse | none | | own gripper | USD 33,696 (S) | yes |

### Catalogue parts
| Part | Key facts | Price |
|---|---|---|
| UFACTORY 850 / xArm 7 | 850 / 700 mm, 5 / 3.5 kg, +-0.02 / +-0.1 mm, ISO 9409 flange (S) | USD 8,999 / 9,999 (S) |
| Franka FR3 | 855 mm, 3 kg, +-0.1 mm, 17.8 kg (S) | USD 29.2k at Vention to about 39k with hand (S) |
| Ewellix LIFTKIT column | 500-1400 mm stroke, 1500 N, +-1 mm; sold for ONE cobot, two-arm moment rating not found (S) | USD 6.4-6.6k (S) |
| igus drylin 7th axis (floor rail) | up to 3 m, +-0.3 mm (S) | not found |
| UFACTORY linear motor | 700 mm, +-5 um, 200 kg (S) | USD 4,000 (S) |
| Clearpath Ridgeback | omnidirectional, 100 kg (S) | USD 37.5k (S) |
| AgileX Ranger Mini 3 | 75-120 kg depending on source (S) | about USD 13.7k (S) |
| MiR250 | 250 kg; docks to +-3 mm on a marker (S) | on request |
A Vention "Mobile Workstation for Dual Franka FR3" appeared in search at USD 66,670 but the page could not be opened.

### Accuracy at the bench after driving
A mobile base alone stops within about 5-10 mm (KUKA KMR iiwa +-5 mm; the Liverpool mobile chemist 10 mm / 0.5 deg).
Lab robots recover sub-millimetre accuracy with a marker on each device seen by a wrist camera, or by touching a
reference block under force control (+-0.12 mm reported), or both. A fixed floor rail largely removes the problem.

Links: mybotshop.de/Realman-Embodied-Dual-arm-Lifting-Platform_1; docs.mybotshop.de/mmp_ridgeback.html;
rainbow-robotics.com/en/products/mobile-humanoid/rb-y-series/rb-y1; franka.de/fr3-duo; franka.de/mobile-fr3-duo;
ufactory.cc/products; vention.com (LIFTKIT part 1990); Burger et al., Nature 2020 (mobile robotic chemist);
frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1462717

## 4. Cheaper arms (search for arms under the UFACTORY 850's USD 8,999)

Requirements used: 6+ joints, maker-stated repeatability +-0.1 mm or better, reach about 600 mm or more, payload about
1.5 kg or more, sold new with a visible price. S = stated, E = estimated.

| Arm | Price | Reach / payload / repeatability | Mass | Wrist flange | In Isaac Sim assets | Note |
|---|---|---|---|---|---|---|
| Fairino FR3 | USD 6,099 (Top3DShop); EUR 4,599 net (Welectron) (S) | 622 mm / 3 kg / +-0.02 mm (S) | about 15 kg | 4x M6 + 6 mm pin (S); ISO 50 designation not confirmed | no | separate control box; URDF folder in the maker's frcobot_ros2 repository |
| Fairino FR5 | USD 6,999 (Top3DShop) (S) | 922 mm / 5 kg / +-0.02 mm (S) | about 22 kg | as FR3 | no | as FR3 |
| UFACTORY xArm 6 | USD 8,399-8,594 (S, snippet) | 700 mm / 5 kg / +-0.1 mm (S) | 12.2 kg | ISO 9409-1-50-4-M6 (S) | yes | repeatability at the limit |
| Elephant myCobot Pro 630 | USD 6,999 (S) | 630 mm / 2 kg / +-0.1 mm (S) | 8.8 kg | not found | no | no advantage over the FR3 |
| Dobot Nova 2 | USD 8,655 (S, snippet) | 625 mm / 2 kg / +-0.05 mm (S) | 11 kg | not found | no | barely cheaper than the 850 |
| AgileX PiPER | USD 2,499 (S, snippet) | 626 mm / 1.5 kg / +-0.1 mm (S) | 4.2 kg | proprietary | no | tool changer + gripper would use up to 84% of its payload; no independent accuracy data |
| Galaxea A1Z | USD 2,999 (S, one reseller, backordered) | 626 mm / 3 kg / +-0.1 mm | 5 kg | not listed | no | no maker datasheet found |

Rejected: too coarse (Trossen WidowX AI 1 mm, igus ReBeL +-1 mm, Lebai LM3 +-0.5 mm, Annin AR4 0.2 mm, myCobot 320
+-0.5 mm); too short or too weak (UFACTORY Lite 6 440 mm, Dobot Magician E6 450 mm / 0.75 kg, JAKA MiniCobo 1 kg);
five joints (xArm 5); dearer than the 850 (RealMan ECO65 USD 11.1k, Elite EC63 15.5k, JAKA Zu 3 19.5k, Dobot CR3A 22k).

Uncertain: resellers state +-0.02 mm for the FR3 while Fairino's catalogue lists +-0.05 mm for some variants; whether
US prices include tariffs; the Fairino flange's ISO designation (its tool changer is also sold for UR arms).

Links: top3dshop.com/product/fairino-fr3; top3dshop.com/product/fairino-fr5-robotic-arm;
welectron.com/Fairino-FR3-Robot-Arm; fairino-doc-en.readthedocs.io; github.com/FAIR-INNOVATION/frcobot_ros2;
global.agilex.ai/products/piper; ufactory.cc/products
