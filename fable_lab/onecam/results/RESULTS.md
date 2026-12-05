# One wrist camera, two tasks: Fable alone, then a small model with Fable as fallback

2026-11-24/25. Simulation only (Isaac Sim), one modelled RealSense D405 on the wrist (colour + depth), every layout seen
for the first time. Every "done" below is the scoring's verdict from the simulator's true positions, which no driver
and no recipe can read. Raw lines: `results.jsonl`; per-episode teacher costs: `<episode>/teacher_costs.jsonl`.

Tasks: **USB** = plug a USB-A plug into a sideways socket. **Tube** = take a capped tube from the work stand, seat it
in the centrifuge's rotor, let go and get clear, take it out again, stand it back in its hole.

## 1. Before: Fable 5.2 drives every step

| Task | Episode (seed) | Done | Commands | Fable tokens | Minutes |
|---|---|---|---|---|---|
| USB | fable_01 (11), empty notes | yes | 10 | 134k | 12.6 |
| USB | fable_02 (12) | yes | 23 | 227k | 31.7 |
| USB | fable_03 (13) | yes | 6 | 169k | 20.3 |
| Tube | fable_01 (11), empty notes | NO: tube thrown during the carry | 28 | 301k | 35.7 |
| Tube | fable_02 (12) | yes | 34 | 252k | 51.2 |
| Tube | fable_03 (13) | yes (came back leaning 1.4 deg) | 19 | 300k | not comparable (*) |

(*) a training run shared the graphics card during this episode and slowed the simulator 10-fold.

Per episode: USB 177k tokens on average, tube 284k.

## 2. Teaching the small model (one-off cost)

- Labels: every pixel Fable identified in its six episodes, spread to the episodes' other pictures through the depth
  picture. Plus picture tours of 14 more layouts, one or two pictures of each marked by Fable (USB 328k tokens for
  8 tours, the first four over-analysed; tube 158k for 6 tours) and spread the same way. 167 USB and 146 tube pictures.
- Model: Qwen3-VL-4B with a LoRA adapter, 4-bit, on the RTX 3080 Ti: 37 minutes of training alone on the card,
  3.2 GB and about 4-5 seconds per picture when serving.

Median error of its points on held-out pictures (1280 x 720), in pixels:

| Thing | Untrained | Round 1 | Round 2 |
|---|---|---|---|
| USB socket opening | 41.1 | 2.6 | 3.6 |
| USB plug grip | 38.1 | 2.5 | 3.4 |
| USB plug shell tip | 46.9 | 3.8 | 3.4 |
| Tube cap | - | 5.3 | 5.1 |
| Rotor hub centre | 28.0 | 3.2 | 2.7 |
| Stand's empty hole | - | said "not in view" every time | 1.6 |
| Empty rotor bore nearest the middle | 123 | 73 | 108 |

Round 2 = trained again with Fable's answers from the first three tube recipe episodes (section 3). The empty rotor
bore was never learned; the recipe does not use it (it reads the bores from depth round the ring, given the hub).

## 3. After: the small model fills in "where is X", a recipe measures and moves, Fable only when a check fails

### USB: 9 of 9 layouts done, no Fable call

| Episode (seed) | Model | Done | Commands | Small-model calls | Fable calls | Minutes | In (mm) | Off to the side (mm) |
|---|---|---|---|---|---|---|---|---|
| rc_201 (201) | round 1 | yes | 14 | 4 | 0 | 4.9 | 9.94 | 0.12 |
| rc_202 (202) | round 1 | yes | 13 | 4 | 0 | 5.1 | 9.97 | 0.15 |
| rc_203 (203) | round 1 | yes | 14 | 5 | 0 | 6.2 | 9.95 | 0.12 |
| rc_204 (204) | round 1 | yes | 13 | 4 | 0 | 6.0 | 9.92 | 0.09 |
| rc_205 (205) | round 1 | yes | 15 | 4 | 0 | 5.6 | 9.91 | 0.06 |
| rc_206 (206) | round 1 | yes | 14 | 4 | 0 | 5.5 | 9.96 | 0.15 |
| rc_207 (207) | round 2 | yes | 15 | 4 | 0 | 6.4 | 9.92 | 0.09 |
| rc_208 (208) | round 2 | yes | 13 | 4 | 0 | 6.3 | 9.96 | 0.14 |
| rc_209 (209) | round 2 | yes | 15 | 4 | 0 | 6.0 | 9.93 | 0.10 |

Fable tokens per episode: 177k before, 0 after. (rc_203 stopped once at its first look because of a weakness in the
recipe's face fit, not a wrong point; the program was fixed and no Fable call was made.)

### Tube round trip

| Episode (seed) | Model | Done | Commands | Small-model calls | Fable calls | Fable tokens | Seated in rotor, from fully down (mm) | Back in stand, from fully down (mm) / tilt |
|---|---|---|---|---|---|---|---|---|
| rc_201 (201) | round 1 | yes | 24 (a) | 6 | 1 point | 64k | 0.27 | 0.28 / 0.9 deg |
| rc_202 (202) | round 1 | yes | 23 | 5 | 1 point + 1 takeover (3 commands) | 156k | 0.27 | 0.27 / 1.0 deg |
| rc_203 (203) | round 1 | yes | 22 | 6 | 1 point | 61k | 0.28 | 0.27 / 0.8 deg |
| rc_204 (204) | round 1 | yes | 22 | 6 | 1 point | 62k | 0.28 | 0.28 / 0.9 deg |
| rc_205 (205) | round 2 | yes | 22 | 6 | 0 | 0 | 0.27 | 0.27 / 0.7 deg |
| rc_206 (206) | round 2 | yes, after Fable closed the lid | 29 | 6 | 1 takeover (8 commands) | 181k | 0.39 | 0.27 / 0.9 deg |
| rc_207 (207) | round 2 | yes | 22 | 5 | 1 takeover (6 commands) | 144k | 0.26 | 0.27 / 0.7 deg |
| rc_208 (208) | round 2 | yes | 29 (b) | 6 | 0 (b) | 0 | 0.25 | 0.27 / 0.7 deg |
| rc_209 (209) | round 2, final recipe | yes | 22 | 6 | 0 | 0 | 0.27 | 0.27 / 0.9 deg |
| rc_210 (210) | round 2, final recipe | yes | 22 | 6 | 0 | 0 | 0.28 | 0.27 / 0.7 deg |
| rc_211 (211) | round 2, final recipe | yes | 22 | 6 | 0 | 0 | 0.27 | 0.27 / 0.7 deg |

(a) two of the 24 were caused by an error in the recipe program (it lifted a second time when resumed) and its repair.
(b) the recipe stopped at the take-out with a 2.4 N grip and asked for a takeover. It was NOT handed to Fable: I
changed the program (see section 4) and resumed the same episode; seven of the 29 commands are that stop and resume.

An episode on the final recipe takes 14-18 minutes of clock time with the simulator (about 3 minutes of robot time);
the small model answers 6 pictures in about 16 seconds in all.

| | Layouts | Done | Fable point calls | Fable takeovers | Fable tokens per episode |
|---|---|---|---|---|---|
| Before: Fable alone | 3 | 2 | - | - | 284k |
| Round 1 model | 4 | 4 | 4 | 1 | 86k |
| Round 2 model (all seven) | 7 | 7 | 0 | 2 | 46k |
| Round 2 model, final recipe only (last three) | 3 | 3 | 0 | 0 | 0 |

One-off teaching cost on top, in Fable tokens: the six Fable-only episodes (USB 531k, tube 853k), the tour markings
(USB 328k, tube 158k), and for the tube the 7 calls above (668k), which also became training data and recipe fixes.

## 4. Where the small model drove alone, and where Fable was needed

**USB.** The small model drove alone in all nine layouts: its three points (socket opening, plug grip, plug tip) in
4-5 pictures per episode were right every time, and every check the recipe makes passed.

**Tube.** The small model's part is four things: the tube's cap, the stand's empty hole, the rotor's hub, an empty
rotor bore.

| Where | What happened | How often | What was done about it |
|---|---|---|---|
| Stand's empty hole (after the pick) | Round 1 model said "not in view"; it had seen 11 pictures of the hole | every round 1 episode (4 of 4) | Fable answered that one picture each time (60-64k tokens); its four answers went into training; the round 2 model found the hole in all 7 episodes (1.6 px on the held-out one) |
| Empty rotor bore | The model's points land on the ring but not on a mouth (73-108 px off) | every episode | Not a Fable call: the recipe reads how the rotor is turned from the depth picture round the ring, given the hub (which the model finds to 3 px). The model's bore point is logged but nothing depends on it |
| Lowering back into the stand (rc_202) | The tube's tip was 1.1 mm off the hole; it went in tilted and slid in the jaws; push fell to 2.8 N; recipe stopped | 1 | Fable took over: 3 commands (open, lift, quit), 96k. Recipe now measures the tip by depth and shifts, and reads the cap's height before deciding |
| Lowering back into the stand (rc_206) | Tube came back leaning 1.9 deg across the jaws; the hole straightened the body against the held lid; the lid came unlatched and sprang open on release; the final check failed | 1 | Fable took over: closed the lid with the shut jaws, 8 commands, 181k. Recipe now lets every tube go 4-5 mm above the bottom so it drops home |
| Take-out from the rotor (rc_207) | Grip 7.5 N instead of 10.5; 6.3 N after the pull; recipe's limit was 7 N | 1 | Fable took over: 6 commands, 144k; it found the tube was held squarely all along. Recipe now accepts 4 N or more if a depth check shows the tube square |
| Take-out from the rotor (rc_208) | Grip 2.4 N twice; recipe asked for a takeover | 1 | Not handed to Fable: I changed the program (close further in steps) and resumed; the grip reached 4.4 N and held to the end |

What Fable was for, in short: in round 1, one perception gap that more examples closed; after that, only places
where the recipe's mechanics were not yet good enough, never a wrong point from the small model.

**Open weakness.** The take-out grip on a seated cap is sometimes light (2.4-7.5 N instead of 10.5 N: 2 of 11 recipe
episodes, and one Fable-only episode). Why is not known. Closing further raises the push only a little (2.3 to 4.4 N
in rc_208); my first explanation of it was wrong and the teacher's observation in rc_207 was right. The final recipe
got through rc_208 at 4.4 N, just over its 4 N limit, so this step can still fail on another layout.

**Stops that were my program's fault, not the model's or Fable's:** rc_201 (tube) lifted twice when resumed after
the point call; rc_203 (USB) could not fit the socket's face at first look because a second face of the block was in
the depth readings. Both fixed, no Fable call made.

## 5. What is not shown here

- Simulation only. The modelled camera is cleaner than a real D405: no trouble with shiny metal or clear plastic,
  sharper depth edges. The real robot's calibration, backlash and gripper are not in it.
- Small numbers: 9 USB layouts and 11 tube layouts after training; one object set, one bench, one lighting.
- The recipes are written for these two tasks. A new task needs Fable-only episodes first, then its own recipe.
- The recipes changed while they were being run (each change is listed in section 4 with the episode that caused
  it), so the later tube episodes ran a better program than the earlier ones, not only a better model.
