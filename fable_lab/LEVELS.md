# Levels of control for the lab robot

One idea, the two results we have for it, and what they mean for how this robot should be built.
Written 2026-11-10. Everything here is from simulation; nothing has run on a real arm.

## The idea

Give every decision to the cheapest level that can make it reliably, and keep the expensive levels for what only
they can do. At the top is a frontier model (Fable 5.2): the most capable, the slowest, the most costly per
decision. At the bottom is a boolean interlock on a wire: it can decide one thing, and it costs almost nothing.
Most decisions a running robot makes are routine and belong near the bottom.

Three rules make this work:

1. **Teach from the top, not in a chain.** Each level learns from the best teacher available, not from the level
   just above it. A copy of a copy loses accuracy at every step.
2. **The lowest levels are designed and tested, not learned.** Interlocks and joint position loops are small enough
   to be checked completely. That certainty is what they are for.
3. **Every level can hand a decision upward.** A cheap level that cannot say "this is not mine" fails silently.

## What we measured

Task: the two centrifuge skills, putting a tube into a rotor bore (insert) and taking it out (remove).
Both solvers were scored on the same 100 starts per skill, in the same simulator scene with the cameras present.

| | Fable-written controller | Small camera network |
|---|---|---|
| What it is | a program Fable 5.2 wrote | a network trained to copy that program |
| What it sees | the simulator's exact tube and bore positions | three small pictures (96, 84 and 112 pixels square: top, side, wrist) and the arm's own readings |
| Insert | **99 / 100** | **71 / 100** and **77 / 100** (same network, two runs) |
| Remove | **100 / 100** | **76 / 100** |
| Size | no weights | 784,587 weights, a 3.2 MB file |
| Time per decision | not timed (a few small matrix operations) | 3.3 ms on the CPU (Ryzen 9 5900); the control loop allows 67 ms |
| Training | none | 89 minutes per skill on the local RTX 3080 Ti (9.2 of 12 GB used) |
| Uses the Jacobian (IK-like) | yes, at every step | no; only its teacher did |

How the camera network was trained: the controller drives first and its episodes are recorded; then the network
drives while the controller, watching the same states, labels each step with what it would have done (imitation
with corrections, 12 rounds, 400,000 labelled steps per skill). No reinforcement learning.

Scores by how the episode started:

| Insert start | Controller | Camera network (two runs) |
|---|---|---|
| tube already in the bore | 29 / 30 | 24 and 27 / 30 |
| 2 to 6 cm from the bore | 41 / 41 | 33 and 34 / 41 |
| 6 to 15 cm | 19 / 19 | 9 and 11 / 19 |
| more than 15 cm | 10 / 10 | 5 and 5 / 10 |

| Remove start | Controller | Camera network |
|---|---|---|
| tube already held | 15 / 15 | 14 / 15 |
| hand less than 5 cm away | 58 / 58 | 46 / 58 |
| hand 5 to 15 cm away | 27 / 27 | 16 / 27 |

What the numbers say:

- **The copy lost about a quarter of the episodes.** 99 and 100 became 71 to 77.
- **The loss grows with distance.** The camera network is close to its teacher when little is left to do and at
  half its teacher's score on the longest carries.
- **The two skills fail differently.** On remove 22 of the 24 misses are outright failures, not stalls. Five
  failures were logged in detail: in four the tube was pushed out of the bore without being gripped, in one the
  gripper closed in the wrong place. On insert the network almost never drops the tube (1 or 2 episodes); it stops
  short and runs out of time (21 to 28 episodes).
- **A score from pictures is only good to about 5 points.** The same insert network scored 71 and 77 on the same
  starts; the likely cause is that the rendered pictures are not exactly repeatable from run to run. The
  controller, which does not use pictures, scored the same with and without the cameras in the scene.
- **It is cheap enough to run anywhere.** 3.3 ms per decision on the CPU, no GPU needed at run time. Cost is not
  what holds this level back; accuracy is.
- **The teacher is still the better level today**, but it only works where exact positions are available. On a real
  arm those have to come from somewhere.

Not established: whether more training rounds would close the gap. During training the insert network was still
improving in the last round (81% of its own episodes); the remove network had been flat between 68% and 79% for
eight rounds.

## How the levels should be laid out for this robot

| Level | Decides | How often | What should do it |
|---|---|---|---|
| 5. Experiment | turn a description into protocol steps; decide what to do when a result is unexpected | once per experiment | frontier model, with a rule-based planner for routine phrasings |
| 4. Supervision | look at a picture at fixed checkpoints: is the tube in the bore, did the tip take up liquid, is anything knocked over | a few times per protocol | frontier or mid-size vision model, called only at checkpoints and on alarms |
| 3. Gross motion | carry the hand to within a few centimetres of the target | every step of a skill | scripted motion planning, or a general learned policy on the local GPU |
| 2. Fine skills | the last few centimetres: grasp, insert, remove, place | 15 times a second | model-written controllers, fed by a small vision model (see below) |
| 1. Joint servo | hold each joint at its commanded angle | about 1000 times a second | the arm's own position loops |
| 0. Interlocks | stop on a limit or an emergency stop; never open the gripper with a tube in the air; lid closed before spin | always | boolean logic, wired or in firmware |

What the two results change in this design:

- **Split level 2 into seeing and acting.** The controller is nearly perfect when it knows where the tube and bore
  are; the network that goes straight from pictures to joint commands is not. So the small vision model should
  output positions (a handful of numbers) and the controller should act on them. Positions can be scored in
  millimetres against a tolerance, one camera at a time, which a joint command cannot. This is a recommendation from
  the two results, not something measured yet.
- **A 75% skill needs a level above it.** If a pictures-to-joints network is used at all, it must stop and hand up
  when it is not making progress (its insert failures are exactly this: it stalls, holding the tube). The controller
  is the fallback; a checkpoint picture at level 4 is the judge.
- **Keep gross motion out of the small network.** Its score falls with distance. Hand over to level 2 only inside a
  few centimetres.
- **Put the frontier model where it paid off: writing the controller.** That is the level-5 model producing a
  level-2 program, which then runs for nothing. It should not be in the 15-times-a-second loop.
- **Score every small model on the same starts as its teacher, more than once.** One run of 100 episodes from
  pictures is not enough to tell 71 from 77.
- **Do not learn levels 0 and 1.** Write them down and test them.

## What is missing

- The controller reads exact positions from the simulator. The vision model that would supply them on a real arm
  has not been built or scored as part of this comparison.
- The camera network has only seen simulator pictures, with fixed lighting and one bench layout.
- Each skill has its own network; nothing here says how one network would do on both.
- The handing-up signals (no progress, finger gap out of range, checkpoint picture disagrees) are listed but not
  wired between levels.

Files: `centrifuge/controllers.py` (the controller), `centrifuge/cam_env.py`, `cam_policy.py`, `cam_distill.py`
(cameras, network, training), `centrifuge/run_eval.py` (scoring). Result rows are in `results/cam_policy_results.jsonl`.
