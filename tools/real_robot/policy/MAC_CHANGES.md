# Changes to make in the robot program on the robot's computer (MacBook)

For whoever (person or Claude session) owns the program that drives the real arm with Fable in the loop and
serves its web page. Goal: the local model on the GPU computer drives first, Fable is the fallback, and a button
on the web page chooses between "Fable in the loop" (as before) and "Local model first". Read `README.md` here first.

`<PC>` below is the GPU computer's address and port, for example `http://10.0.0.17:8770`.
Check it answers: `curl -m 3 <PC>/health`.

1. **Keep the way back.** Commit the current Fable-in-the-loop program as it is, then make a new branch for this
   work (`local-model-driver`). If the program lives in a clone of this repository, base the branch on your work
   merged with `origin/local-model-driver`; otherwise copy `policyio.py`, `episodes.py`, `client.py`, `drive.py`
   into the program (they need only numpy and OpenCV). Going back to Fable only is then a `git checkout` of the
   old branch.

2. **Recorder, in both modes.** One `drive.Shared`. The camera thread calls
   `shared.put_picture(colour_bgr, depth_u16)`; the control loop calls
   `shared.put_robot(q_deg[7], cmd_deg[7], driver="fable" | "leader" | "local")` (degrees, in the order of
   `rebot_dm_common.JOINTS`). Wrap every episode:

       rec = drive.Recorder(shared, "episodes", task_text, rate_hz=30).start()
       ...
       folder = rec.stop(success=True_or_False)          # Fable's or a person's judgement
       try:
           client.PolicyClient("<PC>").upload_episode(folder)
       except client.PolicyError as e:
           ...                                           # an unreachable PC must never stop the robot program

   Episodes that Fable drives, recorded this way, are what the local model learns from. Use exactly the same
   task text every time for the same task.

3. **The switch.** `mode = drive.ModeStore(<a file>, default="fable")`. On the web page: one control with two
   states, "Fable in the loop" and "Local model first (Fable fallback)", showing the current state, backed by a
   GET and a POST endpoint in the framework the page already uses (`mode.get()`, `mode.set("fable" | "local")`).
   Read the mode at the start of each task, not in the middle of a move. Also show who is driving now and the
   last reason Fable was called.

4. **Local mode.**

       out = drive.run_local(task=task_text, client=client.PolicyClient("<PC>"), shared=shared,
                             read_q=..., send_cmd=..., judge=..., takeover=...,
                             limits_deg=(low, high), max_speed_deg_s=60, stop=<the page's stop event>)

   - `judge(reason, text)`: one Fable call on the current picture that returns `"done"`, `"continue"` or `"takeover"`.
   - `takeover(reason, text)`: the existing Fable-in-the-loop routine, finishing the task from where the arm is.
     It keeps calling `shared.put_robot(..., driver="fable")`, so its moves are recorded as new lessons.
   - Before starting, call `client.PolicyClient("<PC>").health()`. If the PC is unreachable, has no model
     (`"model": null`) or does not list the task, run the task with Fable as before and say so on the page.
   - `run_local` never switches a motor on or off and stays inside `limits_deg`. Keep the program's own
     motor on/off, joint limits and stop handling exactly as they are.

5. **Do not start any motion while making these changes.** The first runs on the real arm are done by the user,
   at low speed, with a hand on the power.

What the GPU computer's side needs to know afterwards: how Fable is called (and the format of its answers), the
camera mode and depth scale, the control loop's rate, the task text, and how many episodes were uploaded.
