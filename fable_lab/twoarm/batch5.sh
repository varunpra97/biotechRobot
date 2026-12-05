#!/usr/bin/env bash
# Run a queue of local-model episodes one after the other (one simulator at a time beside the model's server).
#   bash fable_lab/twoarm/batch5.sh <batch dir>
# <batch dir>/queue.txt: one episode per line: <task> <recipe name> <episode name> <seed>
# Writes in <batch dir>: status.jsonl (one row per finished episode, from the simulator's private scoring),
# batch.log, and FINISHED at the end. Recipes are NOT changed while a batch runs: that is what makes its rates mean
# something.
#
# When a recipe stops for the teacher (exit 3), crashes or runs out of time, this writes <batch dir>/WAITING (what is
# asked) and waits, simulator idling, for the keeper to write <batch dir>/RESUME with one word:
#   point     Fable has answered the point call (teacher5.py has been run): run the recipe again
#   takeover  Fable has finished the episode itself and sent quit
#   abandon   nobody finishes it: quit and score it as it stands
# After 110 minutes without RESUME the episode is quit and marked "teacher did not come".
cd "$(dirname "$0")/../.." || exit 9
export PATH="$PATH:/c/Windows/System32"
B=$1
PY=../.venv-vlm/Scripts/python.exe
ISAAC=../.venv-isaac/Scripts/python.exe
MODEL_AND_DESKTOP_MB=4800          # the model's server (3.3 GB) + the desktop: more than this is someone else's job

log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$B/batch.log"; }
used_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' \r' | head -1; }
health() { curl -s -m 8 http://127.0.0.1:8763/health | grep -q '"ok": *true'; }

while read -r task recipe ep seed <&3; do
  [ -z "$task" ] && continue
  grep -q "\"task\": \"$task\", \"episode\": \"$ep\"" "$B/status.jsonl" 2>/dev/null && continue
  E=../data/twoarm/$task/episodes
  D=$E/$ep
  if [ -e "$D" ]; then log "$task $ep: folder exists, skipped"; continue; fi
  until health; do log "model server not answering: waiting"; echo "{\"kind\": \"model server down\"}" > "$B/WAITING"; sleep 60; done
  [ -f "$B/WAITING" ] && rm -f "$B/WAITING"
  u=$(used_mb)
  while [ -z "$u" ] || [ "$u" -gt $MODEL_AND_DESKTOP_MB ]; do log "card busy ($u MiB): waiting 15 min"; sleep 900; u=$(used_mb); done
  mkdir -p "$E/_logs"
  log "$task $ep seed $seed: start (card $u MiB)"
  t0=$(date +%s)
  OMNI_KIT_ACCEPT_EULA=YES $ISAAC fable_lab/twoarm/server.py --out "$D" --seed "$seed" --task "$task" --idle_s 7200 > "$E/_logs/$ep.log" 2>&1 &
  SIM=$!
  help=none
  while true; do
    /usr/bin/timeout -k 20 5400 bash fable_lab/twoarm/run_recipe.sh "$task" "$recipe" "$ep" > "$B/last_run.txt" 2>&1
    rc=$?
    [ $rc -eq 0 ] && break
    if [ $rc -eq 9 ]; then help="no simulator"; break; fi
    if [ $rc -eq 3 ]; then kind=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['kind'])" "$D/need_teacher.json"); else kind="crash (exit $rc)"; fi
    log "$task $ep: recipe stopped, $kind"
    $PY -c "import json,sys; print(json.dumps({'task': sys.argv[1], 'episode': sys.argv[2], 'seed': int(sys.argv[3]), 'kind': sys.argv[4], 'dir': sys.argv[5]}))" "$task" "$ep" "$seed" "$kind" "$D" > "$B/WAITING"
    w=0
    until [ -f "$B/RESUME" ] || [ $w -ge 6600 ]; do sleep 5; w=$((w + 5)); done
    ans=$(tr -d ' \r\n' < "$B/RESUME" 2>/dev/null)
    rm -f "$B/RESUME" "$B/WAITING"
    log "$task $ep: keeper says '${ans:-nothing after 110 min}'"
    case "$ans" in
      point) help="point"; continue ;;
      takeover) help="takeover"; break ;;
      abandon) help="abandoned"; $PY fable_lab/twoarm/client.py "$D" send '{"op": "quit"}' > /dev/null 2>&1; break ;;
      *) help="teacher did not come"; $PY fable_lab/twoarm/client.py "$D" send '{"op": "quit"}' > /dev/null 2>&1; break ;;
    esac
  done
  # the simulator scores the episode as it quits
  for i in $(seq 1 90); do kill -0 $SIM 2>/dev/null || break; sleep 2; done
  if kill -0 $SIM 2>/dev/null; then log "$task $ep: simulator did not quit, killed"; kill $SIM 2>/dev/null; sleep 5; help="$help; simulator killed"; fi
  wait $SIM 2>/dev/null
  $PY fable_lab/twoarm/batch5_row.py "$task" "$ep" "$seed" "$recipe" "$help" $(( $(date +%s) - t0 )) >> "$B/status.jsonl"
  log "$task $ep: $(tail -1 "$B/status.jsonl" | cut -c1-260)"
  sleep 10
done 3< "$B/queue.txt"
date > "$B/FINISHED"
log "queue finished"
