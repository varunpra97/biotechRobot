#!/usr/bin/env bash
# Run (or resume) a recipe on an episode whose simulator is already started as its own job.
#   bash fable_lab/twoarm/run_recipe.sh <task> <recipe name, e.g. transfer> <episode name>
# Waits for the simulator's task.json, sends the first look if no command has been sent yet, then runs the recipe.
# Exit code: the recipe's (0 done, 3 needs the teacher).
cd "$(dirname "$0")/../.." || exit 9
D=../data/twoarm/$1/episodes/$3
for i in $(seq 1 150); do [ -f "$D/task.json" ] && break; sleep 2; done
[ -f "$D/task.json" ] || { echo "no simulator for $D"; exit 9; }
[ -f "$D/out_0000.json" ] || ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/client.py "$D" send '{"op": "look"}' > /dev/null
../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_$2.py "$D" >> "../data/twoarm/$1/episodes/_logs/$3_recipe.log" 2>&1
rc=$?
tail -12 "../data/twoarm/$1/episodes/_logs/$3_recipe.log" | cut -c1-700
echo "recipe exit $rc"
exit $rc
