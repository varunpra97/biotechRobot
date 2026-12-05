"""Turn a typed experiment description into a chain of primitives for scene 2 (two-arm robot, snap-cap tubes,
lidded centrifuge). Rule-based, no language model: each sentence or clause is matched against the few things the
new scene can do so far. Anything else is reported back as not available yet instead of being guessed at.

Same output shape as protocol.plan(), so the web page shows it the same way.
"""
from __future__ import annotations

import re

# primitive name -> (what it does, words that ask for it)
AVAILABLE = {
    "open_tube_lid": ("open the tube's snap lid (right arm holds the tube, left arm's hook lifts the tab)",
                      r"\b(open|uncap|unsnap)\b.*\b(tube|lid|cap)\b|\b(lid|cap)\b.*\bopen"),
    "load_rotor": ("take the tube from the work stand and put it into an empty position of the centrifuge rotor",
                   r"\b(load|put|place|insert|move)\b.*\b(centrifuge|rotor)\b|\bcentrifuge\b.*\btube\b"),
    "transfer": ("pipette reagent into the sample tube (new tip, draw from the reagent tube, dispense, eject the tip)",
                 r"\b(pipett|transfer|add|dispens|aspirat)\w*\b"),
}
NOT_YET = [
    (r"\b(close|shut|cap)\b.*\b(tube|lid|cap)\b", "closing a tube's lid"),
    (r"\b(remove|unload|take)\b.*\b(centrifuge|rotor)\b|\bout of the (centrifuge|rotor)\b", "taking a tube out of the rotor"),
    (r"\b(spin|centrifuge for|run the centrifuge)\b", "spinning the centrifuge"),
    (r"\brack\b", "taking a tube out of the full rack"),
    (r"\b(open|close)\b.*\bcentrifuge\b.*\blid\b|\bcentrifuge lid\b", "opening or closing the centrifuge's own lid"),
]
EXAMPLES = ["Open the tube, then add 100 uL of reagent to it.",
            "Open the tube.",
            "Load the tube into the centrifuge."]
SCENE = {"robot": "two Fairino FR5 arms on the sides of a height-adjustable column, on a rail along the bench; right arm: tube gripper, "
                  "left arm: lid tool (hook, suction cup) with a pipette channel and tip ejector",
         "objects": "one 1.5 mL snap-cap sample tube and an open reagent tube (1000 uL) in a work stand, 10 pipette tips, a waste bin, "
                    "a full 10 x 10 rack of tubes, a 24-place centrifuge with its lid open",
         "can_do": [v[0] for v in AVAILABLE.values()],
         "not_yet": [n for _, n in NOT_YET]}
VOLUME = r"(\d+(?:\.\d+)?)\s*(?:ul|µl|microlit)"


def plan(text):
    text = (text or "").strip()
    out = {"text": text, "scene": "2", "commands": [], "descriptions": [], "notes": [], "steps": [], "final": None, "error": None}
    if not text:
        out["error"] = "Nothing typed."
        return out
    clauses = [c.strip() for c in re.split(r"[.;\n]|,\s*then\b|\bthen\b|\band then\b", text, flags=re.I) if c.strip()]
    loaded = lid_open = False
    total = 0.0
    for c in clauses:
        low = c.lower()
        hit = next((name for name, (_, pat) in AVAILABLE.items() if re.search(pat, low)), None)
        missing = [n for pat, n in NOT_YET if re.search(pat, low)]
        if hit is None or (missing and hit != "load_rotor"):
            out["notes"].append(f'Not available in the new scene yet: "{c}"' + (f" ({', '.join(missing)})" if missing else ""))
            continue
        if hit in ("open_tube_lid", "transfer") and loaded:
            out["notes"].append(f'Skipped "{c}": the tube is in the rotor by then.')
            continue
        if hit == "load_rotor" and lid_open:
            out["notes"].append(f'Skipped "{c}": the tube would go into the rotor with its lid open, and closing a lid is not available yet.')
            continue
        k = len(out["commands"])
        if hit == "transfer":
            m = re.search(VOLUME, low)
            ul = float(m.group(1)) if m else 100.0
            if not m:
                out["notes"].append(f'No volume given in "{c}": using 100 uL.')
            if not 10 <= ul <= 200:
                out["notes"].append(f'Skipped "{c}": one transfer takes 10 to 200 uL.')
                continue
            if total + ul > 600:
                out["notes"].append(f'Skipped "{c}": more than 600 uL in all would overfill the sample tube.')
                continue
            total += ul
            if not lid_open:
                out["notes"].append("The sample tube's lid is opened first, so that it can be pipetted into.")
                out["steps"].append({"command": k, "prim": "open_tube_lid", "label": AVAILABLE["open_tube_lid"][0]})
                lid_open = True
            out["commands"].append({"prim": hit, "text": c, "ul": ul})
            out["descriptions"].append(f"Pipette {ul:g} uL of reagent into the sample tube")
            out["steps"] += [{"command": k, "prim": "attach_tip", "label": "put a new tip on the pipette"},
                             {"command": k, "prim": "aspirate", "args": {"ul": ul}, "label": f"draw {ul:g} uL from the reagent tube"},
                             {"command": k, "prim": "dispense", "label": "dispense into the sample tube"},
                             {"command": k, "prim": "eject_tip", "label": "eject the tip into the waste bin"}]
            continue
        if hit == "open_tube_lid":
            if lid_open:
                continue
            lid_open = True
        if hit == "load_rotor":
            if loaded:
                out["notes"].append(f'Skipped "{c}": there is one tube to load and it is already in the rotor.')
                continue
            loaded = True
        out["commands"].append({"prim": hit, "text": c})
        out["descriptions"].append(AVAILABLE[hit][0][0].upper() + AVAILABLE[hit][0][1:])
        out["steps"].append({"command": k, "prim": hit, "label": AVAILABLE[hit][0]})
    if not out["steps"]:
        out["error"] = "Nothing in this description can be done in the new scene yet. It can: " + "; ".join(SCENE["can_do"]) + "."
    return out


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(plan(" ".join(sys.argv[1:]) or EXAMPLES[0]), indent=1))
