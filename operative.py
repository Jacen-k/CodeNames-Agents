import json, sys, os
from shared import load_func

MIN_SIM = float(os.environ.get("MIN_SIM", 0.12))

BONUS_SIM = float(os.environ.get("BONUS_SIM", 9.0))

def give_guess(req, kv, unit):
    clue = req["clue"]["word"].lower()
    count = req["clue"]["count"]
    options = [c["word"] for c in req["board"] if not c["revealed"]]
    if clue not in kv.key_to_index:
        return options[:1]
    cv = unit[kv.key_to_index[clue]]
    sim = lambda w: float(unit[kv.key_to_index[w]] @ cv) if w in kv.key_to_index else -1.0
    ranked = sorted(options, key=sim, reverse=True)
    out = ranked[:1]
    for w in ranked[1:count]:
        if sim(w) < MIN_SIM:
            break
        out.append(w)
    if len(out) == count and len(ranked) > count and sim(ranked[count]) >= BONUS_SIM:
        out.append(ranked[count])
    return out


if __name__ == "__main__":
    req = json.load(sys.stdin)
    kv, unit = load_func()
    print(json.dumps({"guesses": give_guess(req, kv, unit)}))
            
