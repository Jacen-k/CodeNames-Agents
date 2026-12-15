
import json, sys, os
import numpy as np
from shared import load_func

MAX_COUNT = int(os.environ.get("MAX_COUNT", 6))
MIN_LINK = float(os.environ.get("MIN_LINK", 0.18))
MARGIN = float(os.environ.get("MARGIN", 0.0))
MARGIN_ADD = float(os.environ.get("MARGIN_ADD", 00))
ASS_BONUS = float(os.environ.get("ASS_BONUS", 0.05))
OPP_BONUS = float(os.environ.get("OPP_BONUS", 0.0))

top_n = 300

def past_clues(req):
    used = set()
    for h in req.get("history", []) or []:
        c = (h.get("clue") or h.get("word")) if isinstance(h, dict) else None
        if isinstance(c, dict):
            c = c.get("word")
        if isinstance(c, str):
            used.add(c.lower())
    return used

def stem(w):
    return w[:-1] if w.endswith("s") else w

def give_clue(req, kv, unit):
    team = req["team"]
    live = [c for c in req["board"] if not c["revealed"] and c["word"] in kv.key_to_index]
    words = [c["word"] for c in live]
    mine = np.array([c["type"] == team for c in live])
    ass = np.array([c["type"] == "assassin" for c in live])
    opp = ~mine & ~ass

    if not mine.any():
        return "thing", 1

    cand = np.array([i for i, k in enumerate(kv.index_to_key) if k.isalpha()])

    W = unit[[kv.key_to_index[w] for w in words]]
    sims = unit[cand] @ W.T
    sims = sims + ASS_BONUS * ass + OPP_BONUS * opp

    order = np.argsort(-sims, axis=1)
    ss = np.take_along_axis(sims, order, axis=1)
    ss = np.concatenate([ss, np.full((len(ss),1), -1.0, np.float32)], axis=1)

    lead = np.cumprod(mine[order], axis=1).sum(axis=1)

    rows = np.arange(len(cand))

    used = past_clues(req)
    keys = kv.index_to_key
 
    def legal(i):
        k = keys[cand[i]]
        return k not in used and not any(
            w in k or k in w or stem(w) == stem(k) for w in words)
 
    def best_legal(val):
        for i in np.argsort(-val)[:200]:
            if val[i] <= -1e8:
                return None
            if legal(i):
                return int(i)
        return None
 
    left_mine, left_opp = int(mine.sum()), int(opp.sum())
    risk = 0.6 if left_mine > left_opp else (1.3 if left_mine < left_opp else 1.0)
    best, best_val = None, -1e9
    for n in range(1, min(MAX_COUNT, left_mine) + 1):
        bad = ss[rows, np.minimum(lead, ss.shape[1] - 1)]
        margin = ss[:, n - 1] - bad
        need = (MARGIN + MARGIN_ADD * (n - 1)) * risk
        elig = (lead >= n) & (ss[:, n - 1] >= MIN_LINK) & (margin >= need)
        val = np.where(elig, n + 3 * margin, -1e9)
        i = best_legal(val)
        if i is not None and val[i] > best_val:
            best_val, best = float(val[i]), (keys[cand[i]], n)
    if best:
        return best
    sc = np.where(mine, sims, -1).max(axis=1)
    i = best_legal(sc)
    return (keys[cand[i]] if i is not None else "thing"), 1


if __name__ == "__main__":
    req = json.load(sys.stdin)
    kv, unit = load_func()
    clue, count = give_clue(req, kv, unit)
    print(json.dumps({"clue": clue, "count": count}))