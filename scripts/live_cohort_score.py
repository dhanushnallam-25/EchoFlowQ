"""Score the Tier-4 live-cohort run against a ground-truth annotation.

Reference: results/live_cohort/reference.csv with columns  start_s,end_s,speaker  (one row per true turn;
speaker = exact enrolled name, or a name that is not enrolled).
Hypothesis: results/live_cohort/turns.csv written by scripts/live_cohort_eval.py.

Reports
  * turn-level accuracy: each hypothesis turn's label vs the reference speaker covering most of it;
  * temporal attribution accuracy: share of reference speech time whose hypothesis label is correct;
  * per-speaker recognition (time-weighted), cosine margins to theta_R;
  * threshold sweep of theta_R using the logged per-turn cosines (cos_<name> columns);
  * leave-one-speaker-out open-set test: remove speaker k from the registry (drop its cosine column) and check
    that k's turns are rejected (Unknown) instead of being given another enrolled name.
Output: results/live_cohort/score.json
Usage (project root):  .venv\\Scripts\\python.exe -m scripts.live_cohort_score
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.hf_utils import PROJECT_ROOT

D = PROJECT_ROOT / "results/live_cohort"


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def ref_label(ref: pd.DataFrame, s: float, e: float) -> tuple[str | None, float]:
    best, cov = None, 0.0
    for _, r in ref.iterrows():
        o = overlap(s, e, r.start_s, r.end_s)
        if o > cov:
            best, cov = r.speaker, o
    return best, cov / max(e - s, 1e-9)


def decide(row, names, thr):
    sc = {n: row[f"cos_{n}"] for n in names if pd.notna(row[f"cos_{n}"])}
    if not sc:
        return "Unknown", np.nan
    n = max(sc, key=sc.get)
    return (n if sc[n] >= thr else "Unknown"), sc[n]


def score(hyp: pd.DataFrame, ref: pd.DataFrame, labels: list[str], enrolled: set[str]) -> dict:
    """labels: predicted label per hypothesis turn ('Unknown...' = rejected)."""
    ok_t, tot_t, ok_n, n = 0.0, 0.0, 0, 0
    per = {}
    for (_, h), lab in zip(hyp.iterrows(), labels):
        r, frac = ref_label(ref, h.start_s, h.end_s)
        if r is None:
            continue
        truth = r if r in enrolled else "Unknown"
        pred = "Unknown" if str(lab).startswith("Unknown") else lab
        dur = h.end_s - h.start_s
        good = pred == truth
        ok_n += good; n += 1
        # temporal: only the overlapped part counts toward the reference speaker's time
        for _, rr in ref.iterrows():
            o = overlap(h.start_s, h.end_s, rr.start_s, rr.end_s)
            if o <= 0:
                continue
            t2 = rr.speaker if rr.speaker in enrolled else "Unknown"
            d = per.setdefault(rr.speaker, {"time": 0.0, "correct": 0.0, "labels": {}})
            d["time"] += o; d["correct"] += o * (pred == t2); d["labels"][pred] = d["labels"].get(pred, 0.0) + o
            tot_t += o; ok_t += o * (pred == t2)
    for d in per.values():
        d["accuracy"] = d["correct"] / max(d["time"], 1e-9)
        d["labels"] = {k: round(v, 2) for k, v in sorted(d["labels"].items(), key=lambda x: -x[1])}
    return {"turn_accuracy": ok_n / max(n, 1), "n_turns_scored": n, "temporal_accuracy": ok_t / max(tot_t, 1e-9),
            "scored_time_s": tot_t, "per_speaker": per}


def main() -> None:
    hyp = pd.read_csv(D / "turns.csv")
    ref = pd.read_csv(D / "reference.csv")
    run = json.load(open(D / "pipeline_run.json", encoding="utf-8"))
    names = [c[4:] for c in hyp.columns if c.startswith("cos_")]
    thr0 = float(run["custom_threshold"])
    out = {"theta_R": thr0, "reference_speakers": sorted(ref.speaker.unique()), "enrolled": names,
           "pipeline": score(hyp, ref, hyp.predicted.tolist(), set(names))}
    sweep = {}
    for thr in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.68, 0.70, 0.75):
        labs = [decide(r, names, thr)[0] for _, r in hyp.iterrows()]
        s = score(hyp, ref, labs, set(names))
        sweep[str(thr)] = {"turn_accuracy": s["turn_accuracy"], "temporal_accuracy": s["temporal_accuracy"]}
    out["threshold_sweep_segment_cosine"] = sweep
    loo = {}
    for k in names:
        rest = [n for n in names if n != k]
        labs = [decide(r, rest, thr0)[0] for _, r in hyp.iterrows()]
        s = score(hyp, ref, labs, set(rest))
        pk = s["per_speaker"].get(k)
        loo[k] = {"held_out_time_s": round(pk["time"], 2) if pk else 0.0,
                  "held_out_rejected_share": round(pk["labels"].get("Unknown", 0.0) / pk["time"], 4) if pk else None,
                  "held_out_labels": pk["labels"] if pk else {}, "others_temporal_accuracy": None}
        others = [v for kk, v in s["per_speaker"].items() if kk != k]
        if others:
            loo[k]["others_temporal_accuracy"] = round(sum(v["correct"] for v in others) / sum(v["time"] for v in others), 4)
    out["leave_one_out"] = loo
    # same leave-one-out test at the Streamlit app's current default threshold (0.50), per-turn cosine decision
    loo50 = {}
    for k in names:
        rest = [n for n in names if n != k]
        labs = [decide(r, rest, 0.50)[0] for _, r in hyp.iterrows()]
        pk = score(hyp, ref, labs, set(rest))["per_speaker"].get(k)
        loo50[k] = {"held_out_time_s": round(pk["time"], 2), "rejected_share": round(pk["labels"].get("Unknown", 0.0) / pk["time"], 4),
                    "labels": pk["labels"]} if pk else None
    out["leave_one_out_theta_0.50"] = loo50
    (D / "score.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    p = out["pipeline"]
    print(f"theta_R={thr0}: turn accuracy {p['turn_accuracy']:.3f} ({p['n_turns_scored']} turns), "
          f"temporal accuracy {p['temporal_accuracy']:.3f} over {p['scored_time_s']:.1f}s")
    for spk, d in sorted(p["per_speaker"].items()):
        print(f"  {spk:11s} {d['time']:6.1f}s  acc {d['accuracy']:.3f}  labels {d['labels']}")
    print("sweep:", {k: round(v["temporal_accuracy"], 3) for k, v in sweep.items()})
    print("leave-one-out rejected share:", {k: v["held_out_rejected_share"] for k, v in loo.items()})


if __name__ == "__main__":
    main()
