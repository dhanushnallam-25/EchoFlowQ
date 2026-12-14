"""Paper audit: recompute open-set router metrics from the saved models, add the missing cosine KTA,
and check threshold calibration for leakage. Nothing is retrained.

Outputs results/metrics/paper_audit.json (and caches Multilingual-16 clip embeddings in
results/embeddings/multilingual16_embeddings.npz so the expensive ECAPA pass runs once).

Usage (project root):  .venv\\Scripts\\python.exe -m scripts.paper_audit
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.hf_utils import PROJECT_ROOT
from src.diarization.speaker_assigner import build_routers

MET = PROJECT_ROOT / "results/metrics"
FEAT = PROJECT_ROOT / "data/processed/features"
ML_META = PROJECT_ROOT / "data/metadata/multilingual_splits.csv"
ML_EMB = PROJECT_ROOT / "results/embeddings/multilingual16_embeddings.npz"
K10_UNK_CAL, K10_UNK_TEST = ["unk_01", "unk_02"], ["unk_03", "unk_04", "unk_05"]


def l2(E):
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def centered_kta(K, y):
    n = len(y)
    H = np.eye(n) - 1.0 / n
    L = (y[:, None] == y[None, :]).astype(float)
    Kc, Lc = H @ K @ H, H @ L @ H
    return float(np.sum(Kc * Lc) / (np.linalg.norm(Kc) * np.linalg.norm(Lc)))


def open_set(router, Ek, yk, Eu):
    ik, sk = router.scores(Ek)
    iu, su = router.scores(Eu)
    acc_k = (sk >= router.tau)
    ccr = float(np.mean(acc_k & (np.asarray(ik) == yk)))
    trr = float(np.mean(su < router.tau))
    auroc = float(roc_auc_score(np.r_[np.ones(len(sk)), np.zeros(len(su))], np.r_[sk, su]))
    return {"tau": float(router.tau), "closed_acc": float(np.mean(np.asarray(ik) == yk)), "CCR": ccr, "TRR": trr,
            "FAR": 1 - trr, "AUROC": auroc, "n_known": int(len(yk)), "n_unknown": int(len(su)),
            "pred_known": [int(i) if s >= router.tau else -1 for i, s in zip(ik, sk)],
            "pred_unknown": [int(i) if s >= router.tau else -1 for i, s in zip(iu, su)]}


def calibrate_tau(router, Ek, yk, Eu):
    """Algorithm 'threshold calibration': smallest tau maximising (CCR + TRR) / 2 on calibration data."""
    ik, sk = router.scores(Ek)
    _, su = router.scores(Eu)
    best, best_t = -1.0, None
    for t in np.unique(np.r_[sk, su]):
        b = 0.5 * (np.mean((sk >= t) & (np.asarray(ik) == yk)) + np.mean(su < t))
        if b > best + 1e-12:
            best, best_t = b, float(t)
    return best_t, float(best)


def kannada10():
    r = np.load(FEAT / "ecapa_raw.npz", allow_pickle=True)
    labels = [str(x) for x in r["label_names"]]
    Xtr, ytr, Xte, yte = r["X_train"], r["y_train"], r["X_test"], r["y_test"]
    Xu, su = r["X_unknown"], np.array([str(s) for s in r["spk_unknown"]])
    ids = {s: set(map(str, r[f"ids_{s}"])) for s in ("train", "val", "test", "unknown")}
    leak = {f"{a}&{b}": len(ids[a] & ids[b]) for a in ids for b in ids if a < b}
    norms = np.linalg.norm(Xtr, axis=1)

    routers = build_routers("kannada10")
    tau = json.load(open(MET / "diarization_results.json", encoding="utf-8"))["routers_tau"]
    for k, rt in routers.items():
        rt.tau = float(tau[k])
    Eu_test = Xu[np.isin(su, K10_UNK_TEST)]
    res = {k: open_set(rt, Xte, yte, Eu_test) for k, rt in routers.items()}

    # cosine KTA on the training set (linear kernel of L2-normalised 192-D ECAPA)
    Xn = l2(Xtr.astype(np.float64))
    kta_cos = centered_kta(Xn @ Xn.T, ytr)
    return {"labels": labels, "res": res, "kta_cosine": kta_cos, "embedding_norm_min_max": [float(norms.min()), float(norms.max())],
            "clip_id_overlap": leak, "unknown_cal_speakers": K10_UNK_CAL, "unknown_test_speakers": K10_UNK_TEST,
            "unknown_cal_test_speaker_overlap": sorted(set(K10_UNK_CAL) & set(K10_UNK_TEST)),
            "tau_source": "results/metrics/diarization_results.json routers_tau (tuned on validation mixtures + unk_01/02)"}


def ml16():
    df = pd.read_csv(ML_META)
    if ML_EMB.exists() and len(np.load(ML_EMB)["emb"]) == len(df):
        E = np.load(ML_EMB)["emb"]
    else:
        import soundfile as sf
        from src.features import ecapa
        ecapa.load_encoder()
        E = np.stack([ecapa.embed(sf.read(PROJECT_ROOT / p, dtype="float32")[0]) for p in df.filepath])
        ML_EMB.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ML_EMB, emb=E, clip_id=df.clip_id.to_numpy(str), split=df.split.to_numpy(str))
    routers = build_routers("multilingual")
    labels = routers["cosine"].labels
    lab = {s: i for i, s in enumerate(labels)}
    y = np.array([lab.get(s, -1) for s in df.speaker_label])
    m = {s: (df.split == s).to_numpy() for s in ("train", "val", "test", "impostor_cal", "impostor_test")}
    res = {k: open_set(rt, E[m["test"]], y[m["test"]], E[m["impostor_test"]]) for k, rt in routers.items()}
    # re-derive tau on val + impostor_cal only, to confirm the stored tau never saw impostor_test
    recal = {}
    for k, rt in routers.items():
        t, b = calibrate_tau(rt, E[m["val"]], y[m["val"]], E[m["impostor_cal"]])
        recal[k] = {"stored_tau": float(rt.tau), "recalibrated_tau_val_cal": t, "balanced_acc_cal": b}
    Xn = l2(E[m["train"]].astype(np.float64))
    kta_cos = centered_kta(Xn @ Xn.T, y[m["train"]])
    sp = {s: set(df.speaker_label[m[s]]) for s in m}
    fp = {s: set(df.filepath[m[s]]) for s in m}
    lg = {s: sorted(set(df.language[m[s]])) for s in ("impostor_cal", "impostor_test")}
    return {"res": res, "kta_cosine": kta_cos, "tau_recalibration": recal,
            "impostor_speaker_overlap_cal_test": sorted(sp["impostor_cal"] & sp["impostor_test"]),
            "impostor_languages": lg,
            "filepath_overlap": {f"{a}&{b}": len(fp[a] & fp[b]) for a in fp for b in fp if a < b},
            "enrolled_in_impostor_sets": sorted((sp["impostor_cal"] | sp["impostor_test"]) & sp["train"])}


def main():
    out = {"kannada10": kannada10(), "multilingual16": ml16()}
    (MET / "paper_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for name, d in out.items():
        print(f"\n=== {name} ===  KTA_cosine(train) = {d['kta_cosine']:.3f}")
        for k, v in d["res"].items():
            print(f"  {k:10s} tau={v['tau']:.3f}  acc={v['closed_acc']:.3f}  CCR={v['CCR']:.3f}  TRR={v['TRR']:.3f}  "
                  f"FAR={v['FAR']:.3f}  AUROC={v['AUROC']:.3f}")
        for key in ("clip_id_overlap", "unknown_cal_test_speaker_overlap", "impostor_speaker_overlap_cal_test",
                    "impostor_languages", "filepath_overlap", "enrolled_in_impostor_sets", "tau_recalibration",
                    "embedding_norm_min_max"):
            if key in d:
                print(f"  {key}: {d[key]}")


if __name__ == "__main__":
    main()
