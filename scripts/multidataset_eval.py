"""Tiers 1-3 of the multi-dataset evaluation (no retraining; reads saved models and cached embeddings).

Tier 1  VoxCeleb backbone: verify the frozen speechbrain/spkrec-ecapa-voxceleb checkpoint (embedding size,
        number of VoxCeleb1/VoxCeleb2 training speakers, parameter count).
Tier 2  Kannada-10 (IndicVoices): open-set metrics of the four routers + cosine KTA (from paper_audit.json,
        re-checked here), same/different-speaker cosine statistics.
Tier 3  Multilingual-16 (IndicVoices 7 languages + LibriSpeech English): per-language closed-set accuracy,
        per-language CCR on enrolled test clips, per-language TRR on impostor-test clips.
Plus    cosine statistics of the author-recorded live cohort (3 s enrollment chunks).

Output: results/metrics/multidataset_summary.json
Usage (project root):  .venv\\Scripts\\python.exe -m scripts.multidataset_eval   (run scripts.paper_audit first)
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import torch

from src.data.hf_utils import PROJECT_ROOT
from src.diarization.custom_registry import _decode, l2, speech_chunks
from src.diarization.speaker_assigner import build_routers
from src.features.ecapa import embed, load_encoder

MET = PROJECT_ROOT / "results/metrics"
PM = PROJECT_ROOT / "pretrained_models/spkrec-ecapa-voxceleb"
SR = 16_000


def cos_stats(E: np.ndarray, y: np.ndarray) -> dict:
    E = l2(E.astype(np.float64))
    S = E @ E.T
    same = (y[:, None] == y[None, :]) & ~np.eye(len(y), dtype=bool)
    diff = y[:, None] != y[None, :]
    iu = np.triu_indices(len(y), 1)
    s, d = S[iu][same[iu]], S[iu][diff[iu]]
    # equal error rate of a cosine verifier on all pairs
    thr = np.unique(np.r_[s, d])
    far = np.array([(d >= t).mean() for t in thr]); frr = np.array([(s < t).mean() for t in thr])
    i = int(np.argmin(np.abs(far - frr)))
    return {"n_items": int(len(y)), "n_speakers": int(len(set(y.tolist()))), "same_pairs": int(len(s)), "diff_pairs": int(len(d)),
            "same_mean": float(s.mean()), "same_std": float(s.std()), "diff_mean": float(d.mean()), "diff_std": float(d.std()),
            "pair_eer": float((far[i] + frr[i]) / 2), "same": s.round(4).tolist(), "diff": d.round(4).tolist()}


def tier1() -> dict:
    hp = (PM / "hyperparams.yaml").read_text(encoding="utf-8")
    ids = re.findall(r"'(id\d{5})' =>", (PM / "label_encoder.ckpt").read_text(encoding="utf-8"))
    n_v1 = sum(int(i[2:]) >= 10000 for i in ids)            # VoxCeleb1 ids id10001-id11251, VoxCeleb2 id00012-id09272
    sd = torch.load(PM / "embedding_model.ckpt", map_location="cpu", weights_only=True)
    n_params = int(sum(v.numel() for v in sd.values() if hasattr(v, "numel") and v.dtype.is_floating_point))
    return {"model": "speechbrain/spkrec-ecapa-voxceleb", "n_mels": int(re.search(r"n_mels: (\d+)", hp).group(1)),
            "embedding_dim": int(re.search(r"lin_neurons: (\d+)", hp).group(1)),
            "channels": re.search(r"channels: (\[[^\]]+\])", hp).group(1),
            "training_speakers": len(ids), "voxceleb1_speakers": n_v1, "voxceleb2_speakers": len(ids) - n_v1,
            "embedding_model_float_params": n_params, "frozen": True}


def tier2() -> dict:
    audit = json.load(open(MET / "paper_audit.json", encoding="utf-8"))["kannada10"]
    raw = np.load(PROJECT_ROOT / "data/processed/features/ecapa_raw.npz", allow_pickle=True)
    res = {k: {m: v[m] for m in ("tau", "closed_acc", "CCR", "TRR", "FAR", "AUROC")} for k, v in audit["res"].items()}
    return {"routers": res, "kta_train": audit.get("kta_train_all_routers"),
            "n_utterances": int(len(raw["y_train"]) + len(raw["y_val"]) + len(raw["y_test"]) + len(raw["y_unknown"])),
            "cosine": cos_stats(raw["X_train"], raw["y_train"].astype(int))}


def tier3() -> dict:
    df = pd.read_csv(PROJECT_ROOT / "data/metadata/multilingual_splits.csv")
    E = np.load(PROJECT_ROOT / "results/embeddings/multilingual16_embeddings.npz")["emb"]
    rs = build_routers("multilingual")
    labels = rs["cosine"].labels
    lab = {s: i for i, s in enumerate(labels)}
    y = np.array([lab.get(s, -1) for s in df.speaker_label])
    te, it = (df.split == "test").to_numpy(), (df.split == "impostor_test").to_numpy()
    per = {}
    for k, r in rs.items():
        ik, sk = r.scores(E[te])
        _, su = r.scores(E[it])
        d = {}
        for lang in sorted(df.language.unique()):
            mk = (df.language[te] == lang).to_numpy()
            mu = (df.language[it] == lang).to_numpy()
            row = {"n_known": int(mk.sum()), "closed_acc": float(np.mean(np.asarray(ik)[mk] == y[te][mk])) if mk.any() else None,
                   "CCR": float(np.mean((sk[mk] >= r.tau) & (np.asarray(ik)[mk] == y[te][mk]))) if mk.any() else None,
                   "n_impostor_test": int(mu.sum()), "TRR": float(np.mean(su[mu] < r.tau)) if mu.any() else None}
            d[lang] = row
        per[k] = d
    tr = (df.split == "train").to_numpy()
    return {"per_language": per, "n_clips": int(len(df)), "split_counts": df.split.value_counts().to_dict(),
            "cosine": cos_stats(E[tr], y[tr])}


def live_cohort() -> dict:
    D = PROJECT_ROOT / "sample_recording_dataset"
    names = sorted(p.stem for p in D.glob("*.mp3") if p.stem.lower() != "final_test")
    E, y = [], []
    for i, n in enumerate(names):
        for c in speech_chunks(_decode(D / f"{n}.mp3")):
            E.append(embed(c, SR)); y.append(i)
    st = cos_stats(np.stack(E), np.array(y))
    st["names"] = names
    return st


def main() -> None:
    load_encoder()
    out = {"tier1_voxceleb_backbone": tier1(), "tier2_kannada10": tier2(), "tier3_multilingual16": tier3(),
           "tier4_live_cohort_enrollment": live_cohort()}
    (MET / "multidataset_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    t1 = out["tier1_voxceleb_backbone"]
    print("Tier 1:", {k: v for k, v in t1.items()})
    for key in ("tier2_kannada10", "tier3_multilingual16", "tier4_live_cohort_enrollment"):
        c = out[key]["cosine"] if "cosine" in out[key] else out[key]
        print(f"{key}: same {c['same_mean']:.3f}+/-{c['same_std']:.3f}  diff {c['diff_mean']:.3f}+/-{c['diff_std']:.3f}  "
              f"pair-EER {c['pair_eer']:.3f}  ({c['n_speakers']} spk, {c['n_items']} items)")
    for k, d in out["tier3_multilingual16"]["per_language"].items():
        print(" ", k, {l: (v["closed_acc"], v["CCR"], v["TRR"]) for l, v in d.items()})


if __name__ == "__main__":
    main()
