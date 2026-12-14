"""Tier-4 evaluation: author-recorded live cohort (sample_recording_dataset/).

1. Enroll every per-speaker sample (<Name>.mp3, ~61 s each) into a *dedicated* custom registry
   (results/live_cohort/registry; the Streamlit app's registry is left untouched), using the exact file names.
2. Run the unchanged EchoFlowPipeline on Final_test.mp3 (VAD -> ECAPA-TDNN -> AHC -> registry (Tier 1) ->
   trained open-set router (Tier 2) -> Prisma ASR indic-auto -> translation -> TTS).
3. For every output turn, re-embed the turn's speech and log its cosine to every enrolled centroid, so that
   threshold sweeps and leave-one-speaker-out open-set tests can be scored without re-running the pipeline.

Outputs: results/live_cohort/{enrollment.json, pipeline_run.json, turns.csv}
Scoring against the ground-truth annotation is done by scripts/live_cohort_score.py.

Usage (project root):  .venv\\Scripts\\python.exe -m scripts.live_cohort_eval [--threshold 0.68]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.hf_utils import PROJECT_ROOT
from src.diarization.custom_registry import CustomRegistry, _decode, l2, speech_chunks
from src.features.ecapa import embed, load_encoder
from src.pipeline.echoflow_pipeline import EchoFlowPipeline

DATA = PROJECT_ROOT / "sample_recording_dataset"
OUT = PROJECT_ROOT / "results/live_cohort"
REG = OUT / "registry"
SR = 16_000


def enroll(names: list[str]) -> dict:
    if REG.exists():
        shutil.rmtree(REG)
    reg = CustomRegistry(REG)
    info = {}
    for n in names:
        t = time.perf_counter()
        rec = reg.add(n, "Male", [DATA / f"{n}.mp3"])
        info[n] = {k: rec.get(k) for k in ("id", "n_chunks", "speech_sec", "chunk_consistency")} | {"enroll_s": round(time.perf_counter() - t, 2)}
    reg.reload()
    ids = {s["name"]: s["id"] for s in reg.list()}
    M = np.stack([reg.centroids[ids[n]] for n in names])
    return {"speakers": info, "centroid_cosine": (M @ M.T).round(4).tolist(), "order": names}


def turn_scores(wav: np.ndarray, segs: list[dict], reg: CustomRegistry, names: list[str]) -> np.ndarray:
    ids = {s["name"]: s["id"] for s in reg.list()}
    M = np.stack([reg.centroids[ids[n]] for n in names])
    S = np.full((len(segs), len(names)), np.nan)
    for i, s in enumerate(segs):
        x = wav[int(s["start_sec"] * SR):int(s["end_sec"] * SR)]
        try:
            chunks = speech_chunks(x) if len(x) >= int(1.5 * SR) else []
        except IndexError:          # speech_chunks() fails when a turn yields a single sub-1.5 s chunk
            chunks = []
        if not chunks and len(x) >= int(0.5 * SR):
            chunks = [x]
        if chunks:
            e = l2(np.mean(l2(np.stack([embed(c, SR) for c in chunks])), axis=0))
            S[i] = M @ e
    return S


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.68, help="registry theta_R (paper value 0.68)")
    ap.add_argument("--target", default="English")
    ap.add_argument("--reuse-run", action="store_true", help="re-score an existing registry + pipeline_run.json")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in DATA.glob("*.mp3") if p.stem.lower() != "final_test")
    load_encoder()
    if a.reuse_run:
        res = json.load(open(OUT / "pipeline_run.json", encoding="utf-8"))
    else:
        print("enrolling:", names)
        enr = enroll(names)
        (OUT / "enrollment.json").write_text(json.dumps(enr, indent=2), encoding="utf-8")
        for n, v in enr["speakers"].items():
            print(f"  {n:11s} chunks={v['n_chunks']:3d} speech={v['speech_sec']:6.2f}s consistency={v['chunk_consistency']}")
        pipe = EchoFlowPipeline(custom_registry_dir=REG)
        t = time.perf_counter()
        res = pipe.run(DATA / "Final_test.mp3", target_language=a.target, classifier="Classical RBF-SVM (192-D)",
                       source_language="Auto-Detect", speaker_model="kannada10", synthesize_voice=True,
                       use_custom_registry=True, custom_threshold=a.threshold)
        res["wall_clock_s"] = round(time.perf_counter() - t, 2)
        (OUT / "pipeline_run.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    wav = _decode(DATA / "Final_test.mp3")
    S = turn_scores(wav, res["segments"], CustomRegistry(REG), names)
    rows = []
    for i, r in enumerate(res["segments"]):
        rows.append({"turn": i + 1, "start_s": r["start_sec"], "end_s": r["end_sec"], "duration_s": r["duration_sec"],
                     "predicted": r["speaker_id"], "match_source": r["match_source"],
                     "custom_similarity": r.get("custom_similarity"), "margin": r.get("confidence_margin"),
                     "detected_language": r.get("source_language"), "transcript": r.get("transcript"),
                     "translation": r.get("translation"), "tts_backend": r.get("tts_backend"),
                     **{f"cos_{n}": (None if np.isnan(S[i, j]) else round(float(S[i, j]), 4)) for j, n in enumerate(names)}})
    pd.DataFrame(rows).to_csv(OUT / "turns.csv", index=False, encoding="utf-8")
    print(f"\n{len(rows)} turns, {res['n_clusters']} clusters, latency {res['latency_s']}, RTF {res['real_time_factor']}")
    for r in rows:
        best = max(names, key=lambda n: -1 if r[f'cos_{n}'] is None else r[f'cos_{n}'])
        print(f"  {r['start_s']:7.2f}-{r['end_s']:7.2f}  {r['predicted']:12s} sim={r['custom_similarity']}  "
              f"best={best}:{r[f'cos_{best}']}  lang={r['detected_language']}  | {str(r['transcript'])[:70]}")


if __name__ == "__main__":
    main()
