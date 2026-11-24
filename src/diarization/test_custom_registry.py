"""Verification: live speaker registration → recognised by name in a multi-speaker meeting (no retraining).

Uses a temporary registry (results/custom_speakers is untouched). The enrolled voice is `en_imp` — an
English speaker the trained SVM / quantum models have never seen — enrolled from 2 of its clips that are
NOT part of test_mix_en_to_kn, then the meeting is processed with the classical and the quantum router.

Usage (project root):  .venv\\Scripts\\python.exe -m src.diarization.test_custom_registry
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.hf_utils import PROJECT_ROOT
from src.diarization.custom_registry import CustomRegistry, RegistrationError
from src.pipeline.echoflow_pipeline import EchoFlowPipeline
from src.speech.languages import GNANI_ALL

MIX = PROJECT_ROOT / "data/processed/mixtures/test_mix_en_to_kn"
NAME, TARGET_SPK = "Dhanush", "en_imp"


def time_share(segments, ref, who, label_pred) -> float:
    """Share of `who`'s reference speech time whose predicted label satisfies label_pred."""
    ok = tot = 0.0
    for t in ref:
        if not who(t["speaker"]):
            continue
        tot += t["end"] - t["start"]
        for s in segments:
            o = max(0.0, min(t["end"], s["end_sec"]) - max(t["start"], s["start_sec"]))
            if o and label_pred(s["speaker_id"]):
                ok += o
    return ok / tot if tot else 0.0


def main() -> None:
    meta = json.loads(MIX.with_suffix(".json").read_text(encoding="utf-8"))
    ref, in_mix = meta["turns"], {t["clip_id"] for t in meta["turns"]}
    df = pd.read_csv(PROJECT_ROOT / "data/metadata/multilingual_splits.csv")
    pool = df[(df.speaker_label == TARGET_SPK) & ~df.clip_id.isin(in_mix)].sort_values("clip_id")
    enroll = pool.head(2)
    checks = []

    with tempfile.TemporaryDirectory() as tmp:
        reg = CustomRegistry(Path(tmp) / "reg")
        # -- registry rules
        for bad, kw in (("Unknown-7", {}), ("", {}), ("Asha", {"gender": "Other"})):
            try:
                reg.add(bad, kw.get("gender", "Female"), [PROJECT_ROOT / enroll.filepath.iloc[0]]); rej = False
            except RegistrationError:
                rej = True
            checks.append((f"reject invalid registration {bad or '(empty)'!r} {kw or ''}", rej))
        short = np.zeros(8000, np.float32)
        try:
            reg.add("Short", "Female", [(short, 16000)]); rej = False
        except RegistrationError:
            rej = True
        checks.append(("reject sample without enough speech", rej))

        # -- enroll from a file path + raw WAV bytes (as st.audio_input / st.file_uploader deliver)
        samples = [PROJECT_ROOT / enroll.filepath.iloc[0], (PROJECT_ROOT / enroll.filepath.iloc[1]).read_bytes()]
        rec = reg.add(NAME, "Male", samples)
        checks.append((f"enrolled {NAME}: {rec['n_samples']} samples, {rec['n_chunks']} chunks, {rec['speech_sec']}s speech, "
                       f"chunk consistency {rec['chunk_consistency']}", len(reg) == 1 and rec["n_chunks"] >= 2))
        try:
            reg.add(NAME.lower(), "Male", samples); dup = False
        except RegistrationError:
            dup = True
        checks.append(("duplicate name rejected (case-insensitive)", dup))
        checks.append(("persisted: registry.json + embeddings.npz reload", len(CustomRegistry(reg.root)) == 1))

        pipe = EchoFlowPipeline(custom_registry_dir=reg.root)
        for clf, tgt in (("Classical RBF-SVM (192-D)", "Kannada"), ("Hybrid Quantum-Classical SVM (6 Qubits)", "English")):
            r = pipe.run(MIX.with_suffix(".wav"), tgt, clf, source_language="Auto-Detect", speaker_model="multilingual")
            hit = time_share(r["segments"], ref, lambda s: s == TARGET_SPK, lambda p: p == NAME)
            false_pos = time_share(r["segments"], ref, lambda s: s != TARGET_SPK, lambda p: p == NAME)
            others_ok = time_share(r["segments"], ref, lambda s: s != TARGET_SPK, lambda p: p != NAME)
            voices = {s.get("tts_voice") for s in r["segments"] if s["speaker_id"] == NAME}
            sims = [s["custom_similarity"] for s in r["segments"] if s["speaker_id"] == NAME]
            print(f"\n=== {clf} → {tgt}: {NAME} similarity {min(sims, default=0):.3f}–{max(sims, default=0):.3f} ===")
            for s in r["segments"]:
                print(f"  [{s['start_sec']:5.1f}–{s['end_sec']:5.1f}] {s['speaker_id']:10s} via {s['match_source']:10s} "
                      f"cos={s['custom_similarity'] if s['custom_similarity'] is not None else float('nan'):.3f} | {s['transcript'][:45]:45s} | {s.get('tts_voice')}")
            tag = "quantum" if "Quantum" in clf else "classical"
            checks += [(f"{tag}: {NAME}'s speech labelled '{NAME}' ({hit * 100:.0f}% of his time)", hit >= 0.8),
                       (f"{tag}: nobody else labelled '{NAME}' ({false_pos * 100:.1f}% of others' time)", false_pos <= 0.05),
                       (f"{tag}: other speakers' time not taken over ({others_ok * 100:.0f}% keep their own labels)", others_ok >= 0.9),
                       (f"{tag}: {NAME} voiced with a male TTS voice {sorted(v for v in voices if v)}", bool(voices) and all(v in GNANI_ALL["M"] or "Neural" in str(v) for v in voices if v)),
                       (f"{tag}: output audio written", (PROJECT_ROOT / r["output_audio_path"]).exists())]

        reg.delete(NAME)
        r = pipe.run(MIX.with_suffix(".wav"), "English", "Classical RBF-SVM (192-D)", source_language="Auto-Detect",
                     speaker_model="multilingual", synthesize_voice=False)
        back = time_share(r["segments"], ref, lambda s: s == TARGET_SPK, lambda p: p.startswith("Unknown"))
        checks.append((f"after removal: {NAME} gone, his turns back to Unknown ({back * 100:.0f}%)",
                       len(CustomRegistry(reg.root)) == 0 and all(s["speaker_id"] != NAME for s in r["segments"]) and back >= 0.8))

    print("\n=== Custom speaker registry verification ===")
    for msg, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    print(f"{sum(ok for _, ok in checks)}/{len(checks)} passed")
    if not all(ok for _, ok in checks):
        raise SystemExit("custom registry test FAILED")


if __name__ == "__main__":
    main()
