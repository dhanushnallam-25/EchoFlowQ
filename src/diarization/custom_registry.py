"""Live speaker registration: enroll a named voice from 1+ audio samples, recognise it without retraining.

Storage (results/custom_speakers/):
  registry.json   [{id, name, gender, n_samples, n_chunks, speech_sec, enrolled_utc}]
  embeddings.npz  {id: 192-D L2-normalised centroid}
Enrollment per sample: decode → 16 kHz mono → DC removal → Silero VAD (speech only) → concatenate speech →
cut into ~3 s chunks (≥1.5 s) → ECAPA-TDNN embedding per chunk (L2) → centroid = L2(mean of all chunk embeddings).
Matching: cosine similarity between an L2-normalised query embedding (a diarization turn or cluster centroid)
and each L2-normalised centroid; best match wins if ≥ threshold (default 0.50).

Every input (microphone recording from st.audio_input, uploaded file, path, raw bytes or (array, sr)) is decoded
to mono 16 kHz float32 before VAD and ECAPA-TDNN encode_batch(), exactly like the meeting audio in the pipeline.
"""
from __future__ import annotations

import io
import json
import os
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from src.data.hf_utils import PROJECT_ROOT
from src.preprocessing.audio_cleaning import remove_dc
from src.preprocessing.audio_loader import resample, to_mono

REGISTRY_DIR = PROJECT_ROOT / "results/custom_speakers"
DEFAULT_THRESHOLD = 0.50            # cosine; enrollment (mic) vs meeting (file) audio differ in channel, so cross-session
THRESHOLD_RANGE = (0.35, 0.85)      # same-speaker scores are well below the 0.78 same-session mean
SR = 16_000
CHUNK_SEC, MIN_CHUNK_SEC, MIN_SPEECH_SEC = 3.0, 1.5, 2.0
GENDERS = ("Female", "Male")


class RegistrationError(ValueError):
    pass


def l2(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Row-wise emb / ‖emb‖ (works for one vector or a stack)."""
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def _mono_16k(wav, sr: int) -> np.ndarray:
    """Any channel layout → mono, any rate → 16 kHz, float32. Handles (n,), (n, ch) and channels-first (ch, n)."""
    wav = np.asarray(wav, np.float32)
    if wav.ndim == 2:
        wav = wav.mean(axis=0) if wav.shape[0] < wav.shape[1] and wav.shape[0] <= 8 else to_mono(wav)
    elif wav.ndim != 1:
        raise RegistrationError(f"unsupported audio shape {wav.shape}")
    return np.ascontiguousarray(resample(wav, int(sr), SR), dtype=np.float32)


def _decode(sample) -> np.ndarray:
    """path | bytes | file-like (st.audio_input / st.file_uploader UploadedFile) | (wav, sr) → 16 kHz mono float32."""
    name = str(getattr(sample, "name", sample if isinstance(sample, (str, Path)) else "sample"))
    try:
        if isinstance(sample, tuple):
            wav, sr = sample
            return _mono_16k(wav, sr)
        if isinstance(sample, (str, Path)):
            data = Path(sample).read_bytes()
        else:
            data = bytes(sample) if isinstance(sample, (bytes, bytearray)) else sample.getvalue()
        try:
            wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        except Exception:                                # e.g. mp3/m4a/aac → librosa via a temp file
            import librosa
            with tempfile.NamedTemporaryFile(suffix=Path(name).suffix or ".bin", delete=False) as f:
                f.write(data); tmp = f.name
            try:
                wav, sr = librosa.load(tmp, sr=None, mono=False)
            finally:
                os.unlink(tmp)
        return _mono_16k(wav, sr)
    except RegistrationError:
        raise
    except Exception as e:                               # surface as a form error instead of crashing the app
        raise RegistrationError(f"could not decode '{Path(name).name}' ({type(e).__name__}). "
                                "Use WAV, MP3, FLAC or OGG (3GP/AMR phone recordings need converting first).") from e


def speech_chunks(wav: np.ndarray) -> list[np.ndarray]:
    from src.preprocessing.vad import detect_speech

    wav = remove_dc(wav)
    segs = detect_speech(wav, SR)
    speech = np.concatenate([wav[s.start_sample:s.end_sample] for s in segs]) if segs else np.zeros(0, np.float32)
    n, step = len(speech), int(CHUNK_SEC * SR)
    chunks = [speech[i:i + step] for i in range(0, n, step)]
    if len(chunks) > 1 and len(chunks[-1]) < MIN_CHUNK_SEC * SR:          # fold a short tail into the previous chunk
        chunks[-2] = np.concatenate([chunks[-2], chunks.pop()])
    return [c for c in chunks if len(c) >= MIN_CHUNK_SEC * SR]


class CustomRegistry:
    def __init__(self, root: str | Path = REGISTRY_DIR):
        self.root = Path(root)
        self.meta_path, self.emb_path = self.root / "registry.json", self.root / "embeddings.npz"
        self.reload()

    def reload(self) -> "CustomRegistry":
        self.speakers: list[dict] = json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.exists() else []
        raw = dict(np.load(self.emb_path)) if self.emb_path.exists() else {}
        self.centroids: dict[str, np.ndarray] = {k: l2(v.reshape(-1)) for k, v in raw.items()}   # enforce ‖μ‖ = 1
        self.speakers = [s for s in self.speakers if s["id"] in self.centroids]
        return self

    def __len__(self) -> int:
        return len(self.speakers)

    def list(self) -> list[dict]:
        return [dict(s) for s in self.speakers]

    def genders(self) -> dict[str, str]:
        return {s["name"]: s["gender"][0] for s in self.speakers}

    # ---------------------------------------------------------------- add / delete
    def add(self, name: str, gender: str, samples: list, overwrite: bool = False) -> dict:
        name = " ".join(str(name).split())
        if not name or len(name) > 40:
            raise RegistrationError("name must be 1–40 characters")
        if name.lower().startswith("unknown"):
            raise RegistrationError("'Unknown…' is reserved for rejected voices")
        if gender not in GENDERS:
            raise RegistrationError(f"gender must be one of {GENDERS}")
        existing = [s for s in self.speakers if s["name"].lower() == name.lower()]
        if existing and not overwrite:
            raise RegistrationError(f"'{name}' is already registered (remove it first or overwrite)")
        samples = [s for s in (samples or []) if s is not None]
        if not samples:
            raise RegistrationError("provide at least one audio sample")

        from src.features.ecapa import embed

        embs, speech_sec = [], 0.0
        for smp in samples:
            for c in speech_chunks(_decode(smp)):                     # mono 16 kHz → VAD → 3 s chunks
                embs.append(embed(c, SR)); speech_sec += len(c) / SR  # encode_batch → 192-D
        if speech_sec < MIN_SPEECH_SEC or not embs:
            raise RegistrationError(f"only {speech_sec:.1f}s of speech detected — record at least ~5 s of clear speech")
        E = l2(np.stack(embs))                                        # each chunk: emb / ‖emb‖
        centroid = l2(E.mean(0))                                      # centroid:   μ / ‖μ‖
        for s in existing:
            self._drop(s["id"])
        sid = uuid.uuid4().hex[:12]
        rec = {"id": sid, "name": name, "gender": gender, "n_samples": len(samples), "n_chunks": len(embs),
               "speech_sec": round(speech_sec, 2), "chunk_consistency": round(float((E @ centroid).mean()), 4),
               "enrolled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.speakers.append(rec); self.centroids[sid] = centroid.astype(np.float32)
        self._save()
        return rec

    def delete(self, id_or_name: str) -> bool:
        hit = [s for s in self.speakers if s["id"] == id_or_name or s["name"].lower() == str(id_or_name).lower()]
        for s in hit:
            self._drop(s["id"])
        if hit:
            self._save()
        return bool(hit)

    def _drop(self, sid: str) -> None:
        self.speakers = [s for s in self.speakers if s["id"] != sid]
        self.centroids.pop(sid, None)

    def _save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp_meta, tmp_emb = self.meta_path.with_suffix(".json.tmp"), self.root / "embeddings.tmp.npz"
        tmp_meta.write_text(json.dumps(self.speakers, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez(tmp_emb, **self.centroids) if self.centroids else np.savez(tmp_emb)
        os.replace(tmp_meta, self.meta_path); os.replace(tmp_emb, self.emb_path)       # atomic swap

    # ---------------------------------------------------------------- matching
    def best_matches(self, E: np.ndarray) -> list[tuple[str | None, float]]:
        """For each row of E: (closest registered name, its cosine similarity), regardless of any threshold.
        Both sides are L2-normalised here, so the dot product is exactly the cosine."""
        E = np.atleast_2d(np.asarray(E, np.float32))
        if not self.speakers:
            return [(None, float("nan"))] * len(E)
        names = [s["name"] for s in self.speakers]
        C = l2(np.stack([self.centroids[s["id"]] for s in self.speakers]))
        S = l2(E) @ C.T
        j = S.argmax(1)
        return [(names[k], float(S[i, k])) for i, k in enumerate(j)]

    def match_many(self, E: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> list[tuple[str | None, float]]:
        """For each row of E: (registered name if cosine ≥ threshold else None, best cosine similarity)."""
        return [(n if n is not None and s >= threshold else None, s) for n, s in self.best_matches(E)]

    def match_custom_speaker(self, embedding: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> tuple[str | None, float]:
        return self.match_many(embedding, threshold)[0]
