"""Figures for the multi-dataset / live-cohort evaluation (same print style as make_paper_figures.py).

Inputs: results/metrics/multidataset_summary.json, results/live_cohort/{turns.csv,reference.csv,score.json,
enrollment.json}. Outputs (400 dpi PNG + PDF) to results/figures/paper/, optionally copied to the paper folder.
Usage (project root):  .venv\\Scripts\\python.exe -m scripts.make_multidataset_figures --copy-to deepika_paper/figures
"""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd

from scripts.make_paper_figures import BLUE, GREEN, GREY, ORANGE, OUT, PINK, SKY, VERM, plt, save, style
from src.data.hf_utils import PROJECT_ROOT

LC = PROJECT_ROOT / "results/live_cohort"
MET = PROJECT_ROOT / "results/metrics"
SPK = {"Dhanush": BLUE, "Karthikeya": VERM, "Manikanta": GREEN, "Rajesh": ORANGE, "Ruthwik": PINK,
       "Sakthi": SKY, "Sathwik": "#882255", "Uday": "#999933"}


def fig_cosine(summary: dict, enr: dict) -> None:
    sets = [("Kannada-10\n(IndicVoices)", summary["tier2_kannada10"]["cosine"]),
            ("Multilingual-16\n(IndicVoices+LibriSpeech)", summary["tier3_multilingual16"]["cosine"]),
            ("Live cohort\n(author-recorded)", summary["tier4_live_cohort_enrollment"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    pos = []
    for i, (lab, c) in enumerate(sets):
        for j, (key, col) in enumerate((("same", GREEN), ("diff", VERM))):
            p = i * 3 + j
            pos.append(p)
            v = ax.violinplot(c[key], positions=[p], widths=0.85, showextrema=False)
            for b in v["bodies"]:
                b.set_facecolor(col); b.set_edgecolor("black"); b.set_alpha(0.75)
            m = float(np.mean(c[key]))
            ax.plot([p - 0.3, p + 0.3], [m, m], color="black", lw=2.2)
            ax.text(p, 1.03, f"{m:.3f}", ha="center", fontsize=10.5, fontweight="bold")
        ax.text(i * 3 + 0.5, -0.47, lab, ha="center", va="top", fontsize=10.5)
        ax.text(i * 3 + 0.5, -0.32, f"pair EER {c['pair_eer'] * 100:.1f}%", ha="center", fontsize=10, color=GREY)
    for thr, ls, lab in ((0.68, "--", r"$\theta_R$ = 0.68 (paper)"), (0.50, ":", r"$\theta_R$ = 0.50 (app default)")):
        ax.axhline(thr, color="black", ls=ls, lw=1.6, label=lab)
    ax.set_xticks([])
    ax.set_xlim(-0.8, 7.8)
    ax.set_ylim(-0.25, 1.1)
    ax.set_ylabel("cosine similarity of ECAPA-TDNN pairs")
    ax.plot([], [], color=GREEN, lw=8, label="same speaker"); ax.plot([], [], color=VERM, lw=8, label="different speakers")
    ax.legend(loc="lower left", fontsize=9.5, ncol=2)
    ax.set_title("(a) Same- vs. different-speaker cosine, three datasets")
    ax.grid(axis="x", visible=False)
    # (b) centroid cosine between the enrolled live-cohort voices, value in every cell
    names = enr["order"]
    M = np.array(enr["centroid_cosine"])
    ax = axes[1]
    ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9.5,
                    color="black" if M[i, j] > 0.55 else "white", fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(names)), names, fontsize=10)
    ax.grid(False)
    off = M[~np.eye(len(names), dtype=bool)]
    ax.set_title(f"(b) Registry centroid cosine (max off-diag. {off.max():.2f})")
    fig.tight_layout()
    save(fig, "multidataset_cosine")


def fig_timeline(turns: pd.DataFrame, ref: pd.DataFrame, names: list[str], thr: float) -> None:
    per_turn = []
    for _, r in turns.iterrows():
        sc = {n: r[f"cos_{n}"] for n in names}
        b = max(sc, key=sc.get)
        per_turn.append(b if sc[b] >= thr else "Unknown")
    rows = [("Reference\n(author-confirmed)", list(ref.speaker)),
            (f"EchoFlow-Q pipeline\n" + r"($\theta_R$=" + f"{thr:g})", list(turns.predicted)),
            ("Per-turn best match\n" + r"($\theta_R$=" + f"{thr:g})", per_turn)]
    fig, ax = plt.subplots(figsize=(12.5, 3.9))
    for yi, (title, labs) in enumerate(rows):
        y = len(rows) - 1 - yi
        for (_, r), lab, truth in zip(turns.iterrows(), labs, ref.speaker):
            col = SPK.get(lab, "#D9D9D9")
            ax.barh(y, r.end_s - r.start_s, left=r.start_s, height=0.66, color=col, edgecolor="white", lw=1.2,
                    hatch="xx" if (yi and lab != truth) else None)
            if r.end_s - r.start_s > 7:
                ax.text(r.start_s + 0.6, y, lab[:4] if lab != "Unknown" else "Unk.", va="center", fontsize=9,
                        fontweight="bold", color="white" if lab != "Unknown" else "black")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=10.5)
    ax.set_xlim(0, float(turns.end_s.max()) + 1)
    ax.set_xlabel("time in Final_test.mp3 (s)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SPK.values()] + [plt.Rectangle((0, 0), 1, 1, fc="white", ec="black", hatch="xx")]
    ax.legend(handles, list(SPK) + ["wrong label"], loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=9, fontsize=9.5)
    ax.set_title("Live cohort: who spoke when and who is it on the 311 s author-recorded test audio")
    save(fig, "live_cohort_timeline")


def fig_threshold(turns: pd.DataFrame, ref: pd.DataFrame, names: list[str], score: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    best, second, ok = [], [], []
    for (_, r), truth in zip(turns.iterrows(), ref.speaker):
        sc = {n: r[f"cos_{n}"] for n in names}
        v = sorted(sc.values())
        best.append(sc[truth]); second.append(max(s for n, s in sc.items() if n != truth))
    x = np.arange(1, len(turns) + 1)
    ax.vlines(x, second, best, color=GREY, lw=1.5)
    ax.plot(x, best, "o", color=GREEN, ms=9, mec="black", label="cosine to the true speaker")
    ax.plot(x, second, "v", color=VERM, ms=9, mec="black", label="highest cosine to any other speaker")
    for thr, ls in ((0.68, "--"), (0.50, ":")):
        ax.axhline(thr, color="black", ls=ls, lw=1.6)
        ax.text(len(x) + 0.6, thr, f"{thr:.2f}", va="center", fontsize=10.5, fontweight="bold")
    for xi, b in zip(x, best):
        ax.annotate(f"{b:.2f}", (xi, b), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, rotation=90)
    ax.set_xticks(x)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlim(0.3, len(x) + 1.3)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("turn")
    ax.set_ylabel("per-turn cosine")
    ax.legend(loc="lower left", fontsize=9.5)
    ax.set_title("(a) Per-turn margins (dashed: 0.68, dotted: 0.50)")
    ax = axes[1]
    sw = score["threshold_sweep_segment_cosine"]
    th = np.array([float(k) for k in sw])
    acc = np.array([sw[k]["temporal_accuracy"] for k in sw])
    rej = []
    for t in th:                                  # leave-one-out rejection share at each threshold
        tot = r_ok = 0.0
        for k in names:
            rest = [n for n in names if n != k]
            for (_, r), truth in zip(turns.iterrows(), ref.speaker):
                if truth != k:
                    continue
                d = r.end_s - r.start_s
                tot += d; r_ok += d * (max(r[f"cos_{n}"] for n in rest) < t)
        rej.append(r_ok / tot)
    ax.plot(th, acc, "o-", color=BLUE, ms=8, mec="black", label="enrolled attribution (time)")
    ax.plot(th, rej, "s--", color=VERM, ms=8, mec="black", label="held-out speaker rejected (LOO)")
    for t, a, rj in zip(th, acc, rej):
        ax.annotate(f"{a:.2f}", (t, a), textcoords="offset points", xytext=(0, 8 if a >= rj - 0.02 else -15),
                    ha="center", fontsize=9, color=BLUE)
        if rj < 0.995:
            ax.annotate(f"{rj:.2f}", (t, rj), textcoords="offset points", xytext=(12, -6), ha="left", fontsize=9, color=VERM)
    ax.text(0.715, 1.035, "LOO rejection = 1.00\nfor $\\theta_R\\geq0.60$", fontsize=9, color=VERM, ha="center")
    ax.axvline(0.68, color="black", ls="--", lw=1.4)
    ax.set_xlabel(r"registry threshold $\theta_R$")
    ax.set_ylabel("share of speaking time")
    ax.set_ylim(0.2, 1.12)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.set_title("(b) Threshold trade-off (per-turn decisions)")
    fig.tight_layout()
    save(fig, "live_cohort_threshold")
    return dict(zip(th.tolist(), rej))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-to", default=None)
    a = ap.parse_args()
    style()
    summary = json.load(open(MET / "multidataset_summary.json", encoding="utf-8"))
    enr = json.load(open(LC / "enrollment.json", encoding="utf-8"))
    turns = pd.read_csv(LC / "turns.csv")
    ref = pd.read_csv(LC / "reference.csv")
    score = json.load(open(LC / "score.json", encoding="utf-8"))
    names = [c[4:] for c in turns.columns if c.startswith("cos_")]
    fig_cosine(summary, enr)
    fig_timeline(turns, ref, names, float(score["theta_R"]))
    rej = fig_threshold(turns, ref, names, score)
    score["loo_rejected_share_by_threshold"] = {str(k): round(v, 4) for k, v in rej.items()}
    (LC / "score.json").write_text(json.dumps(score, indent=2), encoding="utf-8")
    print("LOO rejected share by threshold:", score["loo_rejected_share_by_threshold"])
    if a.copy_to:
        for f in ("multidataset_cosine", "live_cohort_timeline", "live_cohort_threshold"):
            for ext in (".png", ".pdf"):
                shutil.copy2(OUT / f"{f}{ext}", PROJECT_ROOT / a.copy_to / f"{f}{ext}")
        print("copied to", a.copy_to)


if __name__ == "__main__":
    main()
