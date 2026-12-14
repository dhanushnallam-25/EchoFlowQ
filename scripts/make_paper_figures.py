"""Regenerate every paper figure at print quality (400 dpi PNG + vector PDF).

All values come from saved artifacts and result files (seed 42); nothing is retrained:
  data/processed/features/*.npz, results/saved_models/*.joblib, results/metrics/*.json,
  results/metrics/paper_audit.json (written by scripts/paper_audit.py, run that first).
Style: Okabe-Ito colour-blind-safe palette, 12-14 pt fonts, 2.2 pt lines, explicit markers,
value labels on bars and annotated heat-map cells.

Usage (project root):  .venv\\Scripts\\python.exe -m scripts.make_paper_figures [--copy-to deepika_paper/figures]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data.hf_utils import PROJECT_ROOT  # noqa: E402

FEAT = PROJECT_ROOT / "data/processed/features"
MODELS = PROJECT_ROOT / "results/saved_models"
MET = PROJECT_ROOT / "results/metrics"
OUT = PROJECT_ROOT / "results/figures/paper"

# Okabe-Ito palette (colour-blind safe, prints well in colour and stays distinct in greyscale by marker)
BLUE, VERM, GREEN, ORANGE, SKY, PINK, YELLOW, BLACK = ("#0072B2", "#D55E00", "#009E73", "#E69F00",
                                                       "#56B4E9", "#CC79A7", "#F0E442", "#000000")
GREY = "#8C8C8C"
ROUTERS = {"cosine": ("Cosine (ECAPA-192)", GREEN, "s", "-"),
           "rbf_192": ("RBF-SVM (192-D)", BLUE, "o", "-"),
           "rbf_pca6": ("RBF-SVM (PCA-6)", ORANGE, "D", "--"),
           "quantum_k6": ("Quantum ZZ-SVM (6 qubits)", VERM, "^", "-.")}
SPK_COLORS = [BLUE, VERM, GREEN, ORANGE, PINK, SKY, "#882255", "#44AA99", "#999933", "#332288"]


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12, "font.weight": "normal",
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 13, "axes.labelweight": "bold",
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11, "legend.frameon": True,
        "legend.framealpha": 0.92, "legend.edgecolor": "#BBBBBB",
        "axes.linewidth": 1.4, "lines.linewidth": 2.2, "lines.markersize": 8,
        "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("  wrote", name)


def centered_kta(K, y):
    n = len(y)
    H = np.eye(n) - 1.0 / n
    L = (y[:, None] == y[None, :]).astype(float)
    Kc, Lc = H @ K @ H, H @ L @ H
    return float(np.sum(Kc * Lc) / (np.linalg.norm(Kc) * np.linalg.norm(Lc)))


def rbf(A, B, gamma):
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))


def block_means(K, y, n_cls, exclude_self=True):
    M = np.zeros((n_cls, n_cls))
    for i in range(n_cls):
        for j in range(n_cls):
            B = K[np.ix_(y == i, y == j)]
            if i == j and exclude_self:
                M[i, j] = B[~np.eye(len(B), dtype=bool)].mean()
            else:
                M[i, j] = B.mean()
    return M


def annotate_cells(ax, M, fmt="{:.2f}", fontsize=9, thresh=0.55, cmap_dark_high=True):
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            dark = (v > thresh) if cmap_dark_high else (v < thresh)
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                    color="black" if dark else "white", fontweight="bold")


def bar_labels(ax, bars, fmt="{:.3f}", rotation=90, fontsize=10, pad=0.01):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + pad, fmt.format(h), ha="center", va="bottom",
                rotation=rotation, fontsize=fontsize, fontweight="bold")


# ------------------------------------------------------------------------------------------- data
def load_k10():
    std = np.load(FEAT / "ecapa_std.npz", allow_pickle=True)
    raw = np.load(FEAT / "ecapa_raw.npz", allow_pickle=True)
    pm = np.load(FEAT / "ecapa_pca_model.npz")
    order = np.argsort(std["y_train"], kind="stable")
    return {"Xs": std["X_train"][order].astype(np.float64), "Xr": raw["X_train"][order].astype(np.float64),
            "y": std["y_train"][order].astype(int), "labels": [str(s) for s in std["label_names"]],
            "pmean": pm["mean"], "W": pm["eigenvectors"], "evals": pm["eigenvalues"], "std": std}


# --------------------------------------------------------------------------------------- figures
def fig_kernels(d, audit):
    from src.quantum.feature_map import build_feature_map
    from src.quantum.quantum_kernel import fidelity_kernel, statevectors

    y, n_cls = d["y"], len(d["labels"])
    Z6 = (d["Xs"] - d["pmean"]) @ d["W"][:, :6]
    g6 = float(joblib.load(MODELS / "svm_classical_pca6.joblib")["model"].gamma)
    g192 = float(joblib.load(MODELS / "svm_classical_ecapa.joblib")["model"].gamma)
    qb = joblib.load(MODELS / "svm_quantum_k6.joblib")["model"]
    Xn = d["Xr"] / np.linalg.norm(d["Xr"], axis=1, keepdims=True)
    K_cos = Xn @ Xn.T
    K_rbf6 = rbf(Z6, Z6, g6)
    K_rbf192 = rbf(d["Xs"], d["Xs"], g192)
    circ = build_feature_map(6, "zz")
    alphas = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    sweep = {}
    for a in alphas:
        S = statevectors(circ, qb.scaler.transform(Z6, a))
        K = fidelity_kernel(S, S)
        sweep[a] = {"kta": centered_kta(K, y), "offdiag": float(K[~np.eye(len(K), dtype=bool)].mean())}
        if abs(a - qb.alpha) < 1e-12:
            K_q = K
    # consistency check against the saved deployment kernel (train-vs-train rows, same order as saved states)
    unsorted_Z6 = (d["std"]["X_train"].astype(np.float64) - d["pmean"]) @ d["W"][:, :6]
    K_saved = qb.kernel(unsorted_Z6)
    assert np.allclose(np.sort(K_saved.ravel()), np.sort(K_q.ravel()), atol=1e-8), "quantum Gram mismatch"
    kta = {"cosine": centered_kta(K_cos, y), "rbf_192": centered_kta(K_rbf192, y),
           "rbf_pca6": centered_kta(K_rbf6, y), "quantum_k6": sweep[qb.alpha]["kta"]}
    print("  KTA (train):", {k: round(v, 3) for k, v in kta.items()}, " alpha*=", qb.alpha)

    # ---- KTA vs bandwidth: full sweep + zoom ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.35, 1]})
    xs, ks = np.array(alphas), np.array([sweep[a]["kta"] for a in alphas])
    base = [("rbf_pca6", "RBF-SVM, same PCA-6 features"), ("rbf_192", "RBF-SVM, all 192 dimensions"),
            ("cosine", "Cosine (linear), 192-D")]
    for ax, zoom in ((axes[0], False), (axes[1], True)):
        ax.plot(xs, ks, color=VERM, marker="o", ms=9, lw=2.5, mec="black", mew=0.8, label="Quantum ZZ fidelity, 6 qubits")
        for k, lab in base:
            ax.axhline(kta[k], color=ROUTERS[k][1], ls=ROUTERS[k][3] if k != "rbf_192" else ":", lw=2.2,
                       label=f"{lab} ({kta[k]:.3f})")
        ax.set_xscale("log")
        ax.set_xticks(xs, [f"{a:g}" for a in xs])
        ax.minorticks_off()
        ax.set_xlabel(r"quantum bandwidth $\alpha$")
        ip = int(np.argmax(ks))
        for i, (a, v) in enumerate(zip(xs, ks)):
            if zoom and v < 0.86:
                continue
            off = (0, 11) if i != ip else ((-44, -4) if not zoom else (0, 12))
            ax.annotate(f"{v:.3f}" if i != ip else f"peak {v:.3f}", (a, v), textcoords="offset points", xytext=off,
                        ha="center", fontsize=11 if i != ip else 12, fontweight="bold",
                        color="black" if i != ip else VERM)
        if zoom:
            ax.set_ylim(0.86, 1.0)
            ax.set_xlim(0.03, 0.08)
            ax.set_xticks([0.05], ["0.05"])
            for k, _ in base:
                ax.text(0.079, kta[k] + 0.002, f"{kta[k]:.3f}", ha="right", va="bottom", fontsize=12,
                        fontweight="bold", color=ROUTERS[k][1])
            ax.set_title(r"(b) Zoom at the peak ($\alpha$ = 0.05)")
        else:
            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("centered KTA (train)")
            ax.set_title(r"(a) KTA vs. $\alpha$ (Kannada-10, $k=6$)")
            ax.text(1.0, sweep[1.0]["kta"] - 0.09, f"mean off-diag. = {sweep[1.0]['offdiag']:.3f}\n"
                    r"($2^{-6}$ = 0.016: concentrated)", ha="right", fontsize=10, color=GREY)
    axes[0].legend(loc="lower left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "kta_vs_alpha")

    # ---- Gram matrices + annotated speaker-block means ----
    mats = [("(a) Linear (cosine) Gram, ECAPA-192", K_cos, kta["cosine"]),
            (f"(b) Classical RBF Gram, PCA-6", K_rbf6, kta["rbf_pca6"]),
            (f"(c) Quantum ZZ-fidelity Gram, 6 qubits", K_q, kta["quantum_k6"])]
    sub = ["L2-normalized dot product", f"$\\gamma$ = {g6:.4f}", f"$\\alpha$ = {qb.alpha:g}"]
    bounds = np.flatnonzero(np.diff(y)) + 0.5
    ticks = [s.replace("spk_", "S") for s in d["labels"]]
    # full Gram matrices
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0))
    for c, (title, K, kt) in enumerate(mats):
        ax = axes[c]
        im = ax.imshow(np.clip(K, 0, 1), cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        for b in bounds:
            ax.axhline(b, color="white", ls="--", lw=0.9, alpha=0.85)
            ax.axvline(b, color="white", ls="--", lw=0.9, alpha=0.85)
        ax.set_title(f"{title}\n{sub[c]}, KTA = {kt:.3f}", fontsize=12.5)
        ax.grid(False)
        centers = [np.flatnonzero(y == i).mean() for i in range(n_cls)]
        ax.set_xticks(centers, ticks, fontsize=9.5, rotation=90)
        ax.set_yticks(centers, ticks, fontsize=9.5)
        if c == 1:
            ax.set_xlabel("training utterances, grouped by speaker")
    cb = fig.colorbar(im, ax=axes, fraction=0.016, pad=0.012)
    cb.set_label(r"$K(\mathbf{x}_i,\mathbf{x}_j)$ (negatives shown as 0)", fontsize=11.5)
    save(fig, "kernel_gram_comparison")
    # annotated speaker-block means (one value per speaker pair)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6))
    for c, (title, K, kt) in enumerate(mats):
        ax = axes[c]
        M = block_means(K, y, n_cls)
        im = ax.imshow(np.clip(M, 0, 1), cmap="viridis", vmin=0, vmax=1)
        for i in range(n_cls):
            for j in range(n_cls):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10,
                        color="black" if M[i, j] > 0.55 else "white", fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(n_cls), ticks, fontsize=10)
        ax.set_yticks(range(n_cls), ticks, fontsize=10)
        ax.grid(False)
        dg, od = np.diag(M).mean(), M[~np.eye(n_cls, dtype=bool)].mean()
        ax.set_title(f"{title.split(',')[0]}\nwithin-speaker {dg:.2f} | between {od:.2f}", fontsize=12.5)
        ax.set_xlabel("speaker")
        if c == 0:
            ax.set_ylabel("speaker")
    cb = fig.colorbar(im, ax=axes, fraction=0.016, pad=0.012)
    cb.set_label("mean kernel value in block", fontsize=11.5)
    save(fig, "kernel_block_means")
    return kta, sweep, {"gamma_pca6": g6, "gamma_192": g192, "alpha": qb.alpha}


def fig_pca_variance(d):
    ev = d["evals"]
    cum = np.cumsum(ev) / ev.sum()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    k = np.arange(1, len(ev) + 1)
    ax.plot(k, cum * 100, color=BLUE, lw=2.5)
    marks = [2, 4, 6, 8, 16, 32, 64]
    ax.plot(marks, cum[np.array(marks) - 1] * 100, "o", color=BLUE, ms=9, mec="black", mew=0.8)
    for m in marks:
        v = cum[m - 1] * 100
        ax.annotate(f"k={m}\n{v:.1f}%", (m, v), textcoords="offset points", xytext=(12, -24 if m > 8 else -4),
                    fontsize=10.5, fontweight="bold", color=VERM if m == 6 else "black")
    ax.axvline(6, color=VERM, ls="--", lw=2)
    ax.text(6.6, 8, "qubit budget\n(k = 6)", color=VERM, fontsize=11, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 6, 8, 16, 32, 64, 128, 192], ["1", "2", "4", "6", "8", "16", "32", "64", "128", "192"])
    ax.minorticks_off()
    ax.set_ylim(0, 102)
    ax.set_xlabel("number of principal components k (log scale)")
    ax.set_ylabel("cumulative explained variance (%)")
    ax.set_title("PCA of standardized ECAPA-TDNN embeddings")
    save(fig, "pca_explained_variance")


def fig_svd(d):
    Xc = d["Xs"] - d["Xs"].mean(0)
    s = np.linalg.svd(Xc, compute_uv=False)
    tol = s.max() * max(Xc.shape) * np.finfo(float).eps
    r = int((s > tol).sum())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.semilogy(np.arange(1, r + 1), s[:r], color=BLUE, lw=2.5, marker="o", ms=4, markevery=8)
    ax.semilogy([1, r], [s[0], s[r - 1]], "o", color=VERM, ms=10, mec="black")
    ax.annotate(rf"$\sigma_1$ = {s[0]:.2f}", (1, s[0]), xytext=(20, s[0] * 0.9), fontsize=12, fontweight="bold",
                arrowprops={"arrowstyle": "->", "lw": 1.5})
    ax.annotate(rf"$\sigma_{{{r}}}$ = {s[r - 1]:.3f}", (r, s[r - 1]), xytext=(r * 0.42, s[r - 1] * 1.8), fontsize=12,
                fontweight="bold", arrowprops={"arrowstyle": "->", "lw": 1.5})
    ax.set_xlabel("index i")
    ax.set_ylabel(r"singular value $\sigma_i$ (log)")
    ax.set_title(f"(a) Singular values (numerical rank {r})")
    ax = axes[1]
    en = np.cumsum(s ** 2) / (s ** 2).sum() * 100
    ax.plot(np.arange(1, len(en) + 1), en, color=GREEN, lw=2.5)
    for m in (2, 6, 16, 64):
        ax.plot(m, en[m - 1], "o", color=GREEN, ms=9, mec="black")
        err = np.sqrt(1 - en[m - 1] / 100) * 100
        ax.annotate(f"k={m}: {en[m - 1]:.1f}%\n(rel. error {err:.1f}%)", (m, en[m - 1]), textcoords="offset points",
                    xytext=(10, -34 if m < 60 else -40), fontsize=10.5, fontweight="bold")
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks([1, 2, 6, 16, 64, 183], ["1", "2", "6", "16", "64", "183"])
    ax.set_ylim(0, 103)
    ax.set_xlabel("rank k of truncated SVD (log)")
    ax.set_ylabel("cumulative energy (%)")
    ax.set_title("(b) Energy kept by the rank-k approximation")
    fig.tight_layout()
    save(fig, "svd_spectrum")


def fig_corr(d):
    C = np.corrcoef(d["Xs"].T)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.05, 1]})
    im = axes[0].imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axes[0].set_title("(a) Correlation of the 192 standardized\nECAPA-TDNN dimensions (train)")
    axes[0].set_xlabel("dimension")
    axes[0].set_ylabel("dimension")
    axes[0].grid(False)
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    cb.set_label("Pearson r")
    nb, w = 8, 24
    A = np.abs(C)
    M = np.zeros((nb, nb))
    for i in range(nb):
        for j in range(nb):
            B = A[i * w:(i + 1) * w, j * w:(j + 1) * w]
            M[i, j] = B[~np.eye(w, dtype=bool)].mean() if i == j else B.mean()
    for b in np.arange(w, 192, w) - 0.5:
        axes[0].axhline(b, color="black", ls="--", lw=0.6, alpha=0.6)
        axes[0].axvline(b, color="black", ls="--", lw=0.6, alpha=0.6)
    im2 = axes[1].imshow(M, cmap="viridis", vmin=0, vmax=max(0.3, M.max()))
    annotate_cells(axes[1], M, fmt="{:.3f}", fontsize=9.5, thresh=0.6 * max(0.3, M.max()))
    ticks = [f"{i * w}-{(i + 1) * w - 1}" for i in range(nb)]
    axes[1].set_xticks(range(nb), ticks, rotation=45, ha="right")
    axes[1].set_yticks(range(nb), ticks)
    axes[1].grid(False)
    off = C[~np.eye(192, dtype=bool)]
    axes[1].set_title(f"(b) Mean |r| per 24-dimension block\n(overall mean off-diagonal |r| = {np.abs(off).mean():.3f})")
    axes[1].set_xlabel("dimension block")
    axes[1].set_ylabel("dimension block")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.03).set_label("mean |r|")
    fig.tight_layout()
    save(fig, "ecapa_covariance_heatmap")


def fig_pca2d(d):
    Z = (d["Xs"] - d["pmean"]) @ d["W"][:, :2]
    y = d["y"]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.6), sharex=True, sharey=True)
    for i, ax in enumerate(axes.ravel()):
        ax.scatter(Z[:, 0], Z[:, 1], s=14, color="#CCCCCC", lw=0)
        ax.scatter(Z[y == i, 0], Z[y == i, 1], s=44, color=SPK_COLORS[i], edgecolor="black", lw=0.6)
        ax.set_title(d["labels"][i], fontsize=13)
        if i % 5 == 0:
            ax.set_ylabel("PC 2")
        if i >= 5:
            ax.set_xlabel("PC 1")
    fig.suptitle("Training embeddings on the first two principal components (one panel per speaker; grey = all others)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "pca_2d_speakers")


def fig_fewshot():
    q = json.load(open(MET / "quantum_results.json", encoding="utf-8"))
    rows = q["experiment_B_summary"]
    Ns = ["3", "5", "10", "full"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    for c, k in enumerate((4, 6)):
        for r, (met, lab) in enumerate((("macro_f1", "closed-set macro-F1"), ("auroc", "open-set AUROC"))):
            ax = axes[r, c]
            for mi, (model, col, mk, ls, dy) in enumerate((("Classical RBF", BLUE, "o", "-", (-24, 9)),
                                                            ("Quantum ZZ", VERM, "^", "--", (24, -17)))):
                pts = [next(x for x in rows if x["k"] == k and str(x["N"]) == n and x["model"] == model) for n in Ns]
                m = np.array([p[f"{met}_mean"] for p in pts])
                s = np.array([p[f"{met}_std"] for p in pts])
                x = np.arange(len(Ns)) + (mi - 0.5) * 0.08
                ax.errorbar(x, m, yerr=s, color=col, marker=mk, ms=9, lw=2.4, ls=ls, capsize=5, capthick=1.8,
                            mec="black", mew=0.7, label=f"{model} (k={k})")
                for xi, mv in zip(x, m):
                    ax.annotate(f"{mv:.3f}", (xi, mv), textcoords="offset points", xytext=dy, ha="center",
                                fontsize=10.5, fontweight="bold", color=col,
                                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85})
            ax.set_xticks(range(len(Ns)), ["3", "5", "10", "full\n(~18)"])
            ax.set_ylim(0.88 if met == "macro_f1" else 0.86, 1.02)
            ax.set_xlim(-0.45, 3.45)
            ax.set_title(f"({'abcd'[r * 2 + c]}) {lab}, k = {k}")
            if r == 1:
                ax.set_xlabel("enrollment clips per speaker (N)")
            if c == 0:
                ax.set_ylabel(lab)
            ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "few_shot_classical_vs_quantum")


def fig_robust():
    r = json.load(open(MET / "robustness_results.json", encoding="utf-8"))["results"]
    cfg = [("snr", ["clean", "20 dB", "10 dB", "5 dB", "0 dB"], "additive white noise (SNR)"),
           ("dur", ["1 s", "2 s", "3 s", "5 s", "full"], "test-utterance duration")]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), sharey="row")
    for c, (axis, conds, xl) in enumerate(cfg):
        for row, (met, yl) in enumerate((("accuracy", "closed-set accuracy"), ("auroc", "open-set AUROC"))):
            ax = axes[row, c]
            x = np.arange(len(conds))
            for k, (name, col, mk, ls) in ROUTERS.items():
                v = [r[axis][cd][k][met] for cd in conds]
                ax.plot(x, v, color=col, marker=mk, ms=9, ls=ls, lw=2.4, mec="black", mew=0.7, label=name)
                if k == "quantum_k6":
                    for xi, vi in zip(x, v):
                        ax.annotate(f"{vi:.3f}", (xi, vi), textcoords="offset points", xytext=(0, -19), ha="center",
                                    fontsize=10, fontweight="bold", color=col)
            ax.axhline(0.95, color=GREY, ls=":", lw=1.6)
            ax.set_xticks(x, conds)
            ax.set_ylim(0.5 if met == "accuracy" else 0.7, 1.03)
            ax.set_title(f"({'abcd'[row * 2 + c]}) {yl} vs. {xl.split(' (')[0]}")
            if c == 0:
                ax.set_ylabel(yl)
            if row == 1:
                ax.set_xlabel(xl)
    axes[0, 0].legend(loc="lower left", ncol=1)
    fig.tight_layout()
    save(fig, "robustness_curves")


def fig_openset_cm(d_audit):
    k10 = d_audit["kannada10"]
    labels = [s.replace("spk_", "S") for s in k10["labels"]] + ["Unk."]
    yk = np.load(FEAT / "ecapa_raw.npz", allow_pickle=True)["y_test"].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    for ax, key in zip(axes, ("rbf_192", "quantum_k6")):
        res = k10["res"][key]
        n = len(labels)
        M = np.zeros((n, n), int)
        for t, p in zip(yk, res["pred_known"]):
            M[t, p if p >= 0 else n - 1] += 1
        for p in res["pred_unknown"]:
            M[n - 1, p if p >= 0 else n - 1] += 1
        ax.imshow(M / np.maximum(M.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                frac = M[i, j] / max(M[i].sum(), 1)
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=11 if M[i, j] else 9,
                        fontweight="bold" if M[i, j] else "normal",
                        color="white" if frac > 0.5 else ("black" if M[i, j] else "#AAAAAA"))
        ax.set_xticks(range(n), labels)
        ax.set_yticks(range(n), labels)
        ax.axhline(n - 1.5, color="black", lw=1.5)
        ax.axvline(n - 1.5, color="black", lw=1.5)
        ax.grid(False)
        ax.set_xlabel("predicted (Unk. = rejected)")
        ax.set_ylabel("true speaker (Unk. = never enrolled)")
        ax.set_title(f"{'(a)' if key == 'rbf_192' else '(b)'} {ROUTERS[key][0]}, " + r"$\tau$" + f" = {res['tau']:.3f}\n"
                     f"CCR {res['CCR']:.3f} | TRR {res['TRR']:.3f} | FAR {res['FAR']:.3f}", fontsize=13)
    fig.tight_layout()
    save(fig, "openset_confusion_k10")


def fig_openset_bars(audit, kta):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    mets = [("CCR", BLUE, ""), ("TRR", GREEN, "//"), ("AUROC", ORANGE, "..")]
    for ax, (ds, title) in zip(axes, (("kannada10", "(a) Kannada-10 (47 known, 30 unseen)"),
                                       ("multilingual16", "(b) Multilingual-16 (32 known, 32 impostor)"))):
        res = audit[ds]["res"]
        x = np.arange(len(ROUTERS))
        w = 0.26
        for i, (m, col, hatch) in enumerate(mets):
            bars = ax.bar(x + (i - 1) * w, [res[k][m] for k in ROUTERS], w, color=col, edgecolor="black", lw=0.8,
                          hatch=hatch, label=m)
            bar_labels(ax, bars, fontsize=10)
        ax.set_xticks(x, [ROUTERS[k][0].replace(" (", "\n(") for k in ROUTERS], fontsize=10.5)
        ax.set_ylim(0.6, 1.12)
        ax.set_title(title, fontsize=13)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("open-set score (raw decision values)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=12)
    save(fig, "openset_router_comparison")


def fig_der():
    d = json.load(open(MET / "diarization_results.json", encoding="utf-8"))
    A, B = d["trackA"]["der"], d["trackB"]["summary"]
    rows = [("A: selected\n(cut 0.75)", A["selected"]), ("A: silhouette", A["silhouette"]), ("A: oracle k", A["oracle_k"]),
            ("B: all speech", B["der"]), ("B: overlap\nexcluded", B["der_no_overlap"]), ("B: oracle k", B["der_oracle_k"])]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for key, lab, col, hatch in (("miss", "missed speech", BLUE, ""), ("false_alarm", "false alarm", ORANGE, "xx"),
                                 ("confusion", "speaker confusion", VERM, "//")):
        v = np.array([r[1][key] * 100 for r in rows])
        ax.bar(x, v, 0.6, bottom=bottom, color=col, edgecolor="black", lw=0.8, hatch=hatch, label=lab)
        bottom += v
    for xi, (_, r) in zip(x, rows):
        ax.text(xi, r["DER"] * 100 + 0.8, f"{r['DER'] * 100:.1f}%", ha="center", fontsize=12, fontweight="bold")
    ax.axvline(2.5, color=GREY, lw=1.5, ls="--")
    ax.text(1.0, 46, "Track A: synthetic meetings", ha="center", fontsize=12, fontweight="bold")
    ax.text(4.0, 46, "Track B: real Kannada meetings", ha="center", fontsize=12, fontweight="bold")
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_ylim(0, 50)
    ax.set_ylabel("DER (%) = miss + FA + confusion")
    ax.set_title("Diarization error rate by component (0.25 s collar)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9))
    ax.grid(axis="x", visible=False)
    save(fig, "der_breakdown")


def fig_timeline():
    import soundfile as sf
    from src.diarization import evaluate_diarization as ed
    from src.diarization.speaker_assigner import UNKNOWN, build_routers

    style()  # importing the diarization module re-applies the project's default (small-font) style
    d = json.load(open(MET / "diarization_results.json", encoding="utf-8"))
    cfg = d["clustering_selected_on_val"]
    m = d["trackA"]["mixtures"][0]
    wav, _ = sf.read(PROJECT_ROOT / "data/processed/mixtures" / f"{m['name']}.wav", dtype="float32")
    E = ed.embed_recording(wav)
    lab, turns = ed.diarize(E, cfg["method"], cfg["threshold"], None, cfg["min_windows"])
    cents = ed.centroids(E.emb, lab)
    routers = build_routers("kannada10")
    for k, r in routers.items():
        r.tau = float(d["routers_tau"][k])
    spk = [s for s in m["speakers"] if s != m["unknown"]]
    color = {s: c for s, c in zip(spk, [BLUE, ORANGE, GREEN, PINK])} | {m["unknown"]: GREY, UNKNOWN: GREY}
    ref = [tuple(r) for r in m["ref"]]
    cl2ref = {cid: ed.majority_ref(turns, ref, cid)[0] for cid in cents}
    rows = [("Ground truth", [(s, e, l, l if l != m["unknown"] else f"{l}*") for s, e, l in ref]),
            ("Diarization clusters", [(s, e, cl2ref[l], f"C{l + 1}") for s, e, l in turns])]
    for key, title in (("rbf_192", "Routed: RBF-192"), ("quantum_k6", "Routed: quantum ZZ")):
        names, _ = routers[key].assign(np.stack([cents[c] for c in sorted(cents)]))
        rmap = dict(zip(sorted(cents), names))
        rows.append((title, [(s, e, rmap[l], rmap[l]) for s, e, l in turns]))
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    for yi, (title, segs) in enumerate(rows):
        yv = len(rows) - 1 - yi
        for s, e, ck, text in segs:
            ax.barh(yv, e - s, left=s, height=0.66, color=color.get(ck, GREY), edgecolor="white", lw=1.5)
            if e - s > 2.4:
                ax.text(s + 0.2, yv, text.replace("spk_", "S"), va="center", fontsize=11, fontweight="bold",
                        color="white" if ck not in (m["unknown"], UNKNOWN) else "black")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=12.5, fontweight="bold")
    ax.set_xlim(0, m["dur"])
    ax.set_xlabel("time (s)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"{m['name']}: who spoke when, then who is it (grey = unknown or rejected; * = not enrolled)", fontsize=14)
    save(fig, "diarization_timeline")


def fig_circuit():
    from qiskit import transpile
    from src.quantum.feature_map import build_feature_map

    circ = transpile(build_feature_map(6, "zz"), basis_gates=["h", "p", "cx"], optimization_level=0)
    fig = circ.draw("mpl", fold=42, scale=1.0, style={"backgroundcolor": "#FFFFFF", "fontsize": 15, "subfontsize": 11})
    fig.savefig(OUT / "quantum_feature_map_circuit.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "quantum_feature_map_circuit.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  wrote quantum_feature_map_circuit")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-to", default=None)
    ap.add_argument("--skip-slow", action="store_true", help="skip the diarization timeline (re-embeds audio)")
    a = ap.parse_args()
    style()
    audit = json.load(open(MET / "paper_audit.json", encoding="utf-8"))
    d = load_k10()
    kta, sweep, hp = fig_kernels(d, audit)
    audit["kannada10"]["kta_train_all_routers"] = kta
    audit["kannada10"]["quantum_kta_by_alpha_local"] = {str(k): v for k, v in sweep.items()}
    audit["kannada10"]["kernel_hyperparameters"] = hp
    (MET / "paper_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    fig_pca_variance(d)
    fig_svd(d)
    fig_corr(d)
    fig_pca2d(d)
    fig_fewshot()
    fig_robust()
    fig_openset_cm(audit)
    fig_openset_bars(audit, kta)
    fig_der()
    fig_circuit()
    if not a.skip_slow:
        fig_timeline()
    if a.copy_to:
        dst = PROJECT_ROOT / a.copy_to
        dst.mkdir(parents=True, exist_ok=True)
        for f in OUT.iterdir():
            shutil.copy2(f, dst / f.name)
        print("copied to", dst)


if __name__ == "__main__":
    main()
