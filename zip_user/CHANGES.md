# EchoFlow-Q report — revision summary

Source: `EchoFlow-Q_updated_source.zip` (main.tex, refs.bib, figures/), extracted to `report_revised/`.
Edited file: `report_revised/main.tex` (2,483 lines → about 1,100). `refs.bib` and all images are unchanged.

## Removed
- All 6 algorithm blocks (pseudocode) and the `algorithm`, `algpseudocode` and `listings` packages.
- The List of Abbreviations, the Notation appendix and the Code appendix.
- Introduction subsections: Scope, Contributions and Paper Organization.
- The "Ambient Acoustic Monitoring for Dementia" literature subsection (cut to one sentence).
- The Clinical Deployment Mapping subsection and its table, "Reading the Benchmarks as Clinical Proxies", the Limitations list, and "Clinical Deployment, Privacy and Ethical Considerations".
- Ambient-media paragraph in the Motivation section.
- Redundant tables: Hyper-parameters (key values now in the text), Per-language Multilingual-16 results, and Live registration (values now in the text).
- Equations that were not essential: DC removal, MFCC, z-score, the separate PCA optimisation step, the SVM primal and Lagrangian, the PSD tolerance, WER/CER, the cosine distance and the cluster centroid.
- Every cross-reference to sections ("Section 4", "Sec. 8A" and so on), "the paper makes no claim…" style sentences, and all `\label{sec:…}`.
- Unused citations (bibliography now lists 34 cited entries instead of about 70; IEEEtran prints only cited ones).

## Shortened
- Abstract, introduction, literature survey (kept: Deep Speaker Embeddings, Open-Set Recognition, Speaker Diarization, Quantum Kernelization, Multilingual Speech Datasets and Services, Research Gap of 3 sentences).
- Motivation: 3 short paragraphs, no subheadings.
- "Research questions" renamed **Questions to Be Discussed in the Project** (4 questions).
- The per-equation symbol tables were replaced by one short "where …" sentence.
- Methodology and Results rewritten more compactly; all numbers are copied unchanged from the original.
- Conclusion: 2 paragraphs. Future Work: 1 sentence.

## Reformatted
- Title block: removed the 12 mm blank row and the line-spacing hacks under the author block.
- Abstract and keywords: no blank line between them.
- Every figure: caption = figure title, then a **Description:** paragraph inside the same float, directly under the image. It is set as a normal justified paragraph (macro `\desc`), not with manual tabs.
- Every table: title (caption) → content → **Description:** paragraph inside the float.
- Appendix figures were moved into the sections where they belong:
  - covariance heatmap → Formulation / Covariance and PCA
  - PCA 2-D speaker projection → Formulation / PCA
  - speaker cards → Results / End-to-End System
- Heatmap descriptions match what each image shows:
  - Gram matrices: colour only, no numbers.
  - Block means: a number in every cell.
  - Covariance: panel (a) has no numbers, panel (b) has numbers.
  - Live-cohort centroid matrix: a number in every cell.
- Abbreviations: written out in Title Case on first use, short form afterwards.

## Preserved
- Title, authors, affiliations, acknowledgement, team details, section order, IEEEtran class, flowchart, all 20 image files (only their display width was changed), all reported results.
- Three citations of the guide's papers (`mamatha2024ellipsoid`, `reddy2026radiator`, `ram_elevator`). They are now in one sentence at the start of the Formulation section instead of three unrelated sentences.

## Second revision
- **Identity checked against the ZIP.** The original zip was re-extracted to `zip_original/` and compared field by field. Title, both authors, emails (with roll-number IDs u4aie25261 / u4aie25260), department, school, institution, guide, GitHub URL and team number all match exactly.
- **Appendix restored word for word from the ZIP.** "Project Details" again contains the Code and Dataset Links list, the Contributions table (both members, unchanged, including "(ASR, MT, TTS)") and the Team Number.
- MT is now written out on first use: "Machine Translation (MT)".
- **Every equation (14) now has every symbol defined right after it** (e.g. $f$, $x$, $\theta_{ij}$, $\vect{X}_c$, $n$, $d$, $\tr$, $\vect{U}$, $\vect{V}$, $\bm{\Sigma}$, $\vect{B}$, $b$, $i$, $|0\rangle^{\otimes k}$, $\vect{K}_{AB}$, $N$, $\vect{L}$, $\vect{I}$, $\vect{1}$, $\mathbb{E}$, $c$, $g_c$, $s$, $\hat y$, $T_{\text{miss}}$, $r$). Each also has a sentence on why it matters. The centering matrix was renamed $\vect{P}$ so it is not confused with the Hadamard gate $H$.
- **Tables (14).** Each is title → content → **Inference:** inside the same float. Captions read "Table 1", "Table 2", …
- **Figures (21).** Each is image → "Figure n" title → **Description:**. Every figure is now referred to in the text; in-text references say "Figure" instead of "Fig.".
- Checked again: there is no "research question", RQ numbering, algorithm, pseudocode or section cross-reference in the source.

## Page count
See the note in the final message. The document must be compiled (pdfLaTeX + BibTeX, e.g. Overleaf) to confirm the page count.
