# FPR evidence pack (facts only), prepared 3 Dec 2026 for Saad Arif, SRN 25062380

Purpose: a checked fact base to write the Final Project Report from. It contains NO report prose. Judgements ("achieved / partly / not") are my reading of the evidence; Saad decides and writes his own. Sources: experiments/evidence/EVIDENCE_LOG.md (E01-E21), git history, arXiv/publisher pages checked on 3 Dec 2026.

Official requirements used (FPR Details PDF, Canvas page): due Mon 14 Dec 2026 15:30 UK; about 6,000 words; sections 1-7 then Final AI Use Statement then References then Appendices; file name like `25062380-Saad-Arif FPR.docx` (doc/docx/rtf, one file); Software Artefact and Viva details are separate Canvas submissions. Weights: 10 / 15 / 15 / 25 / 15 / 15 / 5 (definition, research, design, technical development and ownership, testing and results, evaluation, report quality). Module: IPR 10%, FPR 70%, viva 20%.

## 1. Git history facts (check against what the IPR said)

| Fact | Evidence |
|---|---|
| Repo history starts 29 May 2026 (6 commits that day); 14 commits 31 May; 10 on 1 Jun; then nothing until 19 Nov 2026 | `git log` (57 commits in total, one branch, master) |
| The early repo used random placeholder data: `eeg/dataset.py` generates `np.random.randn` EEG ("Mock dataset size"); `backend/main.py` returns random 512-d embeddings and a canned LLM string | commit 127a0fb and 97bd0a3-era files |
| First real-data commit is a9e430d on 19 Nov 2026 18:31 (+0500): things_dataset.py, baseline_encoder.py, tests, train_things_eeg.py, evidence log, step-1 script | `git log --follow` for each file |
| IPR (9 Nov) said "commits from June 2026" and "the real-data work was committed on 9 November 2026". Git shows 29 May 2026 as the first commit and 19 Nov as the first real-data commit | Do not repeat these two statements in the FPR. The 2-9 Nov work is evidenced by the dated evidence log and screenshots (E01-E09), and by the Colab notebook, not by commits |
| Pre-registration pattern: scripts for E12-E20 were committed BEFORE the runs, evidence commits after (e.g. E19 plan 14f32cb at 10:04 on 27 Nov, evidence 3c6e76f on 30 Nov; E20 plan 517f2b0 19:27, evidence 6e48f18 20:12 on 30 Nov) | git log |
| Authors in history: "Saad-Arif-20" 30 commits, "Saad Arif" 18, "Claude" 9 | `git log --format=%an` |

## 2. IPR objectives: final status according to the evidence

| IPR objective | Evidence | Status by my reading |
|---|---|---|
| 1. Working retrieval baseline on real data, beats chance | E07, E09 (S01), E10 (all 10 subjects: 30.5 +/- 6.8 top-1, 61.9 +/- 8.1 top-5) | Achieved |
| 2. Result is real, not leakage: shuffled control at chance, several seeds | E07, E09, E10 (shuffled controls 0.0-0.5% top-1 for all 10 subjects), later controls on S01 only in E12, E15-E19 | Achieved (controls for E15-E19 are S01 only, state this) |
| 3. At least 5 of 10 subjects by 4 Dec, per-subject and mean with spread | E10 on 19 Nov covered all 10 subjects; every later phase B used all 10 | Achieved and exceeded (10 of 10) |
| 4. Compare NICE-style baseline vs original CNN-Transformer across subjects | E11: Transformer 22.2 / 50.2 vs baseline 30.5 / 61.9; baseline better in all 10 subjects. Caveat: original encoder untuned, built for 64x1000 input | Achieved |
| 5. Picture-order (trial-order) leakage check by 11 Dec | No dedicated experiment exists in the log or code | Not achieved as a dedicated experiment. Facts relevant to the concern: model input is the EEG array only (no trial index); validation holds out whole concepts; shuffled-label controls fall to chance. These reduce the concern but are an argument, not a test. Saad should say so honestly |
| Emerged after the IPR: improve the method with validation-gated experiments | E12-E20; final E19 94.4 +/- 2.7 / 99.9 +/- 0.2 | Not an IPR objective: explain the scope change and why |

## 3. Results progression (test set, 10-subject mean, plain top-1 / top-5 unless stated)

| Step | Change | Result | Evidence |
|---|---|---|---|
| E10 | CNN baseline, 3 seeds per subject | 30.5 / 61.9 | E10 |
| E11 | original CNN+Transformer | 22.2 / 50.2 (worse) | E11 |
| E12 | rep-aug + 3-model ensemble | 33.6 / 67.4 | E12 |
| E13 | blur-prior targets | stopped on validation (+0.0), test not run | E13 |
| E14 | other image backbones | stopped on validation (+0.0), test not run | E14 |
| E15 | DINOv2-base mid-layer teacher fused with CLIP | 53.0 / 84.8 | E15 |
| E16 | more layers, 3-way fusion | 56.3 / 88.1 | E16 |
| E17 | MLP encoder (CSLS separate) | 74.9 / 95.1 (CSLS 87.4 / 99.1) | E17 |
| E18 | catL12 teacher set | 80.0 / 97.1 (CSLS 92.5 / 99.6) | E18 |
| E19 | spatial patch tokens + conv adapter, fusion H | 94.4 / 99.9 (CSLS 99.1 / 100.0), paired +14.4 +/- 3.2 vs E18, 10/10 subjects | E19 |
| E20 | extra patch layers | stopped, +0.9 below +2.0 rule | E20 |

Per-subject E19 plain top-1 (S01-S10, from colab_e20.py E19P): 96.5, 94.0, 97.0, 90.5, 90.5, 97.0, 93.0, 95.5, 92.5, 97.5 (mean 94.35). CSLS top-1 (E19C): 99.5, 99.5, 99.5, 97.0, 98.0, 99.5, 99.5, 99.5, 98.5, 100.0 (mean 99.05). Per-subject baseline top-1 (E10): 25.7, 23.8, 28.0, 27.8, 20.5, 36.5, 31.5, 39.2, 30.7, 41.5 (mean 30.52). I recomputed these means tonight and they match the log. Per-subject E19 top-5 exists only in the screenshot E19b_final_results.jpg.

Validation protocol (no test data): 20 held-out concepts (RandomState 123) = 200 val images, 16,340 train; subjects 1-3, seeds 0-1; decision threshold +2.0 val top-1 fixed in advance; selection on plain score; test used once per chosen configuration.

## 4. Sources verified on 3 Dec 2026 (page opened, existence and quoted figure checked)

| Source | What was confirmed | Not confirmed |
|---|---|---|
| Gifford, Dwivedi, Roig, Cichy (2022) NeuroImage 264:119754, doi 10.1016/j.neuroimage.2022.119754 (PMC9771828, published version) | Ten adults (mean age 28.5, 8F 2M); informed written consent; approved by the ethical committee of the Department of Education and Psychology, Freie Universitaet Berlin, per the Declaration of Helsinki; training and test images have no overlapping object concepts; 1654 training concepts x 10 images = 16,540, 200 test concepts x 1 image; 4 reps train, 80 reps test; 17 occipital/parietal channels selected from a 64-channel recording, downsampled to 100 Hz | Licence statement is not in the paper text I read; licence is from OSF (E21, CC BY 4.0) |
| OSF project 3jk45 | CC BY 4.0 via OSF API (E21, 1 Dec) | Re-check on osf.io before submitting |
| Song et al. NICE-EEG, arXiv 2308.13234 | 15.6 top-1 / 42.8 top-5 (200-way zero-shot). ICLR 2024 proceedings page exists (proceedings.iclr.cc, 2024) | |
| RPA, arXiv 2609.31698 (Jin, Song, Liu; submitted 19 Sep 2026) | 95.4% within-subject top-1 | Top-5 99.8 not on abstract page (read in the full text on 27 Nov; recheck before citing) |
| AttrEcho, arXiv 2611.09123 (Xiao et al.; 9 Nov 2026) | 94.8 / 99.7 intra-subject 200-way | |
| DTHA, arXiv 2611.12798 (Wu et al.; 10 Nov 2026) | 92.4 top-1 | Top-5 99.5 not on abstract page |
| HCF, arXiv 2609.02582 (Wang, Wu, Li; 2 Sep 2026) | 78.1 mean top-1, 86.4 with CSLS | Top-5 98.5 not on abstract page |
| MB2L, arXiv 2605.04680 (Liu et al.; 6 May 2026) | 80.5 / 97.6 | |
| LVBP/HVF, arXiv 2602.07495 (Zheng et al.; 7 Feb 2026, title "Learning Brain Representation with Hierarchical Visual Embeddings") | Paper exists | 75.7 / 94.6 not on abstract page: do not cite the numbers unless you open the paper |
| Shallow Alignment, arXiv 2601.21948 (Du et al.) | Paper exists | 82.6 / 97.7 not on abstract page: same caution |
| UBP, arXiv 2503.04207 (Wu et al., Mar 2025, "Bridging the Vision-Brain Gap with an Uncertainty-Aware Blur Prior") | 50.9 / 79.7 | Page does not say EEG explicitly |
| Benchetrit, Banville, King, arXiv 2310.19812 | Exists; arXiv preprint (no venue on the page); IPR cites it as arXiv, fine | |
| Radford et al. CLIP, arXiv 2103.00020 | Exists | |
| Takagi and Nishimoto, CVPR 2023 | CVPR virtual poster page and openaccess supplementary exist | Full text not opened tonight |
| Hebart et al. (2019) PLoS ONE 14(10):e0223792 | PMC6793944 exists | Full text not opened tonight |

Rule for the FPR: cite only papers you have opened yourself. All 2026 items above are preprints; say so. The published numbers are not like-for-like with ours (different data rate, pipelines, selection).

## 5. Ownership and AI facts for the Final AI Use Statement (facts, not wording)

- Evidence log "Who ran it / code" column: E08 onward reads "Code by Claude; Saad to review/understand" or "Run by Claude" (E01-E09 columns vary, check them).
- Claude wrote or co-wrote the experiment scripts, the analysis and the evidence log text; Saad ran Colab, made go/stop decisions, and committed. Git authors: Claude 9 commits.
- IPR statement said "I designed the pipeline... ran every experiment". The FPR statement should describe the real split accurately, per the brief (p.7: where, why, contribution, how checked, errors found, what is your own).
- Checks that exist: 6 unit tests (E08), shuffled-label controls, seeds, validation-only selection, pre-registered decision rules, bug found by the evidence process (E18 zero-init spatial filters), recomputed means.
- Viva: be able to explain and modify the MLP encoder, InfoNCE loss, validation protocol, the E19 adapter and fusion, and CSLS.

## 6. Known weaknesses to state, and things not verified

- Validation is small (3 subjects x 2 seeds, 200 images) and many candidates were compared, so winner's curse is possible.
- S01-S02 and S03-S10 of E19 come from different Colab sessions.
- Shuffled controls for E15-E19 are S01 only.
- CSLS is transductive; never the headline.
- Earlier baselines in paired comparisons are the earlier per-subject values, not re-runs.
- The raw E19 results file lived on a Colab VM; the per-subject values are preserved in colab_e20.py and the screenshot.
- Literature top-5 figures marked "not confirmed" in section 4 were not re-opened tonight.
- Dataset images are THINGS images: do not republish them.
