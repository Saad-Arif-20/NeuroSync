# Evidence map for the 1 Dec 2026 project update (Saad Arif)

Every claim in the briefing and where it can be checked. Log = experiments/evidence/EVIDENCE_LOG.md; images are in experiments/evidence/.

| Claim in briefing | Evidence | Status |
|---|---|---|
| 200-way retrieval, chance 0.5% / 2.5% | E07, E10 (shuffled controls near chance) | Verified in own runs |
| THINGS-EEG2, 10 subjects, 16,540 train / 200 test pictures, 17 channels x 100 samples | E03, E04, E05 | Verified in own runs |
| Downloaded files match OSF sizes | E03 (4 files), E10 (subject zips size-checked) | Verified in own runs |
| Training and test pictures share no object concepts; 4 / 80 repetitions | bioRxiv preprint 10.1101/2022.03.15.484473 (Results: "no overlapping object concepts", Stimuli, Fig. 1) | Read in preprint; read the published NeuroImage version too before citing |
| Ethics: committee of the Department of Education and Psychology; informed written consent | Same preprint, Participants section | Read in preprint; the Freie Universitaet Berlin attribution should be confirmed in the published paper |
| Licence CC BY 4.0 | E21 (OSF API: api.osf.io/v2/nodes/3jk45/ -> licence 'CC-By Attribution 4.0 International'); E21a, E21b | Verified on OSF project record on 1 Dec 2026; re-check on osf.io before submission |
| Baseline 30.5 / 61.9 | E10 | Verified |
| Training trick + 3 models 33.6 / 67.4 | E12 | Verified |
| DINOv2 + CLIP 53.0 / 84.8 | E15 | Verified |
| More models/layers 56.3 / 88.1 | E16 | Verified |
| Fully connected network 74.9 / 95.1 (CSLS 87.4 / 99.1) | E17 | Verified |
| Better features 80.0 / 97.1 (CSLS 92.5 / 99.6) | E18 | Verified |
| Final 94.4 / 99.9, paired +14.4 +/- 3.2, 10/10 subjects; CSLS 99.1 / 100.0 | E19 (E19b_final_results.jpg); S01-S02 from the first run's printed output | Verified; note runtime was recycled between S02 and S03 (caveat in the log) |
| Shuffled-label control at chance (S01) | E19 (0.5 / 5.0) | Verified, one subject only |
| Transformer worse than baseline (22.2) | E11 | Verified |
| Blur targets stopped on validation | E13 | Verified |
| Longer training worse; extra layers +0.9 below +2.0 bar | E18, E20 | Verified (validation only) |
| Recent preprints about 92-95% top-1 | docs/RESEARCH_NOTES_techniques_2026-11-27.md | Reported by preprints, NOT independently verified |
| Early version used placeholder data | Saad's own statement; early repo history | Check the commit history before presenting |
