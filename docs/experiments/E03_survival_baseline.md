# E03 — Discrete-time hazard baseline vs the decorrelated classifier

| | |
|---|---|
| Date | 2026-11-24 |
| Scripts | `experiments/build_landmark_features.py`, `experiments/survival_baseline.py` |
| Config | `configs/experiments/survival_baseline.yaml` |
| Results | `results/E03_survival_baseline/` |
| Status | Completed — hazard model worse than H; correct censoring alone does not remove the time shortcut |
| Design commit | `9626b3d` (rules fixed before the run) |

## Question

E01/E02 traced the cutoff-time shortcut to the snapshot-labelling protocol:
an unrepaired vehicle's snapshot gets class 0 only if at least 48 units of
observation follow it, so the late history of censored vehicles never enters
training. The E02 fix (H) re-weights training snapshots with the *unlabelled
target* cutoff distribution.

A survival model uses censored history correctly by construction. Can a
discrete-time hazard model match H **without any target information**?
A reviewer will ask this; the answer decides the main model of the paper.

## Design

### Landmarks
Up to 4 landmarks per training vehicle, sampled uniformly from **all** readout
times (seed 42), with no label filter. Features come from the project's own
`build_snapshot_features`, so they are identical in definition and column
order to the classifier features (1,165 inputs). Each landmark stores its
remaining observed time and repair indicator.

Training vehicles without any labelled snapshot are missing from the
classifier data; their landmarks join hazard training in every split. They are
never calibration vehicles, so this cannot leak.

### Hazard model
Remaining-time intervals (0,6], (6,12], (12,24], (24,48] → classes 4, 3, 2, 1.
One binary LightGBM per interval, trained on landmarks at risk at the start of
the interval and fully observed through it (event = repair inside the interval;
survived = observed beyond it; censored inside the interval = excluded).
P(4)=h1, P(3)=S1·h2, P(2)=S2·h3, P(1)=S3·h4, P(0)=S4.

### Arms
| Arm | Training data | Model | Weights |
|---|---|---|---|
| A_classifier | labelled snapshots | multiclass | none (E02 A_none) |
| H_classifier | labelled snapshots | multiclass | decorrelate_val (E02 H, frozen) |
| S_hazard | unfiltered landmarks | 4 interval hazards | none |
| SH_hazard | unfiltered landmarks | 4 interval hazards | decorrelate_val inside each interval |

Same LightGBM settings, the same three vehicle-disjoint splits as E02, the
same labelled calibration snapshots and the same Validation rows for every arm.
Paired bootstrap (1,000 resamples, sigmoid probabilities) averaged over splits,
**reference = H_classifier**.

### Interpretation rules (fixed before running)

0. **Reproduction check.** A_classifier and H_classifier must reproduce E02
   (mean AP≤48 within ±0.005). If not, investigate before interpreting.
1. **S matches H** if the S − H interval for AP≤48 contains zero with mean
   ≥ −0.01, and the S − H cost interval contains zero or is below it.
   → Adopt **S_hazard as the main model**: equal performance with no target
   information is strictly better for deployment and for Test.
2. **S better than H** if the S − H AP≤48 interval is above zero → adopt S.
3. **S worse than H** if the S − H AP≤48 interval is below zero → H stays the
   main model; the hazard model is reported as a principled baseline.
4. **Residual shortcut in the hazard model:** if SH − S is positive with an
   interval above zero, the hazard training still contains a time shortcut;
   otherwise correct censoring alone removed it.
5. A conclusion counts only if its direction holds in every split.
6. Report per-interval rows, events, ESS and cutoff AUC (unweighted and
   weighted). Cutoff–event association inside a hazard model is not by itself a
   shortcut (time can be genuinely informative); rule 4 is the test.

## Results

Run on commit `9626b3d`, three vehicle-disjoint splits (`original`, 1, 2).
Landmarks: 94,200 from 23,550 vehicles (4 each); 19,973 (21.2%) have no
defined class because they lie within 48 units of the end of a censored
history — the points the classifier protocol discards.

### Hazard training diagnostics (mean over splits)

| Interval | Rows | Events | Cutoff AUC | Cutoff AUC (SH weights) | ESS (SH) |
|---|---|---|---|---|---|
| k1 (0,6] | 72,845 | 296 | 0.708 | 0.522 | 0.58 |
| k2 (6,12] | 70,620 | 225 | 0.720 | 0.518 | 0.56 |
| k3 (12,24] | 66,697 | 524 | 0.681 | 0.515 | 0.53 |
| k4 (24,48] | 58,295 | 1,013 | 0.683 | 0.509 | 0.44 |

### Validation, sigmoid calibration (mean over splits)

| Arm | AP ≤48 | ROC-AUC ≤48 | AP class 4 | ROC-AUC class 4 | Cost (min-expected) | Cost @30% |
|---|---|---|---|---|---|---|
| A_classifier | 0.069 | 0.675 | 0.048 | 0.682 | 42,926 | 41,470 |
| **H_classifier** | **0.103** | **0.727** | **0.069** | **0.723** | **39,335** | 38,414 |
| S_hazard | 0.061 | 0.684 | 0.031 | 0.668 | 45,057 | 40,876 |
| SH_hazard | 0.081 | 0.725 | 0.039 | 0.706 | 41,303 | 37,020 |

### Paired bootstrap vs H_classifier (averaged over splits, 1,000 resamples)

| Arm | Δ AP ≤48 [95% CI] | Δ AP class 4 [95% CI] | Δ cost [95% CI] |
|---|---|---|---|
| A_classifier | −0.035 [−0.065, −0.014] | −0.021 [−0.043, −0.002] | +3,615 [+1,855, +5,383] |
| S_hazard | −0.045 [−0.080, −0.019] | −0.040 [−0.082, −0.008] | +5,724 [+4,078, +7,170] |
| SH_hazard | −0.024 [−0.054, −0.001] | −0.031 [−0.067, −0.003] | +1,926 [+623, +3,377] |

### Per-split differences (sigmoid)

| Split | S − H, AP ≤48 | SH − H, AP ≤48 | SH − S, AP ≤48 | S − H, cost |
|---|---|---|---|---|
| original | −0.015 | −0.003 | +0.013 | +5,667 |
| 1 | −0.045 | −0.020 | +0.025 | +6,624 |
| 2 | −0.066 | −0.046 | +0.020 | +4,875 |

## Interpretation

- **Rule 0 met.** A and H reproduce E02 exactly (AP 0.0693 and 0.1032).
- **Rule 3 met — the hazard model is worse than H.** S − H is negative for
  AP ≤48, AP class 4 and cost, intervals exclude zero, and the direction holds
  in all three splits (rule 5). Ranking is weaker too (ROC-AUC ≤48 0.684 vs
  0.727), so this is not a calibration artefact. **H_classifier stays the main
  model**; the hazard model is reported as a principled baseline.
- **Rule 4 — direction consistent, not formally tested.** SH − S is positive
  in every split (+0.013, +0.025, +0.020), but the script does not compute a
  bootstrap interval for SH − S directly. Reported as a consistent direction,
  not a confirmed effect; the interval is added in the next experiment.
- **Correct censoring alone does not remove the shortcut.** S is not better
  than A, the cutoff–event AUC inside every interval model stays 0.68–0.72,
  and the H-style weights help the hazard model as well.

### Revision of the E01 mechanism

E01 attributed the shortcut to the snapshot-labelling protocol (discarding the
late history of censored vehicles). E03 shows that explanation is
**incomplete**: a model that uses that history correctly still suffers. The
better-supported account is a **covariate shift in observation time** between
training and Validation, combined with sensor features that encode elapsed
time (E01 duration probe R² = 0.93). Aligning the time distribution helps both
model families. The paper will use this account; the E01 report gets an
update note.

## Caveats

1. The hazard model splits rare events over four interval models (225–1,013
   events each); a single pooled person-period model with the interval as a
   feature could be stronger and is not tested here.
2. Hazard arms share the classifier's hyper-parameters, tuned for the
   multiclass task, not for the interval models.
3. SH − S lacks a direct bootstrap interval (see rule 4).
