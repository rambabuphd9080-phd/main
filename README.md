# VKLNet: A Vector-Kuramoto-Lohe Physics Network for Freezing-of-Gait Detection in Parkinson's Disease

**Private PhD research repository. All rights reserved — see `LICENSE`. No part of this
code may be copied, run, or redistributed without the author's written permission.**

This repository documents the design, implementation, and evaluation of **VKLNet**, a
physics-grounded deep learning architecture for detecting freezing-of-gait (FOG) episodes
in Parkinson's disease patients from synchronized EEG and gait (wearable IMU) signals. It
is the code and results record underlying a Q1 SCI journal manuscript submission.

---

## 1. Problem Statement

Freezing of gait (FOG) is one of the most disabling motor symptoms of Parkinson's disease:
sudden, brief episodes in which a patient's feet feel "glued" to the floor despite the
intention to walk, sharply raising fall risk. Reliable automated FOG detection from
wearable/physiological sensors could enable real-time cueing interventions, but existing
machine-learning approaches to this problem share two weaknesses:

1. They are largely **black-box** (CNNs, LSTMs, generic attention/transformer fusion),
   offering no interpretable account of *why* a window is classified as FOG versus normal
   gait, and no explicit model of the cross-modal (EEG–gait) coupling dynamics that
   neuroscience suggests underlies FOG.
2. Published FOG-detection work is almost always validated on a **single recording cohort**,
   with little honest reporting of cross-cohort generalization, event-level (not just
   window-level) detection quality, or robustness to sensor/modality degradation — all of
   which matter for real-world deployment.

This project asks: can a physically-motivated, interpretable coupling/synchronization
mechanism match or clarify the behavior of standard black-box fusion baselines on this task,
while being evaluated with the statistical and practical rigor (session-level significance
testing, leakage-free thresholding, event-level metrics, external-cohort testing, modality
robustness) that the existing literature largely omits?

## 2. Proposed Algorithm — VKLNet

VKLNet generalizes the scalar Kuramoto/Lohe coupled-oscillator model to **vector-valued
states on a hypersphere**, learned end-to-end from EEG and gait features, and integrates it
with a compact hand-written attention block. The forward pass (see `vector_kuramoto.py`):

1. **(Optional) SalienceGate** — a diagonal reweighting of raw EEG/gait input features,
   initializable from real logistic-regression feature importances. Disabled
   (`use_salience_gate=False`) in all reported headline results; retained in code as a
   documented, superseded design-exploration component.
2. **VectorStateEmbedding** — projects each modality's hidden features onto a unit vector on
   the hypersphere S^(d-1), d = 8: `x0_m = normalize(W_m h_m)`.
3. **SkewGenerator** — produces a per-sample skew-symmetric generator
   `Omega_m = A_m - A_m^T` in the Lie algebra so(d), guaranteeing the resulting flow is a
   pure, norm-preserving rotation.
4. **VectorCouplingHead** — learns a per-sample pairwise coupling strength
   `K_ij = clamp(tanh(coupling_head(h_i, h_j)), -3.0, 3.0)` between modality states.
5. **LoheODELayer** — integrates the coupled vector ODE
   `dx_i/dt = Omega_i x_i + sum_j K_ij (x_j - <x_i, x_j> x_i)`
   via explicit RK4 (40 steps, dt = 0.05), renormalizing every state back onto the unit
   hypersphere at each step so the dynamics stay a genuine flow on S^(d-1).
6. **Order parameter & pairwise synchrony** — the vector analogue of the classical Kuramoto
   order parameter, `R = || (1/N) sum_m x_{T,m} ||`, plus pairwise synchrony
   `sync_ij = <x_{T,i}, x_{T,j}>`, exposed as interpretable auxiliary outputs.
7. **CustomAttentionBlock** — a small, hand-written (not library-imported) multi-head
   scaled-dot-product attention block (d_model = 16, n_heads = 4, d_ff = 32, residual +
   LayerNorm + feed-forward) applied over the physics-layer outputs. This is the one
   component shown to produce a statistically significant self-improvement over the
   no-attention variant (see Results).
8. **Severity embedding + ClassificationHead** — concatenates `[R, x_T, x0, K, h, attn_out]`
   into a severity embedding, followed by a fully connected classification head.

The **real novelty claim**, stated precisely (not overclaimed): (i) a vector/hypersphere
generalization of scalar Kuramoto–Lohe coupling applied to multimodal physiological FOG
detection; (ii) the hand-written attention integration, the one component with a verified
significant self-improvement; (iii) explicit, interpretable auxiliary outputs (R, pairwise
synchrony) that are class-discriminative, evaluated honestly rather than claimed as proof of
physiological synchronization (see Section 5).

## 3. Dataset

Li et al., "Multimodal Dataset of Freezing of Gait in Parkinson's Disease" (Xuanwu
Hospital, Beijing), filtered-data Mendeley record (DOI `10.17632/r8gmbtv7w2.3`). The
pipeline uses 13 anonymized session folders (two apparent duplicate folders, confirmed
byte-identical via MD5 checksum, correctly excluded). 12,422 total windows, 42.80% FOG
prevalence, real per-timestep onset/offset labels used for both window-level classification
and episode-level reconstruction.

**This repository does not include the raw dataset** (excluded via `.gitignore`) — dataset
access and terms are governed by the original Mendeley record's own license.

## 4. Implementation — Repository Layout

The codebase is organized into one folder per project section, each with its own `README.md`:

| Folder | Contents |
|---|---|
| [`architecture/`](architecture/README.md) | Core VKLNet model (`vector_kuramoto.py`) |
| [`data_preprocessing/`](data_preprocessing/README.md) | Dataset download + EEG/gait/clinical signal preprocessing |
| [`training_baselines/`](training_baselines/README.md) | Headline VKLNet training run + all baseline models + the documented architecture-generation history |
| [`multiclass_staging/`](multiclass_staging/README.md) | Real 3-class / 5-class FOG staging |
| [`ablations/`](ablations/README.md) | Random-coupling, modality/physics on-off, and imbalance-handling ablations |
| [`significance_testing/`](significance_testing/README.md) | Leakage-free nested thresholding, LOSO, seed-stability, DeLong/bootstrap significance tests |
| [`episode_level_and_postprocessing/`](episode_level_and_postprocessing/README.md) | Episode-level evaluation + hysteresis/temporal post-processing |
| [`robustness_and_calibration/`](robustness_and_calibration/README.md) | Modality-degradation robustness + calibration analysis |
| [`external_validation/`](external_validation/README.md) | Zero-shot evaluation + recalibration attempt on the independent FoG-STAR cohort |
| [`physiology_validation/`](physiology_validation/README.md) | Order-parameter class-separation test + raw-signal PLV physiological validation |
| [`metrics_and_efficiency/`](metrics_and_efficiency/README.md) | Metric utilities + parameter-count/inference-time efficiency comparison |
| [`sanity_tests/`](sanity_tests/README.md) | Synthetic-data correctness checks for the physics layers |
| [`legacy_exploration_other_modalities/`](legacy_exploration_other_modalities/README.md) | Earlier, unrelated PD/AD/HC differential-diagnosis exploration kept for a complete project history |

Trained model checkpoints, cached feature datasets, and raw data are intentionally excluded
from this repository (see `.gitignore`) — they are large binary artifacts, not source code,
and some derive from a third-party dataset with its own distribution terms.

## 5. Results (real, reproducible from the scripts above)

### 5.1 Headline binary FOG detection (GroupKFold(5), session-grouped)

| Model | Fold-avg AUC | Pooled OOF AUC |
|---|---|---|
| **VKLNet (proposed, with attention)** | **0.8657** | 0.8512 |
| CrossAttn (hand-written transformer baseline) | 0.8679 | 0.8486 |
| Gait-only VKLNet variant | 0.8769 | — |
| EEG-only VKLNet variant | 0.8661 | — |
| Attention-only, no physics coupling | 0.8644 | — |
| Random-coupling ablation | 0.8658 ± 0.012 | — |

Random coupling is statistically indistinguishable from learned coupling on AUC, and
gait-only features alone slightly outperform the full fusion model — both reported here
plainly rather than hidden, and discussed in Section 6 below.

### 5.2 Robustness checks

| Check | Result |
|---|---|
| LOSO (13-fold) | AUC 0.878 ± 0.040 |
| 3-seed stability | mean AUC 0.8625 ± 0.0027 |
| Window-level DeLong, VKLNet vs CrossAttn | z = 2.5784, p = 0.0099 (significant) |
| Session-level cluster bootstrap, VKLNet vs CrossAttn | p ≈ 0.271 (**not** significant) |
| Session-level cluster bootstrap, VKLNet vs NaiveConcat | p ≈ 0.010 (significant, survives BH correction) |

### 5.3 Leakage-free nested threshold operating point

| Metric | VKLNet (5-fold mean ± std) |
|---|---|
| Accuracy | 0.7798 ± 0.0219 |
| Precision | 0.6777 ± 0.1325 |
| Recall | 0.8369 ± 0.0707 |
| Specificity | 0.7284 ± 0.0695 |
| F1 | 0.7424 ± 0.0863 |

### 5.4 Episode-level detection and temporal post-processing

| Operating mode | Episode sensitivity | False alarms / hour | Mean delay |
|---|---|---|---|
| No post-processing (per-fold thresholds) | 96.9% (314/324) | 199.4 (688 alarms / 3.4506 h) | 0.204 s |
| **Hysteresis thresholding (adopted)** | **97.2% (315/324)** | **175.6** | **0.165 s** |
| Minimum-duration requirement (rejected — sensitivity cost too high) | 70.1% | 84.3 | 0.80 s |

### 5.5 Modality robustness (controlled degradation)

| Condition | AUC | Δ vs clean |
|---|---|---|
| Clean | 0.8512 | — |
| EEG zeroed | 0.7909 | −0.060 |
| Gait zeroed | **0.3913** | **−0.460 (catastrophic, below chance)** |

VKLNet is heavily gait-dependent and fragile to gait-sensor failure — disclosed here as a
real, important deployment-relevant limitation, not a strength.

### 5.6 External-cohort validation (FoG-STAR, Borzì et al. 2026, Zenodo)

The gait-only VKLNet variant (trained only on the original 13-session cohort) was evaluated
zero-shot on 5,432 windows from 22 independent FoG-STAR subjects:

| Evaluation | AUC | Recall at any reasonable threshold |
|---|---|---|
| Zero-shot | 0.598 | 0 (predictions never cross into positive territory) |
| Subject-disjoint recalibration attempt | 0.398 (worse than zero-shot) | 11–18%, precision ~12–13% (near-random) |

Honest conclusion: external generalization of the gait-only pathway to an independent
cohort is **not** established by this work, and a naive domain-recalibration attempt made
ranking performance worse, not better. Full multimodal (EEG+gait) external validation was
not possible, since FoG-STAR does not include EEG.

### 5.7 Interpretability vs. physiological claims

| Finding | Result | Honest interpretation |
|---|---|---|
| Learned order parameter R, Normal vs FOG | 0.750 vs 0.549, Mann–Whitney p < 0.0001 | Real, significant class-discriminative signal in the **learned latent representation** |
| Raw-signal phase-locking value (PLV), Normal vs FOG | 0.0364 vs 0.0364, p = 0.813 | **Null** — does not independently establish physiological EEG–gait synchronization |

R separates classes; this is not treated as proof that R recovers a physiological
synchronization phenomenon, since the raw-signal PLV check found no such effect.

## 6. Honest Summary of the Core Finding

This project's defensible contribution is the **interpretable vector-synchronization
representation and attention mechanism**, validated with real statistical rigor — not an
unqualified claim that the Lohe coupling mechanism outperforms simpler baselines. Gait-only
features and random coupling both perform comparably to or better than the full learned
VKLNet on raw AUC. The honest, reviewer-defensible claim is: (1) the custom attention block
gives a real, significant self-improvement; (2) the learned order parameter R is a genuine
class-discriminative signal, reported as a property of the learned representation rather
than as validated physiology; (3) the architecture's main value at this stage is
interpretability and a documented diagnose-before-redesign development methodology, with
external generalization explicitly identified as unresolved future work.

---

*Private repository — All Rights Reserved. See `LICENSE`.*
