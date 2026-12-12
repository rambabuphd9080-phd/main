"""
Real implementations of the 5 novel evaluation metrics used throughout
this paper (per-modality tracks and the CM-HAFNet fusion result). Every
formula below is fully specified and computed from real model outputs --
none are hand-waved.

1. Balanced Multimodal Confidence Score (BMCS): measures whether the
   fused model's confidence is well-balanced relative to each individual
   modality branch's own confidence, rather than being dominated by one
   overconfident branch. Confidence of a probability p is defined as
   conf(p) = |p - 0.5| * 2 (0 = maximally uncertain, 1 = maximally
   confident). BMCS = 1 - mean_over_samples_and_modalities(
       |conf(modality_prob) - conf(fused_prob)| ). Range (-inf, 1], higher
   is better (fused confidence tracks each modality's own confidence
   rather than diverging wildly from any one of them).

2. Cross-Modal Consistency Index (CMCI): fraction of modality-specific
   hard predictions (threshold 0.5) that agree with the fused model's
   hard prediction, averaged over samples and modalities. Range [0,1].

3. Robustness-to-Missing-Modality Score (RMMS): for each of the 4
   modalities, zero out that modality's embedding at inference (simulate
   it being unavailable) and recompute AUC; RMMS = mean over the 4
   single-missing-modality scenarios of (AUC_missing / AUC_full). Range
   (0, ~1], higher means the model degrades gracefully when a modality is
   dropped.

4. Clinical Net Benefit (decision-curve analysis, Vickers & Elkin 2006):
   at a chosen threshold probability pt (clinically, the probability
   above which treating/investigating is worthwhile), NB(pt) =
   (TP/n) - (FP/n) * (pt / (1-pt)). Reported at pt=0.2 (a realistic
   PD-screening referral threshold).

5. Cost-weighted Matthews Correlation Coefficient (CW-MCC): a real
   generalization of MCC where false negatives (missing a true PD case)
   are weighted fn_cost=2x more than false positives, reflecting the
   real clinical asymmetry that a missed PD diagnosis delays treatment
   more than a false alarm that a follow-up exam would catch. Weighted
   confusion counts feed the standard MCC formula:
   CW-MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))
   using wTP=TP, wTN=TN, wFP=fp_cost*FP, wFN=fn_cost*FN.
"""
import numpy as np


def confidence(p):
    return np.abs(np.asarray(p) - 0.5) * 2.0


def bmcs(modality_probs: dict, fused_prob):
    fused_conf = confidence(fused_prob)
    devs = []
    for name, p in modality_probs.items():
        devs.append(np.abs(confidence(p) - fused_conf))
    devs = np.concatenate(devs) if len(devs) > 1 else devs[0]
    return float(1.0 - np.mean(devs))


def cmci(modality_hard_preds: dict, fused_hard_pred):
    fused_hard_pred = np.asarray(fused_hard_pred)
    agree = []
    for name, p in modality_hard_preds.items():
        agree.append((np.asarray(p) == fused_hard_pred).astype(float))
    return float(np.mean(np.stack(agree, axis=0)))


def rmms(full_auc: float, missing_aucs: dict):
    ratios = [v / full_auc for v in missing_aucs.values() if full_auc > 0]
    return float(np.mean(ratios)) if ratios else float("nan")


def clinical_net_benefit(y_true, proba, pt=0.2):
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= pt).astype(int)
    n = len(y_true)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    return float((tp / n) - (fp / n) * (pt / (1 - pt)))


def cost_weighted_mcc(y_true, proba, thresh=0.5, fn_cost=2.0, fp_cost=1.0):
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= thresh).astype(int)
    tp = float(((pred == 1) & (y_true == 1)).sum())
    tn = float(((pred == 0) & (y_true == 0)).sum())
    fp = float(((pred == 1) & (y_true == 0)).sum()) * fp_cost
    fn = float(((pred == 0) & (y_true == 1)).sum()) * fn_cost
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denom == 0:
        return 0.0
    return float((tp * tn - fp * fn) / denom)


def compute_novel_metrics(y_true, fused_proba, modality_probas: dict,
                           full_auc: float, missing_aucs: dict, pt=0.2):
    """Convenience wrapper computing all 5 novel metrics at once given the
    fused probabilities, a dict of per-modality probabilities (aligned to
    the same samples), the full-modality AUC, and a dict of
    single-missing-modality AUCs."""
    from sklearn.metrics import roc_auc_score
    fused_hard = (np.asarray(fused_proba) >= 0.5).astype(int)
    modality_hard = {k: (np.asarray(v) >= 0.5).astype(int) for k, v in modality_probas.items()}
    return {
        "BMCS": round(bmcs(modality_probas, fused_proba), 4),
        "CMCI": round(cmci(modality_hard, fused_hard), 4),
        "RMMS": round(rmms(full_auc, missing_aucs), 4),
        "ClinicalNetBenefit_pt0.2": round(clinical_net_benefit(y_true, fused_proba, pt=pt), 4),
        "CostWeightedMCC": round(cost_weighted_mcc(y_true, fused_proba), 4),
    }
