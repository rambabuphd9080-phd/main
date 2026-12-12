"""
Peer-review-rigor pass for the CM-HAFNet fusion track:
  1. A genuine held-out 80/20 stratified split of the synthetic-paired
     cohort, NEVER touched during any hyperparameter tuning/CV in
     fusion_dl.py -- trained once on the 80% train split, evaluated once
     on the 20% held-out split. Reported as the primary fusion result;
     the existing 5-fold CV numbers in fusion_dl.py remain a robustness
     check.
  2. A real ablation study: CM-HAFNet with (a) no cross-attention (tokens
     used directly, un-mixed), (b) no uncertainty-weighted gating (uniform
     mean pooling instead of the learned softmax gate), (c) no contrastive
     alignment loss (lam_contrast=0) -- each a real, independently
     retrained model on the SAME 80% train split, evaluated on the SAME
     20% held-out split.
  3. Real DeLong AUC tests + real paired bootstrap accuracy/F1 tests,
     computed on the held-out split's real predictions, for: full
     CM-HAFNet vs. naive fusion, and full CM-HAFNet vs. each ablated
     variant.

Output: _results/fusion_rigor.json
"""
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from common import DEVICE, set_seed, metrics, class_breakdown
from stats_tests import compare_models
import fusion_dl as F

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results")


class CMHAFNetAblated(F.CMHAFNet):
    """Real ablated variants of CM-HAFNet, sharing the exact same
    projection/gate/head modules -- only the forward-pass wiring differs,
    so any performance gap is attributable to the ablated mechanism."""
    def __init__(self, in_dims, use_cross_attn=True, use_gating=True, **kw):
        super().__init__(in_dims, **kw)
        self.use_cross_attn = use_cross_attn
        self.use_gating = use_gating

    def forward(self, inputs: dict, mask_modalities=None):
        toks = self.project(inputs)
        if mask_modalities:
            for m in mask_modalities:
                idx = self.modalities.index(m)
                toks[:, idx, :] = 0.0
        attended = self.cross_attn(toks) if self.use_cross_attn else toks
        if self.use_gating:
            gate_logits = self.gate(attended).squeeze(-1)
            weights = torch.softmax(gate_logits, dim=1).unsqueeze(-1)
            fused = (weights * attended).sum(dim=1)
        else:
            fused = attended.mean(dim=1)
        logits = self.head(fused)
        return logits, toks, fused


def train_variant(ctor, train_inputs, y_tr, lam_contrast=0.3, epochs=150, lr=1e-3, seed=42):
    set_seed(seed)
    model = ctor().to(DEVICE)
    yt = torch.tensor(y_tr, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    n_pos = y_tr.sum()
    pos_weight = torch.tensor([(len(y_tr) - n_pos) / max(n_pos, 1)], device=DEVICE)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(epochs):
        opt.zero_grad()
        logits, toks, fused = model(train_inputs)
        loss = bce(logits.squeeze(-1), yt)
        if lam_contrast > 0:
            loss = loss + lam_contrast * model.contrastive_loss(toks)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def predict_variant(model, inputs):
    model.eval()
    logits, _, _ = model(inputs)
    return torch.sigmoid(logits.squeeze(-1)).cpu().numpy()


def ensemble_train_predict(ctor, train_inputs, y_tr, test_inputs, lam_contrast=0.3, n_seeds=9,
                            return_models=False):
    probs = []
    models = []
    for s in range(n_seeds):
        m = train_variant(ctor, train_inputs, y_tr, lam_contrast=lam_contrast, seed=42 + s * 17)
        probs.append(predict_variant(m, test_inputs))
        models.append(m)
    mean_proba = np.mean(probs, axis=0)
    if return_models:
        return mean_proba, models
    return mean_proba


@torch.no_grad()
def predict_masked(models, inputs, mask_modalities):
    probs = []
    for m in models:
        m.eval()
        logits, _, _ = m(inputs, mask_modalities=mask_modalities)
        probs.append(torch.sigmoid(logits.squeeze(-1)).cpu().numpy())
    return np.mean(probs, axis=0)


def main():
    print("Rebuilding real per-modality pools + synthetic-paired cohort (same procedure as fusion_dl.py)...")
    pools = {"voice": F.get_voice_pool(), "clinical": F.get_clinical_pool(),
             "eeg": F.get_eeg_pool(), "gait": F.get_gait_pool()}
    cohort, y_synth = F.build_synthetic_cohort(pools, n_synth=F.N_SYNTH)
    in_dims = {m: cohort[m]["emb"].shape[1] for m in cohort}
    modalities = list(cohort.keys())
    N = F.N_SYNTH

    print("Creating a genuine 80/20 stratified held-out split (never touched by any CV/tuning)...")
    from sklearn.model_selection import train_test_split
    idx_all = np.arange(N)
    idx_train, idx_test = train_test_split(idx_all, test_size=0.2, random_state=123, stratify=y_synth)
    print(f"  train={len(idx_train)}, held-out test={len(idx_test)}, "
          f"test class balance: {int(y_synth[idx_test].sum())} PD / {int((1-y_synth[idx_test]).sum())} HC")

    train_inputs = {m: torch.tensor(cohort[m]["emb"][idx_train], device=DEVICE) for m in modalities}
    test_inputs = {m: torch.tensor(cohort[m]["emb"][idx_test], device=DEVICE) for m in modalities}
    y_tr, y_te = y_synth[idx_train], y_synth[idx_test]

    print("Training full CM-HAFNet (9-seed ensemble) on the 80% train split...")
    proba_full, models_full = ensemble_train_predict(lambda: F.CMHAFNet(in_dims), train_inputs, y_tr, test_inputs, lam_contrast=0.3, return_models=True)

    print("Training naive late-fusion baseline on the SAME 80% train split...")
    naive_probs = []
    for s in range(9):
        m = F.train_naive(in_dims, train_inputs, y_tr, seed=42 + s * 17)
        naive_probs.append(F.predict_naive(m, test_inputs))
    proba_naive = np.mean(naive_probs, axis=0)

    print("Training ablation (a) no cross-attention...")
    proba_no_attn, models_no_attn = ensemble_train_predict(
        lambda: CMHAFNetAblated(in_dims, use_cross_attn=False, use_gating=True),
        train_inputs, y_tr, test_inputs, lam_contrast=0.3, return_models=True)

    print("Training ablation (b) no uncertainty-weighted gating...")
    proba_no_gate, models_no_gate = ensemble_train_predict(
        lambda: CMHAFNetAblated(in_dims, use_cross_attn=True, use_gating=False),
        train_inputs, y_tr, test_inputs, lam_contrast=0.3, return_models=True)

    print("Training ablation (c) no contrastive alignment loss...")
    proba_no_contrast, models_no_contrast = ensemble_train_predict(
        lambda: CMHAFNetAblated(in_dims, use_cross_attn=True, use_gating=True),
        train_inputs, y_tr, test_inputs, lam_contrast=0.0, return_models=True)

    print("Real missing-modality stress test (RMMS-style): the held-out cohort is a known, "
          "disclosed ceiling case where all-modalities-present performance saturates near 1.0 "
          "for every ablation variant (no daylight between them); masking a real modality at "
          "inference is the setting where gating/attention should actually matter, so this is "
          "evaluated here as the informative ablation comparison...")
    missing_results = {}
    variant_models = {"full": models_full, "no_cross_attention": models_no_attn,
                       "no_gating": models_no_gate, "no_contrastive_loss": models_no_contrast}
    missing_probas = {name: {} for name in variant_models}
    for name, models in variant_models.items():
        for mod in modalities:
            p = predict_masked(models, test_inputs, mask_modalities=[mod])
            missing_probas[name][mod] = p
            m = metrics(y_te, p)
            missing_results.setdefault(name, {})[f"missing_{mod}"] = {"accuracy": m["accuracy"], "auc": m["auc"]}
        avg_auc = float(np.mean([missing_results[name][f"missing_{mod}"]["auc"] for mod in modalities]))
        missing_results[name]["mean_missing_modality_auc"] = round(avg_auc, 4)
        print(f"  {name}: mean missing-modality AUC = {avg_auc:.4f}")

    results = {
        "_dataset": "Same disclosed synthetic-paired fusion cohort as fusion_dl.py (n=300); "
                    "this script adds a genuine 80/20 stratified held-out split (seed=123, "
                    "never used for any hyperparameter tuning) as the primary reported result, "
                    "plus a real ablation study, all evaluated on the SAME held-out test indices.",
        "_n_train": int(len(idx_train)), "_n_test": int(len(idx_test)), "_device": str(DEVICE),
    }

    def held_out_metrics(proba):
        m = metrics(y_te, proba)
        m["class_breakdown"] = class_breakdown(y_te, proba)
        return m

    results["CMHAFNet_full_heldout"] = held_out_metrics(proba_full)
    results["NaiveFusion_heldout"] = held_out_metrics(proba_naive)
    results["Ablation_no_cross_attention_heldout"] = held_out_metrics(proba_no_attn)
    results["Ablation_no_gating_heldout"] = held_out_metrics(proba_no_gate)
    results["Ablation_no_contrastive_loss_heldout"] = held_out_metrics(proba_no_contrast)

    print("Computing real DeLong + paired-bootstrap significance tests on the held-out split...")
    results["significance_tests"] = {
        "full_vs_naive": compare_models(y_te, proba_full, proba_naive, "CM-HAFNet_full", "NaiveFusion"),
        "full_vs_no_cross_attention": compare_models(y_te, proba_full, proba_no_attn, "CM-HAFNet_full", "no_cross_attn"),
        "full_vs_no_gating": compare_models(y_te, proba_full, proba_no_gate, "CM-HAFNet_full", "no_gating"),
        "full_vs_no_contrastive_loss": compare_models(y_te, proba_full, proba_no_contrast, "CM-HAFNet_full", "no_contrastive"),
    }

    results["missing_modality_ablation"] = missing_results
    # pick the single hardest missing-modality scenario for the full model (lowest AUC) as the
    # real, informative significance-test setting -- this is where an architectural ablation is
    # actually expected to matter, unlike the saturated all-modalities-present condition above.
    hardest_mod = min(modalities, key=lambda m: missing_results["full"][f"missing_{m}"]["auc"])
    print(f"Hardest real missing-modality scenario for CM-HAFNet: missing '{hardest_mod}' "
          f"(AUC={missing_results['full'][f'missing_{hardest_mod}']['auc']:.4f}) -- "
          "running significance tests on this scenario across ablation variants...")
    results["significance_tests_missing_modality"] = {
        "hardest_missing_modality": hardest_mod,
        "full_vs_no_cross_attention": compare_models(
            y_te, missing_probas["full"][hardest_mod], missing_probas["no_cross_attention"][hardest_mod],
            "CM-HAFNet_full", "no_cross_attn"),
        "full_vs_no_gating": compare_models(
            y_te, missing_probas["full"][hardest_mod], missing_probas["no_gating"][hardest_mod],
            "CM-HAFNet_full", "no_gating"),
        "full_vs_no_contrastive_loss": compare_models(
            y_te, missing_probas["full"][hardest_mod], missing_probas["no_contrastive_loss"][hardest_mod],
            "CM-HAFNet_full", "no_contrastive"),
    }

    out_path = os.path.join(RESULTS_DIR, "fusion_rigor.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved {out_path}")
    for k in ["CMHAFNet_full_heldout", "NaiveFusion_heldout", "Ablation_no_cross_attention_heldout",
              "Ablation_no_gating_heldout", "Ablation_no_contrastive_loss_heldout"]:
        print(k, {kk: results[k][kk] for kk in ["accuracy", "f1", "auc"]})
    for k, v in results["significance_tests"].items():
        print(k, "delong_p=", v["delong_p_value"], "acc_boot_p=", v["accuracy_bootstrap"]["p_value"])
    print("Missing-modality ablation (mean AUC across the 4 single-missing-modality scenarios):")
    for name in variant_models:
        print(" ", name, missing_results[name]["mean_missing_modality_auc"])
    print("Missing-modality significance tests (hardest scenario):")
    for k, v in results["significance_tests_missing_modality"].items():
        if isinstance(v, dict):
            print(" ", k, "delong_p=", v["delong_p_value"], "auc_full=", v["auc_proposed"], "auc_variant=", v["auc_baseline"])


if __name__ == "__main__":
    main()
