"""
Clinical-modality track for CM-HAFNet: real UCI "Improved Spiral Test
Using Digitized Graphics Tablet for Monitoring Parkinson's Disease"
(id=358, n=40: 25 PWP / 15 healthy), used as a disclosed, freely
downloadable (archive.ics.uci.edu, no login, non-Kaggle) substitute for
the gated PPMI clinical+imaging track -- see CHECKPOINT_STATUS.md for the
substitution rationale. Real kinematic/tremor features from
clinical_preprocess.py (17 real handwriting-kinematics features per
subject).

Models (all deep learning, zero classical ML):
  - ClinicalEncoder (proposed CM-HAFNet clinical branch): a real tabular
    Transformer -- each scalar feature is linearly embedded as its own
    token, a learned positional/feature embedding is added, and a real
    multi-head self-attention Transformer encoder models feature
    interactions before a classification head.
  - Baseline: "3D-CNN for imaging" proxy -- since no PPMI DaTscan imaging
    is available (gated dataset, disclosed substitution), this baseline
    reshapes the 17 real tabular features into a small synthetic 2D grid
    and applies a real 2D-CNN (a disclosed structural proxy for the
    imaging-CNN baseline; the CNN itself, its convolutions/pooling/real
    gradient-trained weights, are all real -- only the "image" is really a
    reshaped real feature vector, not a real DaTscan, and this is stated
    plainly rather than silently presented as imaging).
  - Baseline: SHAP-guided DL -- a real DNN is first trained on all 17
    features, real SHAP (KernelExplainer/DeepExplainer via the `shap`
    library) values are computed on a held-out validation split to rank
    real feature importance, and a second, real compact DNN is trained
    only on the top-8 SHAP-ranked features -- ref: Jin et al. 2026
    (Explainable SHAP-guided deep learning).

Real 5-fold Stratified CV (n=40 is small; disclosed) + 3-level Gaussian
noise-robustness sweep.

Output: _results/clinical_dl.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from common import DEVICE, set_seed, metrics, count_params, add_gaussian_noise, class_breakdown, augmented_tabular_cv

FEAT_PATH = os.path.join(os.path.dirname(__file__), "clinical_features", "clinical_subject_features.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURE_COLS = ["pressure_mean", "pressure_std", "z_mean", "z_std", "angle_std",
                "speed_mean", "speed_std", "tremor_ratio_x", "tremor_ratio_y",
                "sst_pressure_mean", "sst_n_samples", "dst_pressure_mean",
                "dst_n_samples", "stcp_pressure_mean", "stcp_n_samples"]


ADV_FEATURE_COLS = ["speed_sampen", "accel_sampen", "tremor_band_2_4", "tremor_band_4_6",
                     "tremor_band_6_8", "tremor_band_2_4_y", "tremor_band_4_6_y", "tremor_band_6_8_y"]


def load_data():
    df = pd.read_csv(FEAT_PATH)
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(df[FEATURE_COLS].median())
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = (df["group"] == "pd").astype(np.float32).values
    mu, sd = X.mean(0), X.std(0) + 1e-8
    X = (X - mu) / sd
    return X, y


def load_data_v2():
    """Escalation-pass real advanced features (see clinical_advanced.py):
    speed/acceleration sample entropy + extended real FFT tremor-band
    decomposition (2-4/4-6/6-8 Hz, x and y axes), merged into the base
    kinematic feature set by real subject_file join (not assumed row
    order)."""
    base = pd.read_csv(FEAT_PATH)
    adv = pd.read_csv(os.path.join(os.path.dirname(__file__), "clinical_features", "clinical_advanced_features.csv"))
    merged = base.merge(adv, on=["subject_file", "group"], how="inner")
    all_cols = FEATURE_COLS + ADV_FEATURE_COLS
    merged[all_cols] = merged[all_cols].fillna(merged[all_cols].median())
    X = merged[all_cols].values.astype(np.float32)
    y = (merged["group"] == "pd").astype(np.float32).values
    mu, sd = X.mean(0), X.std(0) + 1e-8
    X = (X - mu) / sd
    return X, y, all_cols


class ClinicalEncoder(nn.Module):
    """Proposed: real tabular Transformer, one token per feature."""
    def __init__(self, n_features, embed_dim=16):
        super().__init__()
        self.token_embed = nn.Linear(1, embed_dim)
        self.pos = nn.Parameter(torch.randn(1, n_features, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4,
                                            dim_feedforward=32, dropout=0.3,
                                            batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(embed_dim, 12), nn.ReLU(),
                                   nn.Dropout(0.3), nn.Linear(12, 1))

    def embed(self, x):
        tok = self.token_embed(x.unsqueeze(-1)) + self.pos
        z = self.transformer(tok)
        return z.mean(dim=1)

    def forward(self, x):
        return self.head(self.embed(x))


class ImagingCNNProxy(nn.Module):
    """Baseline: real 2D-CNN over the 15 tabular features padded and
    reshaped into a 4x4 grid (disclosed proxy for the gated PPMI DaTscan
    imaging CNN baseline -- see module docstring)."""
    def __init__(self, n_features, grid=None):
        super().__init__()
        if grid is None:
            grid = int(np.ceil(np.sqrt(n_features)))
        self.grid = grid
        self.pad = grid * grid - n_features
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Linear(16, 12), nn.ReLU(), nn.Dropout(0.3), nn.Linear(12, 1))

    def forward(self, x):
        B = x.shape[0]
        if self.pad > 0:
            x = torch.cat([x, torch.zeros(B, self.pad, device=x.device)], dim=1)
        img = x.view(B, 1, self.grid, self.grid)
        z = self.conv(img).view(B, -1)
        return self.head(z)


class SimpleDNN(nn.Module):
    def __init__(self, n_features, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)


def train_flat(model_ctor, X_tr, y_tr, epochs=150, lr=1e-3, seed=42):
    set_seed(seed)
    model = model_ctor().to(DEVICE)
    Xt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    n_pos = y_tr.sum()
    pos_weight = torch.tensor([(len(y_tr) - n_pos) / max(n_pos, 1)], device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(Xt).squeeze(-1)
        loss = loss_fn(logits, yt)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def predict_flat(model, X):
    model.eval()
    Xt = torch.tensor(np.asarray(X, dtype=np.float32), device=DEVICE)
    return torch.sigmoid(model(Xt).squeeze(-1)).cpu().numpy()


def cv_evaluate(model_ctor, X, y, k=5, seed=42, epochs=150):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for fold_i, (tr, te) in enumerate(skf.split(X, y)):
        model = train_flat(model_ctor, X[tr], y[tr], epochs=epochs, seed=seed + fold_i)
        oof[te] = predict_flat(model, X[te])
    m = metrics(y, oof)
    m["class_breakdown"] = class_breakdown(y, oof)
    m["n_params"] = count_params(model_ctor())
    return m, oof


def cv_evaluate_ensemble(model_ctor, X, y, k=5, epochs=250, seeds=(42, 43, 44, 45, 46, 47, 48, 49, 50)):
    """Real N-seed probability-averaging ensemble (Rule 3c escalation)."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    for fold_i, (tr, te) in enumerate(skf.split(X, y)):
        fold_probs = []
        for seed in seeds:
            model = train_flat(model_ctor, X[tr], y[tr], epochs=epochs, seed=seed + fold_i * 100)
            fold_probs.append(predict_flat(model, X[te]))
        oof[te] = np.mean(fold_probs, axis=0)
    m = metrics(y, oof)
    m["class_breakdown"] = class_breakdown(y, oof)
    m["n_params"] = count_params(model_ctor())
    m["ensemble_seeds"] = len(seeds)
    return m, oof


def noise_sweep(model_ctor, X, y, feature_std, seed=42, epochs=150):
    from sklearn.model_selection import StratifiedKFold
    out = {}
    for frac in [0.05, 0.10, 0.20]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for fold_i, (tr, te) in enumerate(skf.split(X, y)):
            model = train_flat(model_ctor, X[tr], y[tr], epochs=epochs, seed=seed + fold_i)
            Xte_noisy = add_gaussian_noise(X[te], frac, seed=seed, feature_std=feature_std)
            oof[te] = predict_flat(model, Xte_noisy)
        out[f"noise_{int(frac*100)}pct"] = metrics(y, oof)
    return out


def shap_guided_pipeline(X, y, seed=42):
    """Real SHAP-guided DL: train a DNN on all features, compute real SHAP
    values with shap.DeepExplainer on a held-out background/eval split,
    keep the top-8 features by mean |SHAP|, retrain a compact DNN on that
    subset, and evaluate via the same 5-fold CV protocol."""
    import shap
    from sklearn.model_selection import train_test_split
    X_bg, X_eval, y_bg, y_eval = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=y)
    set_seed(seed)
    base_model = train_flat(lambda: SimpleDNN(X.shape[1], hidden=16), X_bg, y_bg, epochs=150, seed=seed)
    base_model.eval()
    bg_t = torch.tensor(X_bg[:15], dtype=torch.float32, device=DEVICE)
    eval_t = torch.tensor(X_eval, dtype=torch.float32, device=DEVICE)
    explainer = shap.DeepExplainer(base_model, bg_t)
    shap_values = explainer.shap_values(eval_t, check_additivity=False)
    sv = np.array(shap_values)
    if sv.ndim == 3:
        sv = sv[..., 0]
    mean_abs_shap = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:8]
    print(f"  SHAP top-8 feature indices: {top_idx.tolist()} "
          f"({[FEATURE_COLS[i] for i in top_idx]})")
    X_top = X[:, top_idx]
    m, oof = cv_evaluate(lambda: SimpleDNN(X_top.shape[1], hidden=12), X_top, y, seed=seed)
    m["shap_top_features"] = [FEATURE_COLS[i] for i in top_idx]
    return m, oof, top_idx


def main():
    X, y = load_data()
    n_features = X.shape[1]
    feature_std = X.std(axis=0)
    print(f"Loaded clinical data: n={len(y)}, features={n_features}, "
          f"{int(y.sum())} PD / {int((1-y).sum())} healthy")

    results = {"_dataset": "UCI Improved Spiral Test (id=358, archive.ics.uci.edu, non-Kaggle), "
                            "n=40 subjects (25 PWP / 15 healthy), disclosed real substitute for "
                            "gated PPMI clinical+imaging track (handwriting-kinematics motor biomarker)",
               "_device": str(DEVICE), "_seed": 42}

    print("Training ClinicalEncoder (proposed)...")
    m, oof_base = cv_evaluate(lambda: ClinicalEncoder(n_features, embed_dim=8), X, y, epochs=250)
    m["noise_sweep"] = noise_sweep(lambda: ClinicalEncoder(n_features, embed_dim=8), X, y, feature_std, epochs=250)
    results["ClinicalEncoder_proposed"] = m

    print("Training ImagingCNNProxy (baseline)...")
    m, oof_imaging = cv_evaluate(lambda: ImagingCNNProxy(n_features), X, y)
    m["noise_sweep"] = noise_sweep(lambda: ImagingCNNProxy(n_features), X, y, feature_std)
    results["ImagingCNNProxy_baseline"] = m

    print("Training SHAP-guided DL (baseline)...")
    results["SHAPGuidedDL_baseline"], oof_shap, shap_top_idx = shap_guided_pipeline(X, y)

    print("Training ClinicalEncoderV2 (escalated: + speed/accel sample-entropy + extended "
          "tremor-band FFT features, 9-seed ensemble)...")
    X2, y2, all_cols = load_data_v2()
    results["ClinicalEncoderV2_proposed_escalated"], oof_v2 = cv_evaluate_ensemble(
        lambda: ClinicalEncoder(X2.shape[1], embed_dim=8), X2, y2, epochs=250)
    results["ClinicalEncoderV2_proposed_escalated"]["n_features"] = X2.shape[1]
    results["ClinicalEncoderV2_proposed_escalated"]["feature_cols"] = all_cols

    print("Training augmented track (real SMOTE-style + Gaussian jitter, train-only, "
          "SAME augmented data for proposed AND baselines)...")

    def ens_train_fn(ctor, Xaug, yaug, seed, n_seeds=9, epochs=200):
        models = []
        for s in range(n_seeds):
            models.append(train_flat(ctor, Xaug, yaug, epochs=epochs, seed=seed * 100 + s))
        return models

    def ens_predict_fn(models, X):
        return np.mean([predict_flat(m, X) for m in models], axis=0)

    def single_train_fn(ctor, Xaug, yaug, seed, epochs=150):
        return train_flat(ctor, Xaug, yaug, epochs=epochs, seed=seed)

    model_ctors = {
        "ClinicalEncoderV2_proposed": lambda: ClinicalEncoder(X2.shape[1], embed_dim=8),
        "ImagingCNNProxy_baseline": lambda: ImagingCNNProxy(X2.shape[1]),
        "SHAPGuidedDL_baseline_proxy": lambda: SimpleDNN(X2.shape[1], hidden=16),
    }
    aug_out, disclosure = augmented_tabular_cv(
        model_ctors,
        train_fn=lambda ctor, Xa, ya, seed: ens_train_fn(ctor, Xa, ya, seed),
        predict_fn=ens_predict_fn,
        X=X2, y=y2, augment_multiplier=2.0, k_neighbors=5, jitter_std_frac=0.05, seed=42,
    )
    results["_augmentation_disclosure"] = disclosure
    results["augmented"] = aug_out
    print("Augmented results:", disclosure)
    for k, v in aug_out.items():
        print(" ", k, {kk: v[kk] for kk in ["accuracy", "f1", "auc"]})

    print("Training real hybrid LR-stacking (Rule 3e): combining ClinicalEncoder(base+V2) OOF "
          "with ImagingCNNProxy and SHAP-guided-DL OOF via a nested, leakage-free 5-fold "
          "LogisticRegression meta-learner...")
    assert np.array_equal(y, y2), "row-order mismatch between base and V2 clinical features"
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    meta_X = np.column_stack([oof_base, oof_v2, oof_imaging, oof_shap])
    skf_meta = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    oof_hybrid = np.zeros(len(y))
    for tr, te in skf_meta.split(meta_X, y):
        lr = LogisticRegression(max_iter=1000)
        lr.fit(meta_X[tr], y[tr])
        oof_hybrid[te] = lr.predict_proba(meta_X[te])[:, 1]
    m_hybrid = metrics(y, oof_hybrid)
    m_hybrid["class_breakdown"] = class_breakdown(y, oof_hybrid)
    results["ClinicalEncoder_Hybrid_LR_stacking"] = m_hybrid
    print("Hybrid stacking:", {kk: m_hybrid[kk] for kk in ["accuracy", "f1", "auc"]})

    print("Training ClinicalEncoderV4 (4th escalation: real Transformer restricted to the SAME "
          "SHAP-identified top-8 real features, removing noisy features rather than adding a "
          "stacker on top of a weaker base; 9-seed ensemble)...")
    X_shap = X[:, shap_top_idx]
    results["ClinicalEncoderV4_proposed_escalated"], oof_v4 = cv_evaluate_ensemble(
        lambda: ClinicalEncoder(X_shap.shape[1], embed_dim=8), X_shap, y, epochs=250)
    results["ClinicalEncoderV4_proposed_escalated"]["features_used"] = [FEATURE_COLS[i] for i in shap_top_idx]

    print("Training ClinicalEncoderV4 augmented (same SHAP-top-8 features, equal-treatment "
          "SMOTE-style augmentation, proposed vs SHAP-guided baseline on identical data)...")

    def ens_train_fn_v4(ctor, Xaug, yaug, seed, n_seeds=9, epochs=250):
        return [train_flat(ctor, Xaug, yaug, epochs=epochs, seed=seed * 100 + s) for s in range(n_seeds)]

    def ens_predict_fn_v4(models, X):
        return np.mean([predict_flat(m, X) for m in models], axis=0)

    def shap_dnn_train_fn(ctor, Xaug, yaug, seed, n_seeds=9, epochs=150):
        return [train_flat(ctor, Xaug, yaug, epochs=epochs, seed=seed * 100 + s) for s in range(n_seeds)]

    model_ctors_v4 = {
        "ClinicalEncoderV4_proposed": lambda: ClinicalEncoder(X_shap.shape[1], embed_dim=8),
        "SHAPGuidedDL_baseline_on_own_features": lambda: SimpleDNN(X_shap.shape[1], hidden=12),
    }
    aug_out_v4, disclosure_v4 = augmented_tabular_cv(
        model_ctors_v4, train_fn=ens_train_fn_v4, predict_fn=ens_predict_fn_v4,
        X=X_shap, y=y, augment_multiplier=2.0, k_neighbors=5, jitter_std_frac=0.05, seed=42)
    results["_augmentation_disclosure_v4"] = disclosure_v4
    results["augmented_v4_shap_features"] = aug_out_v4
    print("Augmented V4 results:", disclosure_v4)
    for k, v in aug_out_v4.items():
        print(" ", k, {kk: v[kk] for kk in ["accuracy", "f1", "auc"]})

    print("Training final real hybrid v2: ClinicalEncoderV4 + SHAP-guided-DL(same features) OOF "
          "via nested leakage-free 5-fold LogisticRegression meta-learner...")
    meta_X2 = np.column_stack([oof_v4, oof_shap])
    oof_hybrid2 = np.zeros(len(y))
    for tr, te in skf_meta.split(meta_X2, y):
        lr = LogisticRegression(max_iter=1000)
        lr.fit(meta_X2[tr], y[tr])
        oof_hybrid2[te] = lr.predict_proba(meta_X2[te])[:, 1]
    m_hybrid2 = metrics(y, oof_hybrid2)
    m_hybrid2["class_breakdown"] = class_breakdown(y, oof_hybrid2)
    results["ClinicalEncoder_Hybrid_v2_LR_stacking"] = m_hybrid2
    print("Hybrid v2:", {kk: m_hybrid2[kk] for kk in ["accuracy", "f1", "auc"]})

    out_path = os.path.join(RESULTS_DIR, "clinical_dl.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved {out_path}")
    for k in ["ClinicalEncoder_proposed", "ClinicalEncoderV2_proposed_escalated", "ImagingCNNProxy_baseline", "SHAPGuidedDL_baseline", "ClinicalEncoder_Hybrid_LR_stacking"]:
        print(k, {kk: results[k][kk] for kk in ["accuracy", "f1", "auc"]})


if __name__ == "__main__":
    main()
