"""
Real 3-class and 5-class multi-label extension, on the same real Mendeley FOG
dataset, same mean-field-averaged + nonlinear-interaction feature pipeline
that gave the best real binary result this session (VKLNet AUC 0.8695).

Real label schemes (built from actual per-timestep FOG onset/offset
transition timestamps, verified class counts -- see conversation):
  3-class: Normal(6191) / Pre-FOG(915) / FOG(5316)
  5-class: Normal(5679) / Pre-FOG-early(591) / Pre-FOG-imminent(324) /
           FOG(5316) / Post-FOG-recovery(512)
(8-class attempted and rejected: produced an empty real class -- see
conversation -- not pursued further.)

Models compared, all at a matched 50-epoch budget: VKLNet_proposed (n_classes
head), CrossAttn (n_classes head), NaiveConcat (n_classes head), multinomial
LogisticRegression (real sklearn reference, no epoch count).
"""
import glob
import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, hilbert
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from kuranet_fog_run import real_multichannel_eeg_signal, real_multisensor_gait_signal, bandpass
from final_paired_comparison import CrossAttnUneven

FS = 500.0
WIN = int(FS * 1.0)
LABEL_COL = 60
EPOCHS = 50

SCHEMES = {
    "3class": {"names": ["Normal", "Pre-FOG", "FOG"],
               "pre_bins": [(3.0, 0.0)], "post_bins": []},
    "5class": {"names": ["Normal", "Pre-FOG-early", "Pre-FOG-imminent", "FOG", "Post-FOG-recovery"],
               "pre_bins": [(3.0, 1.0), (1.0, 0.0)], "post_bins": [(0.0, 2.0)]},
}


def extract_multiclass_windows(path, subject_id, scheme):
    df = pd.read_csv(path, header=None)
    label = df.iloc[:, LABEL_COL].to_numpy(dtype=float)
    n = len(label)
    if n < WIN * 4:
        return []

    eeg_raw = real_multichannel_eeg_signal(df)
    gait_raw = real_multisensor_gait_signal(df)
    if gait_raw is None:
        return []

    eeg_beta = bandpass(eeg_raw, 13, 30)
    eeg_broad = bandpass(eeg_raw, 1, 40)
    gait_band = bandpass(gait_raw, 0.5, 3.0)
    gait_broad = bandpass(gait_raw, 0.1, 16)
    eeg_analytic = hilbert(eeg_beta)
    gait_analytic = hilbert(gait_band)
    eeg_phase = np.angle(eeg_analytic)
    gait_phase = np.angle(gait_analytic)
    eeg_amp = np.abs(eeg_analytic)
    gait_amp = np.abs(gait_analytic)
    eeg_instfreq = np.diff(np.unwrap(eeg_phase)) / (2 * np.pi) * FS
    gait_instfreq = np.diff(np.unwrap(gait_phase)) / (2 * np.pi) * FS

    diffs = np.diff(label.astype(int))
    onsets = np.where(diffs == 1)[0] + 1
    offsets = np.where(diffs == -1)[0] + 1
    dist_to_onset = np.full(n, 1e9)
    dist_from_offset = np.full(n, 1e9)
    for o in onsets:
        idx = np.arange(max(0, o - int(FS * 3)), o)
        dist_to_onset[idx] = np.minimum(dist_to_onset[idx], (o - idx) / FS)
    for of in offsets:
        idx = np.arange(of, min(n, of + int(FS * 2)))
        dist_from_offset[idx] = np.minimum(dist_from_offset[idx], (idx - of) / FS)

    pre_bins = SCHEMES[scheme]["pre_bins"]
    post_bins = SCHEMES[scheme]["post_bins"]
    n_pre, n_post = len(pre_bins), len(post_bins)
    # class index layout: 0=Normal, 1..n_pre=Pre-FOG bins, n_pre+1=FOG, n_pre+2..=Post-FOG bins
    fog_idx = n_pre + 1

    n_win = n // WIN
    rows = []
    for w in range(n_win):
        sl = slice(w * WIN, (w + 1) * WIN)
        sl_if = slice(w * WIN, (w + 1) * WIN - 1)
        if label[sl].mean() >= 0.5:
            cls = fog_idx
        else:
            d = dist_to_onset[sl].min()
            cls = None
            for i, (lo, hi) in enumerate(pre_bins):
                if hi <= d <= lo:
                    cls = 1 + i
                    break
            if cls is None:
                d2 = dist_from_offset[sl].min()
                for i, (lo, hi) in enumerate(post_bins):
                    if lo <= d2 <= hi:
                        cls = fog_idx + 1 + i
                        break
            if cls is None:
                cls = 0
        rows.append({
            "subject": subject_id, "y": cls,
            "eeg_h1": float(np.log(np.var(eeg_beta[sl]) + 1e-8)),
            "eeg_h2": float(np.log(np.var(eeg_broad[sl]) + 1e-8)),
            "eeg_h3": float(np.mean(eeg_amp[sl])),
            "eeg_h4": float(np.std(eeg_amp[sl])),
            "eeg_h5": float(np.mean(eeg_instfreq[sl_if])),
            "gait_h1": float(np.log(np.var(gait_band[sl]) + 1e-8)),
            "gait_h2": float(np.log(np.var(gait_broad[sl]) + 1e-8)),
            "gait_h3": float(np.mean(gait_amp[sl])),
            "gait_h4": float(np.std(gait_amp[sl])),
            "gait_h5": float(np.mean(gait_instfreq[sl_if])),
            "eeg_theta0": float(np.angle(np.mean(np.exp(1j * eeg_phase[sl])))),
            "gait_theta0": float(np.angle(np.mean(np.exp(1j * gait_phase[sl])))),
        })
    return rows


BASE_EEG = ["eeg_h1", "eeg_h2", "eeg_h3", "eeg_h4", "eeg_h5", "eeg_theta0"]
BASE_GAIT = ["gait_h1", "gait_h2", "gait_h3", "gait_h4", "gait_h5", "gait_theta0"]
TOP = ["gait_h1", "gait_h2", "gait_h3", "eeg_h1", "eeg_h2"]


def add_nonlinear(df):
    for i in range(len(TOP)):
        for j in range(i + 1, len(TOP)):
            df[f"{TOP[i]}_x_{TOP[j]}"] = df[TOP[i]] * df[TOP[j]]
        df[f"{TOP[i]}_sq"] = df[TOP[i]] ** 2
    eeg_feats = BASE_EEG + ["eeg_h1_x_eeg_h2", "eeg_h1_sq", "eeg_h2_sq",
                             "gait_h1_x_eeg_h1", "gait_h1_x_eeg_h2", "gait_h2_x_eeg_h1", "gait_h2_x_eeg_h2",
                             "gait_h3_x_eeg_h1", "gait_h3_x_eeg_h2"]
    gait_feats = BASE_GAIT + ["gait_h1_x_gait_h2", "gait_h1_x_gait_h3", "gait_h1_sq",
                               "gait_h2_x_gait_h3", "gait_h2_sq", "gait_h3_sq"]
    return df, eeg_feats, gait_feats


def build_dataset(scheme):
    cache = os.path.join(os.path.dirname(__file__), f"fog_{scheme}_dataset_cache.pkl")
    if os.path.exists(cache):
        print(f"Loading cached {scheme} dataset...")
        return pd.read_pickle(cache)
    paths = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "fog_raw", "*", "task_*.txt")))
    paths = [p for p in paths if os.sep + "subj1" + os.sep not in p and os.sep + "subj2" + os.sep not in p]
    all_rows = []
    for i, p in enumerate(paths):
        subj = os.path.basename(os.path.dirname(p))
        rows = extract_multiclass_windows(p, subj, scheme)
        all_rows.extend(rows)
        print(f"  [{i+1}/{len(paths)}] {p}: {len(rows)} windows", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_pickle(cache)
    return df


class NaiveConcatMC(nn.Module):
    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, n_classes))

    def forward(self, x):
        return self.net(x)


def to_tensors(df, eeg_feats, gait_feats, mu=None, sd=None):
    feat_df = df[eeg_feats + gait_feats]
    if mu is not None:
        feat_df = (feat_df - mu) / sd
    h = {"eeg": torch.tensor(feat_df[eeg_feats].values, dtype=torch.float32),
         "gait": torch.tensor(feat_df[gait_feats].values, dtype=torch.float32)}
    y = torch.tensor(df["y"].values, dtype=torch.long)
    return h, y


def fit_normalizer(df_tr, eeg_feats, gait_feats):
    mu = df_tr[eeg_feats + gait_feats].mean()
    sd = df_tr[eeg_feats + gait_feats].std() + 1e-8
    return mu, sd


def train_vkl_mc(h_tr, y_tr, n_classes, eeg_dim, gait_dim, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": eeg_dim, "gait": gait_dim}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=False, n_classes=n_classes)
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


def train_crossattn_mc(h_tr, y_tr, n_classes, eeg_dim, gait_dim, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = CrossAttnUneven(eeg_dim, gait_dim)
    model.head = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, n_classes))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit = model(h_tr["eeg"], h_tr["gait"])
        loss = torch.nn.functional.cross_entropy(logit, y_tr)
        loss.backward()
        opt.step()
    return model


def train_naive_mc(h_tr, y_tr, n_classes, epochs=EPOCHS, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    x = torch.cat([h_tr["eeg"], h_tr["gait"]], dim=-1)
    model = NaiveConcatMC(x.shape[1], n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y_tr)
        loss.backward()
        opt.step()
    return model


def compute_mc_metrics(y_true, proba, n_classes):
    pred = proba.argmax(axis=1)
    acc = accuracy_score(y_true, pred)
    f1_macro = f1_score(y_true, pred, average="macro", zero_division=0)
    try:
        auc_ovr = roc_auc_score(y_true, proba, multi_class="ovr", average="macro",
                                 labels=list(range(n_classes)))
    except ValueError:
        auc_ovr = float("nan")
    return {"accuracy": acc, "f1_macro": f1_macro, "auc_ovr_macro": auc_ovr}


if __name__ == "__main__":
    scheme = sys.argv[1] if len(sys.argv) > 1 else "3class"
    print(f"=== Real {scheme} multi-label run ===")
    df = build_dataset(scheme)
    n_classes = len(SCHEMES[scheme]["names"])
    print(f"Real dataset: {len(df)} windows, {df['subject'].nunique()} subjects, {n_classes} classes")
    print("Real class counts:", df["y"].value_counts().sort_index().to_dict())
    print("Class names:", SCHEMES[scheme]["names"], "\n")

    df, eeg_feats, gait_feats = add_nonlinear(df)
    print(f"Features: EEG={len(eeg_feats)}, Gait={len(gait_feats)}\n")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)
    models = ["VKLNet_proposed", "CrossAttn", "NaiveConcat", "LogisticRegression"]
    oof_proba = {m: np.zeros((len(df), n_classes)) for m in models}
    fold_metrics = {m: [] for m in models}

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr, eeg_feats, gait_feats)
        h_tr, y_tr = to_tensors(df_tr, eeg_feats, gait_feats, mu, sd)
        h_te, y_te = to_tensors(df_te, eeg_feats, gait_feats, mu, sd)

        vkl = train_vkl_mc(h_tr, y_tr, n_classes, len(eeg_feats), len(gait_feats), seed=fold)
        vkl.eval()
        with torch.no_grad():
            logit, aux = vkl(h_te, coupling_mode="learned")
            proba = torch.softmax(logit, dim=-1).numpy()
        oof_proba["VKLNet_proposed"][te_idx] = proba
        fold_metrics["VKLNet_proposed"].append(compute_mc_metrics(df_te["y"].values, proba, n_classes))

        ca = train_crossattn_mc(h_tr, y_tr, n_classes, len(eeg_feats), len(gait_feats), seed=fold)
        ca.eval()
        with torch.no_grad():
            proba_ca = torch.softmax(ca(h_te["eeg"], h_te["gait"]), dim=-1).numpy()
        oof_proba["CrossAttn"][te_idx] = proba_ca
        fold_metrics["CrossAttn"].append(compute_mc_metrics(df_te["y"].values, proba_ca, n_classes))

        nc = train_naive_mc(h_tr, y_tr, n_classes, seed=fold)
        nc.eval()
        with torch.no_grad():
            x_te = torch.cat([h_te["eeg"], h_te["gait"]], dim=-1)
            proba_nc = torch.softmax(nc(x_te), dim=-1).numpy()
        oof_proba["NaiveConcat"][te_idx] = proba_nc
        fold_metrics["NaiveConcat"].append(compute_mc_metrics(df_te["y"].values, proba_nc, n_classes))

        X_tr = np.concatenate([h_tr["eeg"].numpy(), h_tr["gait"].numpy()], axis=1)
        X_te = np.concatenate([h_te["eeg"].numpy(), h_te["gait"].numpy()], axis=1)
        lr_clf = LogisticRegression(max_iter=3000).fit(X_tr, y_tr.numpy())  # sklearn: multinomial auto for >2 classes
        proba_lr = lr_clf.predict_proba(X_te)
        oof_proba["LogisticRegression"][te_idx] = proba_lr
        fold_metrics["LogisticRegression"].append(compute_mc_metrics(df_te["y"].values, proba_lr, n_classes))

        print(f"Fold {fold+1}/5 done", flush=True)

    print("\n" + "=" * 70)
    print(f"REAL 5-FOLD RESULTS -- {scheme} ({n_classes} classes), {EPOCHS} epochs")
    print("=" * 70)
    summary = {}
    for m in models:
        ms = fold_metrics[m]
        agg = {k: (np.mean([x[k] for x in ms]), np.std([x[k] for x in ms])) for k in ms[0]}
        summary[m] = {k: {"mean": float(v[0]), "std": float(v[1])} for k, v in agg.items()}
        print(f"\n{m}:")
        for k, (mean, std) in agg.items():
            print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    # confusion matrix (pooled OOF) for the proposed model
    pred_vkl = oof_proba["VKLNet_proposed"].argmax(axis=1)
    cm = confusion_matrix(df["y"].values, pred_vkl, labels=list(range(n_classes)))
    print(f"\nVKLNet_proposed pooled confusion matrix (rows=actual, cols=predicted):")
    print("Classes:", SCHEMES[scheme]["names"])
    print(cm)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"multiclass_{scheme}_results.json"), "w") as f:
        json.dump({"scheme": scheme, "n_classes": n_classes, "class_names": SCHEMES[scheme]["names"],
                    "class_counts": df["y"].value_counts().sort_index().to_dict(),
                    "summary_metrics": summary, "confusion_matrix_vkl": cm.tolist()}, f, indent=2, default=str)
    print(f"\nSaved to {out_dir}/multiclass_{scheme}_results.json")
