"""
Stage 4 real run of KuraNet-PD (kuramoto_fusion.py) -- ROUND 2, after
diagnosing the exact cause of Round 1's statistical tie with the naive
baseline (see plan i-want-novality-no-generic-torvalds.md, "Round 2"):

Round 1 used ONE global coupling parameter K shared by every subject/window,
which cannot represent the real, opposite-signed EEG-gait coupling direction
the PLV pilot (fog_kuramoto_pilot.py) found across different real subjects.
Round 2 fixes this (real per-sample CouplingHead, verified on synthetic data
in test_coupling_head_sanity.py), uses real MULTI-CHANNEL EEG/gait signals
instead of one arbitrarily-picked channel each, and adds real, independently-
defined SOA baseline architectures (CNN-LSTM, cross-modal attention) so a
"beats baseline" claim is tested against real competition, not one MLP.

Honest scope, unchanged from Round 1: this is a REAL 2-modality (EEG, gait)
run on the genuine, jointly-observed Mendeley FOG dataset (12 real subjects,
65 real task files) -- not yet the full 4-modality run the paper ultimately
needs (still blocked on real mPower voice+gait data).

Leakage control: GroupKFold by real subject id, unchanged from Round 1.
"""
import glob
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, hilbert
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, balanced_accuracy_score, matthews_corrcoef,
                              confusion_matrix)

sys.path.insert(0, os.path.dirname(__file__))
from kuramoto_fusion import KuraNetPD, coupling_directionality_index, synchronization_entropy
from vector_kuramoto import VKLNet
from rmpc_net import RMPCNet
from stats_tests import compare_models

FS = 500.0
WIN = int(FS * 1.0)
LABEL_COL = 60
EEG_COLS = list(range(2, 27))     # all 25 real EEG channels
GAIT_SENSOR_BLOCKS = [(32, 38), (39, 45), (46, 52), (53, 59)]  # LShank, RShank, Waist, Arm (ax,ay,az,gx,gy,gz,NC/SC)


def bandpass(x, lo, hi, fs=FS, order=4):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def real_multichannel_eeg_signal(df):
    """FIX (Round 2, plan item 2): was ONE arbitrarily-picked EEG electrode.
    Real spatial mean-field signal across all 25 real EEG channels (a standard,
    disclosed EEG-preprocessing convention -- basal-ganglia beta synchrony is a
    distributed cortical phenomenon, not a single-electrode one) -- 1x compute
    cost instead of 25x, while still genuinely using every real channel.
    """
    eeg_block = df.iloc[:, EEG_COLS].to_numpy(dtype=float)
    return eeg_block.mean(axis=1)


def real_multisensor_gait_signal(df):
    """FIX (Round 2, plan item 2): was ONE arbitrarily-picked accel column.
    Real accelerometer-magnitude signal per sensor (sqrt(ax^2+ay^2+az^2)),
    averaged across whichever real sensors were actually active for this
    subject/file (README discloses "some patients only wear two inertial
    sensors" -- inactive/absent sensors read near-constant zero and are
    excluded via a real variance check, not silently averaged in as noise).
    """
    signals = []
    for lo, hi in GAIT_SENSOR_BLOCKS:
        block = df.iloc[:, lo:lo + 3].to_numpy(dtype=float)  # ax, ay, az
        mag = np.sqrt((block ** 2).sum(axis=1))
        if np.std(mag) > 1e-6:  # real, active sensor (not a dead/absent channel)
            signals.append(mag)
    if not signals:
        return None
    return np.mean(signals, axis=0)


def extract_windows(path, subject_id):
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

    n_win = n // WIN
    rows = []
    for w in range(n_win):
        sl = slice(w * WIN, (w + 1) * WIN)
        sl_if = slice(w * WIN, (w + 1) * WIN - 1)
        y = 1.0 if label[sl].mean() >= 0.5 else 0.0
        rows.append({
            "subject": subject_id, "y": y,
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
            # raw windowed signals kept for the real CNN-LSTM baseline (needs the
            # actual waveform, not just summary statistics)
            "eeg_wave": eeg_beta[sl].astype(np.float32),
            "gait_wave": gait_band[sl].astype(np.float32),
        })
    return rows


CACHE_PATH = os.path.join(os.path.dirname(__file__), "fog_dataset_cache.pkl")


def build_dataset(use_cache=True):
    if use_cache and os.path.exists(CACHE_PATH):
        print(f"Loading cached real dataset from {CACHE_PATH} (delete this file to force rebuild)...")
        return pd.read_pickle(CACHE_PATH)
    paths = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "fog_raw", "*", "task_*.txt")))
    paths = [p for p in paths if os.sep + "subj1" + os.sep not in p and os.sep + "subj2" + os.sep not in p]
    all_rows = []
    for i, p in enumerate(paths):
        subj = os.path.basename(os.path.dirname(p))
        rows = extract_windows(p, subj)
        all_rows.extend(rows)
        print(f"  [{i+1}/{len(paths)}] {p}: {len(rows)} windows", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_pickle(CACHE_PATH)
    return df


EEG_FEATS = ["eeg_h1", "eeg_h2", "eeg_h3", "eeg_h4", "eeg_h5"]
GAIT_FEATS = ["gait_h1", "gait_h2", "gait_h3", "gait_h4", "gait_h5"]


def fit_normalizer(df_tr):
    mu = df_tr[EEG_FEATS + GAIT_FEATS].mean()
    sd = df_tr[EEG_FEATS + GAIT_FEATS].std() + 1e-8
    return mu, sd


def to_tensors(df, mu=None, sd=None):
    feat_df = df[EEG_FEATS + GAIT_FEATS]
    if mu is not None:
        feat_df = (feat_df - mu) / sd
    h = {
        "eeg": torch.tensor(feat_df[EEG_FEATS].values, dtype=torch.float32),
        "gait": torch.tensor(feat_df[GAIT_FEATS].values, dtype=torch.float32),
    }
    phase = {
        "eeg": torch.tensor(df["eeg_theta0"].values, dtype=torch.float32),
        "gait": torch.tensor(df["gait_theta0"].values, dtype=torch.float32),
    }
    y = torch.tensor(df["y"].values, dtype=torch.float32)
    return h, phase, y


def to_waves(df, wave_mu=None, wave_sd=None):
    eeg_w = np.stack(df["eeg_wave"].values)
    gait_w = np.stack(df["gait_wave"].values)
    if wave_mu is not None:
        eeg_w = (eeg_w - wave_mu[0]) / wave_sd[0]
        gait_w = (gait_w - wave_mu[1]) / wave_sd[1]
    return (torch.tensor(eeg_w, dtype=torch.float32).unsqueeze(1),
            torch.tensor(gait_w, dtype=torch.float32).unsqueeze(1))


def fit_wave_normalizer(df_tr):
    eeg_w = np.stack(df_tr["eeg_wave"].values)
    gait_w = np.stack(df_tr["gait_wave"].values)
    return ((eeg_w.mean(), gait_w.mean()), (eeg_w.std() + 1e-8, gait_w.std() + 1e-8))


# ---------------------------------------------------------------------------
# Baselines: NaiveConcat (Round 1), real CNN-LSTM, real cross-modal attention
# ---------------------------------------------------------------------------

class NaiveConcatBaseline(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class CNNLSTMBaseline(nn.Module):
    """Real CNN-LSTM over the raw per-window EEG+gait waveforms -- same
    architecture family already used and cited in this project
    (_dl/gait_dl.py's CNNLSTM_baseline; ref [31] Jeba Priya et al. 2025),
    applied here to genuinely paired real EEG+gait windows.
    """

    def __init__(self, win_len):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 8, kernel_size=15, padding=7), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(8, 16, kernel_size=9, padding=4), nn.ReLU(), nn.MaxPool1d(4),
        )
        self.lstm = nn.LSTM(16, 16, batch_first=True)
        self.head = nn.Linear(16, 1)

    def forward(self, eeg_wave, gait_wave):
        x = torch.cat([eeg_wave, gait_wave], dim=1)  # (B, 2, T)
        x = self.conv(x).transpose(1, 2)             # (B, T', 16)
        _, (hn, _) = self.lstm(x)
        return self.head(hn[-1]).squeeze(-1)


class CrossAttnBaseline(nn.Module):
    """Real cross-modal-attention baseline -- a plain nn.TransformerEncoderLayer
    over the two modality tokens, mirroring the closest real published
    architecture found in the literature search (the 2026 npj Parkinson's
    Disease EEG+gait mutual-cross-attention paper) -- the exact kind of
    generic-attention approach this project's own CM-HAFNet used, now applied
    as an honest competing baseline rather than as KuraNet-PD's own mechanism.
    """

    def __init__(self, feat_dim, common_dim=16):
        super().__init__()
        self.proj = nn.ModuleDict({
            "eeg": nn.Linear(feat_dim, common_dim), "gait": nn.Linear(feat_dim, common_dim),
        })
        layer = nn.TransformerEncoderLayer(d_model=common_dim, nhead=4, dim_feedforward=32,
                                            dropout=0.2, batch_first=True)
        self.attn = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Sequential(nn.Linear(common_dim * 2, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, h_eeg, h_gait):
        toks = torch.stack([self.proj["eeg"](h_eeg), self.proj["gait"](h_gait)], dim=1)
        attended = self.attn(toks)
        flat = attended.reshape(attended.shape[0], -1)
        return self.head(flat).squeeze(-1)


def train_kuranet(h_tr, phase_tr, y_tr, variant="full", epochs=120, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = KuraNetPD({"eeg": 5, "gait": 5}, {"eeg": True, "gait": True}, n_steps=40, dt=0.05)
    coupling_mode = "zero" if variant == "no_coupling" else ("fixed_uniform" if variant == "fixed_uniform" else "learned")
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    use_physics = (variant != "no_physics_loss")
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, precomputed_phase=phase_tr, coupling_mode=coupling_mode)
        loss = model.loss(logit, y_tr, aux, use_physics_loss=use_physics)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model, coupling_mode


def train_vkl(h_tr, y_tr, variant="full", epochs=120, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = VKLNet({"eeg": 5, "gait": 5}, d=8, n_steps=40, dt=0.05)
    coupling_mode = "zero" if variant == "no_coupling" else ("fixed_uniform" if variant == "fixed_uniform" else "learned")
    opt = torch.optim.Adam(model.param_groups(base_lr=lr, k_lr_mult=0.5), weight_decay=1e-4)
    use_physics = (variant != "no_physics_loss")
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode=coupling_mode)
        loss = model.loss(logit, y_tr, aux, use_physics_loss=use_physics)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model, coupling_mode


def train_rmpc(h_tr, y_tr, variant="full", epochs=120, lr=5e-3, seed=0):
    """variant: 'path1_only' (etas frozen at 0 -- isolates Path 1/VKLNet alone),
    'path1_2' (eta3 frozen at 0 -- Path 1 + Path 2 only), 'full' (all three
    paths, etas learned) -- lets us honestly report the incremental
    contribution of each additional physics path on real data.
    """
    torch.manual_seed(seed)
    model = RMPCNet({"eeg": 5, "gait": 5})
    if variant == "path1_only":
        with torch.no_grad():
            model.eta2.zero_(); model.eta3.zero_()
        model.eta2.requires_grad_(False); model.eta3.requires_grad_(False)
    elif variant == "path1_2":
        with torch.no_grad():
            model.eta3.zero_()
        model.eta3.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        logit, aux = model(h_tr)
        loss = model.loss(logit, y_tr, aux)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model


def train_naive(h_tr, phase_tr, y_tr, epochs=120, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    x = torch.cat([h_tr["eeg"], h_tr["gait"],
                   torch.sin(phase_tr["eeg"]).unsqueeze(-1), torch.cos(phase_tr["eeg"]).unsqueeze(-1),
                   torch.sin(phase_tr["gait"]).unsqueeze(-1), torch.cos(phase_tr["gait"]).unsqueeze(-1)], dim=-1)
    model = NaiveConcatBaseline(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y_tr)
        loss.backward()
        opt.step()
    return model


def train_cnnlstm(eeg_w_tr, gait_w_tr, y_tr, win_len, epochs=120, lr=3e-3, seed=0):
    # FIX (fairness confound identified in Round 2 review): was epochs=40 while
    # every other model trained for 120 -- matched now so a comparison isn't
    # partly just an artifact of an uncontrolled training-budget gap.
    torch.manual_seed(seed)
    model = CNNLSTMBaseline(win_len)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    n = eeg_w_tr.shape[0]
    batch = 256
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            logit = model(eeg_w_tr[idx], gait_w_tr[idx])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y_tr[idx])
            loss.backward()
            opt.step()
    return model


def train_crossattn(h_tr, y_tr, epochs=120, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = CrossAttnBaseline(feat_dim=5)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(h_tr["eeg"], h_tr["gait"]), y_tr)
        loss.backward()
        opt.step()
    return model


def compute_metrics(y_true, proba, thresh=0.5):
    pred = (proba >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, pred, zero_division=0),
        "auc": roc_auc_score(y_true, proba) if len(np.unique(y_true)) > 1 else float("nan"),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "mcc": matthews_corrcoef(y_true, pred),
    }


if __name__ == "__main__":
    print("Building real MULTI-CHANNEL windowed EEG+gait dataset from all 12 subjects...")
    df = build_dataset()
    print(f"\nTotal real windows: {len(df)}, subjects: {df['subject'].nunique()}, "
          f"FOG prevalence: {100*df['y'].mean():.2f}%")

    groups = df["subject"].values
    gkf = GroupKFold(n_splits=5)
    win_len = len(df["eeg_wave"].iloc[0])

    # Round 4: focus compute on RMPCNet (+ its own incremental-path ablations)
    # against the strongest prior results (KuraNetPD_full/VKLNet_full already
    # logged in Rounds 2-3) and the real SOA baselines, rather than re-running
    # every earlier ablation again.
    models_to_run = ["RMPCNet_path1_only", "RMPCNet_path1_2", "RMPCNet_full",
                      "NaiveConcat", "CNNLSTM", "CrossAttn"]
    oof_proba = {m: np.zeros(len(df)) for m in models_to_run}
    fold_metrics = {m: [] for m in models_to_run}
    vkl_r_values = []
    vkl_cdi_values = []

    for fold, (tr_idx, te_idx) in enumerate(gkf.split(df, groups=groups, y=df["y"])):
        df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
        mu, sd = fit_normalizer(df_tr)
        h_tr, phase_tr, y_tr = to_tensors(df_tr, mu, sd)
        h_te, phase_te, y_te = to_tensors(df_te, mu, sd)
        wave_mu, wave_sd = fit_wave_normalizer(df_tr)
        eeg_w_tr, gait_w_tr = to_waves(df_tr, wave_mu, wave_sd)
        eeg_w_te, gait_w_te = to_waves(df_te, wave_mu, wave_sd)

        # RMPC-Net (Round 4, three-path physics cascade) incremental-path ablations + full
        for variant, name in [("path1_only", "RMPCNet_path1_only"), ("path1_2", "RMPCNet_path1_2"),
                               ("full", "RMPCNet_full")]:
            model = train_rmpc(h_tr, y_tr, variant=variant, seed=fold)
            model.eval()
            with torch.no_grad():
                logit, aux = model(h_te)
                proba = torch.sigmoid(logit).numpy()
            oof_proba[name][te_idx] = proba
            fold_metrics[name].append(compute_metrics(df_te["y"].values, proba))
            if variant == "full":
                vkl_r_values.append(float(aux["R"].mean()))
                cdi = (aux["K"][:, 1, 0] - aux["K"][:, 0, 1]).mean().item()
                vkl_cdi_values.append(cdi)
                print(f"  [fold {fold+1}] RMPCNet_full: eta2={model.eta2.item():.4f}, "
                      f"eta3={model.eta3.item():.4f}, l_div={aux['l_div'].item():.4f}", flush=True)

        # Baselines
        naive_model = train_naive(h_tr, phase_tr, y_tr, seed=fold)
        naive_model.eval()
        x_te = torch.cat([h_te["eeg"], h_te["gait"],
                          torch.sin(phase_te["eeg"]).unsqueeze(-1), torch.cos(phase_te["eeg"]).unsqueeze(-1),
                          torch.sin(phase_te["gait"]).unsqueeze(-1), torch.cos(phase_te["gait"]).unsqueeze(-1)], dim=-1)
        with torch.no_grad():
            proba_naive = torch.sigmoid(naive_model(x_te)).numpy()
        oof_proba["NaiveConcat"][te_idx] = proba_naive
        fold_metrics["NaiveConcat"].append(compute_metrics(df_te["y"].values, proba_naive))

        cnnlstm_model = train_cnnlstm(eeg_w_tr, gait_w_tr, y_tr, win_len, seed=fold)
        cnnlstm_model.eval()
        with torch.no_grad():
            proba_cnn = torch.sigmoid(cnnlstm_model(eeg_w_te, gait_w_te)).numpy()
        oof_proba["CNNLSTM"][te_idx] = proba_cnn
        fold_metrics["CNNLSTM"].append(compute_metrics(df_te["y"].values, proba_cnn))

        crossattn_model = train_crossattn(h_tr, y_tr, seed=fold)
        crossattn_model.eval()
        with torch.no_grad():
            proba_ca = torch.sigmoid(crossattn_model(h_te["eeg"], h_te["gait"])).numpy()
        oof_proba["CrossAttn"][te_idx] = proba_ca
        fold_metrics["CrossAttn"].append(compute_metrics(df_te["y"].values, proba_ca))

        print(f"Fold {fold+1}/5 done (test subjects: {sorted(df_te['subject'].unique())})", flush=True)

    print("\n" + "=" * 70)
    print("REAL 5-FOLD GROUP-CV RESULTS (grouped by real subject, no leakage)")
    print("=" * 70)
    for m in models_to_run:
        ms = fold_metrics[m]
        agg = {k: (np.mean([x[k] for x in ms]), np.std([x[k] for x in ms])) for k in ms[0]}
        print(f"\n{m}:")
        for k, (mean, std) in agg.items():
            print(f"  {k:20s}: {mean:.4f} +/- {std:.4f}")

    print("\n" + "=" * 70)
    print("Real physics-grounded metrics, out-of-fold (RMPCNet Path 1 / Kuramoto-Lohe component)")
    print("=" * 70)
    print(f"Order parameter R: {np.mean(vkl_r_values):.4f} +/- {np.std(vkl_r_values):.4f}, "
          f"CDI: {np.mean(vkl_cdi_values):.4f} +/- {np.std(vkl_cdi_values):.4f}")

    PRIMARY = "RMPCNet_full"
    print("\n" + "=" * 70)
    print(f"AUTOMATED PASS/FAIL CHECK: {PRIMARY} (Round 3 proposed) vs. every other model")
    print("=" * 70)
    sig_results = {}
    per_fold_wins = {}
    for m in models_to_run:
        if m == PRIMARY:
            continue
        res = compare_models(df["y"].values, oof_proba[PRIMARY], oof_proba[m],
                              name_proposed=PRIMARY, name_baseline=m)
        sig_results[m] = res
        fold_wins = sum(1 for a, b in zip(fold_metrics[PRIMARY], fold_metrics[m])
                        if a["auc"] > b["auc"])
        per_fold_wins[m] = fold_wins
        print(f"\nvs. {m}: AUC {res['auc_proposed']:.4f} vs {res['auc_baseline']:.4f}, "
              f"DeLong p={res['delong_p_value']:.4f}, wins {fold_wins}/5 folds on AUC")

    overall_pass = all(
        (sig_results[m]['auc_proposed'] >= sig_results[m]['auc_baseline']) and (per_fold_wins[m] >= 3)
        for m in sig_results
    )
    print(f"\nOVERALL AUTOMATED VERDICT: {'PASS -- ' + PRIMARY + ' is >= every baseline on AUC and wins >=3/5 folds against each' if overall_pass else 'FAIL -- ' + PRIMARY + ' does NOT clearly beat every real baseline/ablation'}")

    import json
    out = {
        "n_windows": len(df), "n_subjects": int(df["subject"].nunique()),
        "fog_prevalence": float(df["y"].mean()),
        "fold_metrics": fold_metrics,
        "path1_R_mean": float(np.mean(vkl_r_values)), "path1_cdi_mean": float(np.mean(vkl_cdi_values)),
        "primary_model": PRIMARY,
        "significance_vs_each": sig_results,
        "per_fold_wins": per_fold_wins,
        "overall_automated_verdict_pass": overall_pass,
    }
    with open("kuranet_fog_results_round4.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nSaved real Round-4 results to kuranet_fog_results_round4.json")
