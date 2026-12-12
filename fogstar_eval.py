"""
Item C (external validation): evaluate VKLNet's real Gait-only model, trained
on the original 13-session Xuanwu dataset, on the completely independent
FoG-STAR dataset (Borzi et al. 2026, Zenodo DOI 10.5281/zenodo.17838806,
CC-BY 4.0, https://zenodo.org/records/17838806), held out end-to-end.

Feature-compatibility mapping (real, not forced):
  Our gait pipeline (kuranet_fog_run.py) uses 4 real accelerometer sensor
  blocks (LShank, RShank, Waist, Arm), each ax,ay,az -> magnitude signal,
  averaged across active sensors (variance check), bandpassed at
  0.5-3.0 Hz (gait_band) and 0.1-16 Hz (gait_broad), then:
    gait_h1 = log-var(gait_band), gait_h2 = log-var(gait_broad),
    gait_h3 = mean(Hilbert-amplitude of gait_band),
    gait_h4 = std(Hilbert-amplitude of gait_band),
    gait_h5 = mean(instantaneous-frequency of gait_band),
    gait_theta0 = circular mean phase of gait_band.
  Nonlinear gait-only features (nonlinear_features_run.py, GAIT_FEATS):
    gait_h1_x_gait_h2, gait_h1_x_gait_h3, gait_h1_sq,
    gait_h2_x_gait_h3, gait_h2_sq, gait_h3_sq.
  FoG-STAR provides 4 real IMU positions (ankleL, ankleR, back, wrist),
  each tri-axial accelerometer (g) -- directly analogous placement
  (two legs + torso + arm/wrist), sampled at 60 Hz (vs our 500 Hz).
  Missing-sensor handling: FoG-STAR has scattered per-sample sensor
  dropout (NaN); short gaps are linearly interpolated per continuous
  recording (same spirit as our "inactive sensor" variance check, extended
  to also treat an all-NaN sensor in a recording as inactive/excluded).

  EEG is NOT available in FoG-STAR, so the EEG branch of the ALREADY-TRAINED
  Gait-only VKLNet model (eeg features zeroed, per
  modality_and_physics_ablation.py's `zero_eeg=True` definition) is zeroed
  at inference exactly as it was zeroed at training time -- this is the
  correct, honest way to evaluate the Gait-only variant, not an approximation.

Training: the original Gait-only ablation (paper's "Gait-only AUC=0.8769") was
run as 5-fold GroupKFold, producing 5 separate fold-models with no single
retained checkpoint (by design, for internal OOF evaluation only). For this
external test we RETRAIN the identical Gait-only variant (same code, same
architecture, same seed=0, same 50 epochs, same nonlinear 27-dim feature
set with eeg zeroed) on ALL 13 original sessions at once (no internal held-out
fold, since the external test here is FoG-STAR, not a withheld session) --
this is disclosed explicitly as a deviation from the paper's internal-CV
numbers, done because external validation requires one fixed, deployable
model, not 5 fold-specific ones.
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt, hilbert
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

sys.path.insert(0, os.path.dirname(__file__))
from vector_kuramoto import VKLNet
from nonlinear_features_run import EEG_FEATS, GAIT_FEATS, fit_normalizer, to_tensors

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "_results", "round6_final")
FOGSTAR_CSV = os.path.join(os.path.dirname(__file__), "fogstar_external", "sensor_data.csv")

FS_FOGSTAR = 60.0
WIN_FOGSTAR = int(FS_FOGSTAR * 1.0)  # 1-second windows, same convention as our pipeline
SENSOR_POS = ["ankleL", "ankleR", "back", "wrist"]


def bandpass(x, lo, hi, fs, order=4):
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, x)


def fogstar_gait_signal(rec):
    """Real accelerometer-magnitude signal, averaged across active sensors
    (same logic as real_multisensor_gait_signal in kuranet_fog_run.py,
    extended with linear interpolation of short per-sample NaN gaps and
    exclusion of an all-NaN sensor in this recording)."""
    signals = []
    for pos in SENSOR_POS:
        cols = [f"{pos}_acc_x", f"{pos}_acc_y", f"{pos}_acc_z"]
        block = rec[cols].copy()
        if block.isna().all().all():
            continue  # sensor entirely absent for this recording
        block = block.interpolate(limit_direction="both")
        if block.isna().any().any():
            continue  # unrecoverable gaps (shouldn't happen after interpolation on real data)
        mag = np.sqrt((block.to_numpy(dtype=float) ** 2).sum(axis=1))
        if np.std(mag) > 1e-6:
            signals.append(mag)
    if not signals:
        return None
    return np.mean(signals, axis=0)


def extract_fogstar_windows(rec, rec_id):
    gait_raw = fogstar_gait_signal(rec)
    label = rec["fog"].to_numpy(dtype=float)
    n = len(label)
    if gait_raw is None or n < WIN_FOGSTAR * 4:
        return []

    gait_band = bandpass(gait_raw, 0.5, 3.0, FS_FOGSTAR)
    gait_broad = bandpass(gait_raw, 0.1, 16.0, FS_FOGSTAR)
    gait_analytic = hilbert(gait_band)
    gait_phase = np.angle(gait_analytic)
    gait_amp = np.abs(gait_analytic)
    gait_instfreq = np.diff(np.unwrap(gait_phase)) / (2 * np.pi) * FS_FOGSTAR

    n_win = n // WIN_FOGSTAR
    rows = []
    for w in range(n_win):
        sl = slice(w * WIN_FOGSTAR, (w + 1) * WIN_FOGSTAR)
        sl_if = slice(w * WIN_FOGSTAR, (w + 1) * WIN_FOGSTAR - 1)
        y = 1.0 if label[sl].mean() >= 0.5 else 0.0
        gait_h1 = float(np.log(np.var(gait_band[sl]) + 1e-8))
        gait_h2 = float(np.log(np.var(gait_broad[sl]) + 1e-8))
        gait_h3 = float(np.mean(gait_amp[sl]))
        row = {
            "rec_id": rec_id, "y": y,
            "gait_h1": gait_h1, "gait_h2": gait_h2, "gait_h3": gait_h3,
            "gait_h4": float(np.std(gait_amp[sl])),
            "gait_h5": float(np.mean(gait_instfreq[sl_if])),
            "gait_theta0": float(np.angle(np.mean(np.exp(1j * gait_phase[sl])))),
            "gait_h1_x_gait_h2": gait_h1 * gait_h2,
            "gait_h1_x_gait_h3": gait_h1 * gait_h3,
            "gait_h1_sq": gait_h1 ** 2,
            "gait_h2_x_gait_h3": gait_h2 * gait_h3,
            "gait_h2_sq": gait_h2 ** 2,
            "gait_h3_sq": gait_h3 ** 2,
        }
        rows.append(row)
    return rows


def build_fogstar_dataset():
    print("Loading FoG-STAR sensor_data.csv ...", flush=True)
    df = pd.read_csv(FOGSTAR_CSV)
    all_rows = []
    groups = df.groupby(["subjectID", "sessionID", "taskID"])
    for (sid, sess, task), rec in groups:
        rec_id = f"s{sid}_sess{sess}_task{task}"
        rows = extract_fogstar_windows(rec, rec_id)
        all_rows.extend(rows)
    out = pd.DataFrame(all_rows)
    print(f"FoG-STAR real windows extracted: {len(out)} from {df['subjectID'].nunique()} subjects, "
          f"{len(groups)} recordings", flush=True)
    print(f"FoG label balance: {out['y'].value_counts().to_dict()}", flush=True)
    return out


def train_gait_only_full(df_orig):
    """Retrain the Gait-only VKLNet variant (eeg zeroed) on ALL 13 original
    sessions at once -- see module docstring for why this deviates from the
    paper's 5-fold internal-CV numbers (one fixed model needed for external test)."""
    mu, sd = fit_normalizer(df_orig)
    h_tr, y_tr = to_tensors(df_orig, mu, sd)
    h_tr["eeg"][:] = 0.0  # Gait-only: eeg branch zeroed, exactly as in modality_and_physics_ablation.py

    torch.manual_seed(0)
    model = VKLNet({"eeg": len(EEG_FEATS), "gait": len(GAIT_FEATS)}, d=8, n_steps=40, dt=0.05,
                    use_salience_gate=False, use_attention=True)
    opt = torch.optim.Adam(model.param_groups(base_lr=5e-3, k_lr_mult=0.5), weight_decay=1e-4)
    for epoch in range(50):
        opt.zero_grad()
        logit, aux = model(h_tr, coupling_mode="learned")
        loss = model.loss(logit, y_tr, aux, use_physics_loss=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
    return model, mu, sd


def evaluate_on_fogstar(model, mu, sd, df_fogstar):
    """FoG-STAR has no EEG features at all -- fill EEG_FEATS columns with 0.0
    (pre-normalization) and zero the eeg tensor post-normalization too, matching
    the Gait-only variant's definition exactly (EEG branch is zeroed both at
    training and at test time, never fabricated)."""
    for feat in EEG_FEATS:
        df_fogstar[feat] = 0.0
    feat_df = df_fogstar[EEG_FEATS + GAIT_FEATS].copy()
    feat_df = (feat_df - mu) / sd
    h = {
        "eeg": torch.zeros(len(df_fogstar), len(EEG_FEATS), dtype=torch.float32),
        "gait": torch.tensor(feat_df[GAIT_FEATS].values, dtype=torch.float32),
    }
    y_true = df_fogstar["y"].values
    model.eval()
    with torch.no_grad():
        logit, aux = model(h, coupling_mode="learned")
        proba = torch.sigmoid(logit).numpy()
    pred = (proba >= 0.5).astype(int)
    auc = float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) > 1 else None
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "auc": auc,
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "n_windows": int(len(df_fogstar)),
        "n_positive": int(y_true.sum()),
        "n_negative": int(len(y_true) - y_true.sum()),
        "n_subjects": int(df_fogstar["rec_id"].str.extract(r"s(\d+)_")[0].nunique()),
    }


if __name__ == "__main__":
    df_fogstar = build_fogstar_dataset()
    df_fogstar.to_pickle(os.path.join(os.path.dirname(__file__), "fogstar_windows_cache.pkl"))

    print("\nLoading original 13-session dataset for training...", flush=True)
    df_orig = pd.read_pickle("fog_nonlinear_dataset_cache.pkl")
    print(f"Original dataset: {len(df_orig)} windows, {df_orig['subject'].nunique()} sessions", flush=True)

    print("\nTraining Gait-only VKLNet on ALL original sessions (full-data retrain for external test)...", flush=True)
    model, mu, sd = train_gait_only_full(df_orig)

    print("\nEvaluating on held-out FoG-STAR (never seen in training)...", flush=True)
    metrics = evaluate_on_fogstar(model, mu, sd, df_fogstar)
    print(json.dumps(metrics, indent=2))

    out = {
        "dataset": "FoG-STAR (Borzi et al. 2026, Zenodo DOI 10.5281/zenodo.17838806, CC-BY 4.0)",
        "methodology": (
            "Gait-only VKLNet (eeg branch zeroed, same architecture/features as "
            "paper's internal Gait-only ablation) retrained on ALL 13 original "
            "sessions (full-data retrain, not 5-fold CV, since external test "
            "requires one fixed model) and evaluated zero-shot on FoG-STAR, "
            "which was never used in any training step."
        ),
        "feature_compatibility": (
            "FoG-STAR provides 4 real tri-axial accelerometer IMUs (ankleL, ankleR, "
            "back, wrist) at 60Hz, directly analogous in placement to our original "
            "4-sensor gait pipeline (LShank, RShank, Waist, Arm). All 11 real "
            "Gait-only features (5 base + theta0 + 6 nonlinear terms) were "
            "recomputed identically from FoG-STAR's accelerometer-magnitude "
            "signal using the same bandpass/Hilbert feature definitions. EEG is "
            "not present in FoG-STAR and was zeroed at inference, matching how "
            "the Gait-only variant was itself trained (eeg zeroed)."
        ),
        "metrics": metrics,
    }
    with open(os.path.join(RESULTS_DIR, "fogstar_external_validation.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {RESULTS_DIR}/fogstar_external_validation.json")
