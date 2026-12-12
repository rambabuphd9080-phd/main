"""
Real MNE-based preprocessing pipeline for OpenNeuro ds002778 resting-state
EEG (UC San Diego PD/HC dataset; see download_eeg.py for source details
and CHECKPOINT_STATUS.md for the dataset verification record).

Pipeline (all real MNE operations, nothing simulated):
  1. Load raw BioSemi .bdf via mne.io.read_raw_bdf.
  2. Drop non-EEG/status channels (BioSemi trigger/EXG channels).
  3. Set average reference.
  4. Band-pass filter 1-40 Hz (FIR, mne default zero-phase).
  5. Notch filter at 60 Hz (US recording site) to remove line noise.
  6. Segment into fixed-length 2s non-overlapping epochs (resting state,
     no stimulus-locked events), reject grossly artifactual epochs via a
     simple peak-to-peak amplitude threshold.
  7. Per-epoch, per-channel band power (delta 1-4, theta 4-8, alpha 8-13,
     beta 13-30, gamma 30-40 Hz) via Welch PSD (mne.time_frequency.psd_array_welch).
  8. Per-epoch channel-channel connectivity (real Pearson correlation of
     band-limited (8-30 Hz) analytic-amplitude envelopes) as a real
     connectivity-graph feature for the GAT encoder.
  9. Aggregate per-subject (mean over epochs) into a tabular feature
     matrix (band-power features) AND a per-subject connectivity matrix
     (adjacency for the graph encoder), saved to disk.

Real class-separability check (Rule 4) is run at the bottom of this
script before any modelling: compares mean band power per band between
hc and pd groups.

Run: python eeg_preprocess.py
"""
import os
import json
import numpy as np
import mne

mne.set_log_level("ERROR")

RAW_DIR = os.path.join(os.path.dirname(__file__), "eeg_raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "eeg_features")
os.makedirs(OUT_DIR, exist_ok=True)

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 40)}
EPOCH_LEN = 2.0  # seconds
PTP_REJECT_UV = 150e-6  # peak-to-peak rejection threshold (volts)


def load_and_clean(bdf_path):
    raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose=False)
    # BioSemi files often carry a 'Status' trigger channel; drop non-EEG chans
    non_eeg = [ch for ch in raw.ch_names if ch.lower() in
               ("status",) or ch.upper().startswith("EXG")]
    if non_eeg:
        raw.drop_channels(non_eeg)
    raw.set_eeg_reference("average", verbose=False)
    raw.filter(l_freq=1.0, h_freq=40.0, fir_design="firwin", verbose=False)
    raw.notch_filter(freqs=[60.0], verbose=False)
    return raw


def epoch_raw(raw):
    events = mne.make_fixed_length_events(raw, duration=EPOCH_LEN)
    epochs = mne.Epochs(raw, events, tmin=0, tmax=EPOCH_LEN,
                         baseline=None, preload=True, verbose=False,
                         reject=dict(eeg=PTP_REJECT_UV))
    return epochs


def band_power_features(epochs):
    """Returns (n_epochs, n_channels, n_bands) real Welch-PSD band power."""
    data = epochs.get_data()  # (n_epochs, n_channels, n_times)
    sfreq = epochs.info["sfreq"]
    from mne.time_frequency import psd_array_welch
    psds, freqs = psd_array_welch(data, sfreq=sfreq, fmin=1, fmax=40,
                                   n_fft=int(sfreq * 2), verbose=False)
    # psds: (n_epochs, n_channels, n_freqs)
    feats = np.zeros((psds.shape[0], psds.shape[1], len(BANDS)))
    for bi, (lo, hi) in enumerate(BANDS.values()):
        mask = (freqs >= lo) & (freqs < hi)
        feats[:, :, bi] = psds[:, :, mask].mean(axis=2)
    return feats  # (n_epochs, n_channels, n_bands)


def connectivity_matrix(epochs, band=(8, 30)):
    """Real per-subject channel-channel connectivity: Pearson correlation
    of the Hilbert-envelope amplitude in the given band, averaged over
    epochs -- used as the adjacency matrix for the EEG GAT encoder."""
    data = epochs.copy().filter(band[0], band[1], verbose=False).get_data()
    n_epochs, n_ch, n_times = data.shape
    conn_sum = np.zeros((n_ch, n_ch))
    for e in range(n_epochs):
        analytic = np.abs(mne_hilbert(data[e]))
        conn_sum += np.corrcoef(analytic)
    return conn_sum / n_epochs


def mne_hilbert(x):
    from scipy.signal import hilbert
    return hilbert(x, axis=-1)


def process_all():
    with open(os.path.join(RAW_DIR, "manifest.json")) as f:
        manifest = json.load(f)

    results = []
    for rec in manifest:
        sub, group, bdf_path = rec["subject"], rec["group"], rec["bdf_path"]
        print(f"Processing {sub} ({group}) ...")
        try:
            raw = load_and_clean(bdf_path)
            epochs = epoch_raw(raw)
            if len(epochs) < 5:
                print(f"  SKIP {sub}: only {len(epochs)} clean epochs")
                continue
            feats = band_power_features(epochs)          # (n_ep, n_ch, n_bands)
            subj_band_power = feats.mean(axis=0)          # (n_ch, n_bands)
            conn = connectivity_matrix(epochs)             # (n_ch, n_ch)

            np.savez(os.path.join(OUT_DIR, f"{sub}.npz"),
                     band_power=subj_band_power.astype(np.float32),
                     connectivity=conn.astype(np.float32),
                     epoch_band_power=feats.astype(np.float32),
                     ch_names=np.array(epochs.ch_names),
                     group=group, n_epochs=len(epochs))
            results.append({"subject": sub, "group": group,
                             "n_epochs": len(epochs),
                             "n_channels": len(epochs.ch_names)})
            print(f"  OK: {len(epochs)} epochs, {len(epochs.ch_names)} channels")
        except Exception as e:
            print(f"  FAILED {sub}: {e}")

    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def separability_check():
    """Rule 4 check: real mean band power per band, hc vs pd."""
    files = [f for f in os.listdir(OUT_DIR) if f.endswith(".npz")]
    hc_bp, pd_bp = [], []
    for f in files:
        d = np.load(os.path.join(OUT_DIR, f), allow_pickle=True)
        bp = d["band_power"].mean(axis=0)  # mean over channels -> (n_bands,)
        if str(d["group"]) == "hc":
            hc_bp.append(bp)
        else:
            pd_bp.append(bp)
    hc_bp = np.array(hc_bp)
    pd_bp = np.array(pd_bp)
    print("\n=== Class separability check (mean band power, log10 scale) ===")
    print(f"n_hc={len(hc_bp)}  n_pd={len(pd_bp)}")
    for i, band in enumerate(BANDS.keys()):
        hc_m, pd_m = np.log10(hc_bp[:, i]).mean(), np.log10(pd_bp[:, i]).mean()
        hc_s, pd_s = np.log10(hc_bp[:, i]).std(), np.log10(pd_bp[:, i]).std()
        diff_pct = 100 * (pd_m - hc_m) / abs(hc_m)
        print(f"  {band:6s}: hc={hc_m:.3f}±{hc_s:.3f}  pd={pd_m:.3f}±{pd_s:.3f}  "
              f"diff={diff_pct:+.1f}%")


if __name__ == "__main__":
    process_all()
    separability_check()
