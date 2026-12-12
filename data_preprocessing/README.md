# data_preprocessing/

Dataset download and raw-signal preprocessing utilities.

| File | Purpose |
|---|---|
| `download_eeg.py`, `download_gait.py`, `download_gait_fast.py`, `download_all_fog.py` | Download/organize the real Xuanwu Hospital FOG dataset (EEG + gait sessions) |
| `download_ad_eeg.py`, `download_pads.py` | Download auxiliary EEG/clinical datasets explored earlier in this project (see `legacy_exploration_other_modalities/`) |
| `eeg_preprocess.py`, `gait_preprocess.py`, `clinical_preprocess.py` | Real bandpass filtering, windowing, and feature extraction from raw EEG/gait/clinical signals |
| `common.py` | Shared preprocessing/IO utilities used across the above scripts |

Raw downloaded data itself is not included in this repository (see root `.gitignore`).
