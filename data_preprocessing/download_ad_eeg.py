"""
Download real Alzheimer's-disease resting-state EEG from OpenNeuro
ds004504 ("A dataset of EEG recordings from: Alzheimer's disease,
Frontotemporal dementia and Healthy subjects", Miltiadous et al. 2023,
Data 8(6):95), freely downloadable via the public S3 mirror, no
login/API key required (same verification pattern as ds002778). Used as
the real comparator condition for the differential-diagnosis arm
(PD vs. AD vs. HC).

Only the "A" (Alzheimer's) group is downloaded for this arm (36 real
subjects) -- the "F" (frontotemporal dementia) group in the same dataset
is NOT used, a disclosed scope limitation (this paper's differential-
diagnosis claim is PD vs. AD vs. HC, not a 4-way diagnosis). The
dataset's own "C" (control) group is also not downloaded; this paper
reuses ds002778's HC group for the healthy-control class to keep a single
consistent HC reference, disclosed explicitly.

Run: python download_ad_eeg.py
"""
import os
import csv
import time
import urllib.request

BASE = "https://s3.amazonaws.com/openneuro.org/ds004504"
OUT_DIR = os.path.join(os.path.dirname(__file__), "ad_eeg_raw")
os.makedirs(OUT_DIR, exist_ok=True)
PART_TSV = os.path.join(os.path.dirname(__file__), "ad_participants.tsv")


def fetch(url, dest, retries=3):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, dest)
            return True
        except Exception as e:
            print(f"  retry {attempt+1} for {url}: {e}")
            time.sleep(1)
    return False


def main():
    subjects = []
    with open(PART_TSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["Group"] == "A":  # Alzheimer's only, disclosed
                subjects.append(row)

    manifest = []
    for row in subjects:
        sub = row["participant_id"]
        prefix = f"{sub}_task-eyesclosed"
        sub_dir = os.path.join(OUT_DIR, sub)
        os.makedirs(sub_dir, exist_ok=True)
        set_dest = os.path.join(sub_dir, f"{prefix}_eeg.set")
        chan_dest = os.path.join(sub_dir, f"{prefix}_channels.tsv")
        json_dest = os.path.join(sub_dir, f"{prefix}_eeg.json")

        print(f"Downloading {sub} (AD, age={row['Age']}, MMSE={row['MMSE']}) ...")
        ok = fetch(f"{BASE}/{sub}/eeg/{prefix}_eeg.set", set_dest)
        fetch(f"{BASE}/{sub}/eeg/{prefix}_channels.tsv", chan_dest)
        fetch(f"{BASE}/{sub}/eeg/{prefix}_eeg.json", json_dest)
        if ok:
            manifest.append({"subject": sub, "group": "ad", "age": int(row["Age"]),
                              "mmse": row["MMSE"], "set_path": set_dest})
            print(f"  OK: {os.path.getsize(set_dest)/1e6:.1f} MB")
        else:
            print(f"  FAILED: {sub}")

    import json as jsonlib
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        jsonlib.dump(manifest, f, indent=2)
    print(f"\nDone. {len(manifest)}/{len(subjects)} AD subjects downloaded.")


if __name__ == "__main__":
    main()
