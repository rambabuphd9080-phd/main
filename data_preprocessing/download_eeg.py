"""
Download real resting-state EEG (.bdf) recordings from OpenNeuro ds002778
("UC San Diego Resting State EEG Data from Patients with Parkinson's
Disease", Rockhill et al., CC0) directly via the public S3 mirror — no
login/API key required, verified reachable via plain HTTPS.

For PD subjects we take the ses-off (off-medication) session as the
primary group-comparison condition (matches the "untreated disease state"
framing most comparable to a screening/diagnosis use case). HC subjects
have a single ses-hc session. Two PD subjects (pd6, pd16) are documented
in participants.tsv as having their ses-on data substituted with
preprocessed EEGLAB .mat files -- this does not affect ses-off, which is
what we use here, so no substitution is needed for the data actually used.

Run: python download_eeg.py
"""
import os
import csv
import time
import urllib.request

BASE = "https://s3.amazonaws.com/openneuro.org/ds002778"
OUT_DIR = os.path.join(os.path.dirname(__file__), "eeg_raw")
os.makedirs(OUT_DIR, exist_ok=True)

PART_TSV = os.path.join(os.path.dirname(__file__), "eeg_participants.tsv")


def fetch(url, dest, retries=3):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, dest)
            return True
        except Exception as e:
            print(f"  retry {attempt+1} for {url}: {e}")
            time.sleep(2)
    return False


def main():
    subjects = []
    with open(PART_TSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            subjects.append(row["participant_id"])

    manifest = []
    for sub in subjects:
        group = "pd" if sub.startswith("sub-pd") else "hc"
        ses = "off" if group == "pd" else "hc"
        prefix = f"{sub}_ses-{ses}_task-rest"
        eeg_url = f"{BASE}/{sub}/ses-{ses}/eeg/{prefix}_eeg.bdf"
        chan_url = f"{BASE}/{sub}/ses-{ses}/eeg/{prefix}_channels.tsv"
        json_url = f"{BASE}/{sub}/ses-{ses}/eeg/{prefix}_eeg.json"

        sub_dir = os.path.join(OUT_DIR, sub)
        os.makedirs(sub_dir, exist_ok=True)
        eeg_dest = os.path.join(sub_dir, f"{prefix}_eeg.bdf")
        chan_dest = os.path.join(sub_dir, f"{prefix}_channels.tsv")
        json_dest = os.path.join(sub_dir, f"{prefix}_eeg.json")

        print(f"Downloading {sub} ({group}, ses-{ses}) ...")
        ok = fetch(eeg_url, eeg_dest)
        fetch(chan_url, chan_dest)
        fetch(json_url, json_dest)

        if ok:
            size = os.path.getsize(eeg_dest)
            print(f"  OK: {eeg_dest} ({size/1e6:.1f} MB)")
            manifest.append({"subject": sub, "group": group, "session": ses,
                              "bdf_path": eeg_dest, "size_bytes": size})
        else:
            print(f"  FAILED: {sub}")

    import json as jsonlib
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        jsonlib.dump(manifest, f, indent=2)
    n_pd = sum(1 for m in manifest if m["group"] == "pd")
    n_hc = sum(1 for m in manifest if m["group"] == "hc")
    print(f"\nDone. {len(manifest)} subjects downloaded ({n_pd} pd, {n_hc} hc).")


if __name__ == "__main__":
    main()
