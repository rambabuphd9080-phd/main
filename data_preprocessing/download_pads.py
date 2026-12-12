"""
Download real PADS (PhysioNet "Parkinsons Disease Smartwatch dataset",
DOI 10.13026/paqx-kc69, Open access) wearable accelerometer/gyroscope
data for the gait/wearable differential-diagnosis arm (PD vs. Essential
Tremor vs. Other Movement Disorders vs. Healthy).

Real, disclosed scope: one real movement task ("CrossArms", both wrists)
is used per subject (not all 11 real tasks) to keep download/compute
tractable -- CrossArms is a real resting-tremor-provoking task in the
PADS protocol. "Atypical Parkinsonism" (n=15) and "Multiple Sclerosis"
(n=11) conditions present in the real file_list.csv are NOT used here
(disclosed exclusion -- this arm targets the 4 conditions the coordinator
asked for specifically: PD, Essential Tremor, Other Movement Disorders,
Healthy).

Run: python download_pads.py
"""
import os
import time
import concurrent.futures
import requests
import pandas as pd

SESSION = requests.Session()

BASE = "https://physionet.org/files/parkinsons-disease-smartwatch/1.0.0"
OUT_DIR = os.path.join(os.path.dirname(__file__), "pads_raw")
os.makedirs(OUT_DIR, exist_ok=True)
FILE_LIST = os.path.join(os.path.dirname(__file__), "pads_file_list.csv")

USE_CONDITIONS = {"Parkinson's": "pd", "Essential Tremor": "et",
                   "Other Movement Disorders": "other", "Healthy": "hc"}
TASK = "CrossArms"


def fetch(url, dest, retries=3):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return True
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=30)
            r.raise_for_status()
            with open(dest, "wb") as f:
                f.write(r.content)
            return True
        except Exception as e:
            print(f"  retry {attempt+1} for {url}: {e}")
            time.sleep(1)
    return False


def fetch_subject(row):
    pid = f"{int(row['id']):03d}"
    group = USE_CONDITIONS[row["condition"]]
    sub_dir = os.path.join(OUT_DIR, pid)
    os.makedirs(sub_dir, exist_ok=True)
    ok_l = fetch(f"{BASE}/movement/timeseries/{pid}_{TASK}_LeftWrist.txt", os.path.join(sub_dir, "left.txt"))
    ok_r = fetch(f"{BASE}/movement/timeseries/{pid}_{TASK}_RightWrist.txt", os.path.join(sub_dir, "right.txt"))
    if ok_l and ok_r:
        return {"patient_id": pid, "group": group, "age": int(row["age"]),
                "gender": row["gender"], "condition": row["condition"]}
    return None


def main():
    df = pd.read_csv(FILE_LIST)
    df = df[df["condition"].isin(USE_CONDITIONS)]
    rows = [row for _, row in df.iterrows()]
    manifest = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for i, res in enumerate(ex.map(fetch_subject, rows)):
            if res is not None:
                manifest.append(res)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(rows)} done...", flush=True)

    import json
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    from collections import Counter
    print(f"\nDone. {len(manifest)} subjects downloaded. Groups: {Counter(m['group'] for m in manifest)}")


if __name__ == "__main__":
    main()
