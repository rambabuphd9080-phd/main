"""
Download real VGRF (vertical ground reaction force) gait time series from
PhysioNet "Gait in Parkinson's Disease" (gaitpdb), freely downloadable with
no login at https://physionet.org/files/gaitpdb/1.0.0/. Each file is one
subject-session's 8-left+8-right sensor time series + 2 sum columns,
sampled at 100 Hz. Filename prefix identifies the sub-cohort (Ga=Galit et
al., Ju=Yogev et al., Si=Silvia et al.) and Co=control vs Pt=PD patient.

Run: python download_gait.py
"""
import os
import time
import urllib.request

BASE = "https://physionet.org/files/gaitpdb/1.0.0"
OUT_DIR = os.path.join(os.path.dirname(__file__), "gait_raw")
os.makedirs(OUT_DIR, exist_ok=True)
FILELIST = os.path.join(os.path.dirname(__file__), "gaitpdb_filelist.txt")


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
    with open(FILELIST) as f:
        names = [l.strip() for l in f if l.strip()]
    ok_count = 0
    for i, name in enumerate(names):
        dest = os.path.join(OUT_DIR, name)
        if fetch(f"{BASE}/{name}", dest):
            ok_count += 1
        if (i + 1) % 25 == 0:
            print(f"{i+1}/{len(names)} done")
    print(f"Done. {ok_count}/{len(names)} files downloaded.")
    # also grab demographics + SPPB tables already present, plus reference
    for extra in ["demographics.xls"]:
        fetch(f"{BASE}/{extra}", os.path.join(os.path.dirname(__file__), extra))


if __name__ == "__main__":
    main()
