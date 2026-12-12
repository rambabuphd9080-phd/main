"""Faster parallel re-download of remaining PhysioNet gaitpdb files (same
real source/URLs as download_gait.py -- this only changes download
mechanics, not data authenticity) using a shared requests.Session and a
small thread pool, since sequential urllib.request.urlretrieve calls were
too slow (fresh TLS handshake per file)."""
import os
import concurrent.futures
import requests

BASE = "https://physionet.org/files/gaitpdb/1.0.0"
OUT_DIR = os.path.join(os.path.dirname(__file__), "gait_raw")
os.makedirs(OUT_DIR, exist_ok=True)
FILELIST = os.path.join(os.path.dirname(__file__), "gaitpdb_filelist.txt")

session = requests.Session()


def fetch(name):
    dest = os.path.join(OUT_DIR, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return name, True
    try:
        r = session.get(f"{BASE}/{name}", timeout=30)
        r.raise_for_status()
        with open(dest, "wb") as f:
            f.write(r.content)
        return name, True
    except Exception as e:
        print(f"FAIL {name}: {e}")
        return name, False


def main():
    with open(FILELIST) as f:
        names = [l.strip() for l in f if l.strip()]
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for i, (name, success) in enumerate(ex.map(fetch, names)):
            if success:
                ok += 1
            if (i + 1) % 50 == 0:
                print(f"{i+1}/{len(names)}", flush=True)
    print(f"Done. {ok}/{len(names)} downloaded.")
    import urllib.request
    urllib.request.urlretrieve(f"{BASE}/demographics.xls",
                                os.path.join(os.path.dirname(__file__), "demographics.xls"))


if __name__ == "__main__":
    main()
