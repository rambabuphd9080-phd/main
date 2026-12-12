"""Download every remaining real file of the Mendeley FOG dataset (r8gmbtv7w2)
not already pulled, into _dl/fog_raw/<folder_id_prefix>/<filename>, using the
real file list + download URLs already fetched into fog_file_list.json.
"""
import json
import os
import concurrent.futures
import urllib.request

HERE = os.path.dirname(__file__)
OUT_ROOT = os.path.join(HERE, "fog_raw")

with open(os.path.join(HERE, "fog_file_list.json"), encoding="utf-8") as f:
    files = json.load(f)

jobs = []
for entry in files:
    fid = entry.get("folder_id")
    if fid is None or entry["filename"] in ("Data Processing.py", "README.docx"):
        continue
    out_dir = os.path.join(OUT_ROOT, fid[:8])
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, entry["filename"])
    if os.path.exists(out_path) and os.path.getsize(out_path) == entry["size"]:
        continue  # already downloaded (e.g. our earlier subj1/subj2 pulls, matched by size)
    url = entry["content_details"]["download_url"]
    jobs.append((url, out_path, entry["size"]))

print(f"{len(jobs)} files to download, total "
      f"{sum(j[2] for j in jobs) / 1e6:.1f} MB")


def fetch(job):
    url, out_path, size = job
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "curl/8.4.0",
            "Accept": "*/*",
        })
        with urllib.request.urlopen(req, timeout=120) as resp, open(out_path, "wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        ok = os.path.getsize(out_path) == size
        print(f"{'OK ' if ok else 'SIZE MISMATCH '} {out_path} ({size/1e6:.1f} MB)")
        return ok
    except Exception as e:
        print(f"FAILED {out_path}: {e}")
        return False


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(fetch, jobs))
    print(f"Done: {sum(results)}/{len(results)} succeeded")
