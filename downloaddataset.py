import json
import os
import random
import sys
import time
import urllib.request
from urllib.parse import urlparse, unquote

# Usage: python downloaddataset.py <urls.json> <out_dir>
# Waits a random 2-4 s between downloads so the S3 bucket isn't hammered.
MIN_DELAY, MAX_DELAY = 2, 4

JSON_FILE = sys.argv[1]
OUT_DIR = sys.argv[2]

with open(JSON_FILE, encoding="utf-8") as f:
    data = json.load(f)

done = skipped = failed = 0
for category, urls in data.items():
    if not urls:
        print(f"{category}: empty, skipped")
        continue
    folder = os.path.join(OUT_DIR, category)
    os.makedirs(folder, exist_ok=True)
    for url in urls:
        fname = unquote(unquote(os.path.basename(urlparse(url).path)))
        path = os.path.join(folder, fname)
        if os.path.exists(path):
            skipped += 1
            continue
        try:
            urllib.request.urlretrieve(url, path)
            done += 1
        except Exception as e:
            failed += 1
            print(f"  FAILED: {fname} -> {e}", flush=True)
        time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))
    print(f"{category}: {len(os.listdir(folder))} images", flush=True)

print(f"downloaded={done} skipped={skipped} failed={failed}")
