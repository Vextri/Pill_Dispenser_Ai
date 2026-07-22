"""
download_consumer_grade.py
===========================
Downloads the top-10-disc target-medication images (see
top10_target_urls.json / top10_download_list.txt) directly into
data/<class>/, skipping .CR2 raw camera files since prepare_dataset.py
and the training pipeline only recognize .jpg/.jpeg/.png.

Source: NIH/NLM C3PI Consumer Grade dataset,
        https://data.lhncbc.nlm.nih.gov/public/Pills/

USAGE
-----
    python download_consumer_grade.py
"""

import json
import os
import time

import requests

BASE_URL = "https://data.lhncbc.nlm.nih.gov/public/Pills/"
MANIFEST = "top10_target_urls.json"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "download_consumer_grade.log")
TIMEOUT = 60
MAX_RETRIES = 3


def download_one(url: str, dest_path: str, log) -> bool:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, timeout=TIMEOUT, stream=True)
            if resp.status_code == 200:
                with open(dest_path, "wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        fh.write(chunk)
                return True
            log.write(f"    HTTP {resp.status_code} (attempt {attempt}/{MAX_RETRIES}): {url}\n")
        except requests.RequestException as exc:
            log.write(f"    error (attempt {attempt}/{MAX_RETRIES}): {exc!r}\n")
        log.flush()
        time.sleep(1.5 * attempt)
    return False


def main() -> None:
    with open(MANIFEST, encoding="utf-8") as fh:
        entries = json.load(fh)

    skipped_cr2 = 0
    downloaded = 0
    failed = []
    per_class = {}

    # Open our own UTF-8 log file rather than relying on stdout/console
    # encoding -- filenames from this dataset contain characters (e.g. "!")
    # that crashed a prior run when printed through redirected stdout under
    # Windows' default console codepage.
    with open(LOG_PATH, "w", encoding="utf-8") as log:
        for i, entry in enumerate(entries, 1):
            try:
                path = entry["path"]
                cls = entry["class"]
                disc = entry["disc"]

                if path.lower().endswith(".cr2"):
                    skipped_cr2 += 1
                    continue

                class_dir = os.path.join(DATA_DIR, cls)
                os.makedirs(class_dir, exist_ok=True)

                original_name = os.path.basename(path)
                dest_name = f"consumer_{disc}_{original_name}"
                dest_path = os.path.join(class_dir, dest_name)

                if os.path.exists(dest_path):
                    log.write(f"[{i}/{len(entries)}] skip-exists {cls}/{dest_name}\n")
                    downloaded += 1
                    per_class[cls] = per_class.get(cls, 0) + 1
                    log.flush()
                    continue

                url = BASE_URL + path
                log.write(f"[{i}/{len(entries)}] download {cls}/{dest_name}\n")
                log.flush()
                ok = download_one(url, dest_path, log)
                if ok:
                    downloaded += 1
                    per_class[cls] = per_class.get(cls, 0) + 1
                else:
                    failed.append((cls, url))
                    if os.path.exists(dest_path):
                        os.remove(dest_path)
            except Exception as exc:  # noqa: BLE001 -- one bad entry must not kill the whole run
                log.write(f"[{i}/{len(entries)}] UNEXPECTED ERROR: {exc!r}\n")
                log.flush()
                failed.append((entry.get("class", "?"), entry.get("path", "?")))

        log.write("\n" + "=" * 60 + "\n")
        log.write(f"Downloaded : {downloaded}\n")
        log.write(f"Skipped (.CR2): {skipped_cr2}\n")
        log.write(f"Failed     : {len(failed)}\n")
        log.write("\nPer-class new image counts:\n")
        for cls, n in sorted(per_class.items()):
            log.write(f"  {cls:<26} {n}\n")
        if failed:
            log.write("\nFailed downloads:\n")
            for cls, url in failed:
                log.write(f"  [{cls}] {url}\n")
        log.write("=" * 60 + "\n")

    print("done -- see download_consumer_grade.log")


if __name__ == "__main__":
    main()
