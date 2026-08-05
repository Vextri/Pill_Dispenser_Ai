"""
build_top10_manifest.py
=======================
Builds a JSON manifest from top10_download_list.txt so download_consumer_grade.py
can run without manual manifest editing.

Input format expected per line:
    [class_name] https://data.lhncbc.nlm.nih.gov/public/Pills/PillProjectDiscXX/images/...

Usage:
    python build_top10_manifest.py
    python build_top10_manifest.py --input top10_download_list.txt --output top10_target_urls.json
"""

import argparse
import json
import os
import re
from typing import Dict, List, Tuple

LINE_RE = re.compile(r"^\[(?P<class>[^\]]+)\]\s+(?P<url>https?://\S+)$")
DISC_RE = re.compile(r"PillProjectDisc(?P<disc>\d+)", re.IGNORECASE)
BASE_PREFIX = "https://data.lhncbc.nlm.nih.gov/public/Pills/"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert top10_download_list.txt into a JSON manifest."
    )
    parser.add_argument(
        "--input",
        default="top10_download_list.txt",
        help="Path to top10 download list text file.",
    )
    parser.add_argument(
        "--output",
        default="top10_target_urls.json",
        help="Output JSON manifest path.",
    )
    return parser


def _parse_line(line: str) -> Tuple[str, str]:
    match = LINE_RE.match(line.strip())
    if not match:
        raise ValueError("line does not match expected [class] URL format")
    cls = match.group("class").strip()
    url = match.group("url").strip()
    return cls, url


def _url_to_path(url: str) -> str:
    if not url.startswith(BASE_PREFIX):
        raise ValueError(f"URL does not start with expected base prefix: {url}")
    return url[len(BASE_PREFIX):]


def _extract_disc(url: str) -> str:
    match = DISC_RE.search(url)
    if not match:
        raise ValueError(f"Could not find disc id in URL: {url}")
    return match.group("disc")


def build_manifest(input_path: str) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    seen = set()
    skipped = 0

    with open(input_path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("==="):
                continue

            try:
                cls, url = _parse_line(line)
                path = _url_to_path(url)
                disc = _extract_disc(url)
            except ValueError:
                skipped += 1
                continue

            key = (cls, path)
            if key in seen:
                continue
            seen.add(key)

            entries.append(
                {
                    "class": cls,
                    "disc": disc,
                    "path": path,
                }
            )

    print(f"Parsed entries: {len(entries)}")
    if skipped:
        print(f"Skipped malformed lines: {skipped}")
    return entries


def main() -> None:
    args = _build_parser().parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    manifest = build_manifest(args.input)
    with open(args.output, "w", encoding="utf-8") as out:
        json.dump(manifest, out, indent=2)

    print(f"Wrote manifest: {args.output}")


if __name__ == "__main__":
    main()
