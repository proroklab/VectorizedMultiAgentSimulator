#!/usr/bin/env python3
"""Check the scenario gallery GIFs referenced from the vmas-media repo.

Gallery animations live in https://github.com/matteobettini/vmas-media
(media/scenarios/<name>.gif) and are referenced by raw URL from
docs/source/scenarios/*.rst, so they are not stored in this repo.
New GIFs should show heuristic/expert behaviour (task succeeding),
not random actions, and be added to vmas-media.

This script verifies every referenced GIF URL returns HTTP 200.
"""
import glob
import os
import re
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    urls = set()
    for path in glob.glob(os.path.join(HERE, "source", "scenarios", "*.rst")):
        urls.update(
            re.findall(
                r"https://raw\.githubusercontent\.com/\S+?\.gif", open(path).read()
            )
        )
    failed = []
    for url in sorted(urls):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, method="HEAD")
            ) as r:
                print(r.status, url)
        except Exception as e:
            failed.append(url)
            print("FAIL", url, e)
    if failed:
        raise SystemExit(f"{len(failed)} GIF(s) missing from vmas-media")


if __name__ == "__main__":
    main()
