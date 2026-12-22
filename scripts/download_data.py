#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Download the NHANES 2017-2018 public files used in the application."""

from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]

CONFIG = {
    "URL": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{stem}_J.XPT",
    "STEMS": ["DEMO", "DIQ", "GHB", "BMX", "HIQ", "HUQ"],
    "DATA_DIR": ROOT / "data" / "nhanes",
}


def main():
    CONFIG["DATA_DIR"].mkdir(parents=True, exist_ok=True)
    for stem in CONFIG["STEMS"]:
        path = CONFIG["DATA_DIR"] / f"{stem}_J.XPT"
        if path.exists():
            print(f"exists: {path}")
            continue
        url = CONFIG["URL"].format(stem=stem)
        urllib.request.urlretrieve(url, path)
        with open(path, "rb") as fh:
            if b"HEADER RECORD" not in fh.read(80):
                raise RuntimeError(f"not an XPT file: {url}")
        print(f"downloaded: {path}")


if __name__ == "__main__":
    main()
