"""Fetch only the plain, thickest version of CQ500 scans:  python studies/fetch_plain.py 10 11 12

A CQ500 zip holds every version of a visit and can pass 200 MB. This reads the zip's table of contents over the
network, looks at one slice of each version, and downloads just the version doctors usually read.
"""

import io
import json
import re
import sys
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pydicom

DATA = Path(__file__).parents[1] / "data"
URL = "https://s3.ap-south-1.amazonaws.com/qure.headct.study/CQ500-CT-{}.zip"


def is_plain(name):
    """Not contrast dye, bone sharpening or a blood-flow run, going by the folder name."""
    name = name.rsplit("/", 1)[-1]
    return not re.search(r"bone|post|oral iv|angio|mmc|cc sec|^CT C\b", name, re.I)


class Remote(io.RawIOBase):
    """A file on the web that can be read in pieces."""

    def __init__(self, url):
        self.url, self.at, self.kept, self.fetched = url, 0, [], 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as reply:
            self.size = int(reply.headers["Content-Length"])

    def keep(self, start, stop):
        stop = min(stop, self.size)
        for attempt in range(4):
            try:
                ask = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{stop - 1}"})
                with urllib.request.urlopen(ask, timeout=90) as reply:
                    data = reply.read()
                if len(data) == stop - start:
                    break
            except OSError:
                if attempt == 3:
                    raise
        else:
            raise OSError("the download kept stopping early")
        self.fetched += len(data)
        self.kept.append((start, data))

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def read(self, count=-1):
        stop = self.size if count is None or count < 0 else min(self.at + count, self.size)
        if stop <= self.at:
            return b""
        for _ in range(2):
            for start, data in reversed(self.kept):
                if start <= self.at and stop <= start + len(data):
                    piece = data[self.at - start : stop - start]
                    self.at = stop
                    return piece
            self.keep(self.at, max(stop, self.at + 65536))
        raise OSError("could not read this piece")


def fetch(number):
    folder = DATA / "cq500" / f"CT-{number}"
    if (folder / "plain.zip").exists():
        return f"{number} already here"
    web = Remote(URL.format(number))
    web.keep(max(web.size - 400_000, 0), web.size)  # the table of contents sits at the end
    with zipfile.ZipFile(web) as archive:
        entries = sorted(archive.infolist(), key=lambda e: e.header_offset)
        ends = [e.header_offset for e in entries[1:]] + [archive.start_dir]
        place = {e.filename: (e.header_offset, end) for e, end in zip(entries, ends, strict=True)}
        versions = defaultdict(list)
        for entry in entries:
            if entry.filename.lower().endswith(".dcm"):
                versions[entry.filename.rsplit("/", 1)[0]].append(entry.filename)
        thick = {}
        for name, files in versions.items():
            web.keep(*place[files[0]])
            first = pydicom.dcmread(io.BytesIO(archive.read(files[0])), stop_before_pixels=True)
            thick[name] = float(first.get("SliceThickness") or 0)
        # Some zips also hold a chest scan, which is far taller than a head.
        plain = [k for k in versions if is_plain(k) and len(versions[k]) >= 5 and thick[k] * len(versions[k]) < 300]
        if not plain:
            raise ValueError(f"no plain version among {list(versions)}")
        chosen = max(plain, key=lambda k: (thick[k], len(versions[k])))
        spans = sorted(place[f] for f in versions[chosen])
        joined = [list(spans[0])]
        for start, stop in spans[1:]:
            if start - joined[-1][1] < 200_000:
                joined[-1][1] = stop
            else:
                joined.append([start, stop])
        for span in joined:
            web.keep(*span)
        folder.mkdir(parents=True, exist_ok=True)
        half = folder / "plain.part"
        with zipfile.ZipFile(half, "w", zipfile.ZIP_DEFLATED) as out:
            for name in versions[chosen]:
                out.writestr(name, archive.read(name))  # zipfile checks each slice against its checksum
        half.replace(folder / "plain.zip")
    about = {"chosen": chosen, "versions": {k: [len(v), thick[k]] for k, v in versions.items()}}
    (folder / "versions.json").write_text(json.dumps(about), encoding="utf8")
    return f"{number} {chosen.rsplit('/', 1)[-1]} {len(versions[chosen])} slices, {web.fetched / 1e6:.0f} MB"


if __name__ == "__main__":

    def attempt(number):
        try:
            return fetch(number)
        except Exception as problem:  # one bad zip must not stop the rest
            return f"{number} FAILED {type(problem).__name__}: {problem}"

    with ThreadPoolExecutor(6) as pool:
        for line in pool.map(attempt, sys.argv[1:]):
            print(line, flush=True)
