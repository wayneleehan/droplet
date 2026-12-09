"""Read a remote zip over HTTP Range requests, so the archive never lands on disk.

Usage:
  python remote_zip.py list    <url_file> [--out listing.tsv]
  python remote_zip.py extract <url_file> <dest> [--workers 16] [--prefix P]

<url_file> holds the signed URL (one line); it is re-read when the URL expires
so a refreshed URL can be dropped in without restarting.
"""
import argparse
import io
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url_file, readahead=4 << 20):
        self.url_file = url_file
        self.url = open(url_file).read().strip()
        self.pos = 0
        self.readahead = readahead
        self.buf_start, self.buf = 0, b""
        self.size = self._head_size()

    def _get(self, start, end):
        for attempt in range(8):
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise IOError(f"expected 206, got {r.status}")
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (400, 401, 403):  # signed URL expired -> re-read url_file
                    self.url = open(self.url_file).read().strip()
                if attempt == 7:
                    raise
            except Exception:
                if attempt == 7:
                    raise
            time.sleep(min(60, 2 ** attempt))

    def _head_size(self):
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers["Content-Range"].split("/")[-1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        bs, be = self.buf_start, self.buf_start + len(self.buf)
        if not (bs <= self.pos and self.pos + n <= be):
            want = max(n, self.readahead)
            end = min(self.size, self.pos + want) - 1
            self.buf_start, self.buf = self.pos, self._get(self.pos, end)
        off = self.pos - self.buf_start
        out = self.buf[off:off + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def cmd_list(a):
    zf = zipfile.ZipFile(HTTPRangeFile(a.url_file))
    infos = zf.infolist()
    lines = [f"{i.filename}\t{i.file_size}\t{i.compress_size}\t{i.compress_type}" for i in infos]
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(lines) + "\n")
    print(f"{len(infos)} entries, {sum(i.file_size for i in infos)/1e9:.2f} GB uncompressed")


_local = threading.local()


def _zf(url_file):
    if not hasattr(_local, "zf"):
        _local.zf = zipfile.ZipFile(HTTPRangeFile(url_file, readahead=1 << 20))
    return _local.zf


def _extract_one(url_file, name, size, dest):
    out = os.path.join(dest, name)
    if os.path.exists(out) and os.path.getsize(out) == size:
        return 0
    zf = _zf(url_file)
    info = zf.getinfo(name)
    # make the readahead cover the whole member in one request
    zf.fp.readahead = info.compress_size + 64 * 1024
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".part"
    with zf.open(info) as src, open(tmp, "wb") as dst:
        while True:
            chunk = src.read(8 << 20)
            if not chunk:
                break
            dst.write(chunk)
    os.replace(tmp, out)
    return size


def cmd_extract(a):
    dest = os.path.abspath(a.dest)
    zf = zipfile.ZipFile(HTTPRangeFile(a.url_file))
    todo = [i for i in zf.infolist() if not i.is_dir() and i.filename.startswith(a.prefix)]
    for i in todo:  # guard against path traversal in member names
        p = os.path.abspath(os.path.join(dest, i.filename))
        if not p.startswith(dest + os.sep):
            sys.exit(f"unsafe member name: {i.filename}")
    total = sum(i.file_size for i in todo)
    print(f"extracting {len(todo)} files, {total/1e9:.2f} GB -> {dest}", flush=True)
    done_b, done_n, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_extract_one, a.url_file, i.filename, i.file_size, dest) for i in todo]
        for f in as_completed(futs):
            done_b += f.result()
            done_n += 1
            if done_n % 200 == 0 or done_n == len(todo):
                el = time.time() - t0
                print(f"{done_n}/{len(todo)} files, {done_b/1e9:.2f} GB new, "
                      f"{done_b/1e6/max(el,1e-6):.1f} MB/s, {el/60:.1f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    l = sp.add_parser("list"); l.add_argument("url_file"); l.add_argument("--out")
    e = sp.add_parser("extract"); e.add_argument("url_file"); e.add_argument("dest")
    e.add_argument("--workers", type=int, default=16); e.add_argument("--prefix", default="")
    a = p.parse_args()
    {"list": cmd_list, "extract": cmd_extract}[a.cmd](a)
