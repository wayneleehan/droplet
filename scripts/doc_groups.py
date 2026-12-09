"""Group StainDoc pairs by source document using their clean targets.

Two pairs belong to the same document when their clean targets are near-identical
(64x64 grayscale thumbnails, mean abs diff < --tol). Reports cross-split overlap of the
official train/test split and writes data/meta/doc_groups.csv.
"""
import argparse
import csv
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

import cv2
import numpy as np

cv2.setNumThreads(1)


def thumb(path):
    g = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/WACV2025-StainDoc/StainDoc")
    p.add_argument("--out", default="data/meta/doc_groups.csv")
    p.add_argument("--tol", type=float, default=4.0)
    a = p.parse_args()
    items = []
    for split in ("train", "test"):
        for fn in os.listdir(f"{a.raw}/{split}/target"):
            items.append((split, fn.rsplit(".", 1)[0]))
    items.sort(key=lambda x: (x[0], int(x[1])))
    shapes = {}
    with Pool(24) as pool:
        th = pool.map(thumb, [f"{a.raw}/{s}/target/{i}.jpg" for s, i in items], chunksize=16)
    for (s, i) in items:
        shapes[(s, i)] = cv2.imread(f"{a.raw}/{s}/target/{i}.jpg", cv2.IMREAD_REDUCED_GRAYSCALE_8).shape
    T = np.stack(th).reshape(len(items), -1)

    # union-find over pairs with same reduced shape and near-identical thumbnails
    parent = list(range(len(items)))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    by_shape = defaultdict(list)
    for k, it in enumerate(items):
        by_shape[shapes[it]].append(k)
    for idx in by_shape.values():
        idx = np.array(idx)
        X = T[idx]
        for j in range(len(idx)):
            d = np.abs(X[j + 1:] - X[j]).mean(1)
            for k in idx[j + 1:][d < a.tol]:
                ra, rb = find(idx[j]), find(k)
                if ra != rb:
                    parent[rb] = ra
    gid = {}
    rows = []
    for k, (s, i) in enumerate(items):
        r = find(k)
        gid.setdefault(r, len(gid))
        rows.append(dict(split=s, id=i, doc=gid[r]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "id", "doc"]); w.writeheader(); w.writerows(rows)

    docs = defaultdict(set)
    for r in rows:
        docs[r["doc"]].add(r["split"])
    sizes = Counter(r["doc"] for r in rows)
    cross = [d for d, ss in docs.items() if len(ss) > 1]
    n_test_cross = sum(1 for r in rows if r["split"] == "test" and r["doc"] in set(cross))
    print(f"{len(rows)} pairs -> {len(docs)} document groups")
    print("group size distribution:", sorted(Counter(sizes.values()).items())[:15])
    print(f"docs in both train and test: {len(cross)}; test pairs whose doc also in train: {n_test_cross}/558")


if __name__ == "__main__":
    main()
