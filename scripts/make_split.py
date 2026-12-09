"""Train/val split: official StainDoc test = val, except pairs whose source document
also appears in official train (doc_groups.csv), which are moved to train so no
document is on both sides. Deterministic (no randomness).

Writes data/meta/split.csv: split (official folder), id, doc, set (train|val).
"""
import argparse

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", default="data/meta/doc_groups.csv")
    p.add_argument("--out", default="data/meta/split.csv")
    a = p.parse_args()
    d = pd.read_csv(a.groups)
    train_docs = set(d.loc[d.split == "train", "doc"])
    d["set"] = "train"
    d.loc[(d.split == "test") & ~d.doc.isin(train_docs), "set"] = "val"
    moved = d[(d.split == "test") & (d.set == "train")]

    assert not set(d.loc[d.set == "train", "doc"]) & set(d.loc[d.set == "val", "doc"])
    d.to_csv(a.out, index=False)
    print(f"moved test->train: {len(moved)} pairs from docs {sorted(moved.doc.unique())}")
    print(d.groupby("set").agg(pairs=("id", "size"), docs=("doc", "nunique")).to_string())
    print(f"val fraction: {(d.set == 'val').mean():.3f}; wrote {a.out}")


if __name__ == "__main__":
    main()
