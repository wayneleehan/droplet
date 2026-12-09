#!/usr/bin/env python
"""Stage 3 encoder data prep (= stage2c_common.prep generalised to the new 190 + dec 275 train-pool scenes).

Per candidate drop meta (train_micro_encoder._scene_drops), padded pages (train_micro_jitter_refine._prep_scene:
synthetic-paper fill, seed 5000 + si, negative anchors seed 7000 + si) for every non-old training scene of the
561 pool.  Old scenes reuse cache/step3b (pages, anchors, meta from cache/step3a/meta.csv) exactly as in Stage 2c.

Writes cache/stage3/{meta_all.csv, neg_anchors_all.csv, prep.json, pages_newdec_pad448.npy (~16 GB)}.
prep.json new_scene_rows maps sk (new 1000 + si, dec 2000 + si) -> row of the page cache; flat_rgb indexed by sk.

    .venv/bin/python scripts/stage3_prep.py
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage2_common as C  # noqa: E402
import stage3_common as S3  # noqa: E402

S3.install()
import stage2c_common as S  # noqa: E402


class RowWriter:
    def __init__(self, mm, row_of):
        self.mm, self.row_of = mm, row_of

    def __setitem__(self, si, v):
        self.mm[self.row_of[si]] = v


def main(threads=12):
    import cv2
    cv2.setNumThreads(2)
    import scene_augment as sa
    import train_micro_encoder as tme
    import train_micro_jitter_refine as trj
    t0 = time.time()
    tab = C.scene_table()
    pool = C.pool_ids(tab)
    metas, anc, flats = [], [], {}
    sks = [S3.sk_of(i) for i in pool if not i.startswith("old")]
    row_of = {sk: r for r, sk in enumerate(sks)}
    P = trj.P_PAD
    pages = np.lib.format.open_memmap(S.NEW_PAGES, mode="w+", dtype=np.uint8,
                                      shape=(len(sks), trj.IMG_H + 2 * P, trj.IMG_W + 2 * P, 3))
    for b in ("new", "dec"):
        sis = sorted(C.parse(i)[1] for i in pool if i.startswith(b))
        root = C.DS[b]
        tme.load_scene = lambda si, root=root: sa.load_scene(si, root=root)
        trj.load_scene = lambda si, root=root: sa.load_scene(si, root=root)
        with ThreadPoolExecutor(threads) as ex:
            rows = [r for rr in ex.map(tme._scene_drops, sis) for r in rr]
        m = pd.DataFrame(rows).sort_values(["scene_index", "drop_id"]).reset_index(drop=True)
        ci = pd.read_csv(root / "candidate_index.csv")
        ci = ci[ci.scene_index.isin(sis)].sort_values(["scene_index", "drop_id"])
        assert len(m) == len(ci) and (m[["scene_index", "drop_id"]].values == ci[["scene_index", "drop_id"]].values).all()
        m["crop_clipped_satellite"] = m.union_cheb > 224.0
        m["crop_clipped_main"] = m.main_cheb > 224.0
        m["batch"] = b
        metas.append(m)
        off = S3.SK_OFF[b]
        cand_uv = {si: g[["cu_page", "cv_page"]].values for si, g in m.groupby("scene_index")}
        for si in sis:
            cand_uv.setdefault(si, np.zeros((0, 2)))
        W = RowWriter(pages, {si: row_of[off + si] for si in sis})
        with ThreadPoolExecutor(threads) as ex:
            for si, flat, rr, _ in ex.map(lambda s: trj._prep_scene(s, W, cand_uv), sis):
                flats[off + si] = flat
                anc += [(t_, off + s_, u, v) for (t_, s_, u, v) in rr]
        print(f"{b}: {len(sis)} scenes, {len(m)} drops, {time.time() - t0:.0f}s", flush=True)
    pages.flush()
    mold = pd.read_csv(ROOT / "cache/step3a/meta.csv")
    mold["batch"] = "old"
    cols = [c for c in metas[0].columns if c in mold.columns]
    meta = pd.concat([mold[cols]] + [m[cols] for m in metas], ignore_index=True)
    meta["id"] = [C.sid(b, s) for b, s in zip(meta.batch, meta.scene_index)]
    meta["sk"] = [S3.sk_of(i) for i in meta.id]
    # sanity: old + new part identical to the Stage 2c meta
    m2c = pd.read_csv(ROOT / "cache/stage2c/meta_all.csv")
    q = meta[meta.batch != "dec"].reset_index(drop=True)
    assert len(q) == len(m2c) and (q.id.values == m2c.id.values).all()
    assert np.allclose(q[["cu_page", "cv_page"]].values, m2c[["cu_page", "cv_page"]].values)
    old_info = json.loads((ROOT / "cache/step3b/prep.json").read_text())
    aold = pd.read_csv(ROOT / "cache/step3b/neg_anchors.csv").rename(columns={"scene_index": "sk"})
    aall = pd.concat([aold[["type", "sk", "u", "v"]], pd.DataFrame(anc, columns=["type", "sk", "u", "v"])], ignore_index=True)
    flat_all = np.zeros((2400, 3))
    flat_all[:96] = np.asarray(old_info["flat_rgb"])
    for sk, f in flats.items():
        flat_all[sk] = f
    meta.to_csv(S.META_ALL, index=False)
    aall.to_csv(S.ANCH_ALL, index=False)
    info = dict(P=P, win=trj.WIN, crop=trj.CROP, new_scene_rows={str(k): v for k, v in row_of.items()},
                flat_rgb=flat_all.tolist(), n_drops=meta.batch.value_counts().to_dict(),
                n_anchors=aall.type.value_counts().to_dict(), prep_s=time.time() - t0)
    S.PREP_JSON.write_text(json.dumps(info))
    print(f"prep done {time.time() - t0:.0f}s: drops {info['n_drops']}, anchors {info['n_anchors']}, "
          f"pages {S.NEW_PAGES.stat().st_size / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
