"""Final consolidated progress figure: test-100 E_3D (hybrid) for Stage 1 / Stage 2 / Stage 2c / Stage 2d,
Phase 2 & 3, single (per-scene 5-model-average error) vs 5-model ensemble, no-TTA vs TTA.
Bootstrap 95 % CI (10 000 resamples over the 100 test scenes, seed 0, percentile).
Read-only on results/; writes qc/final/progress.png and qc/final/progress_values.csv.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "qc" / "final"
OUT.mkdir(parents=True, exist_ok=True)

test_ids = json.load(open(ROOT / "data/meta/new10k_split.json"))["test"]
test_ids = sorted(int(i) for i in test_ids)
assert len(test_ids) == 100

rows = {}  # (stage, phase, tta, kind) -> Series(E_3D indexed by scene_index)
gt = {}    # stage -> DataFrame gt per scene (for join check)

# Stage 1: scene_index in the new batch
s1s = pd.read_csv(R / "stage1_external/per_scene_single.csv")
s1e = pd.read_csv(R / "stage1_external/per_scene_ensemble.csv")
for ph in (2, 3):
    for tta in (False, True):
        cfg = f"P{ph}_hybrid" + ("_tta" if tta else "")
        d = s1s[(s1s.config == cfg) & s1s.scene_index.isin(test_ids)]
        rows[("Stage 1", ph, tta, "single")] = d.groupby("scene_index").E_3D.mean()
        assert d.groupby("scene_index").size().eq(5).all()
        e = s1e[(s1e.config == cfg) & (s1e.ens == "mean") & s1e.scene_index.isin(test_ids)]
        rows[("Stage 1", ph, tta, "ens")] = e.set_index("scene_index").E_3D
        gt["Stage 1"] = e.set_index("scene_index")[["gt_x", "gt_y", "gt_z"]]

# Stage 2 / 2c: id = "new:<scene_index>", N = 286, test set
for stage, d_ in (("Stage 2", "stage2_retrain"), ("Stage 2c", "stage2c_encoder")):
    for ph in (2, 3):
        for kind, f in (("single", "single"), ("ens", "ensemble")):
            df = pd.read_csv(R / d_ / f"phase{ph}_per_scene_{f}.csv")
            df = df[(df["set"] == "test") & (df.N == 286) & (df.xy_mode == "hybrid")]
            assert df.id.str.startswith("new:").all()
            df = df.assign(scene_index=df.id.str[4:].astype(int))
            for tta in (False, True):
                d = df[df.tta == tta]
                if kind == "single":
                    assert d.groupby("scene_index").size().eq(5).all()
                    rows[(stage, ph, tta, kind)] = d.groupby("scene_index").E_3D.mean()
                else:
                    rows[(stage, ph, tta, kind)] = d.set_index("scene_index").E_3D
                    g = d.set_index("scene_index")[["gt_x", "gt_y", "gt_z"]]
                    dev = (g.sort_index() - gt["Stage 1"].sort_index()).abs().to_numpy().max()
                    assert dev < 1e-4, (stage, ph, dev)  # join by scene id verified via GT

# Stage 2d (results/stage2d): Phase 3 = all multi-seed models (single = per-scene mean over the models, ens = mean of
# their predictions); Phase 2 = Task A winner retrained at N = 286 (only if a winner was adopted).
D2 = R / "stage2d"
if (D2 / "phase3_per_scene_single.csv").exists():
    dec = json.load(open(D2 / "decisions.json")) if (D2 / "decisions.json").exists() else {}
    sd = pd.read_csv(D2 / "phase3_per_scene_single.csv")
    sd = sd[sd["set"] == "test"].assign(scene_index=lambda d: d.id.str[4:].astype(int))
    for tta in (False, True):
        d = sd[sd.tta == tta]
        rows[("Stage 2d", 3, tta, "single")] = d.groupby("scene_index").E_3D.mean()
        e = pd.read_csv(D2 / f"phase3_per_scene_ensemble{'_tta' if tta else ''}.csv")
        e = e.assign(scene_index=e.id.str[4:].astype(int)).set_index("scene_index")
        assert (e[["gt_x", "gt_y", "gt_z"]].sort_index() - gt["Stage 1"].sort_index()).abs().to_numpy().max() < 1e-4
        rows[("Stage 2d", 3, tta, "ens")] = e.E_3D
    if dec.get("taskA_winner"):
        for kind, f in (("single", "single"), ("ens", "ensemble")):
            df = pd.read_csv(D2 / f"phase2_per_scene_{f}.csv")
            df = df[(df.cand == dec["taskA_winner"]) & (df["set"] == "test") & (df.N == 286) & (df.xy_mode == "hybrid")]
            df = df.assign(scene_index=df.id.str[4:].astype(int))
            for tta in (False, True):
                d = df[df.tta == tta]
                rows[("Stage 2d", 2, tta, kind)] = (d.groupby("scene_index").E_3D.mean() if kind == "single"
                                                    else d.set_index("scene_index").E_3D)

for k, v in rows.items():
    assert sorted(v.index.tolist()) == test_ids, k

rng = np.random.default_rng(0)
B = 10_000
idx = rng.integers(0, 100, size=(B, 100))
recs = []
for (stage, ph, tta, kind), v in rows.items():
    x = v.loc[test_ids].to_numpy()
    bs = x[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    recs.append(dict(stage=stage, phase=ph, tta=tta, kind=kind, mean=x.mean(),
                     median=np.median(x), lo=lo, hi=hi))
tab = pd.DataFrame(recs)
tab.to_csv(OUT / "progress_values.csv", index=False, float_format="%.4f")
print(tab.round(2).to_string(index=False))

# paired best-vs-others (ens TTA Stage 2c P3 vs Stage 1 P3 ens TTA) for the report
BEST = ("Stage 2d", 3, True, "ens") if ("Stage 2d", 3, True, "ens") in rows else ("Stage 2c", 3, True, "ens")
best = rows[BEST].loc[test_ids].to_numpy()
for key in [("Stage 1", 3, True, "ens"), ("Stage 2", 3, True, "ens"), ("Stage 2c", 3, True, "ens"), ("Stage 2c", 3, False, "ens"),
            ("Stage 2c", 3, True, "single")]:
    if key == BEST:
        continue
    o = rows[key].loc[test_ids].to_numpy()
    dlt = (best - o)[idx].mean(axis=1)
    print("best -", key, f"{(best - o).mean():+.2f} [{np.percentile(dlt, 2.5):+.2f}, {np.percentile(dlt, 97.5):+.2f}]")

# ---------------- figure ----------------
COL = {"Stage 1": "#2a78d6", "Stage 2": "#eb6834", "Stage 2c": "#1baf7a", "Stage 2d": "#7a4fc9"}
LAB = {"Stage 1": "Stage 1 (77 old scenes/fold)", "Stage 2": "Stage 2 (ST retrain, 286 scenes)",
       "Stage 2c": "Stage 2c (+ encoder retrain, 286)", "Stage 2d": "Stage 2d (P2: bagged STs; P3: 3 seeds x 5 k)"}
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
groups = [(2, False), (2, True), (3, False), (3, True)]
glab = ["Phase 2\nno TTA", "Phase 2\n4-rot TTA", "Phase 3\nno TTA", "Phase 3\n4-rot TTA"]
stages = [st for st in ["Stage 1", "Stage 2", "Stage 2c", "Stage 2d"] if (tab.stage == st).any()]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True, facecolor=SURF)
w = 0.78 / len(stages)
for ax, kind, title in zip(axes, ("single", "ens"),
                           ("Single model (per-scene mean over the models; Stage 2d P3: 15)", "Ensemble (mean of predictions; 5 models, Stage 2d P3: 15)")):
    ax.set_facecolor(SURF)
    for gi, (ph, tta) in enumerate(groups):
        for si, st in enumerate(stages):
            r = tab[(tab.stage == st) & (tab.phase == ph) & (tab.tta == tta) & (tab.kind == kind)]
            if r.empty:
                continue
            r = r.iloc[0]
            xpos = gi + (si - (len(stages) - 1) / 2) * (w + 0.02)
            ax.bar(xpos, r["mean"], width=w, color=COL[st], edgecolor=SURF, linewidth=1,
                   label=LAB[st] if gi == 0 else None, zorder=2)
            ax.errorbar(xpos, r["mean"], yerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
            ax.text(xpos, r.hi + 0.08, f"{r['mean']:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(glab)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.yaxis.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axhline(3.20 if kind == "single" else 3.11, color=MUTED, linestyle="--", linewidth=1.2, zorder=1,
               label=None)
axes[0].set_ylabel("E_3D on locked test-100 (mm)")
axes[0].set_ylim(0, 7.6)
best_r = tab[(tab.stage == BEST[0]) & (tab.phase == 3) & tab.tta & (tab.kind == "ens")].iloc[0]
bx = 3 + (stages.index(BEST[0]) - (len(stages) - 1) / 2) * (w + 0.02)
axes[1].annotate(f"best: {best_r['mean']:.2f}", xy=(bx, best_r.hi + 0.45), xytext=(bx, 6.3),
                 ha="center", fontsize=9, color=INK, arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(stages), frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=9)
fig.suptitle("Hybrid (IRLS XY + ST Z), zero GT at test time; same 100 test scenes in every bar; whiskers = 95 % bootstrap CI of the mean.\n"
             "Dashed line = 0B-3 clean-oracle floor (exact GT drop metadata): single 3.20 / ensemble 3.11 mm",
             y=0.93, fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.savefig(OUT / "progress.png", dpi=150, facecolor=SURF)
print("wrote", OUT / "progress.png")
