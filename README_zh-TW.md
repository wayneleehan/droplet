# Droplet3D：由單張俯視影像估計噴濺液滴的三維源點（中文摘要）

[English README](README.md) · 作者：`Wei Han Lee` · 授權：TBD

<p align="center"><img src="assets/teaser.jpg" width="80%" alt="teaser"/></p>

## 簡介

本專案要從**一張由正上方拍攝的 A4 紙影像**，估計噴濺（類血跡）液滴的三維源點 **(X0, Y0, Z0)**。單位為 mm，源點大多在紙外，高度介於 100 到 300 mm。

直接用 CNN 從整張影像回歸源點，誤差停在約 **23–25 mm**。因此我們改用**物理結構化**的流程：

1. **ConvNeXt-T + FPN CenterNet** 液滴偵測器找出每一顆液滴。
2. **逐滴微物理編碼器**讀出飛行方向、撞擊角 α、寬、長與尾巴長度。
3. **可微分 Cauchy-IRLS 射線交會**估計 XY。
4. **Set Transformer** 估計 Z（XY 與 Z 合用的方式稱為 hybrid）。

訓練分兩階段：Phase 2 凍結感知模組，Phase 3 端到端微調。推論時集成 15 個模型（3 seeds × 5 folds），可選用 4 方向旋轉 TTA。

## 主要結果（合成資料，鎖定測試集，單位 mm）

| 模型 | 訓練場景 | test-100 E_3D | testB-100 E_3D |
|---|---|---|---|
| 樸素端到端回歸（5 模型） | 77/fold | 25.09 | — |
| Stage 2c Phase 3（5 模型 + TTA） | 286 | 2.99 | — |
| Stage 2d Phase 3（15 模型 + TTA） | 286 | 2.92 | 3.29 |
| **Stage 3 Phase 3（15 模型 + TTA，最終）** | **561** | **2.62** [2.20, 3.07] | **2.81** [2.37, 3.28] |

- **學習曲線**（兩個測試集合併，TTA）：3.26 → 2.95 → 2.74 mm（N = 286 / 424 / 561）。誤差仍在下降，但邊際效益遞減。
- 兩個測試集合併的最佳估計約為 **2.7 mm**，閱讀時請保留 ±0.3 mm 的誤差範圍。
- 誤差主要來自 Z。
- 詳見 `results/benchmark_final_consolidated.md` 與 `results/benchmark_stage3.md`。

## 限制（重要）

- **只用單一合成產生器的資料訓練與測試，真實照片的準確度尚未驗證。**
- 模擬手機照片的測試只驗證了「幾何校正 + 光照 + JPEG」這條流程，沒有驗證以下差異：
  - 真實墨水或血跡的顏色與質感
  - 紙張纖維與紙張捲曲
  - 鏡頭畸變
  - 真實液滴物理是否與模擬器一致
- 在用於任何結論之前，必須先用已知源點的真實噴濺實驗驗證。
- 照片上下顛倒（180°）無法自動偵測。

## 安裝與使用

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/predict_photos.py --input real_photos/ --out results/real_preds.csv
```

- 照片預測的完整說明見 [`docs/predict_photos.md`](docs/predict_photos.md)。
- 訓練與重現步驟見英文 README 的「Training and reproduction」一節。
- 模型權重尚未公開，資料集也不隨本 repo 發佈。
- 資料格式（`labels/*.json` 的 `source_mm`、2100×2970 px、10 px/mm、座標系）見英文 README 的「Data」一節。

## 座標系

- 原點在紙張左下角；x 向右、y 向上、z 垂直紙面向上，單位 mm。
- 像素換算：`x_px = 10·x_mm`、`y_px = 2970 − 10·y_mm`。
