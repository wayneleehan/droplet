# 用手機照片預測噴濺源 (X0, Y0, Z0) — 使用說明

本工具把「白色 A4 紙放在桌上、由上往下拍的照片」自動校正成模型訓練時用的頁面格式
（2100 × 2970 px、10 px/mm、直式），再用 Stage 3 Phase 3 的 15 個模型集成
（`runs/stage3/phase3_E561/s{0,1,2}/N561/k{0..4}`）預測噴濺源三維位置（單位 mm）。

## 1. 最簡單的用法

```bash
cd droplet   # repository root
.venv/bin/python scripts/predict_photos.py --input real_photos/ --out results/real_preds.csv
```

常用選項：

| 選項 | 說明 |
|---|---|
| `--tta` | 4 方向旋轉 TTA（編碼器運算量 ×4；15 模型集成後幾乎沒有增益，預設關閉） |
| `--save-rectified DIR` | 儲存校正後的頁面 PNG 與四邊形 QC 圖（`DIR/qc/*_quad.jpg`） |
| `--corners corners.json` | 手動指定角點或每張圖的旋轉（自動偵測失敗時使用，格式見第 4 節） |
| `--rotate {0,90,180,270}` | 套用到所有照片的方向修正（見第 3 節） |
| `--already-rectified` | 輸入已經是 2100×2970 的頁面圖（例如合成資料 PNG），跳過校正 |
| `--edge-mode real\|synthetic` | 紙張邊緣規則（預設 `real`，見第 6 節） |
| `--edge-margin-mm 3` | `real` 模式下，污漬外形距紙邊小於此值即捨棄 |
| `--no-flatten` | 關閉光照均勻化（預設開啟：把陰影/亮度梯度除掉，紙色調成合成資料的 (244,245,239)） |
| `--device cpu` | 沒有 GPU 時使用（非常慢） |
| `--n-models N` | 只用前 N 個模型（除錯/加速用，正式結果請用預設 15） |

模型一次只載入一個（每個約 1.5 GB GPU 記憶體），16 GB GPU 與其他程式共用也沒問題。
100 張照片、15 個模型、無 TTA 大約 15–20 分鐘（RTX 4080）。

只想校正、不預測：

```bash
.venv/bin/python scripts/photo_rectify.py real_photos/ --out cache/rectified
```

## 2. 資料夾格式

```
real_photos/
  scene_001.jpg        # 照片（jpg / png / tif / webp 皆可；會自動套用 EXIF 方向）
  scene_001.json       # 可選：真值 {"source_mm": [X0, Y0, Z0]}
  scene_002.jpg
  ...
```

若同名 `.json` 含 `source_mm`，CSV 會多出 `gt_X0, gt_Y0, gt_Z0, E_XY, dZ, absdZ, E_3D`，
並在最後印出平均/中位數誤差。

輸出：

- `results/real_preds.csv`：每張照片一列：`file, X0_mm, Y0_mm, Z0_mm, X0_sd, Y0_sd, Z0_sd`（15 個模型間的標準差，可當不確定度參考）、
  `n_detections`（偵測到並使用的液滴數）、`px_per_mm`（照片中紙張的實際解析度）、`warnings`、（有真值時）誤差欄位。
- `results/real_preds.json`：摘要與每張圖的角點、警告。
- `results/real_preds_qc/`：`*_quad.jpg`（照片上偵測到的紙張四邊形，紅邊 = 紙張上緣 y = 297 mm）與
  `*_pred.jpg`（校正後頁面：綠圈 = 使用的液滴與飛行方向箭頭，灰色叉 = 因靠近紙邊被捨棄，
  紅色十字 = 預測源 XY；源在紙外時畫成指向它的紅色箭頭；藍色 = 真值）。

座標系：原點在紙張左下角，x 向右、y 向上、z 垂直紙面向上，單位 mm；
`x_px = 10·x_mm`、`y_px = 2970 − 10·y_mm`（校正後頁面）。

## 3. 方向規則（很重要）

模型需要知道紙張哪一邊是 y = 297 mm（上緣）。規則：

1. **照片的上方 = 紙張上緣**（以手機/看圖軟體顯示的方向為準，EXIF 方向會先套用）。紙張在照片中應為直式。
2. 若紙張在照片中是**橫式**（長邊水平），程式假設**照片左側 = 紙張上緣**（相當於把照片順時針轉 90°），並發出 `orientation` 警告。
3. `--rotate R`：先把照片**順時針**旋轉 R 度再套用規則 1。例：照片上下顛倒 → `--rotate 180`；
   紙張上緣在照片右側 → `--rotate 270`；在左側 → `--rotate 90`（或不加，規則 2 會自動處理但會警告）。
4. 手動角點（`--corners`）會**直接定義方向**：依序為紙張的 TL、TR、BR、BL（TL = x=0, y=297 mm 那個角）。

**照片上下顛倒（180°）無法自動偵測**（紙上沒有方向線索），程式不會警告，預測會完全錯誤。
建議拍照前在紙張上緣角落用鉛筆寫個小「上」字或箭頭，並檢查 `*_quad.jpg` 的紅邊是否在正確位置。

## 4. 手動角點 / 每張旋轉（corners.json）

```json
{
  "scene_001.jpg": [[812, 403], [2950, 380], [3020, 3410], [760, 3440]],
  "scene_002.jpg": {"corners": [[...], [...], [...], [...]], "rotate": 0},
  "scene_003.jpg": {"rotate": 180}
}
```

- 角點為像素座標（x 向右、y 向下），以**套用 EXIF 後**（即看圖軟體顯示）的照片為準，順序 TL、TR、BR、BL（紙張的角，不是照片的角）。
- 手動角點會自動吸附到附近的紙邊（移動 < 2% 邊長時），否則照原值使用並警告。
- 只寫 `rotate` 則仍自動偵測角點，只改方向。

## 5. 警告代表什麼

| 警告 | 意義 / 建議 |
|---|---|
| `low resolution: … < 10 px/mm` | 照片中紙張解析度低於訓練時的 10 px/mm，會被放大；小衛星液滴與尾巴可能消失 → 靠近一點或用更高解析度拍攝（4000×3000 照片中 A4 大約只有 9–13 px/mm，紙張盡量填滿畫面） |
| `low confidence: quad aspect deviates …` | 偵測到的四邊形長寬比和 A4（297:210）差很多：可能抓錯物體、紙張被裁切/折到，或透視太強 |
| `low confidence: page covers only …%` | 紙張在照片中太小（< 15%） |
| `low confidence: page quad touches the photo border` | 紙張碰到照片邊界，可能沒有拍到整張 |
| `low confidence: page mask fills only …%` | 紙張區域不完整（遮擋、強烈陰影、與背景對比太低） |
| `low confidence: only n/4 page sides found` / `edges not straight` | 全解析度下找不到清楚、筆直的紙邊（紙張捲曲、模糊、背景太白） |
| `strong perspective` | 傾斜拍攝太多（對邊長度差 > 30%），請盡量垂直正上方拍 |
| `orientation: page lies landscape …` | 見第 3 節規則 2，請確認方向 |
| `no detections … fallback` | 某些模型沒偵測到液滴，輸出訓練集平均源位置，結果不可信 |

出現 `low confidence` 時請打開 `*_quad.jpg` 檢查四邊形，必要時用 `--corners` 手動指定。

## 6. 紙邊規則（--edge-mode）

合成資料的標註規則是「液滴中心距紙邊 ≤ 191.5 px（19 mm）即視為被截斷」，偵測器因此丟棄距邊 200 px 以內的所有偵測
（`synthetic` 模式）。真實照片沒有這個規則，所以預設 `real` 模式只丟棄**外形（W×L 橢圓 + 尾巴）距紙邊不到 3 mm**的污漬，
也就是真的碰到或被紙邊切到的液滴。

在合成 testB-100 上（不重新訓練）的代價：見 `results/photo_pipeline/summary.md`（「Edge-margin rule cost」）。
若要讓靠邊液滴真正發揮作用，需要用「真實規則」重新產生標註並重訓偵測器與 Set Transformer（說明見該報告）。
需要與 Stage 3 數字完全一致時用 `--edge-mode synthetic`。

## 7. 合成測試結果（testB-100，從未用於訓練）

見 `results/photo_pipeline/summary.md`：

- (a) `--already-rectified` + `--edge-mode synthetic` 在原始 PNG 上逐場景完全重現 Stage 3（2.80 mm 無 TTA / 2.81 mm TTA）。
- 紙邊規則代價（乾淨頁面，不重訓）：`real` 2.74 vs `synthetic` 2.80 mm（無 TTA，差 −0.06 [−0.50, +0.42]，不顯著）；
  TTA 2.90 vs 2.81（+0.09 [−0.32, +0.59]，不顯著）→ `real` 模式沒有明顯代價。
- (b) 合成「照片」（隨機背景、≤15° 傾斜、≤10° 旋轉、10–14 px/mm、亮度梯度/陰影、模糊、JPEG q85）走完整流程：
  100/100 成功，角點誤差平均 0.03 px（最差 0.34 px）；E_3D `real` 無 TTA 2.58 mm、`synthetic` 無 TTA 2.83 mm
  （與乾淨頁面差 −0.17 / +0.03 mm，皆不顯著）。
- 方向測試：直式、EXIF 旋轉、逆時針 90° 的照片自動正確；順時針 90° 與 180° 需加 `--rotate`。

## 8. 注意事項（請務必閱讀）

- **真實照片的準確度目前未知。** 模型只用合成渲染訓練；合成照片測試只驗證了「幾何校正 + 光照 + JPEG」這條管線，
  沒有驗證真實的墨水/血跡顏色與質感、紙張纖維、捲曲不平、鏡頭畸變、真實液滴物理是否與模擬器一致。
  在用於任何結論之前，必須先用已知源位置的真實噴濺實驗（附 `source_mm` 真值 JSON）測試。
- 紙張需平整、整張入鏡、背景顏色與白紙有對比（深色桌面最好）、正上方拍攝、避免手機/手的陰影落在液滴上。
- 預測的 Z0 誤差通常大於 XY；`Z0_sd`（模型間標準差）大時代表模型間意見不一，結果較不可靠。
- 源位置常在紙外（X0、Y0 可能為負或大於 210/297 mm），這是正常的。
