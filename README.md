# MCS 影像尺度研究

研究 MCS 影像尺度的變化，分成三個部分：

- **A. 模型比較**：用 PFI 上的 fiducial fibre，比較兩個「MCS 像素 → PFI mm」的修正模型
- **B. PSF 與仰角**：比較尺度跳動（2026-07-24 至 09-01 之間）前後的 PSF，以及尺度、影像位置隨仰角的變化
- **C. 只用 pixel**：不做任何轉換，直接由 fiducial 和 cobra 的 pixel 位置量尺度變化（需要先跑 A 的步驟 1）

影像、opdb 資料、輸出結果和簡報不在 git 裡（見 `.gitignore`），要另外取得或重跑產生。

## 重要事件

日期為夏威夷時間（HST）。影像檔頭是 UT（UT = HST + 10 小時）；本文其他地方的影像日期都是 UT。

| 事件 | 日期 (HST) | 說明 |
|---|---|---|
| **碰撞（drop）** | **2023-12-04** | MCS 碰撞事故 |
| 維修 | 2024-01-13 至 01-18 | 01-13 開始，01-18 完成 |
| **尺度跳動（scale change）** | **2026-07-24 04:38 至 08-31 17:50 之間** | mm per pixel 減少約 3000 ppm；這段期間 opdb 沒有影像，無法再縮小 |
| **尺度回復** | **2026-11-26 06:29 至 12-17 19:02 之間** | mm per pixel 增加約 3000 ppm，回到跳動前的值 |

本文的「跳動」指 2026 年 7 至 8 月這一次。碰撞前後（2023-07-28 至 12-21 之間）mm per pixel 也增加了約 3000 ppm。

影像共 75 張：50 張 FITS，加上沒有 FITS 的 25 張（碰撞前 12 張、尺度回復後 13 張）。後者的光點取自 opdb 的 `mcs_data`，
與 FITS 的 SPOTS 是同樣的數值（8 張重疊影像，差 < 0.0003 pixel）。分析只用 Canon 相機的影像。
尺度回復後的 13 張依 cobra 在 home、M2 在正常位置、間隔至少 1.5 小時挑選，不看尺度（見 `fetch_home_spots.py`）。

| 期間 | 影像數 |
|---|---|
| 碰撞前（2023-04-22 至 07-23，opdb 光點） | 12 |
| 碰撞後、維修前（2023-12-22 至 12-30） | 18 |
| 維修期間（2024-01-15、01-17） | 2 |
| 維修後、跳動前（2024-03-16 至 2026-07-24） | 27 |
| 跳動後（2026-09-01 至 10-31） | 3 |
| 尺度回復後（2026-12-18 至 12-20，opdb 光點） | 13 |

## A 的兩個模型

| | 參數 | 說明 |
|---|---|---|
| 模型 1 | x0, y0, theta, dscale, scale2, cx, cy | `updateTransform` 的 5 個參數，加上自由的影像中心 |
| 模型 2 | 模型 1 + e1, e2 | 加上 x/y 縮放差與 skew |

```
模型 1    scale = 1 + dscale + scale2 r^2
模型 2    x' = x'(模型 1) + e1/2 x + e2/2 y        e1 = scale_x - scale_y
          y' = y'(模型 1) + e2/2 x - e1/2 y        e2 = skew
```

e1、e2 是 x、y 的**線性**（一階）項，不是高階畸變。模型中唯一的高階項是 scale2（位移正比於 r^3）。

## 需要的檔案

```
MCSimage/Home_past/*.fits      輸入（A、B、C）：50 張影像
MCSimage/ThroughFocus/*.fits   輸入（B）：10 張不同焦距的影像
opdb/                          輸入（B）：從 opdb 匯出的 CSV
opdb/home_spots/              輸入（A、C）：25 張沒有 FITS 的影像的光點，由 fetch_home_spots.py 產生
mcs_local/                  從 summit 複製的座標轉換與匹配程式，不要修改演算法
  __init__.py               停用 extra_distortion2（見「畸變修正」）
  data/                     boresight.yaml、fiducial 位置、畸變係數
analyze_history.py          步驟 1；也提供模型與擬合函式
compare_models.py           步驟 2
frames.py                   被 import：列出並讀取 A、C 的影像（FITS 或 opdb 光點）
fetch_home_spots.py             A、C：從 opdb 取沒有 FITS 的影像的光點（只需一次）
match_fiducials.py          被 import：執行 summit 的匹配
scan_center.py              被 import：移動影像中心
diagnose_transform.py       被 import：scan_center.py 需要
compare_psf.py              B：從像素量 PSF
fetch_elevation.py          B：從 opdb 取 fiducial 光點（只需一次）
fit_elevation.py            B：每張影像各自擬合，求隨仰角的變化
plot_slides.py              B：畫圖
compare_pixels.py           C：直接由 pixel 位置量尺度變化
subtract_pixels.py          C：跳動前後各一張影像，pixel 位置直接相減
```

`match_fiducials.py`、`scan_center.py`、`diagnose_transform.py` 不必手動執行，但不能刪。

## 畸變修正：extra_distortion 與 extra_distortion2

summit 的 `mcs_pfi` 轉換最後有兩個修正，都在 `mcs_local/DistortionCoefficients.py`：

| | 內容 | 本研究 |
|---|---|---|
| `extra_distortion` | 隨仰角變化的影像位移與變形（2025-09 的 home 影像，量測不同仰角、旋轉角） | 使用 |
| `extra_distortion2` | 固定修正，使天頂的 fiducial 接近登錄位置（Run 31，2026-11 加入） | **絕對不使用** |

**`extra_distortion2` 絕對不能用**：它含有 `1/(1-0.00315)` 的縮放，會讓所有影像的尺度改變約 3000 ppm，
大小與要研究的尺度跳動相近，而且對跳動前後的影像都一樣套用。
`mcs_local/__init__.py` 在匯入時就把它換成不做任何事，所有程式都適用，不需要也沒有開關。

`extra_distortion` 是兩部分相加，在 telescope 座標上計算（旋轉到 PFI 之前）：

1. **變形**：x、y 各最高三次的多項式，乘上 `-(1 - cos za) / (1 - cos 60°)`；za = 90° - 仰角。天頂為 0，仰角 30° 時最大。
2. **整體平移**：za 的二次多項式。天頂時不是 0，而是 (+34, -8) um。

程式中另有一個斜率項，但乘上 0，沒有作用。在半徑 230 mm 內的大小：

| 仰角 | 平均位移 x, y [um] | 扣除平移後的變形 rms [um] | 其中的尺度變化 [ppm] |
|---|---|---|---|
| 90° | +34, -8 | 0 | 0 |
| 75° | 0, +198 | 3 | -3 |
| 60° | -32, +213 | 11 | -11 |
| 45° | -62, +37 | 25 | -23 |
| 30° | -90, -330 | 42 | -40 |

本研究的 home 影像仰角都約 90°，所以它只剩固定的平移，會被擬合的 x0、y0 吸收，不影響尺度。

## 環境

Python 3.14.7，numpy 2.5.5、scipy 1.18.1、pandas 3.1.2、matplotlib 3.11.2、astropy 8.0.3，另需 PyYAML。
除了 `fetch_elevation.py` 和 `fetch_home_spots.py`，不需要網路或資料庫。

## A. 重複模型比較

在專案根目錄執行，順序不能對調：

```bash
# 0. 重跑會覆蓋舊結果，先備份
cp -R output output_backup

# 沒有 opdb/home_spots/ 時才需要：由 opdb 取光點（唯讀，經由 ssh）
python fetch_home_spots.py

# 1. 匹配 fiducial、找影像中心、選出共同的 fiducial（約 100 秒）
python analyze_history.py

# 2. 擬合兩個模型、交叉驗證、畫圖（約 110 秒）
python compare_models.py

# 3. 與備份比較；沒有輸出就是完全相同
diff -r output_backup/model_compare output/model_compare
```

時間是在約 10 個核心同時運算下測得。套件版本或電腦不同時，數值末位和 PNG 可能略有差異。

### 步驟 1 做什麼

1. 用 summit 的三輪匹配程序，把光點對應到 fiducial。
2. 重複「匹配 → 擬合中心」，直到中心移動 < 0.1 pixel 且匹配不變。從三個起點各做一次，檢查是否收斂到同一處。
   若從 `boresight.yaml` 的中心匹配失敗，就依整個畫面的平移修正起點，再試一次（碰撞前 11 張和 PFSC10449200 需要）。
3. 排除 fiducial 93、94，取所有成功影像都有的 fiducial，共 61 個。

輸出在 `output/history/`，步驟 2 會讀取 `centers.csv`、`fiducials.csv`、`common_fiducials.txt`。
`failed.csv` 是匹配失敗的影像。

### 步驟 2 做什麼

1. 從光點重新匹配，用同樣的 61 個 fiducial 擬合兩個模型。
2. 交叉驗證：依方位角把 fiducial 分成三個 120 度扇區，每次留一區不用，以另外兩區擬合後預測它。
3. 與步驟 1 的結果核對，印在畫面上。

正常的畫面輸出：

- `not matched: PFSC11965800 PFSC12071800`：這兩張匹配失敗，其餘 73 張成功
- `largest difference from centers.csv`：都接近 0（約 1e-5 以下）
- `different spots: 0`

## 結果：output/model_compare/

隨日期變化的圖（A 的 1 至 3、C 的 1）都標出碰撞（虛線）和維修期間（灰色區塊）；日期在 `frames.py`。

| 檔案 | 內容 |
|---|---|
| `1_model1_scale.png` | 模型 1 的 dscale、scale2，以及 r = 208 mm 處的 scale |
| `2_error.png` | 上：擬合殘差；下：交叉驗證誤差 |
| `3_model2_parameters.png` | 兩個模型的 scale，以及 e1、e2 |
| `4_residuals.png` | 四張影像的殘差向量圖 |
| `results.csv` | 每張影像一列 |
| `residuals.csv` | 每張影像、每個 fiducial 一列的殘差 |

`results.csv` 的欄位，`m1_`、`m2_` 代表模型 1、2：

| 欄位 | 意義 |
|---|---|
| `r_mm` | sqrt(Σr^4 / Σr^2) = 208 mm，計算 `scale` 的半徑 |
| `m*_scale` | 1 + dscale + scale2 r_mm^2 |
| `m*_cx`, `m*_cy` | 影像中心 [pixel] |
| `m2_e1`, `m2_e2` | 無單位；乘 1e6 為 ppm |
| `m*_*_err` | 1 sigma；相鄰的 fiducial 合併計算，因為殘差相關 |
| `m*_rms_um` | 擬合殘差 [um] |
| `m*_unused_um` | 交叉驗證誤差 [um] |

### 75 張影像的結果

各期間的平均。scale 以 (scale - 1) 的 ppm 表示；「較好」是模型 2 的交叉驗證誤差小於模型 1 的影像數。

| 期間 | 張數 | scale 模型 1 | scale 模型 2 | 交叉驗證 模型 1 / 2 [um] | 模型 2 較好 | e1 [ppm] | e2 [ppm] |
|---|---|---|---|---|---|---|---|
| **碰撞前** | 12 | 3222 | 3222 | 52 / 50 | 8 | -106 | -9 |
| 碰撞後、維修前（不含 PFSC10449200） | 17 | 6203 | 6206 | 39 / 53 | 1 | -4 | -62 |
| 維修期間 | 2 | 6170 | 6171 | 50 / 68 | 0 | -33 | -22 |
| 維修後至 2024-06 | 5 | 6152 | 6152 | 38 / 52 | 0 | -40 | +13 |
| 2024-08 至 2025-07 | 10 | 6080 | 6079 | 73 / 56 | 9 | -188 | +45 |
| 2025-09 至 2026-07 | 10 | 6154 | 6153 | 44 / 48 | 4 | -82 | +26 |
| **跳動後** | 3 | 3066 | 3065 | 92 / 53 | 3 | -264 | +77 |
| **尺度回復後** | 13 | 6060 | 6061 | 58 / 57 | 3 | -143 | -10 |

- **碰撞前後**：+2982 ppm（模型 1）、+2983 ppm（模型 2）。
- **2026 年的跳動**（跳動後減去維修後至跳動前）：-3058（模型 1）、-3058 ppm（模型 2）。
- **尺度回復**（回復後減去跳動後）：+2994（模型 1）、+2996 ppm（模型 2）。比維修後至跳動前的平均（6124）低約 64 ppm。
- 跳動後的 scale 接近碰撞前，只低約 155 ppm；但影像中心沒有回到碰撞前的位置（(4452, 2887) 與 (4436, 2857) pixel）。
- **兩個模型的 scale 相同**：每張影像的差別都在 7 ppm 以內。
- **模型 2 不是一律較好**：72 張（不含 PFSC10449200）中有 28 張的交叉驗證誤差較小，主要在碰撞前、2024-08 至 2025-07 和跳動後。
- 2024-08 至 2025-07 大致就是左側 fiducial 偏移的時期（見「已知問題」），這時的 e1 至少有一部分是在吸收 fiducial 的偏移。
  跳動時 e1 的改變則有 C 的 cobra 支持。
- 維修前後 scale 只差約 -80 ppm，而且 C 的 cobra 看不到（差約 -20 ppm），所以主要是 fiducial 本身的移動。
  影像中心 cy 則在 2024-01-15 至 01-17 之間由 2871 移到 2844 pixel。
- PFSC10449200（2023-12-30）拍攝時 M2 歸零（檔頭 `M2-POS3` 是 0.02 mm，前後兩張約 4.1 mm），畫面移動 (-37, +71) pixel，
  scale 是 5932，比同期低約 270 ppm。這是當時的機構位置，不是相機的變化，所以不列入上表。
- `M2-POS3` 在 2026 年跳動前後是 4.77 與 4.79 mm，不能解釋跳動。
- PFSC10508100（2024-01-17，維修期間）的殘差約 55 um，是其他影像的兩倍，判讀時不要倚重。

## 判讀時注意

- 模型 2 多兩個參數，`rms_um` 一定不會比較大，不能單憑它判斷模型 2 較好。要看 `unused_um`，以及 e1、e2 相對於誤差的大小。
- 比較不同日期時用 `scale`，不要只看 `dscale`。dscale 是外推到 r = 0 的值，會和 scale2 互相補償。

## 換成其他影像

把 FITS 放進 `MCSimage/Home_past/`（或改 `fetch_home_spots.py` 的 `FRAMES`），重跑兩個步驟。共同的 fiducial 會重新選，數量可能改變，
所以**舊影像的數值也會跟著變**。`4_residuals.png` 顯示的影像由 `compare_models.py` 的 `SHOW` 指定。

## B. PSF 與仰角

在專案根目錄依序執行；後面的步驟會讀前面的結果：

```bash
python compare_psf.py       # 約 10 秒，輸出在 output/psf/
python fit_elevation.py     # 約 5 秒，輸出在 output/elevation/
python plot_slides.py       # 約 3 秒，十張圖在 output/slides/
```

`fit_elevation.py` 需要 `opdb/elevation_frames.csv` 和 `opdb/elevation_spots.csv.gz`。沒有時先執行 `fetch_elevation.py`：
它經由 ssh 唯讀查詢 opdb，需要連線權限，並需要先有 `opdb/mcs_exposure.csv` 和 `opdb/mcs_pfi_transformation.csv`
（opdb 中同名資料表的匯出檔）。

| 圖 | 內容 |
|---|---|
| `psf_shape.png` | 五個視場區域的平均 PSF，跳動前後 |
| `psf_flux_size.png` | 光點流量隨日期、PSF 大小隨溫度的變化 |
| `pixel_movement.png` | 跳動前後光點的 pixel 移動（需要先跑 C 的 `compare_pixels.py`） |
| `two_images.png` | 跳動前後各一張影像的 pixel 位置相減（需要先跑 C 的 `subtract_pixels.py`） |
| `history_model1.png`, `history_model2.png`, `history_pixels.png` | A、C 的時間圖（全部 75 張）的投影片版本 |
| `image_pairs.png` | 跨越碰撞、跳動、回復和對照的兩張影像相減，畫在同一張圖 |
| `elevation_scale.png` | 各仰角的尺度下降量，以及尺度隨仰角的變化 |
| `elevation_xy.png` | 影像中心位置隨仰角的變化 |

`output/elevation/` 的 scale 是影像尺度（ppm），正負號與圖和 `dscale`（mm per pixel）相反。

## 已知問題：不穩定的 fiducial

2024-08 至 2025-06 以及 2026-10-31，左側（x < -90 mm）的 fiducial 往 -x 偏，附近的 cobra 卻幾乎不動：

| 程度 | Fiducial ID | x 位移 [um] |
|---|---|---|
| 最嚴重 | 29、11、14、24、28 | -63 至 -79 |
| 嚴重 | 7、8、12、19、20、23、25 | -45 至 -56 |
| 中等 | 21、22、27、30 | -32 至 -39 |
| 較輕 | 15、16、17、18、26、31 | -22 至 -26 |

- 左側以外可疑的：72、91、49、95。
- 它們不是尺度跳動的原因：模型 1 去掉左側 21 個後，跳動是 -3006 ppm，全部 63 個是 -3057 ppm。
- 但偏移期的 fiducial 尺度平均偏低約 72 ppm，判讀幾十 ppm 的變化時要小心。
- 這些數字來自已刪除的 cobra 分析，程式在 git 的 commit `526b42e`（`compare_cobras.py`、`check_fiducials.py`）。

## C. 只用 pixel 位置量尺度變化

```bash
python compare_pixels.py    # 約 3 秒，輸出在 output/pixels/
```

以各光點在全部影像的 pixel 位置中位數為基準，對每張影像擬合「平移 + 旋轉 + 單一縮放」，fiducial 與 cobra 分開做。
不轉成 mm，也不用畸變模型。有些影像的相機轉了約 0.3 度，所以取中位數前先去掉平移和旋轉（不動縮放）；
`*_plain_ppm` 是直接取中位數的結果，跳動的差別不到 5 ppm。

| 檔案 | 內容 |
|---|---|
| `1_scale_pixels.png` | 影像大小的變化隨日期 |
| `2_movement_pixels.png` | 跳動前後每個光點的移動，以及向外移動量與距離的關係 |
| `results.csv`, `spots.csv` | 每張影像、每個光點的數值 |

- 正值代表影像在偵測器上變大，也就是 mm per pixel 變小，**正負號與 A 相反**。
- 0 是碰撞後至跳動前 47 張的平均：

| | fiducial [ppm] | cobra [ppm] |
|---|---|---|
| 碰撞前（12 張） | +2783 | +2786 |
| 跳動後（3 張） | +2942 | +2852 |
| 尺度回復後（13 張） | +96 | +33 |

- 也就是碰撞前後影像縮小約 2800 ppm，2026 年跳動時放大約 2900 ppm，12 月回復時又縮小約 2800 ppm。
- PFSC10449200（M2 歸零，見 A）的 cobra 是 +270 ppm；它包含在平均內，影響約 6 ppm。
- 維修前後沒有明顯的尺度變化：cobra 的平均由 +7（不含 PFSC10449200）變為 -15 ppm。
- 數值比 A 小約 5%，因為鏡頭畸變是固定的。
- 簡報用的圖由 `plot_slides.py` 產生。

### 只用兩張影像直接相減

最直接的證據：跳動前後各選一張，同一個光點的 pixel 位置直接相減，不扣除平移、旋轉或縮放。

```bash
python subtract_pixels.py   # 約 3 秒，需要先跑 A 的步驟 1
```

選的是跳動前最後一張（2026-07-24，PFSC14774400）和跳動後第一張（2026-09-01，PFSC14830100），
仰角都是 89.95°，主鏡溫度 7.1 與 6.7 °C。對照組是跳動前的兩張（2026-07-08 與 07-24）。
若只有尺度改變，dx 對 x、dy 對 y 都是直線，斜率就是尺度變化；平移只會讓直線上下移動。

| | dx 對 x 的斜率 [ppm] | dy 對 y 的斜率 [ppm] | 尺度變化 [ppm] |
|---|---|---|---|
| 跨越跳動 | +2824 | +2981 | +2902 ± 9 |
| 對照：都在跳動前 | -49 | -46 | -47 ± 3 |
| 跨越碰撞（2023-07-23 與 12-22） | -2720 | -2821 | -2770 ± 7 |
| 跨越尺度回復（2026-10-31 與 12-18） | -2787 | -2890 | -2839 ± 10 |

- x、y 的斜率差為 -157 ppm，與 A 中 e1 同時改變約 -150 ppm 一致（pixel 的 x 軸對應 PFI 的 y 軸，
  而這裡是影像大小、A 是 mm per pixel，兩次變號抵消）。
- `3_two_images.png` 是圖，`two_images.csv` 是每個光點的相減結果，`two_images_fit.csv` 是斜率。
- 配對後位置偏離 4 sigma 以上的光點（移動過的 cobra）不參加擬合，跨越跳動的只有 3 個。
