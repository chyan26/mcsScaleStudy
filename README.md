# MCS 影像尺度研究

研究 MCS 影像尺度的變化，分成五個部分：

- **A. 模型比較**：用 PFI 上的 fiducial fibre，比較兩個「MCS 像素 → PFI mm」的修正模型
- **B. PSF 與仰角**：比較尺度跳動（2026-07-24 至 09-01 之間）前後的 PSF，以及尺度、影像位置隨仰角的變化
- **C. Cobra 比較**：用約 2390 個 cobra 的 home position 求尺度變化，並與 A 的 fiducial 結果比較（需要先跑 A）
- **D. Cobra home position**：只用 fiducial 轉成 mm，看每個 cobra 的 home position 變化（需要先跑 A）
- **E. 只用 pixel**：不做任何轉換，直接由 fiducial 和 cobra 的 pixel 位置量尺度變化（需要先跑 A 的步驟 1）

影像、opdb 資料、輸出結果和簡報不在 git 裡（見 `.gitignore`），要另外取得或重跑產生。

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
MCSimage/Home_past/*.fits      輸入（A、B、C）：30 張影像
MCSimage/ThroughFocus/*.fits   輸入（B）：10 張不同焦距的影像
opdb/                          輸入（B）：從 opdb 匯出的 CSV
mcs_local/                  從 summit 複製的座標轉換與匹配程式，不要修改演算法
  __init__.py               停用 extra_distortion2（見「畸變修正」）
  data/                     boresight.yaml、fiducial 位置、畸變係數
analyze_history.py          步驟 1；也提供模型與擬合函式
compare_models.py           步驟 2
match_fiducials.py          被 import：讀 FITS、執行 summit 的匹配
scan_center.py              被 import：移動影像中心
diagnose_transform.py       被 import：scan_center.py 需要
compare_psf.py              B：從像素量 PSF
fetch_elevation.py          B：從 opdb 取 fiducial 光點（只需一次）
fit_elevation.py            B：每張影像各自擬合，求隨仰角的變化
plot_slides.py              B：畫圖
compare_cobras.py           C：用 cobra home position 求尺度變化；也提供函式給 D
cobra_home.py               D：每個 cobra 的 home position 變化
compare_pixels.py           E：直接由 pixel 位置量尺度變化
check_fiducials.py          C：找出不穩定的 fiducial，並檢查它們對尺度的影響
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
除了 `fetch_elevation.py`，不需要網路或資料庫。

## A. 重複模型比較

在專案根目錄執行，順序不能對調：

```bash
# 0. 重跑會覆蓋舊結果，先備份
cp -R output output_backup

# 1. 匹配 fiducial、找影像中心、選出共同的 fiducial（約 45 秒）
python analyze_history.py

# 2. 擬合兩個模型、交叉驗證、畫圖（約 50 秒）
python compare_models.py

# 3. 與備份比較；沒有輸出就是完全相同
diff -r output_backup/model_compare output/model_compare
```

時間是在約 10 個核心同時運算下測得。套件版本或電腦不同時，數值末位和 PNG 可能略有差異。

### 步驟 1 做什麼

1. 用 summit 的三輪匹配程序，把光點對應到 fiducial。
2. 重複「匹配 → 擬合中心」，直到中心移動 < 0.1 pixel 且匹配不變。從三個起點各做一次，檢查是否收斂到同一處。
3. 排除 fiducial 93、94，取所有成功影像都有的 fiducial，共 63 個。

輸出在 `output/history/`，步驟 2 會讀取 `centers.csv`、`fiducials.csv`、`common_fiducials.txt`。
`failed.csv` 是匹配失敗的影像。

### 步驟 2 做什麼

1. 從 FITS 重新匹配，用同樣的 63 個 fiducial 擬合兩個模型。
2. 交叉驗證：依方位角把 fiducial 分成三個 120 度扇區，每次留一區不用，以另外兩區擬合後預測它。
3. 與步驟 1 的結果核對，印在畫面上。

正常的畫面輸出：

- `not matched: PFSC11965800 PFSC12071800`：這兩張原本就匹配失敗，其餘 28 張成功
- `largest difference from centers.csv`：都接近 0（約 1e-5 以下）
- `different spots: 0`

## 結果：output/model_compare/

| 檔案 | 內容 |
|---|---|
| `1_model1_scale.png` | 模型 1 的 dscale、scale2，以及 r = 207 mm 處的 scale |
| `2_error.png` | 上：擬合殘差；下：交叉驗證誤差 |
| `3_model2_parameters.png` | 兩個模型的 scale，以及 e1、e2 |
| `4_residuals.png` | 四張影像的殘差向量圖 |
| `results.csv` | 每張影像一列 |
| `residuals.csv` | 每張影像、每個 fiducial 一列的殘差 |

`results.csv` 的欄位，`m1_`、`m2_` 代表模型 1、2：

| 欄位 | 意義 |
|---|---|
| `r_mm` | sqrt(Σr^4 / Σr^2) = 207 mm，計算 `scale` 的半徑 |
| `m*_scale` | 1 + dscale + scale2 r_mm^2 |
| `m*_cx`, `m*_cy` | 影像中心 [pixel] |
| `m2_e1`, `m2_e2` | 無單位；乘 1e6 為 ppm |
| `m*_*_err` | 1 sigma；相鄰的 fiducial 合併計算，因為殘差相關 |
| `m*_rms_um` | 擬合殘差 [um] |
| `m*_unused_um` | 交叉驗證誤差 [um] |

## 判讀時注意

- 模型 2 多兩個參數，`rms_um` 一定不會比較大，不能單憑它判斷模型 2 較好。要看 `unused_um`，以及 e1、e2 相對於誤差的大小。
- 比較不同日期時用 `scale`，不要只看 `dscale`。dscale 是外推到 r = 0 的值，會和 scale2 互相補償。

## 換成其他影像

把 FITS 放進 `MCSimage/Home_past/`，重跑兩個步驟。共同的 fiducial 會重新選，數量可能改變，
所以**舊影像的數值也會跟著變**。`4_residuals.png` 顯示的影像由 `compare_models.py` 的 `SHOW` 指定。

## B. PSF 與仰角

在專案根目錄依序執行；後面的步驟會讀前面的結果：

```bash
python compare_psf.py       # 約 10 秒，輸出在 output/psf/
python fit_elevation.py     # 約 5 秒，輸出在 output/elevation/
python plot_slides.py       # 約 3 秒，五張圖在 output/slides/
```

`fit_elevation.py` 需要 `opdb/elevation_frames.csv` 和 `opdb/elevation_spots.csv.gz`。沒有時先執行 `fetch_elevation.py`：
它經由 ssh 唯讀查詢 opdb，需要連線權限，並需要先有 `opdb/mcs_exposure.csv` 和 `opdb/mcs_pfi_transformation.csv`
（opdb 中同名資料表的匯出檔）。

| 圖 | 內容 |
|---|---|
| `psf_shape.png` | 五個視場區域的平均 PSF，跳動前後 |
| `psf_flux_size.png` | 光點流量隨日期、PSF 大小隨溫度的變化 |
| `pixel_movement.png` | 跳動前後光點的 pixel 移動（需要先跑 E 的 `compare_pixels.py`） |
| `elevation_scale.png` | 各仰角的尺度下降量，以及尺度隨仰角的變化 |
| `elevation_xy.png` | 影像中心位置隨仰角的變化 |

`output/elevation/` 的 scale 是影像尺度（ppm），正負號與圖和 `dscale`（mm per pixel）相反。

## C. 用 cobra home position 比較尺度

需要 A 的 `output/history/` 和 `output/model_compare/`：

```bash
python compare_cobras.py    # 約 65 秒，輸出在 output/cobras/
```

1. 用 A 的模型 1 把各影像的光點轉到 PFI，去掉 fiducial 附近 1 mm 內的光點，取各光點位置的中位數作為 home position。
2. 以 home position 代替 fiducial 位置，對每張影像擬合同樣的模型 1、2；再用擬合結果重算 home position，重複兩次。
3. 用 cobra 的擬合轉換 fiducial，檢查 fiducial 是否相對於 cobra 移動。

A 匹配失敗的兩張影像（PFSC11965800、PFSC12071800）會先粗略搜尋平移和旋轉，因此也有 cobra 的結果。

| 檔案 | 內容 |
|---|---|
| `1_scale.png` | fiducial 與 cobra 的尺度變化 |
| `2_e1_e2.png` | fiducial 與 cobra 的 e1、e2 變化 |
| `3_jump_residual.png` | 跳動前後的 cobra 位置差，扣除模型 1 或模型 2 之後 |
| `4_fiducial_shift.png` | fiducial 相對於 cobra 的位移 |
| `5_home_repeatability.png` | 各 cobra home position 的重複性 |
| `results.csv` | 每張影像一列；`m1_`、`m2_` 是 cobra 的擬合，`fid_*_ppm`、`cob_*_ppm` 是相對於跳動前平均的變化 |
| `cobras.csv` | 每個 cobra 的 home position、出現的影像數、偏離的中位數與最大值 |
| `fiducial_shift.csv` | 每張影像中，左側（x < -90 mm）與其他 fiducial、左側附近 cobra 往 -x 的平均位移 [um] |

### 結果（30 張影像）

- 跳動的尺度變化：fiducial 為 -3057 ppm，cobra 為 -3019 ppm。e1 同時改變約 -150 ppm，兩者一致。
- 2024-08 至 2025-06 以及 2026-10-31，左側 22 個 fiducial 往 -x 偏約 30 至 48 um，而附近的 cobra 移動不到 3 um。
  這些影像的 fiducial 尺度因此有偏差，最多約 100 ppm。

### 不穩定的 fiducial

需要先跑 A 和 `compare_cobras.py`：

```bash
python check_fiducials.py   # 約 5 秒，輸出在 output/fiducials/
```

`stability.csv` 每個 fiducial 一列，`shifts.csv` 是每張影像的位移，`scale.csv` 是排除不同 fiducial 後的尺度變化。
排除哪些 fiducial 由腳本中的 `UNSTABLE`、`SUSPECT` 指定。

下表是上述偏移期（2024-08 至 2025-06 的 9 張，加上 2026-10-31）與其他影像的平均 x 位置差，
以 cobra 擬合轉換，並扣除其他 41 個 fiducial 的共同位移：

| 程度 | Fiducial ID | x 位移 [um] |
|---|---|---|
| 最嚴重 | 29、11、14、24、28 | -63 至 -79 |
| 嚴重 | 7、8、12、19、20、23、25 | -45 至 -56 |
| 中等 | 21、22、27、30 | -32 至 -39 |
| 較輕 | 15、16、17、18、26、31 | -22 至 -26 |

- 11 有一張影像沒有匹配到，所以不在 63 個共同 fiducial 內。96 在左側的 22 個之中，但只差約 -6 um。
- 左側以外可疑的：72（變化時間不同）、91 和 49（同時期往 +x，約 +32、+26 um）、95（rms 約 25 um，只匹配到 24 張）。
- 每個日期只有一張影像，原因還不清楚。

它們不是尺度跳動的原因。用模型 1 排除後重新擬合，跳動幾乎不變：

| 使用的點 | 跳動 [ppm] | 偏移期（2024-08 至 2025-06）相對於 cobra 的尺度偏差 [ppm] |
|---|---|---|
| 63 個 fiducial | -3057 | -72 |
| 去掉左側 21 個 | -3006 | +3 |
| cobra | -3019 | 0 |

2026-10-31 的 fiducial 尺度比 9 月又低約 70 ppm，但 cobra 沒有，所以很可能是左側 fiducial 偏移造成的。
追蹤幾十 ppm 的長期變化時，應以 cobra 為主。

### 判讀時注意

- home position 取自這些影像本身，所以只有**變化**有意義；絕對尺度仍要靠 fiducial。
- PFI 整體的均勻脹縮和 MCS 尺度變化無法區分。
- 誤差只包含擬合誤差。每個日期只有一張影像，幾十 ppm 的變化不一定是長期趨勢。
- 加入新影像後 home position 會重算，舊影像的數值也會略有改變。

## D. 每個 cobra 的 home position 變化（只用 fiducial 轉換）

C 用 cobra 自己擬合，會吸收共同的位移。這裡只用 A 的 fiducial 擬合把光點轉成 mm，不對 cobra 做任何擬合：

```bash
python cobra_home.py        # 用模型 1；python cobra_home.py 2 用模型 2（會覆蓋結果）
```

home position 是各影像位置的中位數，變化 = 該影像的位置 - home position。只包含 fiducial 匹配成功的影像。
own 變化是再減去最近 20 個 cobra 的中位數，代表該 cobra 自己的移動。

| 檔案（`output/cobra_home/`） | 內容 |
|---|---|
| `1_change_maps.png` | 每張影像中，每個 cobra 的位移箭頭 |
| `2_change_with_time.png` | 全部 cobra 的 x、y、距離變化隨日期的分布 |
| `3_rms_map.png` | 每個 cobra 變化大小的分布圖 |
| `4_largest_changes.png` | own 變化最大的 12 個 cobra |
| `positions.csv.gz` | 每個 cobra、每張影像一列：位置 [mm] 與變化 [um] |
| `cobras.csv`, `images.csv` | 每個 cobra、每張影像的摘要 |

- 整片同方向的位移來自 fiducial 或整體座標，不代表每個 cobra 各自移動。
- `cobra` 是本腳本的流水號，不是 PFI 的 cobra ID；請用 mm 位置對照。
- 移動超過 1 mm 的 cobra 會配對不到。
- 編號中有 2 個光點不是 cobra，而是標為 bad 的 fiducial 32 (-55.1, 233.2) 和 61 (55.2, 231.9) mm。

## E. 只用 pixel 位置量尺度變化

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

- 正值代表影像在偵測器上變大，也就是 mm per pixel 變小，**正負號與 A、C 相反**。
- 跳動：fiducial +2914 ppm，cobra +2868 ppm。
- 數值比 A、C 小約 5%，因為鏡頭畸變是固定的：把 C 的模型反推回 pixel，預測也是 2868 ppm。
- 簡報用的圖由 `plot_slides.py` 產生。
