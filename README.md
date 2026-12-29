# MCS 影像尺度：模型 1 與模型 2 的比較

用 PFI 上的 fiducial fibre，比較兩個「MCS 像素 → PFI mm」的修正模型。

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
MCSimage/Home_past/*.fits   輸入：30 張影像（用到 SPOTS 表和 header）
mcs_local/                  從 summit 複製的座標轉換與匹配程式，不要修改演算法
  data/                     boresight.yaml、fiducial 位置、畸變係數
analyze_history.py          步驟 1；也提供模型與擬合函式
compare_models.py           步驟 2
match_fiducials.py          被 import：讀 FITS、執行 summit 的匹配
scan_center.py              被 import：移動影像中心
diagnose_transform.py       被 import：scan_center.py 需要
```

最後三個檔案不必手動執行，但不能刪。

## 環境

Python 3.14.7，numpy 2.5.5、scipy 1.18.1、pandas 3.1.2、matplotlib 3.11.2、astropy 8.0.3，另需 PyYAML。
不需要網路或資料庫。

## 重複實驗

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
