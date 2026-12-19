# 目前結果總整理

2026-12-19 · Group 23 · Qwen2.5-VL-7B-Instruct

**一句話**：三種方法都沒有讓正確率穩定提升；它們修好一些題目，也弄錯差不多數量的其他題目。Qwen 答錯，大多是一開始就把圖看錯（perception），不是後面推錯。

---

## 1. 做了什麼

- **Model**：Qwen2.5-VL-7B-Instruct，greedy decoding。四種方法用同一個 prompt、同樣的長度上限。
- **Dataset**：每個抽 300 題，固定 seed，分層抽樣。
  - VisualPuzzles：視覺推理謎題。
  - Do-You-See-Me：純視覺感知。
  - MathVision testmini：需要看圖的數學題。
- **方法**：baseline，加上三種推論時的 intervention。三種方法的超參數都是論文在 LLaVA 上的預設值，沒有針對 Qwen 調整。
  - **PAI**：放大對圖片的 attention。
  - **VCD**：用加了雜訊的圖做 contrastive decoding。
  - **VTI**：在 hidden state 加上一個「更忠於圖片」的方向。
- **錯誤分類**：用 AI 讀每一題錯題的推理過程，判斷**最早、而且決定了結果的那個錯誤**屬於哪一類（slides 上的六類）。另外有兩位組員人工標註 50 題，用來檢查 AI 判得準不準。

## 2. 正確率

| 方法 | VisualPuzzles | Do-You-See-Me | MathVision |
|---|---|---|---|
| baseline | 30.0% | 39.7% | 23.3% |
| PAI | **34.7%** (+14 題, p=0.18) | 33.7% (−18, p=0.05) | 22.7% (−2, p=0.91) |
| VCD | 32.7% (+8, p=0.49) | 36.7% (−9, p=0.30) | **27.0%** (+11, p=0.21) |
| VTI | 25.0% (−15, p=0.14) | 32.7% (**−21, p=0.03**) | 20.0% (−10, p=0.30) |
| 全猜最常見的答案 | 25.2% | 46.0% | 17.1% |

括號裡是跟 baseline 比的淨變化題數，p 值用 McNemar 檢定，沒有做多重比較校正。

- **沒有一個方法在三個 dataset 都進步。** 唯一 p<0.05 的是 VTI 在 Do-You-See-Me 上**退步**。
- VTI 三個 dataset 都退步，而且回答被截斷的比例幾乎加倍（約 5% → 9%）。
- 在 Do-You-See-Me 上，所有方法都**低於全猜最常見答案的 46%**，代表 model 在這個 benchmark 上本來就很弱。

## 3. 錯誤分類：判題 AI 準不準

兩位組員各自標註同樣的 50 題錯題，再跟兩個判題 AI 比對。

| 比較 | 一樣的比例 | kappa |
|---|---|---|
| 標註者 A vs 標註者 B | 90% | 0.68 |
| Claude Opus 5.5 vs A / B | 90% / 98% | 0.66 / 0.93 |
| Gemini Decision 2 vs A / B | 88% / 92% | 0.52 / 0.68 |

- 兩位標註者判得一樣的 45 題中，Claude 判對 45 題，Gemini Decision 判對 43 題。
- **Decision 的偏差**：圖看對、後面推錯的題目，它有時判成 perception。所以下面表格的 reasoning 數字可能**偏低**。
- 考量費用：Claude 跑全部約要 23 美元，Decision 免費。所以全部 2,345 題錯題用 **Gemini Decision** 分類。
- Gemini 4 Hydrogen 的免費額度每天只有 20 次，所以沒有使用。

試跑的詳細內容在 [pilot_judges_50.md](pilot_judges_50.md)。

## 4. 錯誤分類：全部錯題（Gemini Decision）

### 各方法的錯誤類型

只列出有出現的類別；memory_access 在所有方法和 dataset 都是 0。cut_off 是回答被截斷、沒有給答案的題目，這一類不送 AI 判斷。

| Dataset | 方法 | perception | reasoning | integration | evidence_util. | other | cut_off |
|---|---|---|---|---|---|---|---|
| VisualPuzzles | baseline | 179 | 21 | 1 | 0 | 0 | 9 |
| | PAI | 166 | 18 | 0 | 0 | 1 | 11 |
| | VCD | 178 | 16 | 0 | 2 | 0 | 6 |
| | VTI | 195 | 10 | 1 | 0 | 1 | 18 |
| Do-You-See-Me | baseline | 166 | 0 | 0 | 0 | 0 | 15 |
| | PAI | 185 | 2 | 0 | 1 | 1 | 10 |
| | VCD | 177 | 0 | 0 | 0 | 0 | 13 |
| | VTI | 174 | 0 | 0 | 0 | 0 | 28 |
| MathVision | baseline | 165 | 47 | 1 | 1 | 0 | 16 |
| | PAI | 179 | 41 | 3 | 2 | 0 | 7 |
| | VCD | 146 | 61 | 1 | 0 | 0 | 11 |
| | VTI | 172 | 40 | 0 | 1 | 0 | 27 |

### 修好 vs 新弄錯（perception）

| Dataset | PAI 修好 / 新錯 | VCD 修好 / 新錯 | VTI 修好 / 新錯 |
|---|---|---|---|
| VisualPuzzles | 41 / 31 | 44 / 39 | 31 / 45 |
| Do-You-See-Me | 25 / 47 | 22 / 34 | 31 / 48 |
| MathVision | 24 / 31 | 27 / 18 | 19 / 33 |

- 「修好」：baseline 犯了這類錯，用了方法之後答對。
- 「新錯」：baseline 答對，用了方法之後犯了這類錯。

### 發現

1. **答錯的題目約 80% 是看錯圖**：baseline 在三個 dataset 都是 perception 最多。人工標註也是同樣結果，兩人各標了 41/50 題 perception。
2. **方法比較像是把錯誤換了一批，而不是減少錯誤。** 每個方法都修好 20–40 題看錯圖的錯誤，同時又新弄錯差不多數量的題目。這表示它們確實改變了 model「看」的方式，但沒有穩定地看得更好。
3. **VCD 在 MathVision 上，看錯圖減少、推理錯增加**：perception 從 165 降到 146（p=0.03），reasoning 從 47 升到 61（p=0.04）。可能的解讀：VCD 讓 model 看對了一些圖，但看對之後還是推錯，所以正確率只多了 11 題。不過表格裡做了大約 40 個檢定，校正之後就不顯著，**只能說是趨勢**。
4. **VTI 讓回答被截斷的題目變多**：三個 dataset 的被截斷錯題都接近加倍（9→18、15→28、16→27）。單獨看都沒有到 p<0.05，但三個方向一致。這可能是 VTI 正確率下降的原因之一。

## 5. 限制

- 每個 dataset 只抽 300 題，正確率差 10 題以內大多看不出顯著差異。
- 超參數用 LLaVA 的預設值，沒有針對 Qwen 調整。方法沒效，也可能只是參數不適合。
- 錯誤分類是根據 model **寫出來的推理過程**判斷，不是探測 model 內部（v5 的 P1–P5 probe），只能算近似。
- Gemini Decision 可能低估 reasoning；人工標註只有 50 題。

## 6. 可以討論的下一步

- 在一小部分題目上調整超參數（α 等），看方法沒效是不是參數的問題。
- 用 Claude 重新判 MathVision 的錯題（842 題，約 8 美元），確認 VCD「perception 換成 reasoning」的趨勢是不是真的，而不是 Decision 的偏差。
- 補做第二個 backbone（例如 LLaVA），看結果是 Qwen 特有的，還是各個 model 都一樣。

---

重現方式：`python summarize.py`（正確率）、`python error_table.py --errors errors/gemini-decision-2`（錯誤分類）。判題結果在 `errors/`，人工標註在 `labels/`。
