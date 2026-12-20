# 目前結果總整理

2026-12-19 · Group 23 · Qwen2.5-VL-7B-Instruct

> **GQA 評分更新**：exact match 與格式正規化會漏判等價答案，現改由 Codex 審閱全部 2,400 個回答（600 題 × 4 種方法）。原有三個 benchmark 的結果及評分不變。政策、凍結標籤及重現方式見 [GQA 說明](gqa.md#scoring-and-current-results)。

**一句話**：三種方法都沒有讓正確率穩定提升；它們修好一些題目，也弄錯差不多數量的其他題目。Qwen 答錯，大多是一開始就把圖看錯（perception），不是後面推錯。

---

## 1. 做了什麼

- **Model**：Qwen2.5-VL-7B-Instruct，greedy decoding。四種方法用同一個 prompt、同樣的長度上限。
- **Dataset**：原三個各抽 300 題；新增 GQA 為 600 題。固定 seed，分層抽樣。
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

## 2b. GQA（Codex 答案語意評分）

每個方法 **600 題**；Codex 檢查全部 **2,400 個回答**是否與 reference 等價。
原 300 題的判定不變，另新增 300 題、1,200 個回答的審閱。
`at the bottom` 與 `bottom` 算對；`player` 與 `baseball player` 不算同樣具體。
這是答案匹配，不是錯誤分類或推理品質評估，尚未經獨立人工驗證。

| 方法 | 正確率 | 修好 | 弄壞 | 淨變化 |
|---|---:|---:|---:|---:|
| baseline | 65.5% (393/600) | — | — | — |
| PAI | 64.5% (387/600) | 37 | 43 | −6 |
| VCD | 62.7% (376/600) | 32 | 49 | −17 |
| VTI | 57.5% (345/600) | 43 | 91 | −48 |

新增 300 題的 baseline / PAI / VCD / VTI 答對數為 186 / 181 / 179 / 167；
PAI 修好/弄壞 20/25，VCD 15/22，VTI 25/44。這批各方法都比前一批低，僅作描述，
不能據此認定批次造成表現差異。未新增錯誤類型標註。

PAI 與 VCD 的配對差異不顯著 (p=0.576、0.0748)。VTI 下降 8.0 個百分點，
McNemar p=0.0000411，四個 dataset 共 12 組比較的 Holm 校正後 p=0.000493。
VTI 新增批次有 4 個回答觸及 token 上限；依其已輸出內容判題，並非一律判錯。
判題的不確定性未納入檢定；同張圖片有多題也可能影響獨立性假設。
原三個 benchmark 未重新評分。完整政策與分批結果見 [GQA](gqa.md#scoring-and-current-results)。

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

## 4b. 修好和弄壞的題目，到底差在哪裡（2026-12-19 新增）

### 按題型（dataset 自帶的標籤，`python flip_table.py`）

| Dataset · 題型 | baseline 答對 | PAI 修好 / 弄壞 | VCD | VTI |
|---|---|---|---|---|
| Do-You-See-Me · color_and_shape_disambiguation | 39/47 | **+1 / −10** | +0 / −5 | +4 / −7 |
| Do-You-See-Me · geometric_dataset | 11/28 | **+2 / −11** | +3 / −8 | **+1 / −8** |
| MathVision · statistics | 10/19 | +3 / −4 | +1 / −2 | **+0 / −7** |
| VisualPuzzles · spatial | 17/74 | +19 / −6 | +12 / −9 | +6 / −14 |

粗體表示 p<0.05，未校正。baseline 答對越多的題型越容易被弄壞（天花板效應），解讀時要一起看「baseline 答對」那一欄。

### 細分看錯了什麼（Claude 比較兩個回答，667 組，`python flip_judge.py --table`）

範圍：同一題 baseline 和方法一個對、一個錯。Claude 不知道哪個回答是哪個方法，也不知道這組是修好還是弄壞。
- 「修好」那一列，是 **baseline** 看錯的東西。
- 「弄壞」那一列，是**方法**看錯的東西。

各方法修好 / 弄壞的題數：

| 看錯的種類 | VisualPuzzles PAI | VCD | VTI | Do-You-See-Me PAI | VCD | VTI | MathVision PAI | VCD | VTI |
|---|---|---|---|---|---|---|---|---|---|
| 數量 | **+9/−1** | +7/−9 | +7/−11 | +6/−12 | +5/−5 | +3/−10 | +5/−0 | +4/−1 | +4/−6 |
| 位置 / 方向 | **+16/−3** | +13/−9 | +5/−6 | +3/−3 | +1/−4 | +1/−5 | +9/−7 | +7/−5 | +8/−5 |
| 形狀 / 圖案 | +6/−5 | +12/−7 | +8/−12 | +11/−20 | +13/−13 | +15/−19 | +4/−7 | +8/−3 | +3/−8 |
| 漏看 | +0/−2 | +0/−1 | +0/−4 | +3/−1 | **+0/−8** | **+2/−10** | +3/−2 | +3/−2 | +3/−8 |
| 推理錯（非視覺） | +9/−13 | +9/−8 | +3/−4 | +0/−1 | +0/−0 | +2/−0 | +9/−5 | +6/−9 | +10/−5 |

顏色、讀數字、長度角度、對應關係的題數都很少，沒有列出，完整表格請看 `flip_judge.py --table`。

**最重要的發現：大部分「修好」和「弄壞」都是運氣。**
- Claude 也檢查了答對的那一方是不是真的看對、想對。結果 667 組中**只有 123 組（18%）**是靠正確的視覺事實和推理答對的。其餘 82% 是猜對，或是自己也有錯卻剛好選到正確答案。
- 只看這 123 組「真的答對」的情況：

| Dataset | PAI 修好 / 弄壞 | VCD | VTI |
|---|---|---|---|
| VisualPuzzles | +6 / −5 | +5 / −7 | +1 / −8 |
| Do-You-See-Me | +6 / −16 | +8 / −6 | +6 / −16 |
| MathVision | +2 / −5 | +5 / −4 | +6 / −11 |

**解讀：**
1. 正確率上看到的「修好幾十題、弄壞幾十題」，大多是 model 在不確定的題目上換了個猜法，**並不是真的看對或看錯**。這很可能就是正確率變化都不顯著的原因。
2. 只看「真的答對」的情況，**VTI 和 PAI 弄壞的題目明顯比修好的多**（VTI 合計 +13 / −35，PAI 合計 +14 / −26）。**VCD 大致持平**（+18 / −17）。
3. 看錯的種類有一些方向：
   - PAI 在 VisualPuzzles 上主要修好數量和位置 / 方向的錯誤。不過這些修好的題目裡也有很多是猜對的。
   - VCD 和 VTI 在 Do-You-See-Me 上會讓 model **漏看**原本看得到的東西。
4. 限制：「是不是猜對」由 Claude 判斷，沒有經過人工確認；細分之後每一格的題數都很少。

## 4c. 答對的題目，有幾題是真的對？（2026-12-20 新增）

組員的建議：答對的回答也可能是猜的，所以把答對的再分成「真的對」和「過程錯但猜對」，猜對的也歸到五種錯誤之一。

**做法：** 三個 dataset 全部 1,066 個不重複的答對回答（答案被截斷的不算），用 Gemini Decision 判斷（免費）。結果是 `sound`（視覺事實和推理都對），或是「雖然答對，但過程中最早的關鍵錯誤」屬於哪一類。指令：`python classify_errors.py --correct --submit --model gemini-decision-2`，表格：`python correct_table.py`。

**可不可信：** 4b 的 667 組配對中，Claude 也判過答對那一方是不是真的對。兩者判同一個回答，一致率 **94%**（kappa 0.78）；Decision 信心高的 315 題一致率 98%。跟人工標註的一致程度差不多。

### 答對的回答中，過程也正確的比例

| | VisualPuzzles | Do-You-See-Me | MathVision |
|---|---|---|---|
| baseline | 16 / 90（18%） | 50 / 119（42%） | 22 / 70（31%） |
| PAI | 10 / 104（10%） | 36 / 101（36%） | 17 / 68（25%） |
| VCD | 12 / 98（12%） | 55 / 110（50%） | 22 / 81（27%） |
| VTI | 8 / 75（11%） | 19 / 98（19%） | 16 / 60（27%） |

猜對的回答中，錯誤種類：perception 652、reasoning 111、evidence_utilization 23；memory_access、integration、other 都是 0。

### 只算「真的對」，跟 baseline 比（多了 / 少了，McNemar）

| | VisualPuzzles | Do-You-See-Me | MathVision |
|---|---|---|---|
| PAI | +4 / −10 | +18 / −32（p=0.06） | +3 / −8 |
| VCD | +3 / −7 | +21 / −16 | +5 / −5 |
| VTI | **+1 / −9（p=0.02）** | **+6 / −37（p<0.001）** | +7 / −13 |

### 發現
1. **大部分答對其實不是真的對。** VisualPuzzles 只有 10–18% 的答對過程正確，選擇題猜對的機會很高。只看正確率會高估模型。
2. **PAI 在 VisualPuzzles 的進步全是猜對的。** 答對從 90 題變成 104 題，但真的對從 16 題變成 10 題。
3. **VTI 明顯讓「真的看對、想對」的題目變少**，Do-You-See-Me 從 50 題掉到 19 題。**VCD 是唯一沒有變差的方法。**
4. 這跟 4b 的結論方向一致（VTI 弄壞最多、VCD 打平）。4b 用 Claude 只看修好/弄壞的配對，這裡用 Decision 看全部答對的題目，換了判題模型和範圍，結論仍然相同。

**限制：** Decision 只根據寫出來的推理過程判斷；拿來比對的 667 組配對偏向猜對的題目，在一般題目上的一致率可能不同；沒有人工確認。

## 4d. 把正確的視覺事實直接告訴模型（2026-12-20 新增）

**問題：** 如果瓶頸真的是「看錯圖」，那把正確的視覺事實寫在題目前面，模型應該就會答對。方法加上事實之後，如果比 baseline 加事實更好，就代表方法對推理也有幫助。

**做法：**
1. 選題：baseline 答錯、Decision 判為 perception 的題目，VisualPuzzles 和 MathVision 各 30 題（`make_facts.py`）。
2. Claude 為每題寫出解題需要的視覺事實，規定不能寫答案、規則或結論。
3. 兩位組員各自確認（`review_facts.py`），兩人都標「正確」的題目才用。
   - 兩人判定一致率 87%（52/60）。
   - 都標正確的有 40 題；其中 17 題兩人改的文字不同，逐題決定用哪個版本，有爭議的看原圖確認。
   - 另外拿掉 1 題：VisualPuzzles 1122 的規則就是「圖形有沒有連在一起」，事實本身等於答案。
   - 最後用 **39 題：MathVision 25、VisualPuzzles 14**。VisualPuzzles 很多題的事實本身就是答案，所以題數比較少。
4. 4 個方法都重跑這 39 題，事實放在題目前面：`python run.py --dataset visualpuzzles mathvision --method baseline pai vcd vti --facts facts/facts.json`。結果在 `results_facts/`。
5. 剩下的錯題用 Decision 分類，判題時一併給它看模型拿到的事實（`python classify_errors.py --facts facts/facts.json --submit --model gemini-decision-2`）。表格指令是 `python facts_table.py`。

### 結果

| | 沒給事實 答對 | 給了事實 答對 |
|---|---|---|
| baseline | 0 / 39（選題條件） | **8 / 39（21%）** |
| PAI | 7 / 39 | 8 / 39 |
| VCD | 7 / 39 | 7 / 39 |
| VTI | 4 / 39 | 7 / 39 |

分 dataset：

| | VisualPuzzles（14 題） | MathVision（25 題） |
|---|---|---|
| baseline | 0 → 4 | 0 → 4 |
| PAI | 3 → 5 | 4 → 3 |
| VCD | 3 → 2 | 4 → 5 |
| VTI | 1 → 3 | 3 → 4 |

### 給了事實還是答錯：錯在哪裡（判題看得到事實，2026-12-20 重判）

第一次分類時，判題模型**沒看到**題目附的事實，所以「明明給了正確事實，模型卻講錯」也被算成 perception。這次重判做了兩個改動：
- 判題輸入多了模型拿到的事實（`<verified_facts>`）。
- 規則改為：模型講出跟事實矛盾的內容，或沒用到決定答案的事實，算 **evidence_utilization（沒用上已有的證據）**；只有事實沒涵蓋到的地方看錯，才算 perception。

全部 120 個錯誤回答重判，沒有失敗：

| | 第一次（判題看不到事實） | 重判（判題看得到事實） |
|---|---|---|
| perception | 74 | **1** |
| evidence_utilization | 3 | **59** |
| reasoning | 41 | **60** |
| memory_access | 2 | 0 |

原本 74 個 perception，有 51 個變成 evidence_utilization、22 個變成 reasoning。重判的信心：high 36、medium 70、low 14。

各方法（兩個 dataset 合計，給了事實還是答錯、而且沒有被截斷的回答）：

| | 答錯 | evidence_utilization | reasoning | perception |
|---|---|---|---|---|
| baseline | 29 | 11 | **18** | 0 |
| PAI | 31 | **24** | 7 | 0 |
| VCD | 30 | 9 | **20** | 1 |
| VTI | 30 | 15 | 15 | 0 |

再看 baseline 和方法**都答錯**的題目，比較誰比較常「不用給它的事實」（McNemar）：

| | 都答錯 | 只有方法不用事實 | 只有 baseline 不用事實 | p |
|---|---|---|---|---|
| PAI | 23 | **11** | 1 | **0.0063**（Holm 校正 3 個比較後 0.019） |
| VTI | 24 | 6 | 2 | 0.29 |
| VCD | 26 | 4 | 5 | 1 |

抽查例子：
- PAI，MathVision 92：事實寫「格子上方有一個朝右的箭頭」，PAI 寫成「朝上的箭頭」，接著推出錯的走法。
- PAI，VisualPuzzles 780：事實逐格列出 4×4 格子裡的符號，PAI 沒有使用，只說「每行每列混著四種符號」，然後猜了答案。
- 判成 reasoning 的題目，事實多半照抄正確，錯在推理或計算。例如 MathVision 270 用了「12 個頂點」，卻套用平面多邊形的內角和公式，但事實寫了這個多邊形不是平的。

### 發現
1. **把正確的視覺事實告訴模型，baseline 也只多答對 8 / 39 題。** 所以這些題目的瓶頸不只是「看錯圖」。
2. **給了事實之後，剩下的錯誤幾乎都不是「看錯」**：一半是推理錯（reasoning 60），一半是沒用上給它的事實（evidence_utilization 59），perception 只剩 1 個。也就是說，事實確實讓推理問題浮現出來，但同樣多的錯誤是模型不用、甚至違背我們給它的正確證據。
3. **PAI 最常不用給它的事實**：PAI 答錯的 31 題中有 24 題是 evidence_utilization；在兩者都答錯的題目上，PAI 不用事實的情況明顯比 baseline 多（11 比 1，p=0.0063）。PAI 會放大模型對圖片的注意力，一個合理的解釋是：它讓模型更相信自己對圖的（錯誤）解讀，壓過了文字裡的正確事實。baseline 和 VCD 剩下的錯誤則以 reasoning 為主。
4. **方法加事實沒有比 baseline 加事實好**（7–8 題 vs 8 題）。沒有證據顯示 PAI、VCD、VTI 能幫助模型使用證據或推理；PAI 在「使用文字給的證據」上反而更差。
5. 結合 4b 和 4c：這三個方法主要是改變模型「怎麼看」，而且常常變差；它們沒有改善模型使用證據、做推理的能力，而後者才是很多題目真正的瓶頸。

**限制：** 只有 39 題，正確率的差距都不顯著（McNemar p 都 ≥ 0.12）。看得到事實的判題規則沒有用人工標註驗證過，而且 reasoning 和 evidence_utilization 的界線本來就比較模糊（重判有 14 個是 low confidence）。PAI 的 p=0.0063 是在 23 題上算的，應視為需要更多題目確認的線索。事實由 Claude 撰寫、經過人工確認，但可能仍有遺漏。舊的分類（判題看不到事實）保留在 `errors/gemini-decision-2-facts/`。判題規則依照組員的 [facts-aware rubric 建議](next_steps_plan.md#後續判題注意已給視覺事實時的-rubric待實作2026-12-20)；其中「答對的回答也重判」和「不確定／事實不足」另記狀態兩項還沒做。

## 5. 限制

- 原三個 dataset 各抽 300 題，GQA 為 600 題；樣本仍有限，小幅差異可能無法可靠區分。
- 超參數用 LLaVA 的預設值，沒有針對 Qwen 調整。方法沒效，也可能只是參數不適合。
- 錯誤分類是根據 model **寫出來的推理過程**判斷，不是探測 model 內部（v5 的 P1–P5 probe），只能算近似。
- Gemini Decision 可能低估 reasoning；人工標註只有 50 題。

## 6. 可以討論的下一步

- 在一小部分題目上調整超參數（α 等），看方法沒效是不是參數的問題。
- 用 Claude 重新判 MathVision 的錯題（842 題，約 8 美元），確認 VCD「perception 換成 reasoning」的趨勢是不是真的，而不是 Decision 的偏差。
- 補做第二個 backbone（例如 LLaVA），看結果是 Qwen 特有的，還是各個 model 都一樣。

---

重現方式：`python summarize.py`（正確率）、`python error_table.py --errors errors/gemini-decision-2`（錯誤分類）、`python correct_table.py`（答對的題目）、`python facts_table.py`（視覺事實實驗）。判題結果在 `errors/`，人工標註在 `labels/`。
