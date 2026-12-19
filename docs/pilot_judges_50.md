# 錯誤分類試跑結果（50 題）

2026-12-18 · Group 23

## 做了什麼

我們從 Qwen2.5-VL-7B 的錯題中抽出 50 題，請 AI 判斷每題的錯誤類型。題目是三個 dataset 的錯題：VisualPuzzles 17 題、Do-You-See-Me 17 題、MathVision 16 題。這 50 題就是標註頁 `label_sheet.html` 上的同一批題目，之後可以直接拿人工標註來比對。

判斷方式：AI 會讀題目、圖片、標準答案和 Qwen 寫出來的推理過程，找出**最早、而且決定了結果的那個錯誤**，然後歸到 slides 上的六類之一：perception、memory_access、evidence_utilization、integration、reasoning、other。

| 判題 model | 狀態 | 費用 | 會給什麼 |
|---|---|---|---|
| Claude Opus 5.5 | 50/50 完成 | 約 0.48 美元（每題約 1 美分） | 類別、信心、理由、出錯的那句話 |
| Gemini Decision 2 | 50/50 完成 | 免費 | 類別、各類機率（**不給理由**） |
| Gemini 4 Hydrogen | 尚未完成 | 免費 | 類別、信心、理由 |

Hydrogen 的狀態：Google 回 503，原因是這個 model 太多人在用。之後再跑同一個指令，會從頭接著做。

## 結果

### 各類別題數

| 錯誤類型 | Claude | Decision |
|---|---|---|
| perception（看錯圖） | 42 | 45 |
| reasoning（推理錯） | 6 | 4 |
| integration | 1 | 1 |
| evidence_utilization | 1 | 0 |
| memory_access / other | 0 | 0 |

### 各 dataset（Claude 的判斷）

| Dataset | 題數 | perception | reasoning | 其他 | 兩個 model 一致 |
|---|---|---|---|---|---|
| VisualPuzzles | 17 | 15 | 1 | 1 | 15/17 |
| Do-You-See-Me | 17 | 16 | 1 | 0 | 17/17 |
| MathVision | 16 | 11 | 4 | 1 | 13/16 |

### 重點

1. **Qwen 答錯多半是因為一開始就看錯圖**：兩個 model 都判 84–90% 是 perception。目前來看，要改進的方向可能是「看」，而不是「想」。
2. **MathVision 的推理錯誤比較多**（4/16）。這個 dataset 比較需要多步推理，跟預期相符。
3. **兩個 model 有 90% 的題目判得一樣**（45/50）。扣掉碰巧一致之後，一致程度（kappa）是 0.57，算中等。kappa 不高的原因是幾乎每題都是 perception，碰巧一樣的機會本來就很大。
4. Claude 對 35 題信心高、15 題中等。有 3 題 Claude 認為**標準答案沒辦法從圖確認**：visualpuzzles_1167、visualpuzzles_29、visualpuzzles_318。這幾題可能是題目本身有問題，標註時可以特別看一下。

### 兩個 model 判得不一樣的 5 題

標註時請特別看這幾題，人的判斷可以決定哪個 model 比較可信。

| 題目 | Claude | Decision（機率） | Claude 的理由（摘要） |
|---|---|---|---|
| mathvision_455 | reasoning | perception (0.56) | 正確列出 6 種分數，卻自己發明規則把 5 排除掉 |
| mathvision_216 | perception | reasoning (0.72) | 把點的位置看錯（在三角形外），後面才亂湊相似三角形 |
| visualpuzzles_185 | reasoning | perception (0.80) | 圖看對了，但推論「送禮的人戴著禮物」是錯的 |
| mathvision_742 | reasoning | perception (0.60) | 展開圖的面相鄰關係沒推，直接選 C |
| visualpuzzles_321 | evidence_utilization | perception (0.39) | 已經推出答案是跳躍的狗，最後卻選了郊狼 C |

規律：**Claude 比較會分出「圖看對了，是後面推錯」的情況，Decision 則傾向全部歸成 perception。** 但到底誰對，要等人工標註來確認。

## 要注意的地方

- 這只是 50 題的試跑，數字的誤差大約 ±10–15%。
- 判斷依據是 Qwen 寫出來的推理過程，不是直接探測 model 內部（v5 的 P1–P5 probe）。所以只能算錯誤類型的**近似**。
- perception 佔這麼多，可能是真的，也可能是判題 model 的偏好。**要跟人工標註比過才知道。**

## 接下來需要大家做的事

1. **標註 50 題**：打開 `label_sheet.html`，每題選一個類別，大約 2–2.5 小時。做完按 Export，把 `labels_<名字>.json` 傳給我。進度會存在瀏覽器裡，可以分幾次標。
2. **決定用哪個判題 model 跑全部約 2,345 題**：
   - **Claude**：約 23 美元，有理由可以引用到報告裡。
   - **Gemini Decision**：免費，但只有類別和機率。
   - 等標註結果出來，看哪個跟人比較一致再決定。

## 更新（2026-12-19）：跟人工標註比對

兩位組員各自標註了同樣的 50 題。

| 比較 | 一樣的比例 | kappa |
|---|---|---|
| 標註者 A vs B | 90% | 0.68 |
| Claude vs A / B | 90% / 98% | 0.66 / 0.93 |
| Decision vs A / B | 88% / 92% | 0.52 / 0.68 |

- 兩位標註者判得一樣的 45 題中，Claude 判對 45 題，Decision 判對 43 題。
- 上面「判得不一樣的 5 題」裡，有 3 題兩位標註者都同意 Claude，沒有一題兩人都同意 Decision。
- Decision 誤判的情況跟之前猜的一樣：圖看對、是後面推錯的題目，它判成 perception。
- 考量費用，全部錯題決定用免費的 Decision 分類，結果整理在 [results_summary.md](results_summary.md)。
- Hydrogen 的免費額度每天只有 20 次，不使用。
