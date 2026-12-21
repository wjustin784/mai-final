# 初步觀察：固定方法，看它修好／弄壞什麼

2026-12-21 · **Partial observations / 探索性觀察，尚非機制結論**

本筆記重讀現有標註，沒有新增 inference 或 API 判題。目的是整理各方法的行為線索，
不是再做一輪錯誤分類，也不假設每個方法一定有清楚、不同的作用機制。

## 資料與讀法

- 來源：`errors/flips-claude-opus-5-5/judgments.jsonl`，共 667 組 baseline–method 配對。
- 範圍：原三個 benchmark、**未給額外 visual facts**；只包含一方答案對、一方答案錯且錯誤回答未截斷的配對。
  不含 GQA，也不是後來 222 題的 facts-assisted 實驗。
- Claude 比較兩個回答，標出錯誤回答最早的關鍵錯誤、visual subtype、雙方引文、差異與 `right_is_sound`。
- 「修好」指 baseline 答錯、方法答對；「弄壞」反之。表中 subtype 描述**答錯那一方**的錯誤，
  不保證答對那一方在同一點或整個過程都正確。
- sound 篩選僅留下 `right_is_sound = true` 的配對；這是 judge 對寫出來的解釋的評估，
  不能由不 sound 直接斷言模型內部在猜。

## 目前看到的方向

除特別註明外，以下合併三個 benchmark；數字為修好／弄壞的配對數。

| 方法 | 錯誤 subtype／範圍 | 全部配對 修好／弄壞 | 答對方 sound 的配對 修好／弄壞 |
|---|---|---:|---:|
| VTI | missed_element | 5 / 22 | 1 / 13 |
| VTI | counting | 14 / 27 | 2 / 3 |
| VTI | shape_pattern | 26 / 39 | 3 / 9 |
| VCD | missed_element | 3 / 11 | 1 / 1 |
| VCD | shape_pattern | 33 / 23 | 4 / 4 |
| PAI | position_direction，僅 VisualPuzzles | 16 / 3 | — |
| PAI | counting，僅 VisualPuzzles | 9 / 1 | — |
| PAI | position_direction，三個 benchmark 合併 | 28 / 13 | 1 / 4 |

### VTI：漏掉關鍵元素是目前較清楚的線索

missed_element 的修好／弄壞分別為 VisualPuzzles 0/4、Do-You-See-Me 2/10、
MathVision 3/8；三個 benchmark 方向一致。只留答對方 sound 的配對，合計仍是 1/13。
counting 與 shape_pattern 也偏向弄壞，但 counting 在 sound 篩選後差距縮小。

既有 judge 的案例 `mathvision_2634`：baseline 列出 A–E 五根長條，數值 6、8、4、2、5，
總數 25；VTI 只列四根長條，漏掉 E，得到總數 20，後續又把 E 誤讀為 2。
judge 將 baseline 判為 sound、此配對 confidence 為 high。
這支撐「回答漏列元素，連帶改變計算」的行為描述，不能直接推論 hidden-state steering 的因果機制。

### VCD：有遺漏線索，但較弱

Do-You-See-Me 的 missed_element 為 0/8；跨 benchmark 為 3/11。
然而 sound 篩選後跨 benchmark 僅 1/1，不能把原始不對稱都解讀為可靠能力的損失。
shape_pattern 的表面優勢 33/23 在 sound 篩選後也是 4/4。

既有 judge 的案例 `doyouseeme_2359`：baseline 指出後方被部分遮住的黑色圓錐；
VCD 只數到紫色和粉色的圓錐，漏掉黑色圓錐。judge 將 baseline 判為 sound、confidence 為 high。
這是具體案例，不足以單獨證明 VCD 普遍較容易漏看遮擋物。

### PAI：答案層級的空間／計數改善，不宜直接叫作可靠感知改善

VisualPuzzles 的 position_direction 16/3、counting 9/1，看似偏向修好。
但跨 benchmark 的 position_direction 在 sound 篩選後為 1/4；
因此應區分「答案變對」與「關鍵視覺事實和推理都正確」。兩列範圍不同，不應直接拿數字互減。

## 限制與後續

- 這是挑出來的初步方向，未針對本表做多重比較校正；不能當已確認的統計發現。
- 配對只涵蓋答案改變的情況，不含 both-wrong／both-correct 的完整比較；同一 baseline 回答可能出現在多個方法的配對。
- subtype 計數不是每類題目的錯誤率，也不是經 baseline 成功／失敗機會數正規化後的修好率。
- 引文與案例摘要來自既有 judge，本次沒有重新人工看圖驗證。
- 本次記錄的下一步是綜合既有證據與檢查代表案例，並非重新送出這 667 組判題。
- 真正未完成的標註範圍：222 題 facts-assisted 實驗中，186 個答案正確回答的 facts-aware 過程判定；
  完成後才可比較該實驗的「答案正確且 explanation sound」修好／弄壞。

## 重現

`python flip_judge.py --table` 可列出每個 dataset 的 subtype 修好／弄壞表與 sound 總表。
本頁合併值由同一 JSONL 依 `method`、`primary`、`visual_kind`、`direction` 分組加總；
sound 欄再篩選 `right_is_sound`，案例以 `id` 查閱。
