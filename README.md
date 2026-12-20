# Multimodal intervention 到底修好了什麼？

MAI Final Project，Group 23

我們在同一個 model（Qwen2.5-VL-7B-Instruct）上，比較 **baseline** 和三種不重新訓練的 intervention：**PAI、VTI、VCD**。重點不是誰分數高，而是每種方法**修好了哪些題、又弄壞了哪些題**。

| 步驟 | 狀態 |
|---|---|
| 1. Dataset loading（3 個） | 完成 |
| 2. Model loading，串接後直接跑 benchmark | 完成 |
| 3. Baseline + 3 種 intervention | 完成，12 組各 300 題 |
| 4. 用 API 把錯誤分類 | 程式完成，**還沒送 API**；人工標註可以先開始，見[第 6 節](#6-錯誤分類) |

**想看結果**：讀下一節就好。**想看某一題的回答**：看[第 2 節](#2-看每一題的回答不需要-gpu)。**想自己跑**：看[第 3 節](#3-自己跑)。**想幫忙標錯誤類型**：看[第 6 節](#6-錯誤分類)。

## 1. 結果

> **GQA 評分更新**：exact match 與格式正規化都漏判語意相同的答案，因此改由 **Codex 審閱全部 2,400 個回答（600 題 × 4 種方法）**，以答案語意及必要的具體程度判定對錯。原有三個 benchmark 不變。評分政策、結果與重現方式見 [docs/gqa.md](docs/gqa.md#scoring-and-current-results)。

原三個 benchmark 每組 300 題；新增 GQA 已擴充至 600 題。各 benchmark 的四種方法答的是同一批題目。

| Dataset | 方法 | 正確率 | 修好 | 弄壞 | 淨變化 | p 值 | 寫到長度上限 |
|---|---|---|---|---|---|---|---|
| **VisualPuzzles**（綜合推理） | baseline | 30.0% | – | – | – | – | 3.0% |
| | PAI | 34.7% | 53 | 39 | +14 | 0.175 | 3.7% |
| | VCD | 32.7% | 55 | 47 | +8 | 0.488 | 2.0% |
| | VTI | 25.0% | 37 | 52 | −15 | 0.137 | 6.0% |
| **Do-You-See-Me**（純感知） | baseline | 39.7% | – | – | – | – | 5.0% |
| | PAI | 33.7% | 30 | 48 | −18 | 0.054 | 3.3% |
| | VCD | 36.7% | 25 | 34 | −9 | 0.298 | 4.3% |
| | VTI | 32.7% | 34 | 55 | −21 | 0.033 | 9.3% |
| **MathVision**（視覺數學） | baseline | 23.3% | – | – | – | – | 5.3% |
| | PAI | 22.7% | 35 | 37 | −2 | 0.906 | 2.3% |
| | VCD | 27.0% | 37 | 26 | +11 | 0.207 | 3.7% |
| | VTI | 20.0% | 33 | 43 | −10 | 0.302 | 9.0% |

**欄位說明**

- **修好**：baseline 答錯，用了這個方法後答對的題數。**弄壞**：反過來。**淨變化** = 修好 − 弄壞。
- **p 值**：McNemar 檢定。如果方法其實沒有幫助也沒有傷害，會看到這麼懸殊（或更懸殊）的修好／弄壞比例的機率。
- **寫到長度上限**：回答寫滿 1024 tokens 還沒結束，通常是一直重複。這些題算答錯。

**可以說的**

1. **沒有任何方法顯著提升正確率。** 最小的 p 值是 VTI 在 Do-You-See-Me 的 0.033（變差），但我們做了 9 次比較，校正後（門檻約 0.0056）也不顯著。
2. **淨變化小，不代表方法沒作用。** PAI 在 MathVision 的淨變化只有 −2，實際上翻動了 72 題（修好 35、弄壞 37）。只看正確率會完全錯過這件事，這也是 proposal RQ4 的重點。

**只能當線索的**

- 三種方法在純感知題（Do-You-See-Me）都沒有變好，數字都偏低。這和 v5 的 H1（這幾類方法會改善 See）方向不同，值得追。
- VTI 在三個 dataset 的淨變化都是負的。它的強度是我們調低過的，見[第 5 節](#5-寫報告前要知道的事)。

**現在還不能說的**：某方法修好的是「感知」還是「推理」。那要等錯誤分類或 v5 的 probe 做完。

## 2. 看每一題的回答（不需要 GPU）

所有回答都在 `results/`，不用重跑。`show.py` 只用到 Python 內建套件：

```bash
python show.py visualpuzzles                          # 每種方法修好／弄壞了哪些題
python show.py visualpuzzles --method pai --fixed     # 列出 PAI 修好的題（--broke 是弄壞的）
python show.py mathvision mathvision_59               # 某一題：四種方法的完整回答
python show.py mathvision mathvision_59 --image q.png # 同時存下題目的圖（要先裝 requirements-judge.txt）

python summarize.py                                   # 重新產生上面的結果表
python summarize.py --by category                     # 依題型細分（每格題數少，別過度解讀）
```

Dataset 名稱：`visualpuzzles`、`doyouseeme`、`mathvision`。

原始檔是 `results/<dataset>/<方法>.jsonl`，一行一題：

| 欄位 | 意思 |
|---|---|
| `id`, `question`, `options`, `prompt` | 題號、題目、選項、實際送進 model 的文字 |
| `answer` / `extracted` | 正確答案／從回答抓出的答案（抓不到是 `null`） |
| `correct` | 是否答對 |
| `response` | model 的完整回答，包含推理過程 |
| `truncated`, `n_tokens`, `sec` | 是否寫到長度上限、長度、平均每題秒數 |
| `meta` | 題型、難度等 |

旁邊的 `<方法>.config.json` 是那次執行的完整設定。

## 3. 自己跑

**新增 GQA（真實場景）**：下載、CPU 檢查及 100 → 300 → 600 題執行指令見 [docs/gqa.md](docs/gqa.md)。沿用同一套 Qwen 和三種 intervention，輸出格式相同。

需要 Python 3.11 和一張 24 GB 的 GPU（實測最高用 19 GB）。Model（約 16 GB）和 dataset 會自動下載。

```bash
pip install -r requirements.txt

python -m unittest tests.test_cpu          # 幾秒，不需要 GPU
python -m tests.check_gpu                  # 確認 model 和三種方法在你的機器上正常

# 先跑一小批試試。--out 換資料夾，才不會動到 repo 裡的結果
python run.py --dataset mathvision --method baseline pai --limit 20 --out results_test
python summarize.py --results results_test

# 完整的 3 × 4 組、每組 300 題；RTX 3090 約 6 小時
bash run_all.sh 300 --out results_full
python summarize.py --results results_full
```

- **中斷了**：同樣的指令再下一次，會從停下的地方接著跑。
- **想加題數**：把 `--limit` 調大即可，原本的題目會保留。題目依題型按比例抽樣。
- **想改強度**：`--set` 改設定，`--tag` 取新名字，例如
  `python run.py --dataset mathvision --method vcd --limit 300 --set vcd.alpha=0.5 --tag vcd_a0.5`
- **第一次用 VTI** 會多花約 5 分鐘計算方向，之後會用 cache。

## 4. Code 導覽

```
run.py                     主程式：載入資料和 model、套用方法、寫結果
show.py                    看每一題的回答
summarize.py               產生結果表
rescore.py                 改了評分規則後，用存檔的回答重新評分（不需 GPU）
classify_errors.py         用 API 把錯誤分類（要付費，預設只試算）
label_errors.py            人工標註頁，以及計算一致程度
error_table.py             每種方法修好、引入了哪類錯誤
configs/default.yaml       所有設定和超參數
mmdiag/data.py             三個 dataset 的 loader
mmdiag/model.py            載入 Qwen、組 prompt
mmdiag/decode.py           四種方法共用的生成迴圈
mmdiag/scoring.py          從回答抓出答案並比對
mmdiag/judge.py            錯誤類別的定義、給 API 的 prompt
mmdiag/interventions/      base.py（= baseline）、pai.py、vti.py、vcd.py
tests/                     測試，以及選 VTI 強度用的 degeneration_sweep.py
```

| 方法 | 做法 | 強度設定 |
|---|---|---|
| **PAI** | 放大 model 對圖片 token 的 attention，再扣掉「沒看圖時」的預測 | alpha 0.2、gamma 1.1 |
| **VTI** | 先算好「減少幻覺」的方向，再沿著它推動 model 每一層的內部狀態 | 圖片 0.9、文字 0.4 |
| **VCD** | 把圖加上雜訊再預測一次，扣掉「看不清楚時也會說」的內容 | alpha 1、noise step 500 |

四種方法的 prompt、題目和生成方式完全相同，差別只在 intervention 本身。

**加 dataset**：在 `mmdiag/data.py` 寫一個回傳 `Item` list 的函式，加上 `@register('名稱')`。
**加方法**：繼承 `interventions/base.py` 的 `Intervention`，在 `interventions/__init__.py` 的 `METHODS` 登記，並在 `configs/default.yaml` 加一段同名設定。

## 5. 寫報告前要知道的事

**VTI 的文字強度是 0.4，不是原作者的 0.9。** 用 0.9 時 Qwen 的輸出會整個壞掉，一直重複。我們的規則是：用原作者的預設值，除非輸出壞掉，那就取不會壞的最大強度。挑選時用的是正式 300 題以外的 48 題，而且**沒有看正確率**，避免對著 benchmark 調參。寫到長度上限的題數：

| baseline | PAI | VCD | VTI 0.3 | **0.4** | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| 1/48 | 1/48 | 2/48 | 1/48 | **2/48** | 7/48 | 18/48 | 36/48 | 44/48 | 48/48 |

**其他超參數是原作者給 LLaVA-1.5 的預設值，沒有針對 Qwen 調過。** 所以結果只能說「這些設定在 Qwen 上的表現」，不能說方法本身沒用。

**Do-You-See-Me 的答案分布很偏。** 例如 `3D_visual_form_constancy` 全部 80 題的答案都是 No。每個題型都猜最常見的答案就有 46.0%，比 baseline 的 39.7% 還高。看到進步時，要先排除只是比較會猜。

**和官方實作的差異**（三種方法都是為 Qwen 重寫的）：

- 全部用 greedy decoding，沒有 repetition penalty。VCD 官方用 sampling，VTI 官方用 beam search。
- VTI 的圖片方向改成對所有 token 取平均。官方是每個位置一個方向，但 Qwen 的圖片 token 數不固定，沒辦法照做。
- VTI 的文字方向是在沒改動過的 model 上算的。官方是先套用圖片方向再算。
- VCD 的雜訊在 Qwen 複製出來的兩個 frame 上相同，否則會互相抵銷。
- PAI 其實包含兩個部分：attention 放大和 decoding 修正。用 `--set pai.use_cfg=false` 可以只看前者。

**和 v5 spec 的差異**：

- v5 的主要 model 是 LLaVA-1.5-7B，這裡先做 Qwen。
- RD-Bench 和 VisualFLIP 還沒放進來，2026-12-16 查的時候都下載不到。
- v5 的其他 intervention family、probe P1–P5 和強度 sweep 都還沒做。

## 6. 錯誤分類

程式寫好了，**但還沒有真的送給 API，所以目前沒有分類結果**。到現在只用假的 API server 測過流程。

要分類的是 2,345 個答錯的回答。寫到長度上限的不送，另外算成 `cut_off`；四種方法中完全相同的回答只判一次。

| 類別 | 判斷方式：最早、而且導致答錯的那個錯誤是什麼 |
|---|---|
| `perception` | 視覺事實第一次講就講錯，或關鍵的東西沒注意到 |
| `memory_access` | 一開始講對，後面引用時變了、漏了 |
| `evidence_utilization` | 關鍵事實都講對了，但答案沒有用到它 |
| `integration` | 個別事實都對也有用到，但沒有正確結合多個條件 |
| `reasoning` | 事實都對，推論、公式或計算錯 |
| `other` | 題目或標準答案有問題、回答其實是對的、沒有內容可判斷 |

完整定義在 `mmdiag/judge.py`，人和 API 看到的是同一份。送給 API 的內容不含方法名稱，避免偏見。

以下都不需要 GPU，也不需要 torch：

```bash
pip install -r requirements-judge.txt
```

**人工標註（不需要 API，現在就能開始）**

```bash
python label_errors.py sheet --n 50         # 產生 label_sheet.html，用瀏覽器打開
python label_errors.py agree labels_amy.json labels_bob.json                 # 兩個人的一致程度
python label_errors.py agree labels_amy.json errors/gemini-4-hydrogen        # 人和某個 AI 的一致程度
```

v5 第 9 節要求兩個人標同一批。標完按 Export 會下載 `labels_<名字>.json`。請各自標，不要先討論。
之後想擴大，用 `--n 100` 重新產生即可：前 50 題相同，同一個瀏覽器標過的會保留。

**用 AI 分類**

三個 model 可選，結果各自存在 `errors/<model>/`，不會混在一起：

| `--model` | 費用 | 會給什麼 |
|---|---|---|
| `claude-opus-5-5`（預設） | 付費，batch 半價 | 類別、理由、引用原句、是否驗證過標準答案 |
| `gemini-4-hydrogen` | 免費額度 | 同上（同一份指示和格式） |
| `gemini-decision-2` | 免費額度 | 只有類別和機率，沒有理由 |

憑證由執行的人自己設定：Claude 用 `ant auth login` 或 `ANTHROPIC_API_KEY`，Gemini 用 `GEMINI_API_KEY`（在 Google AI Studio 申請）。**不要把 key 寫進程式或 commit。** Gemini 免費版送出的內容 Google 可能拿去改進產品。

```bash
# 1. 試跑：只分類標註頁上那 50 題，才能跟人比
python classify_errors.py --sample 50                                   # 只列出會送多少，不花錢
python classify_errors.py --sample 50 --submit                          # Claude，結束時印出實際花費
python classify_errors.py --sample 50 --submit --model gemini-4-hydrogen
python classify_errors.py --sample 50 --submit --model gemini-decision-2

# 2. 比較：每個 AI 跟人的一致程度，對照兩個人彼此的一致程度
python label_errors.py agree labels_amy.json errors/claude-opus-5-5

# 3. 選定一個 model 後跑全部，再看結果
python classify_errors.py --submit --model <選定的>
python error_table.py --errors errors/<選定的>
```

中斷後再下一次同樣的指令就會接著跑，不會重複送。Gemini 免費額度用完時程式會停下，隔天（太平洋時間午夜重置）再跑同一個指令即可。結果在 `errors/<model>/judgments.jsonl`。

**解讀時要注意**

- 這是「看回答文字」做的分類，不是 v5 的 probe（P1–P5）。Model 寫出來的推理不一定是它真正的計算過程，尤其 `memory_access` 和 `evidence_utilization` 只能當近似。
- 任何擾動都會碰巧修好一些題。要看的是**某一類的修好比例是否明顯高於其他類**，而不是「有修好」。
- `error_table.py` 的 p 值沒有校正多重比較，表很大，有幾個低於 0.05 是正常的。
- `--high-confidence` 只看 AI 有把握、而且自己驗證過標準答案的題（Decision 不會驗證，所以這個選項會排除它的全部結果）。結論若在這裡消失，就不要寫進報告。
