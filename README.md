# Do Visual Interventions Help, or Just Reroll the Answer?

MAI（Multimodal AI）Final Project，**Group 23**
報告：*A Controlled Diagnostic Study of PAI, VCD and VTI on Qwen2.5-VL*（另外繳交 PDF）
GitHub：https://github.com/wjustin784/mai-final

我們在 **Qwen2.5-VL-7B-Instruct** 上，比較 baseline 和三種不重新訓練的 visual intervention：**PAI、VCD、VTI**。
重點不在誰分數高，而在每種方法**修好哪些題、弄壞哪些題**，以及這些變化是否多於「無害的改動」（改寫 prompt、隨機 sampling）本來就會造成的變化。

這份程式包含報告用到的**所有程式、模型回答、判題結果和人工標註**。報告裡的數字和圖，**不需要 GPU、也不需要 API key**，用第 2 節的指令就能重新算出來。

---

## 0. 目錄

1. [資料夾內容](#1-資料夾內容)
2. [不用 GPU：重現報告裡的數字](#2-不用-gpu重現報告裡的數字)
3. [用 GPU 重跑模型](#3-用-gpu-重跑模型)
4. [用 API 判題（付費或免費額度）](#4-用-api-判題)
5. [程式架構](#5-程式架構)
6. [方法實作與設定](#6-方法實作與設定)
7. [結果檔格式與看單題回答](#7-結果檔格式與看單題回答)
8. [注意事項與 AI 工具使用聲明](#8-注意事項與-ai-工具使用聲明)

---

## 1. 資料夾內容

| 路徑 | 內容 |
|---|---|
| `run.py`, `mmdiag/` | 主程式：載入資料和模型、套用 intervention、生成並評分 |
| `configs/default.yaml` | 所有超參數（方法強度、decoding、prompt） |
| `results/` | **主實驗**：3 個 benchmark × 4 種方法（baseline / PAI / VCD / VTI）的完整回答，每組 300 題 |
| `runs_boundary/` | **對照組**：同 900 題的改寫 prompt（reworded）、兩次隨機 sampling（sample1/2），以及 `boundary.py` 量的模型內部訊號 |
| `runs_probe/` | **PAI/VCD 探測實驗**：合成場景（無文字／正確描述／錯誤描述）、VLMBias 改圖、PAI 拆解（只 attention boost／只 guidance）、VCD 不同雜訊強度 |
| `results_facts_all/` | **給事實實驗**：在題目前面加上驗證過的視覺事實後重跑（222 題）。`results_facts/` 是第一輪的 39 題 |
| `data/scenes/` | 合成場景的圖片與描述（`make_scenes.py` 產生） |
| `facts/` | 視覺事實：Claude 草稿、兩位組員的審核、最後採用的 `facts_all.json` |
| `errors/` | AI 判題結果（各子資料夾見[第 4 節](#4-用-api-判題)） |
| `labels/` | 人工標註：`human_A.json`、`human_B.json`（50 題錯誤類型）；`gqa_codex.json`（GQA 2,400 個回答的語意評分） |
| `scripts/method_analysis/` | 不靠判題 AI 的 PAI/VCD 行為分析（重複使用事實的比例、視覺用詞、多數或少數等） |
| `tests/` | 單元測試（CPU）與 GPU 檢查 |
| `docs/` | 實驗設計與過程紀錄（見下方），`docs/figures/` 是 `make_figures.py` 產生的圖 |

**`docs/` 裡值得看的文件**

| 文件 | 內容 |
|---|---|
| `docs/results_summary.md` | 主實驗、錯誤分類、對錯是否真的合理、給事實實驗的完整結果（中文） |
| `docs/boundary_experiment.md` | 對照組（noise floor）與模型內部訊號的設計和紀錄 |
| `docs/probe_experiment.md` | 合成場景、VLMBias、PAI 拆解的設計，以及**跑實驗前寫下的預測** |
| `docs/method_analysis_pai_vcd.md`, `docs/NEW_FINDINGS.md` | 從原始回答分析 PAI 和 VCD 的行為 |
| `docs/gqa.md` | GQA 的下載、選題、評分方式 |

**沒有放進這個 zip 的東西**

- 報告和海報的 LaTeX、PDF（`docs/report*/`、`docs/poster/`）另外繳交，不在這裡。唯一保留的是畫報告新圖的 `docs/report_v3/make_figures_v3.py`。
- **GQA 的原始回答**（`results_gqa/`）因為檔案大沒有 commit；GQA 的評分結果在 `labels/gqa_codex.json`，數字見 `docs/gqa.md`。
- 模型權重和 benchmark 資料：第一次執行時會自動從 Hugging Face 下載。

---

## 2. 不用 GPU：重現報告裡的數字

只需要 Python 3.11，以及：

```bash
pip install -r requirements-judge.txt matplotlib    # 不需要 torch
```

以下指令都在專案根目錄執行，只讀已存好的回答和判題結果，**不會呼叫模型或 API**，每個幾秒鐘。

| 報告內容 | 指令 |
|---|---|
| Table 3 正確率、修好／弄壞、McNemar p | `python summarize.py` |
| Figure 1、Table 9 對照組（改寫 prompt、sampling）、Sec. 4.9 模型內部訊號 | `python analyze_boundary.py` |
| Figure 2、Table 5、6、10 合成場景、改圖、PAI 拆解 | `python analyze_probe.py` |
| Table 4、15 給事實實驗 | `python facts_table.py` |
| Table 7 哪些方法特徵通過對照組 | `python analyze_boundary.py`、`python analyze_probe.py`、`scripts/method_analysis/` |
| Table 11 判題 AI 和人的一致程度 | `python label_errors.py agree labels/human_A.json labels/human_B.json`（把第二個檔案換成 `errors/claude-opus-5-5` 或 `errors/gemini-decision-2` 可以比 AI） |
| Table 12、Figure 3 答對的回答中過程正確的比例 | `python correct_table.py` |
| Table 13 錯誤類型 | `python error_table.py --errors errors/gemini-decision-2` |
| Table 14 修好／弄壞的 667 組比較 | `python flip_judge.py --table` |
| 按題型的修好／弄壞 | `python flip_table.py` |
| 報告的新圖（noise floor、scenes） | `python docs/report_v3/make_figures_v3.py`（輸出到 `docs/report_v3/figures/`） |
| 其他圖（正確率、錯誤類型、sound/lucky、facts） | `python make_figures.py`（輸出到 `docs/figures/`） |
| PAI/VCD 行為分析（Sec. 4.5–4.8） | `python scripts/method_analysis/<名稱>.py`，例如 `facts2.py`（事實用詞）、`desc.py`（視覺用詞）、`cnt.py`（多數或少數）、`fragility.py`（弄壞 sound／lucky 答案）、`vcd_photo.py` |

單元測試（不需要 GPU）：

```bash
python -m unittest tests.test_cpu tests.test_judge tests.test_flips tests.test_probe tests.test_boundary tests.test_gqa_scoring
```

---

## 3. 用 GPU 重跑模型

需要一張 24 GB 的 GPU（RTX 3090 實測最高用 19 GB）。模型約 16 GB，和 dataset 一樣會自動下載。

```bash
pip install -r requirements.txt
python -m tests.check_gpu                  # 確認模型和三種方法能正常跑
```

**先試小量**：加 `--out` 寫到新資料夾，才不會覆蓋 repo 裡的結果。

```bash
python run.py --dataset mathvision --method baseline pai --limit 20 --out results_test
python summarize.py --results results_test
```

**完整實驗**（中斷後下同樣指令，會從停下的地方接著跑）

| 實驗 | 指令 |
|---|---|
| 主實驗：3 benchmark × 4 方法 × 300 題 | `bash run_all.sh 300 --out results_new`（RTX 3090 約 6 小時） |
| 對照組與內部訊號 | `bash run_boundary.sh all`（也可以分開跑 `signals`、`reworded`、`sample1`、`sample2`） |
| 合成場景、VLMBias、PAI 拆解、VCD 雜訊 | `bash run_probe.sh`（先跑 `bash run_probe.sh quick` 試幾題；RTX 3090 約 7–8 小時） |
| 給事實實驗 | `python run.py --dataset visualpuzzles mathvision --method baseline pai vcd vti --facts facts/facts_all.json --out results_facts_new` |
| GQA（600 題） | 見 `docs/gqa.md`（需先 `bash scripts/download_gqa.sh`） |

`run_boundary.sh` 和 `run_probe.sh` 預設寫進 `runs_boundary/`、`runs_probe/`；已經跑過的題目會被跳過，所以要從頭重跑請先換資料夾或刪掉舊檔。

其他常用選項：

- `--limit N`：題數。題目依題型按比例抽樣，種子固定；調大時原本的題目會保留。
- `--set key=value --tag 名稱`：改設定並另存，例如
  `python run.py --dataset mathvision --method vcd --limit 300 --set vcd.alpha=0.5 --tag vcd_a0.5`
- 第一次用 VTI 會多花約 5 分鐘計算方向，之後用 cache（`cache/`）。

---

## 4. 用 API 判題

**所有判題結果都已經在 `errors/` 和 `facts/` 裡，重現報告不需要再跑這一節。** 只有想重新判題時才需要。

```bash
pip install -r requirements-judge.txt
```

憑證由執行的人自己設定：Claude 用 `ant auth login` 或 `ANTHROPIC_API_KEY`，Gemini 用 `GEMINI_API_KEY`。**不要把 key 寫進程式或 commit。** 不加 `--submit` 時只列出會送多少、估計費用，不會真的送出。

| `errors/` 子資料夾 | 判什麼 | 判題 AI | 產生指令 |
|---|---|---|---|
| `gemini-decision-2/` | 全部 2,345 個錯誤回答，最早的關鍵錯誤屬於哪一類 | Gemini Decision 2 | `python classify_errors.py --submit --model gemini-decision-2` |
| `claude-opus-5-5/` | 同上，只判人工標註的 50 題，用來驗證判題 AI | Claude Opus 5.5 | `python classify_errors.py --sample 50 --submit` |
| `gemini-decision-2-correct/` | 1,066 個答對的回答，過程是否正確（sound 或 lucky） | Gemini Decision 2 | `python classify_errors.py --correct --submit --model gemini-decision-2` |
| `flips-claude-opus-5-5/` | 667 組「baseline 和方法一對一錯」的回答，錯的那個看錯了什麼。**判題 AI 不知道哪個回答來自哪個方法** | Claude Opus 5.5 | `python flip_judge.py --submit` |
| `gemini-decision-2-facts/`, `-facts-aware/` | 給了事實後仍答錯的回答 | Gemini Decision 2 | `python classify_errors.py --facts facts/facts_all.json ...`（見 `facts_table.py` 開頭說明） |

錯誤類別（定義在 `mmdiag/judge.py`，人和 AI 看的是同一份）：

| 類別 | 最早、而且導致答錯的錯誤是 |
|---|---|
| `perception` | 視覺事實第一次講就講錯，或漏看關鍵的東西 |
| `memory_access` | 一開始講對，後面引用時變了或漏了 |
| `evidence_utilization` | 事實都講對了，但答案沒有用到 |
| `integration` | 個別事實都對，但沒有正確結合多個條件 |
| `reasoning` | 事實都對，推論或計算錯 |
| `other` | 題目或標準答案有問題，或回答其實是對的 |

寫到 1,024 token 上限的回答不送判題，另外算成 `cut_off`。

**人工標註與視覺事實**

- `python label_errors.py sheet --n 50` 產生標註網頁 `label_sheet.html`，按 Export 下載 JSON。兩位組員各自標了同一批 50 題，結果在 `labels/`。
- 視覺事實：`python make_facts.py --submit` 由 Claude 寫草稿（只描述圖上看得到的東西，不能寫答案）。接著用 `python review_facts.py sheet` 產生審核網頁，兩位組員各自審核。`python review_facts.py merge A.json B.json` 只保留兩人都判為正確的題目。

---

## 5. 程式架構

```
run.py                     主程式：載入資料和模型、套用方法、生成、評分、寫結果（可接續）
probe.py                   PAI/VCD 各成分在模型內部的效果（只做 forward pass，不生成）
boundary.py                模型內部訊號：圖片對答案的影響何時出現
summarize.py               正確率與修好／弄壞表
analyze_boundary.py        對照組與內部訊號的表格
analyze_probe.py           合成場景、改圖、拆解的表格
facts_table.py             給事實實驗
error_table.py             各方法修好、引入哪類錯誤
correct_table.py           答對的回答中過程正確的比例
flip_table.py              按題型的修好／弄壞
flip_judge.py              修好／弄壞配對的判題與表格
classify_errors.py         錯誤／正確回答的判題（Claude 或 Gemini，batch）
label_errors.py            人工標註網頁與一致程度（Cohen's kappa）
make_facts.py, review_facts.py   視覺事實的草稿與人工審核
make_scenes.py             產生合成場景
make_figures.py            docs/figures/ 的圖
show.py                    看單題回答
rescore.py, rescore_gqa.py 用存好的回答重新評分（不需 GPU）
check_gqa.py               檢查 GQA 檔案與選題

configs/default.yaml       所有設定
mmdiag/
  data.py                  VisualPuzzles、Do-You-See-Me、MathVision、GQA 的 loader 與抽樣
  probe_data.py            合成場景、VLMBias 的 loader
  gqa.py                   GQA 選題與評分
  model.py                 載入 Qwen、組 prompt
  decode.py                四種方法共用的生成迴圈
  scoring.py               從回答抓出答案並比對
  judge.py                 錯誤類別定義、判題 prompt 與 schema
  batches.py, gemini.py    Claude batch 與 Gemini 的共用流程
  interventions/           base.py（baseline）、pai.py、vcd.py、vti.py、sample.py（隨機 sampling 對照組）
scripts/method_analysis/   不靠判題 AI 的回答分析
tests/                     單元測試；degeneration_sweep.py 是選 VTI 強度用的
```

**加 dataset**：在 `mmdiag/data.py` 寫一個回傳 `Item` list 的函式，加上 `@register('名稱')`。
**加方法**：繼承 `interventions/base.py` 的 `Intervention`，在 `interventions/__init__.py` 的 `METHODS` 登記，並在 `configs/default.yaml` 加一段同名設定。

---

## 6. 方法實作與設定

三種方法都是為 Qwen2.5-VL 重新實作的。所有方法用**同一個 prompt、同樣的題目、同樣的 decoding**（greedy、最多 1,024 個新 token、沒有 repetition penalty），差別只在 intervention 本身。

Prompt：`Think step by step. First state the relevant facts you see in the image, then reason to the answer.` 最後一行要寫 `Answer: <答案>`。

| 方法 | 做法 | 設定 |
|---|---|---|
| **PAI** | (1) 在第 2 層以後，把目前位置對圖片 token 的正 attention 分數放大 1+α 倍；(2) 再用「沒有圖片」的 prompt 做 guidance | α 0.2、γ 1.1、β 0.1 |
| **VCD** | 用乾淨圖片和加雜訊圖片的預測做對比：2 × 乾淨 − 1 × 加雜訊，並加上 plausibility cutoff | α 1、noise step 500、β 0.1 |
| **VTI** | 用 50 張示範圖片事先算好方向，推動 vision encoder 和 LLM 的 hidden state | 圖片 0.9、**文字 0.4** |
| 對照組：改寫 prompt | 換一個意思相同的 prompt（`prompt=cot_reworded`） | – |
| 對照組：sampling | 在 plausible token 中依機率隨機抽（temperature 1，cutoff 同 PAI/VCD），抽兩次（`sample1`、`sample2`） | – |

**超參數是原作者給 LLaVA-1.5 的預設值，沒有為 Qwen 調整**，只有 VTI 的文字強度例外：原本的 0.9 會讓 Qwen 一直重複、輸出壞掉。我們在正式題目以外的 48 題上，**不看正確率**，取不會壞掉的最大強度。下表是各設定寫到長度上限的題數：

| baseline | PAI | VCD | VTI 0.3 | **0.4** | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| 1/48 | 1/48 | 2/48 | 1/48 | **2/48** | 7/48 | 18/48 | 36/48 | 44/48 | 48/48 |

**和官方實作的差異**

- 全部用 greedy decoding。VCD 官方用 sampling，VTI 官方用 beam search。
- VTI 的圖片方向改成對所有圖片 token 取平均，因為 Qwen 的圖片 token 數不固定。文字方向是在沒有修改過的模型上算的。
- VCD 的雜訊在 Qwen 複製出來的兩個 frame 上相同，否則會互相抵銷。
- PAI 可以拆開跑：`--set pai.use_cfg=false` 只做 attention 放大，`--set pai.use_attn=false` 只做 guidance。

---

## 7. 結果檔格式與看單題回答

每個結果檔是 `<資料夾>/<dataset>/<方法>.jsonl`，一行一題；旁邊的 `<方法>.config.json` 是那次執行的完整設定。

| 欄位 | 意思 |
|---|---|
| `id`, `question`, `options`, `prompt` | 題號、題目、選項、實際送進模型的文字 |
| `answer` / `extracted` | 標準答案／從回答抓出的答案（抓不到是 `null`） |
| `correct` | 是否答對 |
| `response` | 模型的完整回答，包含推理過程 |
| `truncated`, `n_tokens`, `sec` | 是否寫到長度上限、回答長度、秒數 |
| `meta` | 題型、難度等 |

```bash
python show.py visualpuzzles                          # 每種方法修好／弄壞了哪些題
python show.py visualpuzzles --method pai --fixed     # PAI 修好的題（--broke 是弄壞的）
python show.py mathvision mathvision_59               # 某一題：四種方法的完整回答
python summarize.py --by category                     # 依題型細分
```

Dataset 名稱：`visualpuzzles`、`doyouseeme`、`mathvision`、`gqa`，以及探測實驗的 `scenes_none`、`scenes_correct`、`scenes_wrong`、`vlmbias`、`vlmbias_original`。

---

## 8. 注意事項與 AI 工具使用聲明

**解讀結果時要注意**

- 只測了一個模型，而且用預設強度，調過強度的方法可能表現不同。
- 錯誤類型是「看回答文字」判的；模型寫出的推理不一定是它真正的計算過程。
- Do-You-See-Me 的答案分布很偏（每個題型都猜最常見的答案就有 46.0%），看到進步時要先排除只是比較會猜。
- 多數表格的 p 值沒有校正多重比較；報告中只有 VTI 在 GQA 的下降通過 Holm 校正。

**AI 工具使用**

- **判題**：Gemini Decision 2 判全部錯題的類型和答對回答的合理性；Claude Opus 5.5 判 667 組修好／弄壞配對，以及 50 題的驗證。兩者都和人工標註比較過（報告 Table 11）。
- **GQA 評分**：Codex 審閱 2,400 個回答是否與標準答案語意相同。
- **視覺事實**：Claude 寫草稿，兩位組員逐題審核修正後才使用。
- **程式與寫作**：Claude（Claude Code）協助撰寫程式、分析和報告。所有數字都由本 repo 的程式從存好的結果算出。
