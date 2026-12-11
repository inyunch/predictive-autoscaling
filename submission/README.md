# CMSE 831 期末繳交包

| 檔案 | 用途 | 交到哪裡 |
|---|---|---|
| `CMSE831_FinalProject.ipynb` | 依課程模板整理的 notebook（Background / Methodology / Results / Discussion / References），所有程式碼都在裡面，已執行並含輸出 | **D2L → Final Project** |
| `CMSE831_FinalProject_Slides.pdf` | 投影片 PDF（7 頁，用 241.potx 模板） | **D2L → Final Project** |
| `CMSE831_FinalProject_Slides.pptx` | 可編輯的投影片，講稿在每頁的備忘稿 | 錄影用，不用交 |
| `Speaker_Script.md` | 英文講稿，約 7 分鐘（905 字） | 錄影用，不用交 |
| `make_notebook.py` | 從 `src/` 自動組出 notebook 的腳本 | 不用交 |

## 繳交前要改的地方

1. **名字**：把 `[Your Name]` 換成你的名字
   - 投影片第 1 頁（標題頁）和第 1 頁備忘稿
   - Notebook 第一格 `### ✅ [Your Name]`
2. **生成式 AI 聲明**：Notebook 最後 References 第 7 點。課程規定用了 AI 必須註明，請依你實際使用的情況改寫。
3. 改完投影片後重新匯出 PDF（PowerPoint：檔案 → 匯出 → PDF）。

## 繳交清單

- [ ] D2L「Final Project」上傳 `CMSE831_FinalProject.ipynb` 和 `CMSE831_FinalProject_Slides.pdf`
- [ ] 錄影 ≤ 8 分鐘（評分標準寫 7 分鐘簡報；講稿約 6.5–7 分鐘）
- [ ] 上傳影片到 MSU Mediaspace：https://mediaspace.msu.edu/
- [ ] 在老師的 Google Sheet 找到你的名字那一列（第二欄），貼上影片連結和 1–2 句專題描述（見下）
- [ ] 看你那一列最後 6 欄指定的 6 位同學的影片，用 Google Form 給回饋（只有老師看得到）

## 給 Google Sheet 的 1–2 句描述

> I forecast real Azure Functions traffic with a Poisson regression fitted by seven optimizers written from scratch, derive the budget-optimal capacity allocation from the KKT conditions, and replay held-out traffic to compare predictive against reactive autoscaling. Predictive scaling saves about 20% at equal overload on periodic apps but has no reliable edge on bursty ones.

## 評分標準對照

| 評分項目 | 對應 |
|---|---|
| 簡報 7 分鐘、7–8 頁、標題頁含名字與課號 | 7 頁；標題頁有 `[Your Name]` 和 CMSE 831 |
| 問題、計算方法、答案 | 第 2 頁問題 → 第 3–6 頁方法與結果 → 第 7 頁量化答案 |
| 圖文並茂、避免大段文字 | 每頁有圖或數字卡片，條列式 |
| Notebook 四段結構 + 註解程式碼 | Background / Methodology（含全部程式碼）/ Results / Discussion and Conclusion / References |
| Discussion 要有量化答案、遇到的困難、下次會怎麼做 | 都有，在 Discussion and Conclusion |

## 重新產生 notebook

```bash
python submission/make_notebook.py
jupyter nbconvert --to notebook --execute --inplace submission/CMSE831_FinalProject.ipynb
```

需要 numpy、pandas、scipy、matplotlib 和 jupyter，在專案根目錄執行（會讀 `data/series.npz`）。執行約 30 秒，結果寫到 `notebook_outputs/`，和 `results/` 的數字完全相同。
