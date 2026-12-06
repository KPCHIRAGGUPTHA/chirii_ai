# S7 training on Kaggle (owner runs it)

**Not before:** the owner has checked the sample of Hinglish template sentences in
`chirii/data/s7/SAMPLE_HINGLISH_15.md` (5 Dec; the earlier owner's checks are `CHECK_OWNER_20_round*.md`) and said go
(`chirii/PLAN.md`, S7). The data is fictional and was built and checked on the laptop; nothing personal goes to
Kaggle.

## 1. Upload the data (once)

1. On kaggle.com: **Datasets → New Dataset**, name it `chirii-s7-data`, visibility **Private**.
2. Upload exactly these three files from `C:\dev\chirii_ai\chirii\data\s7\`: `train.jsonl`, `val.jsonl`,
   `manifest.json`. The notebook stops if their SHA-256 differs from the manifest.
3. The notebook finds the files itself: Kaggle mounts a dataset under a longer path than
   `/kaggle/input/chirii-s7-data` (run 1 stopped at cell 3, "manifest not found"), so cell 2 sets
   `DATA = next(p.parent for p in Path("/kaggle/input").rglob("manifest.json"))`.

## 2. Run the notebook

1. **Code → New Notebook → File → Import Notebook**, and choose `chirii/gpu/s7/s7_lora.ipynb`.
2. Right panel:
   - **Add Input** → your dataset `chirii-s7-data`;
   - **Accelerator** → GPU T4 x2 (or P100);
   - **Internet** → On (needed for the base model and the pip packages; it needs a phone-verified Kaggle account).
3. **Run All**. Expected: about 1–3 hours on a T4, depending on the final data size. Training stops with an error if
   the data was changed after the check.

## 3. Bring the results back

From the notebook's **Output** (`/kaggle/working`), download:
- `chirii-s7-f16.gguf` (about 3.1 GB) and the SHA-256 printed by the last cell;
- `train_report.json` (settings, base revision, data hashes, losses);
- the `adapter/` folder (small; kept for the record).

Put them in `C:\dev\chirii_ai\models\qwen_s7\` (git ignores `models/`). Then, on the laptop, check the download's
SHA-256 and make the Q8_0:

```powershell
(Get-FileHash C:\dev\chirii_ai\models\qwen_s7\chirii-s7-f16.gguf -Algorithm SHA256).Hash
```
```powershell
C:\dev\chirii_ai\models\llama.cpp\b12359\llama-quantize.exe C:\dev\chirii_ai\models\qwen_s7\chirii-s7-f16.gguf C:\dev\chirii_ai\models\qwen_s7\chirii-s7-q8_0.gguf Q8_0
```

Commit `train_report.json` (into `chirii/results/s7/`), and give the builder the hashes. The builder records them in
`chirii/data/SOURCES.md`, then runs the S7 bars (`chirii/CRITERIA.md`) once.

## If Kaggle is not available

The same notebook runs on lab PC 30 (RTX A2000 12 GB) before 30 December: run it with Jupyter, and set `DATA` in the
second cell to the folder holding the three files.
