# S7 bar 4: GSM8K on Kaggle (owner runs it)

Scores plain Qwen2.5-1.5B-Instruct and the S7 fine-tune on all 1,319 GSM8K test questions, in one Kaggle session, at
the `chirii/CRITERIA.md` settings: lm-evaluation-harness 0.4.13, 0-shot, chat template, greedy, 256 new tokens,
"flexible-extract" score; float32, batch 16, seed 1234 and repetition_penalty 1.0, as in the December GPU job
(`chirii/gpu/benchmarks/run_benchmarks.sh`). Bar: the fine-tune within 2 points of plain Qwen.

Nothing personal goes to Kaggle: the only upload is the model file. GSM8K and plain Qwen are downloaded by the notebook.

## 1. Upload the model (once)

1. On kaggle.com: **Datasets → New Dataset**, name it `chirii-s7-f16`, visibility **Private**.
2. Upload one file: `C:\dev\chirii_ai\models\qwen_s7\chirii-s7-f16.gguf` (3,093,669,184 bytes). The notebook stops
   unless its SHA-256 is `3ce6751f4d1ca68bec87c6542a8b918502ad7a6565aa04414c8bbed2a969776e` (`chirii/data/SOURCES.md`).
3. The notebook finds the file itself, wherever Kaggle mounts the dataset.

## 2. Run the notebook

1. **Code → New Notebook → File → Import Notebook**, and choose `chirii/gpu/s7/s7_gsm8k.ipynb`.
2. Right panel:
   - **Add Input** → your dataset `chirii-s7-f16`;
   - **Accelerator** → GPU T4 x2 (the two models then run side by side, one per GPU);
   - **Internet** → On (pip, plain Qwen and GSM8K).
3. **Run All** (or **Save Version → Save & Run All** so it keeps running with the browser closed).

What the cells do:
- check lm-eval is 0.4.13 and the GGUF's SHA-256;
- turn the GGUF into a Hugging Face model (exact; the tokenizer and chat template come from plain Qwen at the training
  revision `989aa79…`) and compare every weight with plain Qwen. It stops if a tensor differs by more than a LoRA can
  change it, which would mean a wrongly converted file;
- run GSM8K for both models;
- write `gsm8k_report.json`: both scores with standard errors, the difference in points, pass or fail against the
  2-point bar, and the paired comparison (questions only one model got right, exact McNemar p).

Expected time: about 1–1.5 hours with T4 x2 (about twice that with one GPU).

## 3. Bring the results back

From the notebook's **Output** (`/kaggle/working`), download:
- `gsm8k_report.json`;
- the `gsm8k/` folder (lm-eval's results and every question's answer, for the record);
- `gsm8k_plain.log` and `gsm8k_s7.log` if a run failed.

Put them in `C:\dev\chirii_ai\chirii\results\s7\gsm8k\` and tell the builder. The builder adds bar 4 to the S7
report and applies the ship rule. **Run it once**; if a cell fails before the GSM8K runs finish, fix the cause and
run it again (no score has been seen yet), and say what failed.
