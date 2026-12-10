# Open-model generator (Qwen2.5-7B): baseline, then SFT and DPO

Only the answer generator changes: plans and passages are the recorded ones, so an open model and gpt-4o-mini answer
from the SAME passages and are graded by the same judge and grounding check. The GPU work runs on Kaggle; everything
else runs here.

```
Mac:     export_prompts.py  ──► prompts.jsonl ──► Kaggle dataset
Kaggle:  kaggle/generate/generate.py (Qwen on 2× T4) ──► answers.jsonl
Mac:     grade_answers.py answers.jsonl ──► the judge + check_answer, next to gpt-4o-mini
```

## Zero-shot baseline (no training)

1. Export (offline, free): `uv run python finetune/export_prompts.py --split dev`
   → `data/finetune/dev/kaggle/prompts.jsonl` (59 prompts; 3 dev questions are refused before generation).
2. Upload it as a private Kaggle dataset (`kaggle datasets create -p data/finetune/dev/kaggle`, with a
   `dataset-metadata.json` there).
3. On Kaggle: new notebook → paste `kaggle/generate/generate.py` → Add Input: the dataset → Settings: Accelerator
   **GPU T4 x2**, Internet **on** → Run All (~20–30 min) → download `answers.jsonl` from the Output panel.
4. Grade: `uv run python finetune/grade_answers.py answers.jsonl --split dev --label qwen2.5-7b`

Self-test: grading gpt-4o-mini's own recorded answers through this script reproduces
`eval/baseline_e2e_dev_gpt-5.4-mini.json` exactly (correct 0.870, faithfulness 0.968, grounding 49/49).

## Rules

- test3 is spent; don't train or tune on any golden split. Fine-tuned models get a new held-out set (test4), written
  before training.
- Training data comes from companies that are not in the eval corpus.
- SFT targets come from open models (OpenAI's terms restrict training competing models on its outputs).
