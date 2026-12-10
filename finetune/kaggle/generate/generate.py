"""Kaggle: answer the exported prompts with an open model. Settings: Accelerator "GPU T4 x2", Internet on.

Input:  the dataset holding prompts.jsonl (finetune/export_prompts.py), attached to this notebook.
Output: /kaggle/working/answers.jsonl  {"id", "answer", "input_tokens", "output_tokens", "seconds"}

Greedy decoding (like the gpt-4o-mini eval run at temperature 0), fp16 split across both T4s. ADAPTER: a LoRA adapter
(a Hugging Face repo or a /kaggle/input path) on top of MODEL, for the fine-tuned runs later; empty = the base model.
"""
import glob
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-7B-Instruct")
ADAPTER = os.environ.get("ADAPTER", "")
MAX_NEW_TOKENS = 600  # the app's MAX_OUTPUT_TOKENS
BATCH = 4

gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("GPUs:", gpus)
if len(gpus) < 2:
    raise SystemExit("Select Accelerator 'GPU T4 x2' in the notebook settings: a 7B model in fp16 needs both GPUs")

paths = glob.glob("/kaggle/input/**/prompts.jsonl", recursive=True)
if not paths:
    raise SystemExit("Attach the dataset with prompts.jsonl (Add Input → Your Datasets)")
with open(paths[0]) as f:
    rows = [json.loads(line) for line in f]
print(f"{len(rows)} prompts from {paths[0]}")

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")
if ADAPTER:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()

texts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in rows]
order = sorted(range(len(rows)), key=lambda i: len(texts[i]))  # similar lengths per batch: less padding
out = {}
for b in range(0, len(order), BATCH):
    idx = order[b:b + BATCH]
    enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
    t = time.perf_counter()
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id)
    secs = (time.perf_counter() - t) / len(idx)
    for j, i in enumerate(idx):
        new = gen[j, enc["input_ids"].shape[1]:]
        n_out = int((new != tok.pad_token_id).sum())
        out[i] = {"id": rows[i]["id"], "answer": tok.decode(new, skip_special_tokens=True).strip(),
                  "input_tokens": int(enc["attention_mask"][j].sum()), "output_tokens": n_out, "seconds": secs}
    print(f"  {min(b + BATCH, len(order))}/{len(order)} answered")

with open("/kaggle/working/answers.jsonl", "w") as f:
    for i in range(len(rows)):
        f.write(json.dumps({**out[i], "model": MODEL, "adapter": ADAPTER}) + "\n")
print("wrote /kaggle/working/answers.jsonl; first answer:\n", out[0]["answer"][:500])
