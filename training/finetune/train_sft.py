#!/usr/bin/env python3
"""Stage A: QLoRA supervised fine-tune of the shipped archer model.

The starting point is the *merged* build the app already serves
(`cree-work/out/export/merged`), not the bare Qwen base: it carries the Cree
tokenizer graft and everything the previous run learned. Training a fresh
adapter on the base model would throw that away and call the result an
improvement.

LoRA rather than a full fine-tune, for four reasons specific to this machine:
a 14B in nf4 fits one 80 GB card with room for activations; the instruction
set is about 4k rows, far too small to justify updating 14B parameters; LoRA
adapters can be merged into the same fp16 copy the export already produces; and
the previous run's adapter can be compared against the new one without keeping
two full models. Rank 32 (half the previous run's 64) because the new signal is
vocabulary and refusal behaviour, not a new language: a high rank on 4k rows
mostly memorises them.

    # pilot: ~60 steps, a subset, loss and samples printed, no export
    python training/finetune/train_sft.py --pilot

    # full run (only after the pilot is approved)
    python training/finetune/train_sft.py --epochs 2 --out-dir cree-work/finetune/sft_v2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = Path("/u50/upadhh1/cree-work/out/export/merged")
DEFAULT_DATA = ROOT / "data" / "train"

PROMPTS = [
    "What is the Cree word for dog?",
    "How do you say water in Cree?",
    "What does maskwa mean in English?",
    "Translate into Plains Cree (SRO):\nthe children are playing outside",
    "Translate into English:\nniwîcêwâkan sîpiy",
    "What is the Cree word for wifi?",
    "Is pîhcâyihk a Plains Cree word?",
    "What is the Cree word for tractor?",
]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_example(tok, messages: list[dict], seq_len: int) -> dict | None:
    """Token ids with loss only on the assistant turn."""
    try:
        prefix = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception:
        return None
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if len(f_ids) > seq_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    if all(x == -100 for x in labels):
        return None
    return {"input_ids": f_ids, "labels": labels[: len(f_ids)]}


class ChatSet:
    def __init__(self, rows: list[dict], tok, seq_len: int):
        self.examples = []
        dropped = 0
        for row in rows:
            ex = build_example(tok, row["messages"], seq_len)
            if ex is None:
                dropped += 1
            else:
                self.examples.append(ex)
        self.dropped = dropped

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> dict:
        return self.examples[i]


def collate(batch: list[dict], pad_id: int) -> dict:
    import torch

    width = max(len(b["input_ids"]) for b in batch)
    ids, labels, mask = [], [], []
    for b in batch:
        n = len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * (width - n))
        labels.append(b["labels"] + [-100] * (width - n))
        mask.append([1] * n + [0] * (width - n))
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }


def load_model(base: Path, lora_r: int, lora_alpha: int, lora_dropout: float):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(base), quantization_config=quant, device_map={"": 0},
        torch_dtype=torch.bfloat16, attn_implementation="eager",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    config = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, config)
    return model, tok


def sample(model, tok, prompts: list[str], max_new: int = 48) -> list[dict]:
    import torch

    was_training = model.training
    model.eval()
    out = []
    system = None
    for row in READ_ROWS_FOR_SYSTEM:
        system = row["messages"][0]["content"]
        break
    system = system or "You are a helpful Plains Cree assistant."
    for prompt in prompts:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id,
                                 eos_token_id=tok.eos_token_id)
        answer = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        out.append({"prompt": prompt, "answer": answer})
    if was_training:
        model.train()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA / "sft_v2_train.jsonl")
    ap.add_argument("--val", type=Path, default=DEFAULT_DATA / "sft_v2_val.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "cree_work_finetune" / "sft_v2")
    ap.add_argument("--pilot", action="store_true", help="60 steps on a 1,200-row subset")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--save-every", type=int, default=0)
    args = ap.parse_args()

    global READ_ROWS_FOR_SYSTEM
    random.seed(args.seed)

    import torch
    from transformers import get_cosine_schedule_with_warmup

    if args.pilot:
        args.max_steps = args.max_steps or 60
        args.max_rows = args.max_rows or 1200
        args.seq_len = min(args.seq_len, 1024)
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "_pilot")

    rows = read_jsonl(args.data)
    READ_ROWS_FOR_SYSTEM = rows
    if args.max_rows:
        random.shuffle(rows)
        rows = rows[: args.max_rows]
    val_rows = read_jsonl(args.val)[:48]

    started = time.time()
    model, tok = load_model(args.base, args.lora_r, args.lora_alpha, args.lora_dropout)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"base {args.base}")
    print(f"trainable {trainable / 1e6:.1f}M of {total / 1e9:.2f}B ({100 * trainable / total:.2f}%)")

    before = sample(model, tok, PROMPTS)
    train_set = ChatSet(rows, tok, args.seq_len)
    val_set = ChatSet(val_rows, tok, args.seq_len)
    print(f"rows {len(train_set)} train (dropped {train_set.dropped} over {args.seq_len} tokens), "
          f"{len(val_set)} val")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(train_set) / (args.micro_batch * args.grad_accum))
    if args.max_steps:
        total_steps = args.max_steps
    else:
        total_steps = max(1, int(steps_per_epoch * args.epochs))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(1, int(total_steps * 0.03)), total_steps)

    model.train()
    order = list(range(len(train_set)))
    random.shuffle(order)
    cursor = 0
    running, running_n = 0.0, 0
    tokens_seen = 0
    step_started = time.time()
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, total_steps + 1):
        micro_losses = []
        for _ in range(args.grad_accum):
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            batch = [train_set[i] for i in order[cursor:cursor + args.micro_batch]]
            cursor += args.micro_batch
            batch = collate(batch, tok.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            tokens_seen += int(batch["attention_mask"].sum().item())
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()
            micro_losses.append(float(out.loss.detach()))
            running += float(out.loss.detach())
            running_n += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 5 == 0 or step == total_steps:
            seconds = time.time() - step_started
            row = {"step": step, "loss": round(running / max(1, running_n), 4),
                   "lr": scheduler.get_last_lr()[0], "tokens": tokens_seen,
                   "tok_per_s": round(tokens_seen / max(1e-9, seconds))}
            print(json.dumps(row), flush=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            running, running_n = 0.0, 0
            if args.save_every and step % args.save_every == 0:
                model.save_pretrained(str(args.out_dir / f"checkpoint-{step}"))

    model.save_pretrained(str(args.out_dir))
    tok.save_pretrained(str(args.out_dir))

    # held-out loss and samples
    model.eval()
    val_loss, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_set), 4):
            batch = collate([val_set[j] for j in range(i, min(i + 4, len(val_set)))], tok.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            val_loss += float(model(**batch).loss)
            n += 1
    after = sample(model, tok, PROMPTS)
    summary = {
        "base": str(args.base),
        "rows": len(train_set),
        "steps": total_steps,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "seq_len": args.seq_len,
        "trainable_params": trainable,
        "val_loss": round(val_loss / max(1, n), 4),
        "train_seconds": round(time.time() - started, 1),
        "before": before,
        "after": after,
    }
    (args.out_dir / "pilot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rows", "steps", "val_loss", "train_seconds")},
                     indent=1))
    for b, a in zip(before, after):
        print(f"\nQ: {b['prompt']}\n  base: {b['answer']}\n  new : {a['answer']}")
    print(f"\nadapter -> {args.out_dir}")
    return 0


READ_ROWS_FOR_SYSTEM: list[dict] = []

if __name__ == "__main__":
    raise SystemExit(main())
