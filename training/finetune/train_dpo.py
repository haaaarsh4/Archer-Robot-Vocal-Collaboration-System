#!/usr/bin/env python3
"""Stage B: preference tuning on labelled pairs, on top of the Stage-A adapter.

A reference model and a policy model are loaded separately. The policy is the
merged model plus the SFT adapter plus a fresh LoRA; the reference is the merged
model frozen, which is what the DPO objective compares against. The learning
rate is 1e-6, following the pipeline's own finding that 5e-5 collapsed the
policy into repeating one symbol.

    python training/finetune/train_dpo.py --pilot        # 20 steps, 200 pairs
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = Path("/u50/upadhh1/cree-work/out/export/merged")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def completion_ids(tok, messages: list[dict], answer: str) -> tuple[list[int], int]:
    """Prompt ids and full ids for one answer."""
    prefix = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = prefix + answer + (tok.eos_token or "")
    return (tok(prefix, add_special_tokens=False)["input_ids"],
            tok(full, add_special_tokens=False)["input_ids"])


def sequence_logprob(model, ids: list[int], prompt_len: int) -> "torch.Tensor":
    import torch

    input_ids = torch.tensor([ids], device=model.device)
    with torch.no_grad() if not model.training else torch.enable_grad():
        out = model(input_ids=input_ids)
    logits = out.logits[0, :-1].float()
    targets = input_ids[0, 1:]
    logp = torch.log_softmax(logits, dim=-1)
    token_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(token_lp)
    mask[prompt_len - 1:] = 1.0
    return (token_lp * mask).sum()


def load_pair(argv):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base, adapter, lora_r = argv
    tok = AutoTokenizer.from_pretrained(str(base), trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    kwargs = dict(quantization_config=quant, device_map={"": 0},
                  torch_dtype=torch.bfloat16, attn_implementation="eager")
    policy_base = AutoModelForCausalLM.from_pretrained(str(base), **kwargs)
    policy_base.config.use_cache = False
    policy_base.gradient_checkpointing_enable()
    policy_base.enable_input_require_grads()
    config = LoraConfig(
        r=lora_r, lora_alpha=lora_r * 2, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    # The SFT adapter is loaded into a fresh LoRA of the same shape rather than
    # stacked as a second adapter: same target modules and the same rank, so the
    # state dict maps exactly, and the DPO step then updates one set of weights.
    policy = get_peft_model(policy_base, config)
    state = load_file(str(Path(adapter) / "adapter_model.safetensors"))
    result = set_peft_model_state_dict(policy, state)
    print(f"loaded SFT adapter: {result}")

    reference = AutoModelForCausalLM.from_pretrained(str(base), **kwargs)
    reference.eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    return policy, reference, tok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--adapter", type=Path,
                    default=ROOT / "cree_work_finetune" / "sft_v2_pilot")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data" / "train" / "dpo_v2.jsonl")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "cree_work_finetune" / "dpo_v2")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    if args.pilot:
        args.steps = args.steps or 20
        args.limit = args.limit or 200
        args.out_dir = args.out_dir.with_name(args.out_dir.name + "_pilot")

    import torch
    from transformers import get_cosine_schedule_with_warmup

    random.seed(args.seed)
    pairs = read_jsonl(args.pairs)
    random.shuffle(pairs)
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        print(f"no pairs at {args.pairs}; run build_dpo_pairs.py first")
        return 2
    print(f"{len(pairs)} pairs")

    policy, reference, tok = load_pair((args.base, args.adapter, args.lora_r))
    params = [p for p in policy.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.1f}M")
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95))
    steps = args.steps or len(pairs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, steps // 10), steps)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = args.out_dir / "dpo_log.jsonl"
    log.write_text("", encoding="utf-8")
    policy.train()
    started = time.time()
    order = list(range(len(pairs)))
    random.shuffle(order)
    cursor = 0
    for step in range(1, steps + 1):
        totals = {"loss": 0.0, "margin": 0.0, "acc": 0.0}
        for _ in range(4):  # gradient accumulation of 4
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            row = pairs[order[cursor]]
            cursor += 1
            messages, chosen = row["prompt"], row["chosen"]
            p_ids, c_ids = completion_ids(tok, messages, chosen)
            _p2, r_ids = completion_ids(tok, messages, row["rejected"])
            if max(len(c_ids), len(r_ids)) > args.seq_len:
                continue
            p_len = len(p_ids)
            pi_c = sequence_logprob(policy, c_ids, p_len)
            pi_r = sequence_logprob(policy, r_ids, p_len)
            with torch.no_grad():
                ref_c = sequence_logprob(reference, c_ids, p_len)
                ref_r = sequence_logprob(reference, r_ids, p_len)
            logits = args.beta * ((pi_c - ref_c) - (pi_r - ref_r))
            loss = -torch.nn.functional.logsigmoid(logits) / 4
            loss.backward()
            totals["loss"] += float(loss.detach()) * 4
            totals["margin"] += float((pi_c - pi_r).detach())
            totals["acc"] += float(pi_c > pi_r)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 5 == 0 or step == steps:
            row = {"step": step, "loss": round(totals["loss"], 4),
                   "margin": round(totals["margin"], 4), "acc": round(totals["acc"], 3),
                   "lr": scheduler.get_last_lr()[0]}
            print(json.dumps(row), flush=True)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

    policy.save_pretrained(str(args.out_dir))
    summary = {"pairs": len(pairs), "steps": steps, "beta": args.beta, "lr": args.lr,
               "seconds": round(time.time() - started, 1),
               "loss_log": str(log)}
    (args.out_dir / "pilot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
