from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn as nn
from loguru import logger

from translation.dataset import BOS_ID, EOS_ID, PAD_ID
from translation.model import TransformerMT

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CORPUS = Path("data/processed/parallel_cr_en_clean.jsonl")
SPM = "data/models/spm.model"
EVAL_PAIRS = Path("data/eval/parallel_test_110.jsonl")
OUT = Path("data/models/transformer_mt_candidate.pt")

MODEL_CONFIG = {
    "d_model": 256, "nhead": 4, "num_encoder_layers": 3,
    "num_decoder_layers": 3, "dim_feedforward": 512, "dropout": 0.2, "max_len": 128,
}
MAX_LEN = MODEL_CONFIG["max_len"]


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())

def load_pairs(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if str(r.get("cree", "")).strip() and str(r.get("english", "")).strip()]

def exclude_eval(rows: list[dict]) -> tuple[list[dict], int]:
    if not EVAL_PAIRS.exists():
        return rows, 0
    held = {norm(r["cree"]) for r in load_pairs(EVAL_PAIRS)}
    held |= {norm(r["english"]) for r in load_pairs(EVAL_PAIRS)}
    kept = [r for r in rows if norm(r["cree"]) not in held]
    return kept, len(rows) - len(kept)

def encode(sp: spm.SentencePieceProcessor, text: str) -> list[int]:
    ids = sp.encode(text.strip(), out_type=int)[: MAX_LEN - 2]
    return [BOS_ID] + ids + [EOS_ID]

def load_morfessor():
    config_path = Path(SPM.rsplit(".", 1)[0] + "_config.json")
    if not config_path.exists():
        return None
    try:
        config = json.loads(config_path.read_text())
    except json.JSONDecodeError:
        return None
    if not config.get("use_morfessor"):
        return None
    from translation.cree_morfessor import get_model

    logger.info("Morfessor pre-segmentation enabled for Cree input (matches the served model)")
    return get_model()

def encode_source(sp: spm.SentencePieceProcessor, text: str, morfessor=None) -> list[int]:
    if morfessor is not None:
        from translation.cree_morfessor import segment_cree_text

        text = segment_cree_text(text, morfessor)
    return encode(sp, text)

def make_batches(pairs: list[tuple[list[int], list[int]]], batch_size: int, generator: random.Random):
    order = list(range(len(pairs)))
    generator.shuffle(order)
    chunk = batch_size * 20
    for start in range(0, len(order), chunk):
        part = order[start:start + chunk]
        part.sort(key=lambda i: len(pairs[i][0]))
        for b in range(0, len(part), batch_size):
            idx = part[b:b + batch_size]
            srcs = [pairs[i][0] for i in idx]
            tgts = [pairs[i][1] for i in idx]
            max_src = max(len(s) for s in srcs)
            max_tgt = max(len(t) for t in tgts)
            src = torch.full((len(idx), max_src), PAD_ID, dtype=torch.long)
            tgt = torch.full((len(idx), max_tgt), PAD_ID, dtype=torch.long)
            for i, (s, t) in enumerate(zip(srcs, tgts)):
                src[i, :len(s)] = torch.tensor(s)
                tgt[i, :len(t)] = torch.tensor(t)
            yield src, tgt

@torch.no_grad()
def greedy(model: TransformerMT, sp: spm.SentencePieceProcessor, source: str, max_len: int = 96,
           morfessor=None) -> str:
    ids = encode_source(sp, source, morfessor)
    src = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    memory, src_pad = model.encode(src)
    out = [BOS_ID]
    for _ in range(max_len):
        tgt = torch.tensor([out], dtype=torch.long, device=DEVICE)
        logits = model.decode_step(tgt, memory, src_pad)[:, -1, :]
        nxt = int(logits.argmax(-1))
        if nxt == EOS_ID:
            break
        out.append(nxt)
    return sp.decode([i for i in out[1:] if i not in (BOS_ID, EOS_ID, PAD_ID)])

def heldout_chrf(model: TransformerMT, sp: spm.SentencePieceProcessor,
                 rows: list[dict], limit: int = 0, morfessor=None) -> float:
    import sacrebleu

    sample = rows[:limit] if limit else rows
    model.eval()
    hyps = [greedy(model, sp, r["cree"], morfessor=morfessor) for r in sample]
    refs = [r["english"] for r in sample]
    return round(float(sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score), 2)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--eval-limit", type=int, default=0,
                    help="Score only the first N held-out rows per epoch (0 = all).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=SPM)
    morfessor = load_morfessor()
    rows, removed = exclude_eval(load_pairs(args.corpus))
    logger.info(f"{len(rows)} training pairs ({removed} held-out rows removed), vocab {sp.get_piece_size()}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    val_n = max(20, int(len(rows) * args.val_fraction))
    val_rows, train_rows = rows[:val_n], rows[val_n:]
    train_pairs = [(encode_source(sp, r["cree"], morfessor), encode(sp, r["english"]))
                   for r in train_rows]

    model = TransformerMT(vocab_size=sp.get_piece_size(), **MODEL_CONFIG).to(DEVICE)
    logger.info(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98),
                                  eps=1e-9, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.1)

    best = -1.0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for src, tgt in make_batches(train_pairs, args.batch_size, rng):
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            optimiser.zero_grad()
            logits = model(src, tgt[:, :-1])
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += float(loss.item())
            seen += 1

        score = heldout_chrf(model, sp, val_rows, args.eval_limit, morfessor)
        logger.info(f"epoch {epoch}/{args.epochs} loss={total / max(1, seen):.4f} "
                    f"val_chrf++={score:.2f} ({time.perf_counter() - started:.0f}s)")
        if score > best:
            best = score
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state": model.state_dict(),
                "vocab_size": sp.get_piece_size(),
                "model_config": dict(MODEL_CONFIG),
                "heldout_chrf_pp": best,
                "trained_on": str(args.corpus),
                "epochs": epoch,
            }, args.out)
            logger.info(f"saved {args.out} at held-out chrF++ {best:.2f}")

    final = heldout_chrf(model, sp, val_rows, morfessor=morfessor)
    print(json.dumps({"out": str(args.out), "best_val_chrf_pp": best,
                      "final_state_chrf_pp": final,
                      "epochs": args.epochs, "pairs": len(train_rows),
                      "val_pairs": len(val_rows)}, indent=1))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
