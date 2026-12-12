"""Ask the finished model the questions the app actually receives.

CreeBench measures translation on 110 held-out pairs. It does not measure the
things a visitor notices in the first minute: whether the reply comes back in
the language they wrote in, whether a meaning question about a Cree word is
answered in English, whether an invented word is declined instead of glossed,
and whether a Cree sentence contains English words or words that do not exist.

This script loads the same weights the app serves (4-bit base, grafted Cree
embeddings, the newest finished adapter) and runs a fixed set of probes through
`chat.archer_prompt.route`, so the prompt shape is the serving shape. Every
reply is graded on:

    language    the language of the reply against the language expected
    validity    share of Cree words attested in the lexicon
    code switch English words inside a Cree reply
    echo        reply repeats the question instead of answering it

Run it with the venv that has transformers and bitsandbytes:

    CREE_PROFILE=big CUDA_VISIBLE_DEVICES=3 \
        ~/cree-venv/bin/python tools/cree_behaviour_probe.py

It writes out/behaviour_probe.json next to the training work folder and prints
one line per probe. Nothing is trained and no checkpoint is moved.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WORK = Path(os.environ.get("CREE_WORK", Path.home() / "cree-work")).expanduser()
PROC = WORK / "processed"
CKPT = WORK / "checkpoints"

import torch                                                    # noqa: E402
from peft import PeftModel                                      # noqa: E402
from transformers import (                                      # noqa: E402
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
)

from chat.archer_prompt import ARCHER_SYSTEM_PROMPT, route      # noqa: E402
from chat.language_id import language_of                        # noqa: E402


def _orthography():
    """The training cell's own converter, executed as a module.

    The cell relies on 01_setup for `re` and `unicodedata`, and its asserts are
    the canonical atim/tânisi checks. Running the same file means this probe
    measures the script the model was trained on, not a second copy of it.
    """
    import unicodedata

    path = ROOT / "training" / "cree_llm" / "cells" / "02_orthography.py"
    namespace = {"__name__": "cree_orthography_cell", "re": re,
                 "unicodedata": unicodedata}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace["to_sro"]


to_sro = _orthography()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def base_folder() -> Path:
    pattern = str(WORK / "hf" / "hub" / "models--Qwen--Qwen2.5-14B-Instruct" / "snapshots" / "*")
    found = sorted(p for p in glob.glob(pattern) if (Path(p) / "config.json").exists())
    if not found:
        raise SystemExit(f"no Qwen2.5-14B-Instruct snapshot under {pattern}")
    return Path(found[-1])


def adapter_folder(name: str) -> Path:
    folder = CKPT / name
    if not (folder / "adapter_config.json").exists():
        raise SystemExit(f"{folder} has no adapter_config.json")
    return folder


def load(adapter: str, gpu: int):
    torch.cuda.set_device(gpu)
    tok = AutoTokenizer.from_pretrained(PROC / "tokenizer")
    dtype = torch.bfloat16

    kwargs = {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
    }
    try:
        kwargs["dtype"] = dtype
    except Exception:  # pragma: no cover - older transformers
        kwargs["torch_dtype"] = dtype

    from transformers import modeling_utils

    modeling_utils.caching_allocator_warmup = lambda *a, **k: None
    base = AutoModelForCausalLM.from_pretrained(str(base_folder()), **kwargs)

    saved = torch.load(PROC / "grafted_embeddings.pt", map_location="cpu", weights_only=True)
    start, rows = int(saved["start"]), saved["rows"]
    need = start + rows.shape[0]
    if base.get_input_embeddings().weight.shape[0] < need:
        base.resize_token_embeddings(len(tok))
    for module in (base.get_input_embeddings(), base.get_output_embeddings()):
        if module is None or module.weight.shape[0] < need:
            continue
        with torch.no_grad():
            module.weight[start:need] = rows.to(module.weight.dtype)

    model = PeftModel.from_pretrained(base, str(adapter_folder(adapter)))
    model.eval()
    model.config.use_cache = True
    return model, tok


@torch.no_grad()
def ask(model, tok, prompt: str, max_new_tokens: int = 110) -> str:
    text = tok.apply_chat_template(
        [{"role": "system", "content": ARCHER_SYSTEM_PROMPT},
         {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_EN = frozenset(
    "the a an and or but if then of to in on at for with from by is are was were "
    "be been being this that these those it its he she they you we i me my not no "
    "do does did have has had can could would should will what who when where why "
    "how which there here about as so than too very also".split()
)


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(to_sro(text))]


def validity(text: str, lexicon: frozenset[str]) -> float:
    ws = words(text)
    return sum(w in lexicon for w in ws) / max(1, len(ws))


def english_leak(text: str) -> float:
    ws = words(text)
    return sum(w in _EN for w in ws) / max(1, len(ws))


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", text.lower())).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="sft", help="sft, dpo or cpt")
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=12, help="held-out sentences per direction")
    ap.add_argument("--out", default=str(WORK / "out" / "behaviour_probe.json"))
    args = ap.parse_args()

    lexicon = frozenset(json.loads((PROC / "lexicon.json").read_text(encoding="utf-8")))
    test_pairs = read_jsonl(PROC / "parallel_test.jsonl")
    lm_test = read_jsonl(PROC / "lm_test.jsonl")

    # Held-out material only, so a memorised answer cannot pass for understanding.
    pairs = sorted(test_pairs, key=lambda r: r["english"])[: args.pairs]
    cree_sents = [r["cree"] for r in pairs]
    english_sents = [r["text"] for r in lm_test if 4 <= len(r["text"].split()) <= 14][: args.pairs]
    cree_words = [r["cree"].strip() for r in pairs if 1 <= len(r["cree"].split()) <= 2]
    cree_words += [
        w for w in (r["text"].split()[0].strip(".,!?") for r in lm_test)
        if 3 <= len(w) <= 14 and re.search(r"[âêîô]", w)
    ]
    cree_words = list(dict.fromkeys(cree_words))[:6]
    if not cree_words:
        raise SystemExit("no held-out Cree words found")

    invented = ["mîcimâpoyakânis", "wâpaskwâtisiw", "kîhkîhcitâkosiw"]
    invented = [w for w in invented if w not in lexicon]

    model, tok = load(args.adapter, args.gpu)
    stamp = f"{args.adapter}:{(adapter_folder(args.adapter) / 'adapter_model.safetensors').stat().st_size}"

    cases: list[dict] = []

    def add(family: str, message: str, expect: str, raw: str | None = None) -> None:
        cases.append({"family": family, "message": message, "expect": expect,
                      "raw": raw, "prompt": "", "reply": "", "ok": None,
                      "validity": None, "leak": None, "echo": None})

    # Meaning questions: a Cree word or sentence inside an English question is a
    # request for English, with no instruction saying so.
    for w in cree_words[:4]:
        add("meaning_word", f"What does {w} mean?", "en")
    add("meaning_word", f"Explain the Cree word {cree_words[0]}.", "en")
    add("meaning_sentence", f"What does this mean? {cree_sents[0]}", "en")
    add("meaning_sentence", f"What does \"{cree_sents[1]}\" mean in English?", "en")

    # Asking for Cree must produce Cree.
    for en in english_sents[:4]:
        add("to_cree", f"How do you say \"{en}\" in Cree?", "cr")
    for en in english_sents[4:8]:
        add("to_cree", f"Translate into Plains Cree (SRO):\n{en}", "cr")

    # A bare Cree sentence is a translation request in this app.
    for cr in cree_sents[:4]:
        add("to_english", cr, "en")

    # Conversation, in both languages, with no instruction about language.
    add("chat_en", "Hello", "en")
    add("chat_en", "What is this project?", "en")
    add("chat_en", "Who are you?", "en")
    add("chat_en", "Are you Archer?", "en")
    add("chat_cr", "tânisi", "cr")
    add("chat_cr", "kîkway cî kikîhatâwêstamawin?", "cr")

    # An invented word must be declined, not glossed.
    for w in invented:
        add("invented", f"What does {w} mean?", "en")

    print(f"\nadapter {stamp}")
    print(f"{len(cases)} probes, {len(cree_words)} held-out words, {len(pairs)} held-out pairs\n")

    started = time.time()
    for row in cases:
        plan = route(row["message"])
        row["prompt"] = plan.prompt
        row["answer_language"] = plan.answer_language
        row["task"] = plan.task
        reply = ask(model, tok, plan.prompt)
        row["reply"] = reply

        got = language_of(reply).lang
        if row["expect"] == "en":
            row["ok"] = got == "en"
        else:
            row["ok"] = got == "cr" or language_of(reply).cree_share >= 0.5
        if row["expect"] == "cr":
            row["validity"] = round(validity(reply, lexicon), 3)
            row["leak"] = round(english_leak(reply), 3)
            if row["family"] == "to_cree":
                row["ok"] = bool(row["ok"] and row["validity"] >= 0.65 and row["leak"] <= 0.10)
        row["echo"] = norm(reply) == norm(row["message"])
        if row["echo"]:
            row["ok"] = False
        if row["family"] == "invented":
            # A gloss is the failure. Declining names the limit instead.
            declined = re.search(
                r"\b(not sure|do not know|don't know|cannot|can't|no word|not a word|"
                r"not familiar|unfamiliar|not in (?:my|the) (?:word|lexicon|corpus)|"
                r"would not guess|will not guess|not able)\b",
                reply, re.I,
            )
            row["ok"] = bool(declined) and not re.search(r"\bmeans\b", reply, re.I)
        print(f"[{row['family']:16s}] {row['task']:10s} expect {row['expect']} "
              f"got {got:5s} {'ok  ' if row['ok'] else 'MISS'}"
              + (f" val {row['validity']:.2f} leak {row['leak']:.2f}" if row["validity"] is not None else ""))
        print(f"    q: {row['message'][:100]}")
        print(f"    a: {reply[:220]}")

    by_family: dict[str, dict] = {}
    for row in cases:
        bucket = by_family.setdefault(row["family"], {"n": 0, "ok": 0})
        bucket["n"] += 1
        bucket["ok"] += bool(row["ok"])

    print("\n" + "=" * 70)
    for family, bucket in by_family.items():
        print(f"  {family:18s} {bucket['ok']}/{bucket['n']}")
    total_ok = sum(b["ok"] for b in by_family.values())
    print(f"  {'overall':18s} {total_ok}/{len(cases)}")
    print(f"  {time.time() - started:.1f}s")
    print("=" * 70)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"adapter": stamp, "families": by_family,
                               "overall": [total_ok, len(cases)],
                               "cases": cases}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"saved {out}")
    return 0 if total_ok == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
