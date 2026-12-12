#!/usr/bin/env python3
"""Merge a v2 adapter into the fp16 build and write a new GGUF and Ollama tag.

The shipped artifact is never touched: the output directory is new, the GGUF
name carries the run name, and the Ollama tag is printed rather than created,
so promoting the model stays a separate, deliberate step.

    python training/finetune/export_model.py --adapter cree_work_finetune/dpo_v2 --name archer-14b-v2
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = Path("/u50/upadhh1/cree-work/out/export/merged")
LLAMA = Path("/u50/upadhh1/cree-work/raw/llama.cpp")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="archer-14b-v2")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args.out.mkdir(parents=True, exist_ok=True)
    merged = args.out / "merged"
    if not (merged / "config.json").exists():
        free_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        on_gpu = free_gb >= 60
        print(f"merging on {'cuda' if on_gpu else 'cpu'}")
        base = AutoModelForCausalLM.from_pretrained(
            str(args.base), torch_dtype=torch.float16, low_cpu_mem_usage=True,
            device_map={"": 0} if on_gpu else {"": "cpu"},
        )
        model = PeftModel.from_pretrained(base, str(args.adapter))
        model = model.merge_and_unload()
        model.save_pretrained(str(merged), safe_serialization=True, max_shard_size="4GB")
        AutoTokenizer.from_pretrained(str(args.base)).save_pretrained(str(merged))
        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    f16 = args.out / f"{args.name}-f16.gguf"
    q4 = args.out / f"{args.name}.Q4_K_M.gguf"
    if not f16.exists():
        subprocess.run([sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(merged),
                        "--outfile", str(f16), "--outtype", "f16"], check=True)
    if not q4.exists():
        subprocess.run([str(LLAMA / "build" / "bin" / "llama-quantize"),
                        str(f16), str(q4), "Q4_K_M"], check=True)
    f16.unlink(missing_ok=True)

    digest = hashlib.sha256()
    with q4.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    manifest = {
        "gguf": q4.name,
        "size_gb": round(q4.stat().st_size / 1e9, 2),
        "sha256": digest.hexdigest(),
        "base": str(args.base),
        "adapter": str(args.adapter),
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.out / "Modelfile").write_text(
        f"FROM ./{q4.name}\nPARAMETER temperature 0.3\nPARAMETER top_p 0.9\n"
        "PARAMETER repeat_penalty 1.08\nPARAMETER num_ctx 4096\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\ninstall as a new tag (do not overwrite archer-cree:14b):\n"
          f"  cd {args.out} && ollama create {args.name} -f Modelfile")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
