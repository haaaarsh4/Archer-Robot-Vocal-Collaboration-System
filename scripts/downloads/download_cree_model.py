from __future__ import annotations

import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET = ROOT / "data" / "models" / "cree"

MODELS = [
    ("facebook/mms-1b-all", "facebook--mms-1b-all",
     "the acoustic model (both crk adapters are separate files inside it)", "4.0GB"),
    ("facebook/mms-tts-crk-script_latin", "facebook--mms-tts-crk-script_latin",
     "the Plains Cree voice the transcriber is measured against", "145MB"),
    ("facebook/mms-tts-crk-script_syllabics", "facebook--mms-tts-crk-script_syllabics",
     "the same voice written in syllabics, for the syllabics check", "145MB"),
    ("facebook/wav2vec2-lv-60-espeak-cv-ft", "facebook--wav2vec2-lv-60-espeak-cv-ft",
     "the phone recogniser behind the vocable reading", "1.2GB"),
]

VOCABS = ["crk-script_latin.txt", "crk-script_syllabics.txt"]

BASES: dict[str, list[str]] = {
    "facebook--mms-1b-all": [
        "config.json", "preprocessor_config.json", "tokenizer_config.json",
        "special_tokens_map.json", "model.safetensors", "model.safetensors.index.json",
        "adapter.crk-script_latin.safetensors",
        "adapter.crk-script_syllabics.safetensors",
    ],
}


def _download(repo_id: str, name: str, what: str, size: str) -> None:
    from huggingface_hub import snapshot_download

    out = TARGET / name
    if (out / "config.json").exists() and any(out.glob("*.safetensors")):
        print(f"  {name}: already present, skipping")
        return
    print(f"Downloading {repo_id} ({size}) to {out} ...")
    print(f"  {what}")
    snapshot_download(repo_id=repo_id, local_dir=str(out),
                      allow_patterns=BASES.get(name))
    print(f"  done -> {out}")

def _download_vocabs() -> None:
    from huggingface_hub import hf_hub_download

    dest = TARGET / "facebook--mms-1b-all" / "vocabs"
    dest.mkdir(parents=True, exist_ok=True)
    for name in VOCABS:
        target = dest / name
        if target.exists() and target.stat().st_size > 0:
            print(f"  vocabs/{name}: already present, skipping")
            continue
        print(f"Downloading vocabs/{name} ...")
        path = hf_hub_download("facebook/mms-1b-all", f"vocabs/{name}")
        shutil.copy(path, target)
        print(f"  done -> {target}")

if __name__ == "__main__":
    TARGET.mkdir(parents=True, exist_ok=True)
    for repo_id, name, what, size in MODELS:
        _download(repo_id, name, what, size)
    _download_vocabs()
    print("\nAll Plains Cree speech models are in place. The transcriber loads them lazily,")
    print("so server.py starts either way -- /api/cree/transcribe/health says what is "
          "missing if anything is.")
