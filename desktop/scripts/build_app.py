#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "desktop" / "build"
DEFAULT_OUT = BUILD / "app-tree"

EXCLUDED = {
    ".git", ".venv", ".freebuff", ".pytest_cache", ".cloud-attachments",
    "AGENTS.md", "pytest.ini", "__pycache__", "logs", "node_modules", "desktop",
    "tests", "training", "eval", "cree_llm_work", "cree_work_finetune",
}
EXCLUDED_NAMES = {"__pycache__", ".pytest_cache", ".DS_Store", ".venv", "venv", "logs"}

CORPORA = ("data/cree_songs", "data/cree_singsong")
LOCAL_ONLY_DATA = {"eval", "reports"}

PYTHON_VERSION = "3.12"


def log(message: str) -> None:
    print(f"[stage] {message}", flush=True)

def run(cmd: list[str], **kwargs) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, **kwargs)

def find_uv() -> str:
    for candidate in (shutil.which("uv"), str(Path.home() / ".local/bin/uv")):
        if candidate and Path(candidate).exists():
            return candidate
    raise SystemExit(
        "uv is required to stage the app.\n"
        "  curl -LsSf https://astral.sh/uv/install.sh | sh      (Linux/macOS)\n"
        "  powershell -c \"irm https://astral.sh/uv/install.ps1 | iex\"   (Windows)"
    )

def install_runtime(uv: str, version: str, dest: Path, install_dir: Path) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(install_dir),
               UV_PYTHON_PREFERENCE="only-managed")
    run([uv, "python", "install", version], env=env)

    candidates = sorted(p for p in install_dir.iterdir() if f"cpython-{version}." in p.name)
    if not candidates:
        raise SystemExit(f"uv did not install Python {version} into {install_dir}")
    source = candidates[-1]
    log(f"runtime {version}: {source.name} -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(dest))
    return dest

def python_in(runtime: Path) -> Path:
    exe = "python.exe" if os.name == "nt" else "bin/python3"
    return runtime / exe

CPU_TORCH_INDEX = "https://download.pytorch.org/whl/cpu"


def pip_install(uv: str, python: Path, requirements: Path, extra: list[str] | None = None) -> None:
    cmd = [uv, "pip", "install", "--python", str(python), "--system",
           "--break-system-packages", "--index-strategy", "unsafe-best-match",
           "--index-url", CPU_TORCH_INDEX, "--extra-index-url", "https://pypi.org/simple",
           "-r", str(requirements)]
    if extra:
        cmd += extra
    run(cmd, cwd=ROOT)

def copytree(src: Path, dest: Path) -> None:
    def ignore(directory, names):
        return {name for name in names if name in EXCLUDED_NAMES}

    shutil.copytree(src, dest, ignore=ignore, symlinks=False, dirs_exist_ok=True)

def stage_code_and_data(out: Path, with_corpora: bool, skip_models: bool = False) -> None:
    log(f"staging the application into {out}")
    out.mkdir(parents=True, exist_ok=True)

    corpus_names = {Path(p).name for p in CORPORA}
    skip_in_data = set() if with_corpora else corpus_names

    def data_ignore(directory, names):
        ignored = {n for n in names if n in EXCLUDED_NAMES}
        if Path(directory) == ROOT / "data":
            ignored |= {n for n in names if n in skip_in_data or n in LOCAL_ONLY_DATA}
        return ignored

    for entry in sorted(ROOT.iterdir()):
        if entry.name in EXCLUDED or entry in {ROOT / p for p in CORPORA}:
            continue
        if skip_models and entry.name in {"data", "assets"}:
            continue
        target = out / entry.name
        if entry.is_dir():
            if entry.name == "data":
                shutil.copytree(entry, target, ignore=data_ignore, symlinks=False, dirs_exist_ok=True)
            else:
                copytree(entry, target)
        elif entry.is_file():
            shutil.copy2(entry, target)

    (out / "logs").mkdir(parents=True, exist_ok=True)

def write_build_info(out: Path, args) -> None:
    def size_of(path: Path) -> int:
        total = 0
        for base, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(base, name))
                except OSError:
                    pass
        return total

    info = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": PYTHON_VERSION,
        "with_corpora": bool(args.with_corpora),
        "skip_runtimes": bool(args.skip_runtimes),
        "size_bytes": size_of(out) if out.exists() else 0,
    }
    (out / "build-info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log(f"app tree size: {info['size_bytes'] / 1e9:.1f} GB")

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--with-corpora", action="store_true",
                    help="Also copy the training corpora (adds about 2.7 GB).")
    ap.add_argument("--skip-runtimes", action="store_true",
                    help="Keep the staged Python runtime; only re-copy code and models.")
    ap.add_argument("--skip-models", action="store_true",
                    help="Do not copy data/ and assets/ (fast UI iteration).")
    ap.add_argument("--keep-out", action="store_true",
                    help="Do not delete the destination first.")
    args = ap.parse_args()

    out: Path = args.out.resolve()
    if not args.keep_out and out.exists():
        log(f"clearing {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    uv = find_uv()

    if not args.skip_runtimes:
        runtimes = out / "runtime"
        runtimes.mkdir(parents=True, exist_ok=True)
        install_root = BUILD / "python-install"
        install_root.mkdir(parents=True, exist_ok=True)

        runtime = install_runtime(uv, PYTHON_VERSION, runtimes / "python", install_root)
        log("installing project dependencies (CPU torch)")
        pip_install(uv, python_in(runtime), ROOT / "requirements.txt")
        run([str(python_in(runtime)), str(ROOT / "desktop" / "scripts" / "make_icon.py")])

    if args.skip_models:
        log("skipping models and data (code only)")
    stage_code_and_data(out, args.with_corpora, args.skip_models)

    write_build_info(out, args)
    log("staged. next: npx electron-builder --config desktop/electron-builder.yml")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
