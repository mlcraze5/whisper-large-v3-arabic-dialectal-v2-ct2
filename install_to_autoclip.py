#!/usr/bin/env python3
"""Download (or assemble locally) and install the CT2 int8_float16 Arabic Whisper model into AutoClip's cache."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zlib
from pathlib import Path

RAW_BASE = "https://raw.githubusercontent.com/mlcraze5/whisper-large-v3-arabic-dialectal-v2-ct2/v1.0.0"
DEFAULT_REPO_ID = "oddadmix/whisper-large-v3-arabic-dialectal-v2-ct2"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def default_autoclip_snapshot_dir(repo_id: str = DEFAULT_REPO_ID) -> Path:
    if os.name == "nt":
        appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
        base = appdata / "AutoClip" / "whisper-models" / "hub"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "AutoClip" / "whisper-models" / "hub"
    else:
        base = Path.home() / ".local" / "share" / "AutoClip" / "whisper-models" / "hub"
    cache_root = base / ("models--" + repo_id.replace("/", "--"))
    (cache_root / "refs").mkdir(parents=True, exist_ok=True)
    (cache_root / "refs" / "main").write_text("main\n", encoding="utf-8")
    snap = cache_root / "snapshots" / "main"
    snap.mkdir(parents=True, exist_ok=True)
    return snap


def fetch_file(rel_path: str, dest: Path, expected_sha256: str, base_url: str) -> Path:
    if dest.is_file() and sha256_file(dest) == expected_sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{base_url}/{rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "AutoClip-Arabic-Installer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    got = sha256_file(tmp)
    if got != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {rel_path}: expected {expected_sha256}, got {got}")
    tmp.replace(dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Install CT2 Arabic Whisper model for faster-whisper / AutoClip.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Target directory (defaults to AutoClip hub snapshot dir).")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="HF-style repo_id used in AutoClip's asr_catalog.json.")
    parser.add_argument("--base-url", default=RAW_BASE, help="Raw GitHub base URL.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel download workers.")
    parser.add_argument("--keep-parts", action="store_true", help="Keep downloaded compressed parts after assembling model.bin.")
    args = parser.parse_args()

    target_dir = args.output_dir or default_autoclip_snapshot_dir(args.repo_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Target model directory: {target_dir}")

    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    local_manifest = script_dir / "manifest.json"
    if local_manifest.is_file() and (script_dir / "parts").is_dir():
        manifest = json.loads(local_manifest.read_text(encoding="utf-8"))
        work_dir = script_dir
        is_local_checkout = True
        print("Using local repository checkout.")
    else:
        is_local_checkout = False
        work_dir = target_dir / "_dl_parts"
        work_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{args.base_url}/manifest.json", timeout=30) as r:
            manifest = json.loads(r.read().decode("utf-8"))

    # 1. Copy or download metadata files
    for fname, meta in manifest["files"].items():
        dest = target_dir / fname
        if is_local_checkout and (work_dir / fname).is_file():
            shutil.copy2(work_dir / fname, dest)
        else:
            fetch_file(fname, dest, meta["sha256"], args.base_url)
        assert sha256_file(dest) == meta["sha256"], f"Checksum failed for {fname}"
        print(f"  [OK] {fname} ({meta['size']:,} bytes)")

    # 2. Assemble model.bin if not already valid
    model_bin = target_dir / "model.bin"
    if model_bin.is_file() and model_bin.stat().st_size == manifest["model_bin_size"] and sha256_file(model_bin) == manifest["model_bin_sha256"]:
        print("  [OK] model.bin already present and verified!")
        return

    parts_meta = manifest["parts"]
    part_paths: list[Path] = []
    if is_local_checkout:
        for pm in parts_meta:
            p = work_dir / pm["path"]
            if not p.is_file() or sha256_file(p) != pm["sha256"]:
                raise RuntimeError(f"Missing or corrupt local part: {p}")
            part_paths.append(p)
    else:
        print(f"Downloading {len(parts_meta)} compressed parts ({args.workers} parallel streams)...")
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(fetch_file, pm["path"], work_dir / pm["path"], pm["sha256"], args.base_url): pm["path"]
                for pm in parts_meta
            }
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
                done += 1
                print(f"  Downloaded {done}/{len(parts_meta)}: {futures[fut]}", flush=True)
        part_paths = [work_dir / pm["path"] for pm in parts_meta]

    print("Decompressing and verifying model.bin...")
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    hasher = hashlib.sha256()
    tmp_bin = target_dir / "model.bin.tmp"
    with tmp_bin.open("wb") as out:
        for p in part_paths:
            with p.open("rb") as inp:
                for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                    raw = decomp.decompress(chunk)
                    if raw:
                        out.write(raw)
                        hasher.update(raw)
        tail = decomp.flush()
        if tail:
            out.write(tail)
            hasher.update(tail)

    got_sha = hasher.hexdigest()
    if got_sha != manifest["model_bin_sha256"]:
        tmp_bin.unlink(missing_ok=True)
        raise RuntimeError(f"model.bin SHA256 mismatch: expected {manifest['model_bin_sha256']}, got {got_sha}")
    tmp_bin.replace(model_bin)
    print(f"  [OK] model.bin ({model_bin.stat().st_size:,} bytes, SHA256 verified!)")

    if not is_local_checkout and not args.keep_parts:
        shutil.rmtree(work_dir, ignore_errors=True)

    print("\nSUCCESS! All 5 CTranslate2 model files are installed and verified.")


if __name__ == "__main__":
    main()
