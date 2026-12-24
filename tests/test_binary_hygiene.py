"""Binary hygiene, disassembly safety, manifest integrity, and leak audit tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = REPO_ROOT / "dist" / "portfolio_arm64"


def test_binary_size_and_macho_hygiene() -> None:
    assert BIN_PATH.exists(), "dist/portfolio_arm64 missing"
    size = BIN_PATH.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} exceeds 65,536 B cap"

    # Zero undefined libc/libm symbols
    nm = subprocess.run(["nm", "-u", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert nm.returncode == 0 and nm.stdout.strip() == "", f"Undefined symbols found: {nm.stdout!r}"

    # Valid inline SHA-256 Mach-O code signature
    cs = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], capture_output=True, text=True, timeout=10)
    assert cs.returncode == 0, f"codesign verification failed: {cs.stderr}"


def test_disassembly_neon_and_safety_guards() -> None:
    otool = subprocess.run(
        ["otool", "-tvj", str(BIN_PATH)], capture_output=True, text=True, check=True, timeout=10
    )
    lines = otool.stdout.splitlines()

    # Genuine 128-bit NEON FP64 vector opcodes
    neon_lines = [ln for ln in lines if ".2d" in ln]
    assert len(neon_lines) >= 30, f"Expected >= 30 NEON .2d opcodes, got {len(neon_lines)}"

    # Forbidden NaN-swallowing or unordered convergence instructions
    forbidden = re.compile(r"\b(fmaxnm|fminnm|b\.lt|b\.le)\b")
    bad_fp = [ln for ln in lines if forbidden.search(ln)]
    assert not bad_fp, "Forbidden FP instructions found:\n" + "\n".join(bad_fp[:10])

    # Reg-31 / SP hazard scan across entire disassembly:
    # Any `mov xN, sp` (from asm.mov(r, XZR) mistake), `orr ... sp`, or `sub xN, xM, sp` is forbidden.
    reg31_bad = re.compile(
        r"\b(mov\s+[xw]\d+,\s*sp|orr\s+[^,]+,\s*[^,]+,\s*sp|sub\s+[xw]\d+,\s*[xw]\d+,\s*sp)\b"
    )
    bad_r31 = [ln for ln in lines if reg31_bad.search(ln)]
    assert not bad_r31, "Reg-31 / SP hazards found:\n" + "\n".join(bad_r31[:10])

    # Verify hardware timer instructions present
    assert any("CNTVCT_EL0" in ln for ln in lines), "CNTVCT_EL0 timer read missing"
    assert any("CNTFRQ_EL0" in ln for ln in lines), "CNTFRQ_EL0 frequency read missing"


def test_manifest_pinned_hashes_readonly() -> None:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    assert "data/ff49_daily_2000_2026.csv" in files and "data/ff49_daily.bin" in files
    for rel, meta in files.items():
        p = REPO_ROOT / rel
        assert p.exists(), f"Missing pinned file: {rel}"
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        actual_bytes = p.stat().st_size
        assert actual_sha == meta["sha256"] and actual_bytes == meta["bytes"], (
            f"Hash/size mismatch for {rel}: expected {meta['sha256']} ({meta['bytes']} B), "
            f"got {actual_sha} ({actual_bytes} B)"
        )


def test_zero_workflows_and_zero_personal_leaks() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (CI Local rule)"

    # Scan all tracked/source text files for personal paths or Gmail addresses
    leak_re = re.compile(r"/" + r"Users/[A-Za-z0-9_.-]+|" + r"/" + r"Volumes/[A-Za-z0-9_.-]+|" + r"@gmail\.com")
    exts = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh"}
    leaks: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file() or p.suffix not in exts:
            continue
        if any(part in {".git", "build", "__pycache__", ".pytest_cache"} for part in p.parts):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            if leak_re.search(line):
                leaks.append(f"{p.relative_to(REPO_ROOT)}:{idx}: {line.strip()[:120]}")
    assert not leaks, "Personal path or Gmail leaks found:\n" + "\n".join(leaks)

    # Verify pyproject.toml author email
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "deluair@users.noreply.github.com" in pyproject
