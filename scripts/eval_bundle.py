"""The data the offline regression gates read but git doesn't hold, as one archive for CI.

  .cache/embeddings, .cache/chat_json   vectors and LLM outputs (planner plans, judge verdicts, relation extractions):
                                        with them the gates replay without any API call (CI has no key)
  .cache/rerank                         cross-encoder scores (retrieval.rerank): CI replays them instead of running
                                        the model on its CPU (~50 min -> minutes), strictly
  data/raw/<accession>.html             the 10 pinned eval filings (eval/corpus.json), so CI never calls EDGAR

Run: uv run python scripts/eval_bundle.py pack [eval-data.tar.zst]     (here; then upload as a release asset)
     uv run python scripts/eval_bundle.py unpack eval-data.tar.zst     (CI)
     gh release create eval-data-v2 eval-data.tar.zst --notes "..."   a new version when a gate needs new entries;
                                                                       bump EVAL_DATA_RELEASE in .github/workflows/ci.yml
Needs the zstd CLI (Homebrew / ubuntu runners have it).
"""
import json
import subprocess
import sys
from pathlib import Path

from ledgerlens import config


def eval_filings() -> list[Path]:
    accs = [d["accession"] for d in json.loads((config.EVAL_DIR / "corpus.json").read_text())["filings"]]
    paths = [config.DATA_DIR / "raw" / f"{a}.html" for a in accs]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"eval filings not downloaded: {missing} (run `ledgerlens eval retrieval` once)")
    return paths


def pack(out: Path) -> None:
    dirs = [config.CACHE_DIR / d for d in ("embeddings", "chat_json", "rerank")]
    rel = [p.relative_to(config.ROOT) for p in [*dirs, *eval_filings()]]
    tar = subprocess.Popen(["tar", "-cf", "-", "-C", str(config.ROOT), *map(str, rel)], stdout=subprocess.PIPE)
    subprocess.run(["zstd", "-19", "-T0", "-q", "-f", "-o", str(out)], stdin=tar.stdout, check=True)
    if tar.wait():
        raise SystemExit("tar failed")
    print(f"{out}: {out.stat().st_size / 1e6:.0f} MB")


def unpack(archive: Path) -> None:
    """Into CACHE_DIR / DATA_DIR (archive paths are .cache/... and data/raw/...)."""
    for d in (config.CACHE_DIR, config.DATA_DIR / "raw"):
        d.mkdir(parents=True, exist_ok=True)
    zstd = subprocess.Popen(["zstd", "-d", "-c", str(archive)], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-xf", "-", "-C", str(config.ROOT)], stdin=zstd.stdout, check=True)
    if zstd.wait():
        raise SystemExit("zstd failed")
    n = sum(1 for _ in (config.ROOT / ".cache").rglob("*.json"))
    print(f"unpacked {archive}: {n} cached vectors / LLM outputs, {len(eval_filings())} eval filings")


if __name__ == "__main__":
    cmd, path = sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "eval-data.tar.zst")
    {"pack": pack, "unpack": unpack}[cmd](path)
