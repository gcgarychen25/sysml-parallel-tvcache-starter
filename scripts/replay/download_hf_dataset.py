#!/usr/bin/env python3
"""Download a Hugging Face dataset repo (or part of it) to a local folder.

Needs: pip install --user huggingface_hub   (and network access to huggingface.co, e.g. a NERSC login node)

  python scripts/replay/download_hf_dataset.py Valen-Team/Roller-WildClawBench-Trajectories --out data/roller
  python scripts/replay/download_hf_dataset.py yixuanli97/finding-the-right-fit --out data/rightfit
  python scripts/replay/download_hf_dataset.py OpenHands/CodeScout_Training_Rollouts --out data/codescout --include "*14B*"
  python scripts/replay/download_hf_dataset.py yuzhenm/delm-720-trajectories --out data/delm
  python scripts/replay/download_hf_dataset.py AgentNativeResearchLab/lhtb-glm5.2-trajectories --out data/lhtb

Put data/ on $PSCRATCH (or anywhere outside git); the importer reads .json/.jsonl/.parquet/.zip directly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("repo", help="owner/name of the dataset repo")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include", action="append", help="glob(s) of files to fetch, e.g. '*kimi*' (default: everything)")
    p.add_argument("--revision", default=None)
    args = p.parse_args()
    try:
        from huggingface_hub import list_repo_files, snapshot_download  # noqa: PLC0415
    except ImportError:
        raise SystemExit("needs huggingface_hub: pip install --user huggingface_hub")
    files = list_repo_files(args.repo, repo_type="dataset", revision=args.revision)
    print(f"{args.repo}: {len(files)} files", file=sys.stderr)
    for f in files[:40]:
        print("  ", f, file=sys.stderr)
    path = snapshot_download(args.repo, repo_type="dataset", local_dir=str(args.out), allow_patterns=args.include,
                             revision=args.revision)
    print(f"downloaded to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
