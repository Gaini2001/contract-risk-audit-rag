#!/usr/bin/env python3
"""Download CUAD from Hugging Face (theatticusproject/cuad/CUAD_v1)."""

import sys
import os
from pathlib import Path
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))

from legal_rag.logging import get_logger

log = get_logger(__name__)


def download_cuad():
    """Download CUAD files from Hugging Face CUAD_v1 directory."""
    raw_dir = Path("data/raw/CUAD_v1")

    # Suppress HF download logs
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    # Clean up previous attempts
    if raw_dir.exists():
        shutil.rmtree(raw_dir)

    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download

        # Download entire CUAD_v1 folder from repo (quiet mode)
        repo_path = snapshot_download(
            repo_id="theatticusproject/cuad",
            repo_type="dataset",
            allow_patterns=["CUAD_v1/*"],
            cache_dir="./data/hf_cache"
        )

        # Move CUAD_v1 folder contents to our target directory
        cuad_v1_src = Path(repo_path) / "CUAD_v1"

        if not cuad_v1_src.exists():
            raise FileNotFoundError(f"CUAD_v1 folder not found in {repo_path}")

        # Copy files silently
        for item in cuad_v1_src.iterdir():
            dest = raw_dir / item.name
            if item.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)

        # Verify and summarize
        files_present = {
            "master_clauses.csv": False,
            "CUAD_v1.json": False,
            "full_contract_txt": False,
        }

        for fname in files_present:
            files_present[fname] = (raw_dir / fname).exists()

        # Summary output
        print("\n" + "="*60)
        print("📊 CUAD Dataset Download Summary")
        print("="*60)
        for fname, present in files_present.items():
            status = "✅" if present else "❌"
            print(f"{status} {fname}")

        missing = [f for f, p in files_present.items() if not p]
        if missing:
            print("\n❌ Missing files:", ", ".join(missing))
            return False

        print(f"\n✅ All files ready at: {raw_dir}")
        print("="*60 + "\n")

        log.msg("cuad_ready", path=str(raw_dir))
        return True

    except ImportError:
        print("⚠️  Installing huggingface_hub library...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
        return download_cuad()  # Retry

    except Exception as e:
        log.exception("cuad_download_failed", error=str(e))
        print(f"\n❌ Download failed: {e}\n")
        return False


if __name__ == "__main__":
    success = download_cuad()
    sys.exit(0 if success else 1)
