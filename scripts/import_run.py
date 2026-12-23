"""Import a Colab-exported training run archive into artifacts/runs/."""

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

REQUIRED_KEYS = {"run_id", "status", "model_family", "task", "domains", "results"}


def validate_run_dir(run_dir: Path) -> None:
    run_json = run_dir / "run.json"
    if not run_json.is_file():
        raise ValueError(f"Missing run.json in {run_dir}")

    record = json.loads(run_json.read_text(encoding="utf-8"))
    missing = REQUIRED_KEYS - set(record.keys())
    if missing:
        raise ValueError(f"run.json missing required keys: {sorted(missing)}")

    for domain in record.get("domains") or []:
        result = (record.get("results") or {}).get(domain, {})
        ckpt = result.get("checkpoint")
        if ckpt and not Path(ckpt).exists():
            alt_ckpt = run_dir / "models" / domain
            if not alt_ckpt.exists():
                raise ValueError(f"Checkpoint not found for domain '{domain}': {ckpt}")

    print(f"Validated run: {run_dir.name} ({record['model_family']} / {record['task']})")


def import_run(zip_path: Path, runs_root: Path, delete_zip: bool = False) -> Path:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    runs_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        top_levels = {Path(name).parts[0] for name in zf.namelist() if Path(name).parts}
        if len(top_levels) != 1:
            raise ValueError(f"Archive must contain a single run folder, found: {sorted(top_levels)}")
        run_folder_name = next(iter(top_levels))
        target_dir = runs_root / run_folder_name
        if target_dir.exists():
            raise FileExistsError(f"Target run folder already exists: {target_dir}")
        zf.extractall(runs_root)

    try:
        validate_run_dir(target_dir)
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    if delete_zip:
        zip_path.unlink()
        print(f"Deleted archive: {zip_path}")

    return target_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Import and validate a Colab run .zip into artifacts/runs/.")
    parser.add_argument("zip_path", type=Path, help="Path to the run .zip archive")
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"), help="Destination runs directory")
    parser.add_argument("--delete-zip", action="store_true", help="Delete the .zip file after successful import")
    args = parser.parse_args()

    target = import_run(args.zip_path, args.runs_dir, delete_zip=args.delete_zip)
    print(f"Imported successfully to: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
