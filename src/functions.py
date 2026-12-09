import shutil
from pathlib import Path


def stage_model_to_local_disk(source_dir: str, target_dir: Path) -> str:
    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(
            f"Model directory not found at '{src}'. Attach the Mistral dataset in Kaggle 'Add Input'."
        )
    # Only copy if running from slow /kaggle/input mount and not already staged
    if str(src).startswith("/kaggle/input"):
        if not (target_dir / "config.json").exists():
            print(f"[STAGE] Copying model weights from {src} to {target_dir} for fast loading...")
            target_dir.mkdir(parents=True, exist_ok=True)
            for item in src.iterdir():
                dest = target_dir / item.name
                if item.is_file() and not dest.exists():
                    shutil.copy2(item, dest)
            print("[STAGE] Model copy complete.")
        return str(target_dir)
    return str(src)


