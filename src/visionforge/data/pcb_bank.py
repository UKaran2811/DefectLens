from pathlib import Path

EXT = {".png", ".jpg", ".jpeg", ".bmp"}

def images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in EXT)

def mask_for(root: Path, image: Path) -> Path | None:
    for p in images(root / "ground_truth" / "bad"):
        if p.stem in (image.stem, image.stem + "_mask"):
            return p
    return None
