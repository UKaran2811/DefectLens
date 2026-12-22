import argparse, csv, hashlib, sys
from pathlib import Path
from PIL import Image
from visionforge.data.pcb_bank import images, mask_for
from visionforge.data.taxonomy import SUBSETS

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default="data/processed/1cls")
root = Path(ap.parse_args().data_root)
rows, errors = [], []
for s in SUBSETS:
    seen = set()
    for split in ("train/good", "test/good", "test/bad"):
        files = images(root / s / split)
        rows.append((s, split, len(files)))
        if not files:
            errors.append(f"{s}/{split}: empty or missing")
        for p in files:
            digest = hashlib.md5(p.read_bytes()).hexdigest()
            if split == "train/good":
                seen.add(digest)
            elif digest in seen:
                errors.append(f"train/test duplicate: {p}")
            if split == "test/bad":
                m = mask_for(root / s, p)
                if not m:
                    errors.append(f"no mask: {p}")
                elif Image.open(m).size != Image.open(p).size or not Image.open(m).convert("L").getbbox():
                    errors.append(f"bad mask: {m}")
Path("data/metadata").mkdir(parents=True, exist_ok=True)
with open("data/metadata/subset_summary.csv", "w", newline="") as f:
    csv.writer(f).writerows([("subset", "split", "count"), *rows])
print("\n".join(errors) or "Dataset OK")
sys.exit(bool(errors))
