import argparse
from pathlib import Path
from visionforge.core.config import ARTIFACTS
from visionforge.data.pcb_bank import images
from visionforge.data.taxonomy import SUBSETS
from visionforge.vision.detector import Detector

ap = argparse.ArgumentParser()
ap.add_argument("--data-root", default="data/processed/1cls")
ap.add_argument("--subsets", nargs="+", default=SUBSETS)
ap.add_argument("--size", type=int, default=448)
ap.add_argument("--max-bank", type=int, default=20000)
a = ap.parse_args()
ARTIFACTS.mkdir(exist_ok=True)
for s in a.subsets:
    d = Detector(a.size)
    d.fit(images(Path(a.data_root) / s / "train/good"), a.max_bank)
    d.save(ARTIFACTS / f"{s}.pt")
    print(f"{s}: threshold={d.threshold:.3f}")
