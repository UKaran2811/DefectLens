"""Writes predictions for human grading. Model findings are empty: image-only baseline."""
import argparse, json
from pathlib import Path
from PIL import Image
from visionforge.vlm import client

ap = argparse.ArgumentParser()
ap.add_argument("--annotations", required=True)
a = ap.parse_args()
with open("artifacts/vlm_predictions.jsonl", "w") as out:
    for line in Path(a.annotations).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        res = client.ask(Image.open(r["image_path"]), r["question"], [], r["subset"])
        out.write(json.dumps({**r, "prediction": res, "human_grade": None}) + "\n")
