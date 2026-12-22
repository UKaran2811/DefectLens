import io, uuid
from functools import lru_cache
import numpy as np
from PIL import Image
from scipy.ndimage import laplace
from ..core import config
from ..data.taxonomy import TAXONOMY
from ..db import AuditEvent, Inspection
from ..vision.anomaly_localizer import regions
from . import rules_service

def audit(db, row, event, payload):
    db.add(AuditEvent(inspection_id=row.id, event=event, payload=payload))

def create(db, data: bytes, subset: str):
    if len(data) > config.MAX_BYTES:
        raise ValueError("File is too large")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in {"PNG", "JPEG", "BMP"} or not 64 <= min(img.size) or max(img.size) > 6000:
            raise ValueError
        img = img.convert("RGB")
    except Exception:
        raise ValueError("Upload a PNG, JPEG or BMP between 64 and 6000 px")
    row = Inspection(id=str(uuid.uuid4()), pcb_subset=subset, findings=[], versions={})
    config.STORAGE.mkdir(parents=True, exist_ok=True)
    row.image_path = str(config.STORAGE / f"{row.id}.png")
    img.save(row.image_path)
    db.add(row)
    audit(db, row, "created", {"subset": subset})
    return row

@lru_cache(maxsize=7)
def detector(subset):
    from ..vision.detector import Detector
    path = config.ARTIFACTS / f"{subset}.pt"
    if not path.exists():
        raise FileNotFoundError(f"No trained model for {subset}; run scripts/train_anomaly_model.py")
    return Detector.load(path), f"{subset}-{int(path.stat().st_mtime)}"

def analyze(db, row):
    model, version = detector(row.pcb_subset)
    image = Image.open(row.image_path)
    amap = model.anomaly_map(image)
    row.findings = regions(amap, model.threshold)
    row.anomaly_score = float(amap.max())
    sharpness = float(laplace(np.asarray(image.convert("L"), dtype=float)).var())
    row.anomaly_status = rules_service.status(row.anomaly_score, model.threshold, row.findings,
                                              sharpness, config.BLUR_THRESHOLD)
    row.versions = {"model": version, "vlm": config.VLM_MODEL, "prompt": config.PROMPT_VERSION,
                    "rules": config.RULE_VERSION, "taxonomy": TAXONOMY["version"]}
    row.report = None
    audit(db, row, "analyzed", {"findings": row.findings, **row.versions})
