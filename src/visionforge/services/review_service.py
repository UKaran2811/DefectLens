from ..data.taxonomy import labels
from .inspection_service import audit

def review(db, row, req):
    ids = {f["region_id"] for f in row.findings}
    allowed = {c.lower() for c in labels(row.pcb_subset)}
    for c in req.corrected_classes:
        if c.region_id not in ids or c.defect_class.lower() not in allowed:
            raise ValueError(f"Invalid correction for {c.region_id}")
    row.review = req.model_dump()
    row.report = {**row.report, "human_decision": req.decision}
    audit(db, row, "reviewed", row.review)
