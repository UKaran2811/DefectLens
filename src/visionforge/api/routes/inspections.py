import io
from collections import Counter
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import Image
from ...core import config
from ...core.security import require_key
from ...data.taxonomy import SUBSETS, labels
from ...db import Inspection, Session
from ...schemas import AskRequest, ReviewRequest
from ...services import inspection_service as svc, review_service
from ...vision.visualization import overlay
from ...vlm import client, report_generator

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_key)])

def session():
    with Session() as db:
        yield db

def get_row(iid: str, db=Depends(session)):
    row = db.get(Inspection, iid)
    if not row:
        raise HTTPException(404, "Inspection not found")
    return db, row

def out(row):
    return {c.name: getattr(row, c.name) for c in row.__table__.columns if c.name != "image_path"}

def analyzed(row):
    if not row.anomaly_status:
        raise HTTPException(409, "Analyze the image first")

@router.get("/profiles")
def profiles():
    return [{"subset_code": s, "labels": labels(s)} for s in SUBSETS]

@router.post("/inspections", status_code=201)
def create(file: UploadFile = File(...), pcb_subset: str = Form(...), db=Depends(session)):
    if pcb_subset not in SUBSETS:
        raise HTTPException(422, "Unknown PCB subset")
    try:
        row = svc.create(db, file.file.read(config.MAX_BYTES + 1), pcb_subset)
    except ValueError as e:
        raise HTTPException(422, str(e))
    db.commit()
    return out(row)

@router.get("/inspections/{iid}")
def read(ctx=Depends(get_row)):
    return out(ctx[1])

@router.get("/inspections/{iid}/image")
def image(annotated: bool = False, ctx=Depends(get_row)):
    row = ctx[1]
    img = Image.open(row.image_path)
    if annotated:
        img = overlay(img, row.findings)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")

@router.post("/inspections/{iid}/analyze")
def analyze(ctx=Depends(get_row)):
    db, row = ctx
    if row.review:
        raise HTTPException(409, "Already reviewed")
    try:
        svc.analyze(db, row)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    db.commit()
    return out(row)

@router.post("/inspections/{iid}/ask")
def ask(req: AskRequest, ctx=Depends(get_row)):
    db, row = ctx
    analyzed(row)
    try:
        result = client.ask(Image.open(row.image_path), req.question, row.findings, row.pcb_subset)
    except client.VLMError as e:
        raise HTTPException(503, str(e))
    svc.audit(db, row, "asked", {"question": req.question, **result})
    db.commit()
    return result

@router.post("/inspections/{iid}/report")
def report(ctx=Depends(get_row)):
    db, row = ctx
    analyzed(row)
    if row.review:
        raise HTTPException(409, "Already reviewed")
    row.report = report_generator.build(row, Image.open(row.image_path))
    svc.audit(db, row, "report_created", row.report)
    db.commit()
    return row.report

@router.post("/inspections/{iid}/review")
def review(req: ReviewRequest, ctx=Depends(get_row)):
    db, row = ctx
    if not row.report or row.review:
        raise HTTPException(409, "Needs a report that has not been reviewed")
    try:
        review_service.review(db, row, req)
    except ValueError as e:
        raise HTTPException(422, str(e))
    db.commit()
    return out(row)

@router.get("/analytics/summary")
def summary(db=Depends(session)):
    rows = db.query(Inspection).all()
    return {"total": len(rows),
            "status": Counter(r.anomaly_status or "pending" for r in rows),
            "decisions": Counter(r.review["decision"] for r in rows if r.review),
            "defects": Counter(c["defect_class"] for r in rows if r.review for c in r.review["corrected_classes"])}
