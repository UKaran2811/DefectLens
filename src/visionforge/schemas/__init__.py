from typing import Literal
from pydantic import BaseModel, Field

Decision = Literal["accepted", "rejected", "reinspect"]

class RegionFinding(BaseModel):
    region_id: str
    predicted_class: str | None = None
    confidence: float | None = Field(None, ge=0, le=1)
    bbox_xyxy: list[float] | None = None
    evidence_source: Literal["vision_model", "human_inspector"]
    explanation: str

class InspectionReport(BaseModel):
    inspection_id: str
    pcb_subset: Literal["pcb1", "pcb2", "pcb3", "pcb4", "pcb5", "pcb6", "pcb7"]
    anomaly_status: Literal["anomaly_detected", "no_anomaly_detected", "uncertain"]
    findings: list[RegionFinding]
    summary: str
    recommendation: Literal["review_required", "reinspect", "no_anomaly_detected"]
    human_decision: Decision | None = None

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

class Correction(BaseModel):
    region_id: str
    defect_class: str

class ReviewRequest(BaseModel):
    decision: Decision
    reviewer: str = Field(min_length=1, max_length=80)
    corrected_classes: list[Correction] = []
    comment: str = Field("", max_length=2000)
