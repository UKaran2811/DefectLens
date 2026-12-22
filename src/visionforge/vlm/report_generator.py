from ..schemas import InspectionReport
from ..services.rules_service import recommendation
from . import client

def build(row, image):
    try:
        summary = client.ask(image, "Summarize the visible evidence for a quality report.",
                             row.findings, row.pcb_subset)["answer"]
    except client.VLMError:
        summary = (f"Status: {row.anomaly_status}. {len(row.findings)} region(s) flagged by the vision model. "
                   "No VLM narrative available.")
    return InspectionReport(inspection_id=row.id, pcb_subset=row.pcb_subset,
                            anomaly_status=row.anomaly_status, findings=row.findings,
                            summary=summary, recommendation=recommendation(row.anomaly_status)).model_dump()
