import json
from ..core.config import ROOT

TAXONOMY = json.loads((ROOT / "configs/pcb_taxonomy.json").read_text())
SUBSETS = list(TAXONOMY["subsets"])

def labels(subset: str) -> list[str]:
    return list(TAXONOMY["subsets"][subset].values())

def class_name(subset: str, mask_id: int) -> str | None:
    return TAXONOMY["subsets"][subset].get(str(mask_id))
