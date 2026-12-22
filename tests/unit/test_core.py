import numpy as np
from visionforge.data.taxonomy import class_name
from visionforge.services.rules_service import recommendation, status
from visionforge.vision.anomaly_localizer import regions

def test_taxonomy():
    assert class_name("pcb4", 6) == "Wrong Place"
    assert class_name("pcb7", 9) is None

def test_regions():
    m = np.zeros((100, 100))
    m[10:30, 20:50] = 5
    assert regions(m, 1)[0]["bbox_xyxy"] == [20, 10, 50, 30]
    assert regions(m, 10) == []

def test_rules():
    assert status(5, 1, [{}], 100, 15) == "anomaly_detected"
    assert status(0, 1, [], 1, 15) == "uncertain"
    assert recommendation("uncertain") == "reinspect"
