from scipy import ndimage

def regions(amap, threshold, min_area=50, limit=10):
    lab, _ = ndimage.label(amap > threshold)
    found = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(lab), 1):
        hit = lab[ys, xs] == i
        if hit.sum() >= min_area:
            found.append((float(amap[ys, xs][hit].max()), [xs.start, ys.start, xs.stop, ys.stop]))
    found.sort(reverse=True)
    return [{"region_id": f"R{n}", "predicted_class": None, "confidence": None,
             "bbox_xyxy": box, "evidence_source": "vision_model",
             "explanation": f"Anomaly score {s:.2f} (threshold {threshold:.2f}); defect type not classified."}
            for n, (s, box) in enumerate(found[:limit], 1)]
