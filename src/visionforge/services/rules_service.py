def status(score, threshold, findings, sharpness, blur_threshold):
    if sharpness < blur_threshold:
        return "uncertain"
    if findings:
        return "anomaly_detected"
    return "uncertain" if score > threshold else "no_anomaly_detected"

def recommendation(anomaly_status):
    return {"anomaly_detected": "review_required", "uncertain": "reinspect",
            "no_anomaly_detected": "no_anomaly_detected"}[anomaly_status]
