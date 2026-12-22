from PIL import ImageDraw

def overlay(image, findings):
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    for f in findings:
        box = f["bbox_xyxy"]
        draw.rectangle(box, outline="#ff3b30", width=max(2, out.width // 300))
        draw.text((box[0], max(0, box[1] - 12)), f["region_id"], fill="#ff3b30")
    return out
