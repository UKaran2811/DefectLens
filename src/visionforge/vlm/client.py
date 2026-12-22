import base64, io, json
import httpx
from ..core import config
from ..data.taxonomy import labels

class VLMError(Exception):
    pass

def ask(image, question, findings, subset):
    if not (config.VLM_BASE_URL and config.VLM_MODEL):
        raise VLMError("VLM is not configured; set VLM_BASE_URL and VLM_MODEL")
    img = image.convert("RGB")
    size = img.size
    img.thumbnail((1536, 1536))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    context = {"subset": subset, "allowed_labels": labels(subset), "original_size": size,
               "model_findings": findings, "question": question}
    body = {"model": config.VLM_MODEL, "temperature": 0, "messages": [
        {"role": "system", "content": (config.ROOT / f"configs/prompts/{config.PROMPT_VERSION}.txt").read_text()},
        {"role": "user", "content": [
            {"type": "text", "text": json.dumps(context)},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}]}]}
    headers = {"Authorization": f"Bearer {config.VLM_API_KEY}"} if config.VLM_API_KEY else {}
    try:
        r = httpx.post(f"{config.VLM_BASE_URL}/chat/completions", json=body, headers=headers, timeout=90)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"].strip()
        data = json.loads(text[text.find("{"):text.rfind("}") + 1])
        known = {f["region_id"] for f in findings}
        return {"answer": str(data["answer"]),
                "region_ids": [i for i in data.get("region_ids", []) if i in known],
                "uncertain": bool(data.get("uncertain", True))}
    except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError) as e:
        raise VLMError(f"VLM request failed: {type(e).__name__}")
