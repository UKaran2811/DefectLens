import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
load_dotenv(ROOT / ".env")
env = os.getenv
DATABASE_URL = env("DATABASE_URL") or "sqlite:///visionforge.db"
STORAGE = Path(env("IMAGE_STORAGE_DIR") or "storage/inspections")
ARTIFACTS = ROOT / "artifacts"
MAX_BYTES = int(env("MAX_UPLOAD_MB") or 10) * 1024 * 1024
BLUR_THRESHOLD = float(env("BLUR_THRESHOLD") or 15)
API_KEY = env("API_KEY", "")
VLM_BASE_URL = env("VLM_BASE_URL", "").rstrip("/")
VLM_MODEL = env("VLM_MODEL", "")
VLM_API_KEY = env("VLM_API_KEY", "")
PROMPT_VERSION = "pcb_inspection_v1"
RULE_VERSION = "rules_v1"
