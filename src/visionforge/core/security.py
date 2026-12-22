from fastapi import Header, HTTPException
from . import config

def require_key(x_api_key: str = Header("")):
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(401, "Invalid API key")
