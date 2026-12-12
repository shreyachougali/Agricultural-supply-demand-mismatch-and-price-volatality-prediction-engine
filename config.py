"""Backend configuration and safe .env loader for AgriPredict AI.

Never exposes MSG91_AUTHKEY to frontend JavaScript, HTML, or API responses.
"""

from __future__ import annotations

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
DB_PATH = BASE_DIR / "agsmart.db"
DATA_CSV_PATH = BASE_DIR / "processed_data" / "karnataka_31districts_clean.csv"


def load_dotenv_file(env_file: Path = ENV_PATH) -> None:
    """Parse KEY=VALUE lines from .env into os.environ without overwriting existing vars."""
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


load_dotenv_file()


def get_msg91_settings() -> dict[str, str]:
    """Return current MSG91 configuration from environment variables."""
    load_dotenv_file()
    daily_tpl = os.environ.get("MSG91_TEMPLATE_ID", "").strip()
    vol_tpl = os.environ.get("MSG91_VOLATILITY_TEMPLATE_ID", "").strip() or daily_tpl
    otp_tpl = os.environ.get("MSG91_OTP_TEMPLATE_ID", "").strip() or daily_tpl
    return {
        "authkey": os.environ.get("MSG91_AUTHKEY", "").strip(),
        "template_id": daily_tpl,
        "volatility_template_id": vol_tpl,
        "otp_template_id": otp_tpl,
        "sender_id": os.environ.get("MSG91_SENDER_ID", "").strip(),
        "country_code": os.environ.get("MSG91_COUNTRY_CODE", "91").strip() or "91",
        "short_url": os.environ.get("MSG91_SHORT_URL", "0").strip() or "0",
    }


def is_msg91_configured() -> bool:
    """Return True only when real non-placeholder Authkey and Template ID are set."""
    cfg = get_msg91_settings()
    auth = cfg["authkey"]
    tpl = cfg["template_id"]
    if not auth or not tpl:
        return False
    placeholders = {"your_msg91_authkey_here", "your_approved_dlt_flow_template_id_here"}
    return auth not in placeholders and tpl not in placeholders


def get_backend_url() -> str:
    load_dotenv_file()
    return os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def get_admin_token() -> str:
    load_dotenv_file()
    return os.environ.get("ADMIN_API_TOKEN", "agsmart-local-admin").strip()
