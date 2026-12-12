"""Official MSG91 v5 SMS Flow API client and delivery report mapper."""

from __future__ import annotations

import json
import re
from typing import Any
import requests

from config import get_msg91_settings, is_msg91_configured


MSG91_FLOW_URL = "https://control.msg91.com/api/v5/flow/"

MSG91_DLR_STATUS_MAP = {
    "1": "DELIVERED",
    "2": "FAILED",
    "9": "NDNC",
    "16": "REJECTED",
    "17": "BLOCKED",
    "25": "REJECTED",
    "DELIVERED": "DELIVERED",
    "FAILED": "FAILED",
    "NDNC": "NDNC",
    "REJECTED": "REJECTED",
    "BLOCKED": "BLOCKED",
}


def normalize_indian_mobile(mobile: str) -> str | None:
    """Validate and normalize a 10-digit Indian mobile number (returns 10 digits or None)."""
    digits = re.sub(r"\D", "", str(mobile or ""))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if re.fullmatch(r"[6-9]\d{9}", digits):
        return digits
    return None


def map_msg91_dlr_status(raw_status: Any) -> str:
    """Map MSG91 webhook status code or text into a canonical status label."""
    key = str(raw_status or "").strip().upper()
    return MSG91_DLR_STATUS_MAP.get(key, key or "UNKNOWN")


def send_flow_sms(
    mobile: str,
    farmer_name: str,
    crop: str,
    predicted_price: int | float,
    market: str,
    trend: str,
    prediction_date: str,
    alert_type: str = "DAILY",
) -> dict[str, Any]:
    """Send a template-based SMS via MSG91 v5 Flow API.

    Credentials are read strictly on the backend from environment variables.
    """
    clean_mobile = normalize_indian_mobile(mobile)
    if not clean_mobile:
        return {
            "ok": False,
            "status": "FAILED",
            "template_id": "",
            "request_id": "",
            "error": "Invalid 10-digit Indian mobile number (must start with 6-9).",
            "raw_response": "",
        }

    settings = get_msg91_settings()
    if not is_msg91_configured():
        return {
            "ok": False,
            "status": "FAILED",
            "template_id": settings["template_id"],
            "request_id": "",
            "error": "MSG91 credentials are not configured in .env (set MSG91_AUTHKEY and MSG91_TEMPLATE_ID).",
            "raw_response": "",
        }

    template_id = (
        settings["volatility_template_id"] if alert_type == "VOLATILITY" else settings["template_id"]
    )
    price_str = f"{int(round(predicted_price))}"
    json_data: dict[str, Any] = {
        "template_id": template_id,
        "short_url": settings["short_url"],
        "mobiles": f"{settings['country_code']}{clean_mobile}",
        # Standard MSG91 positional variables (##VAR1##..##VAR6##)
        "VAR1": farmer_name,
        "VAR2": crop,
        "VAR3": f"Rs.{price_str}/qtl",
        "VAR4": market,
        "VAR5": trend,
        "VAR6": prediction_date,
        # Named aliases in case approved DLT template uses named placeholders
        "name": farmer_name,
        "crop": crop,
        "price": price_str,
        "market": market,
        "trend": trend,
        "date": prediction_date,
    }
    if settings["sender_id"]:
        json_data["sender"] = settings["sender_id"]

    headers = {
        "Authkey": settings["authkey"],
        "accept": "application/json",
        "content-type": "application/json",
    }

    try:
        resp = requests.post(MSG91_FLOW_URL, json=json_data, headers=headers, timeout=15)
        try:
            data = resp.json()
            raw_text = json.dumps(data)
        except ValueError:
            data = {}
            raw_text = resp.text

        is_success = resp.ok and str(data.get("type", "")).lower() == "success"
        request_id = str(data.get("request_id") or data.get("message") or "")
        if is_success:
            return {
                "ok": True,
                "status": "SENT",
                "template_id": template_id,
                "request_id": request_id,
                "error": "",
                "raw_response": raw_text,
            }
        err_msg = str(data.get("message") or raw_text or f"HTTP {resp.status_code}")
        return {
            "ok": False,
            "status": "FAILED",
            "template_id": template_id,
            "request_id": request_id,
            "error": err_msg,
            "raw_response": raw_text,
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "status": "FAILED",
            "template_id": template_id,
            "request_id": "",
            "error": str(exc),
            "raw_response": "",
        }


def send_otp_sms(
    mobile: str,
    farmer_name: str,
    otp_code: str,
) -> dict[str, Any]:
    """Send a 6-digit login verification OTP via MSG91 v5 Flow API."""
    clean_mobile = normalize_indian_mobile(mobile)
    if not clean_mobile:
        return {
            "ok": False,
            "status": "FAILED",
            "template_id": "",
            "request_id": "",
            "error": "Invalid 10-digit Indian mobile number.",
            "raw_response": "",
        }

    settings = get_msg91_settings()
    template_id = settings["otp_template_id"]
    if not is_msg91_configured() or not template_id:
        return {
            "ok": False,
            "status": "FAILED",
            "template_id": template_id,
            "request_id": "",
            "error": "MSG91 credentials are not configured in .env (set MSG91_AUTHKEY and MSG91_TEMPLATE_ID / MSG91_OTP_TEMPLATE_ID).",
            "raw_response": "",
        }

    json_data: dict[str, Any] = {
        "template_id": template_id,
        "short_url": settings["short_url"],
        "mobiles": f"{settings['country_code']}{clean_mobile}",
        "VAR1": otp_code,
        "VAR2": farmer_name or "Farmer",
        "otp": otp_code,
        "OTP": otp_code,
        "name": farmer_name or "Farmer",
    }
    if settings["sender_id"]:
        json_data["sender"] = settings["sender_id"]

    headers = {
        "Authkey": settings["authkey"],
        "accept": "application/json",
        "content-type": "application/json",
    }

    try:
        resp = requests.post(MSG91_FLOW_URL, json=json_data, headers=headers, timeout=15)
        try:
            data = resp.json()
            raw_text = json.dumps(data)
        except ValueError:
            data = {}
            raw_text = resp.text

        is_success = resp.ok and str(data.get("type", "")).lower() == "success"
        request_id = str(data.get("request_id") or data.get("message") or "")
        if is_success:
            return {
                "ok": True,
                "status": "SENT",
                "template_id": template_id,
                "request_id": request_id,
                "error": "",
                "raw_response": raw_text,
            }
        err_msg = str(data.get("message") or raw_text or f"HTTP {resp.status_code}")
        return {
            "ok": False,
            "status": "FAILED",
            "template_id": template_id,
            "request_id": request_id,
            "error": err_msg,
            "raw_response": raw_text,
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "status": "FAILED",
            "template_id": template_id,
            "request_id": "",
            "error": str(exc),
            "raw_response": "",
        }
