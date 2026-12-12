"""Secure Flask backend for AgriPredict AI MSG91 SMS notifications & daily scheduling."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
import secrets
import threading
import time
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.security import check_password_hash, generate_password_hash

from config import get_admin_token, get_msg91_settings, is_msg91_configured, load_dotenv_file
import database as db
import msg91_service
import prediction_engine


load_dotenv_file()
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": ["http://127.0.0.1:8501", "http://localhost:8501"]}})

_SCHEDULER_LOCK = threading.Lock()
_SCHEDULER_STARTED = False


def _require_admin() -> tuple[dict[str, str], int] | None:
    expected = get_admin_token()
    if not expected:
        return None
    provided = request.headers.get("X-Admin-Token", "").strip()
    if provided != expected:
        return {"ok": False, "error": "Unauthorized admin request."}, 401
    return None


def dispatch_daily_and_volatility_alerts(trigger_source: str = "manual") -> dict[str, Any]:
    """Fetch real predictions for consented farmers and dispatch MSG91 daily & volatility SMS."""
    with _SCHEDULER_LOCK:
        sched = db.get_scheduler_config()
        threshold_pct = float(sched["volatility_threshold_pct"])
        farmers = db.list_farmers(consented_only=True)

        summary = {
            "trigger_source": trigger_source,
            "consented_farmers": len(farmers),
            "daily_sent": 0,
            "daily_skipped_duplicate": 0,
            "volatility_sent": 0,
            "volatility_skipped_duplicate": 0,
            "failed": 0,
            "errors": [],
        }

        for farmer in farmers:
            pred = prediction_engine.get_prediction_for_farmer(
                crop=farmer["selected_crop"],
                district=farmer["district"],
                volatility_threshold_pct=threshold_pct,
            )
            if pred is None:
                continue

            # 1. Daily Crop Price SMS (deduplicated per farmer + crop + prediction_date)
            daily_key = f"DAILY:{farmer['mobile']}:{pred['crop']}:{pred['prediction_date']}"
            if db.was_alert_sent(daily_key):
                summary["daily_skipped_duplicate"] += 1
            else:
                res = msg91_service.send_flow_sms(
                    mobile=farmer["mobile"],
                    farmer_name=farmer["name"],
                    crop=pred["crop"],
                    predicted_price=pred["predicted_price"],
                    market=pred["market"],
                    trend=pred["trend"],
                    prediction_date=pred["prediction_date"],
                    alert_type="DAILY",
                )
                db.log_sms(
                    farmer_id=farmer["id"],
                    farmer_name=farmer["name"],
                    mobile=farmer["mobile"],
                    crop=pred["crop"],
                    market=pred["market"],
                    predicted_price=pred["predicted_price"],
                    trend=pred["trend"],
                    prediction_date=pred["prediction_date"],
                    alert_type="DAILY",
                    status=res["status"],
                    template_id=res["template_id"],
                    request_id=res["request_id"],
                    dedupe_key=daily_key,
                    error_message=res["error"],
                    raw_response=res["raw_response"],
                )
                if res["ok"]:
                    summary["daily_sent"] += 1
                else:
                    summary["failed"] += 1
                    summary["errors"].append(f"{farmer['mobile']} (DAILY): {res['error']}")

            # 2. Significant Price Volatility Alert (deduplicated per farmer + crop + date + trend)
            if pred["is_volatile"]:
                vol_key = f"VOLATILITY:{farmer['mobile']}:{pred['crop']}:{pred['prediction_date']}:{pred['trend']}"
                if db.was_alert_sent(vol_key):
                    summary["volatility_skipped_duplicate"] += 1
                else:
                    res_vol = msg91_service.send_flow_sms(
                        mobile=farmer["mobile"],
                        farmer_name=farmer["name"],
                        crop=pred["crop"],
                        predicted_price=pred["predicted_price"],
                        market=pred["market"],
                        trend=f"Alert-{pred['trend']} ({pred['pct_change']:+.1f}%)",
                        prediction_date=pred["prediction_date"],
                        alert_type="VOLATILITY",
                    )
                    db.log_sms(
                        farmer_id=farmer["id"],
                        farmer_name=farmer["name"],
                        mobile=farmer["mobile"],
                        crop=pred["crop"],
                        market=pred["market"],
                        predicted_price=pred["predicted_price"],
                        trend=f"{pred['trend']} ({pred['pct_change']:+.1f}%)",
                        prediction_date=pred["prediction_date"],
                        alert_type="VOLATILITY",
                        status=res_vol["status"],
                        template_id=res_vol["template_id"],
                        request_id=res_vol["request_id"],
                        dedupe_key=vol_key,
                        error_message=res_vol["error"],
                        raw_response=res_vol["raw_response"],
                    )
                    if res_vol["ok"]:
                        summary["volatility_sent"] += 1
                    else:
                        summary["failed"] += 1
                        summary["errors"].append(f"{farmer['mobile']} (VOLATILITY): {res_vol['error']}")

        db.mark_daily_run_completed(datetime.now().strftime("%Y-%m-%d"))
        return summary


def _scheduler_loop() -> None:
    """Background daemon loop checking every 30s if the configured daily run is due."""
    while True:
        try:
            sched = db.get_scheduler_config()
            if sched["enabled"] == 1 and is_msg91_configured():
                now = datetime.now()
                today_str = now.strftime("%Y-%m-%d")
                is_due = (now.hour, now.minute) >= (int(sched["daily_hour"]), int(sched["daily_minute"]))
                if is_due and sched["last_daily_run_date"] != today_str:
                    dispatch_daily_and_volatility_alerts(trigger_source="scheduler")
        except Exception:
            pass
        time.sleep(30)


def start_scheduler_thread() -> None:
    global _SCHEDULER_STARTED
    if _SCHEDULER_STARTED:
        return
    t = threading.Thread(target=_scheduler_loop, daemon=True, name="msg91-daily-scheduler")
    t.start()
    _SCHEDULER_STARTED = True


@app.get("/api/health")
def health() -> Any:
    db.init_db()
    settings = get_msg91_settings()
    return jsonify(
        {
            "ok": True,
            "database": "sqlite",
            "msg91_configured": is_msg91_configured(),
            "template_configured": bool(settings["template_id"]) and settings["template_id"] != "your_approved_dlt_flow_template_id_here",
            "sender_id": settings["sender_id"] or "(default from flow)",
        }
    )


@app.post("/api/farmers/register")
def register_farmer() -> Any:
    body = request.get_json(silent=True) or {}
    name = str(body.get("name", "")).strip()
    clean_mobile = msg91_service.normalize_indian_mobile(body.get("mobile", ""))
    password = str(body.get("password", ""))
    village = str(body.get("village", "")).strip()
    district = str(body.get("district", "")).strip()
    selected_crop = str(body.get("selected_crop", "")).strip()
    sms_consent = bool(body.get("sms_consent", False))

    if not name:
        return jsonify({"ok": False, "error": "Farmer name is required."}), 400
    if not clean_mobile:
        return jsonify({"ok": False, "error": "Valid 10-digit Indian mobile number is required."}), 400
    if len(password) < 6:
        return jsonify({"ok": False, "error": "Password must be at least 6 characters."}), 400
    if not district or not selected_crop:
        return jsonify({"ok": False, "error": "District and preferred crop are required."}), 400

    pw_hash = generate_password_hash(password)
    farmer = db.upsert_farmer(
        name=name,
        mobile=clean_mobile,
        village=village,
        district=district,
        selected_crop=selected_crop,
        sms_consent=sms_consent,
        password_hash=pw_hash,
    )
    return jsonify({"ok": True, "farmer": farmer})


@app.post("/api/auth/send-otp")
def auth_send_otp() -> Any:
    """Validate mobile + password, generate a 6-digit OTP, and send it via MSG91."""
    body = request.get_json(silent=True) or {}
    clean_mobile = msg91_service.normalize_indian_mobile(body.get("mobile", ""))
    password = str(body.get("password", ""))

    if not clean_mobile:
        return jsonify({"ok": False, "error": "Enter a valid 10-digit registered mobile number."}), 400
    if not password:
        return jsonify({"ok": False, "error": "Password is required before requesting an OTP."}), 400

    farmer = db.get_farmer_by_mobile(clean_mobile)
    if not farmer:
        return jsonify({"ok": False, "error": "Mobile number is not registered. Please register first."}), 404
    if not farmer.get("password_hash") or not check_password_hash(farmer["password_hash"], password):
        return jsonify({"ok": False, "error": "Incorrect password for this mobile number."}), 401

    now = datetime.now()
    latest_otp = db.get_latest_otp(clean_mobile)
    if latest_otp and int(latest_otp["consumed"]) == 0:
        resend_at = datetime.fromisoformat(latest_otp["resend_available_at"])
        if now < resend_at:
            remaining = int((resend_at - now).total_seconds()) + 1
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": f"Please wait {remaining}s before requesting another OTP.",
                        "cooldown_remaining": remaining,
                    }
                ),
                429,
            )

    otp_code = f"{secrets.randbelow(900000) + 100000}"
    otp_hash = generate_password_hash(otp_code)
    expires_at = (now + timedelta(minutes=5)).isoformat(timespec="seconds")
    resend_available_at = (now + timedelta(seconds=45)).isoformat(timespec="seconds")

    sms_res = msg91_service.send_otp_sms(
        mobile=clean_mobile,
        farmer_name=farmer["name"],
        otp_code=otp_code,
    )
    db.log_sms(
        farmer_id=farmer["id"],
        farmer_name=farmer["name"],
        mobile=clean_mobile,
        crop=farmer["selected_crop"],
        market=f"{farmer['district']} APMC",
        predicted_price=0.0,
        trend="OTP",
        prediction_date=now.strftime("%Y-%m-%d"),
        alert_type="OTP",
        status=sms_res["status"],
        template_id=sms_res["template_id"],
        request_id=sms_res["request_id"],
        dedupe_key=None,
        error_message=sms_res["error"],
        raw_response=sms_res["raw_response"],
    )

    if not sms_res["ok"]:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": f"MSG91 OTP dispatch failed: {sms_res['error']}",
                }
            ),
            502,
        )

    db.create_otp_record(
        mobile=clean_mobile,
        otp_hash=otp_hash,
        expires_at=expires_at,
        resend_available_at=resend_available_at,
        request_id=sms_res["request_id"],
        max_attempts=5,
    )
    return jsonify(
        {
            "ok": True,
            "message": f"6-digit OTP sent via MSG91 to +91-{clean_mobile}. Valid for 5 minutes.",
            "cooldown_seconds": 45,
            "expires_in_seconds": 300,
            "request_id": sms_res["request_id"],
        }
    )


@app.post("/api/auth/verify-otp")
def auth_verify_otp() -> Any:
    """Verify the 6-digit OTP on the backend (5-min expiry, max 5 attempts)."""
    body = request.get_json(silent=True) or {}
    clean_mobile = msg91_service.normalize_indian_mobile(body.get("mobile", ""))
    otp_code = str(body.get("otp", "")).strip()

    if not clean_mobile:
        return jsonify({"ok": False, "error": "Valid 10-digit mobile number is required."}), 400
    if len(otp_code) != 6 or not otp_code.isdigit():
        return jsonify({"ok": False, "error": "Enter a valid 6-digit numeric OTP."}), 400

    record = db.get_latest_otp(clean_mobile)
    if not record or int(record["consumed"]) == 1:
        return jsonify({"ok": False, "error": "No active OTP found. Please click Send OTP first."}), 400

    now = datetime.now()
    if now > datetime.fromisoformat(record["expires_at"]):
        db.consume_otp_record(record["id"])
        return jsonify({"ok": False, "error": "OTP has expired (5-minute limit). Please request a new OTP."}), 400

    if int(record["attempts"]) >= int(record["max_attempts"]):
        db.consume_otp_record(record["id"])
        return jsonify({"ok": False, "error": "Too many incorrect OTP attempts. Please request a new OTP."}), 429

    if int(record["verified"]) == 1:
        return jsonify({"ok": True, "verified": True, "message": "OTP already verified. You may now click Login."})

    if not check_password_hash(record["otp_hash"], otp_code):
        attempts_now = db.increment_otp_attempts(record["id"])
        remaining = max(0, int(record["max_attempts"]) - attempts_now)
        if remaining == 0:
            db.consume_otp_record(record["id"])
            return jsonify({"ok": False, "error": "Maximum incorrect OTP attempts reached. Request a new OTP."}), 429
        return jsonify({"ok": False, "error": f"Invalid OTP. {remaining} attempt(s) remaining."}), 401

    db.mark_otp_verified(record["id"])
    return jsonify({"ok": True, "verified": True, "message": "OTP verified successfully. Click Login to continue."})


@app.post("/api/auth/login")
def auth_login() -> Any:
    """Authenticate farmer with mobile + password + verified OTP."""
    body = request.get_json(silent=True) or {}
    clean_mobile = msg91_service.normalize_indian_mobile(body.get("mobile", ""))
    password = str(body.get("password", ""))

    if not clean_mobile or not password:
        return jsonify({"ok": False, "error": "Registered mobile number and password are required."}), 400

    farmer = db.get_farmer_by_mobile(clean_mobile)
    if not farmer or not farmer.get("password_hash") or not check_password_hash(farmer["password_hash"], password):
        return jsonify({"ok": False, "error": "Invalid mobile number or password."}), 401

    record = db.get_latest_otp(clean_mobile)
    if not record or int(record["consumed"]) == 1 or int(record["verified"]) != 1:
        return jsonify({"ok": False, "error": "OTP verification is required before logging in."}), 403

    if datetime.now() > datetime.fromisoformat(record["expires_at"]):
        db.consume_otp_record(record["id"])
        return jsonify({"ok": False, "error": "Verified OTP has expired. Please request and verify a new OTP."}), 403

    db.consume_otp_record(record["id"])
    return jsonify({"ok": True, "farmer": db.sanitize_farmer(farmer)})


@app.get("/api/farmers")
def get_farmers() -> Any:
    auth_err = _require_admin()
    if auth_err:
        return jsonify(auth_err[0]), auth_err[1]
    consented_only = request.args.get("consented_only", "false").lower() == "true"
    farmers = db.list_farmers(consented_only=consented_only)
    return jsonify({"ok": True, "farmers": farmers, "count": len(farmers)})


@app.get("/api/predictions")
def get_predictions() -> Any:
    crop = request.args.get("crop")
    district = request.args.get("district")
    sched = db.get_scheduler_config()
    threshold = float(sched["volatility_threshold_pct"])
    if crop and district:
        pred = prediction_engine.get_prediction_for_farmer(crop, district, volatility_threshold_pct=threshold)
        if pred is None:
            return jsonify({"ok": False, "error": "No prediction data for selected crop & district."}), 404
        return jsonify({"ok": True, "prediction": pred})
    preds = prediction_engine.get_all_latest_predictions(volatility_threshold_pct=threshold, crop=crop)
    return jsonify({"ok": True, "predictions": preds, "count": len(preds)})


@app.post("/api/sms/test")
def send_test_sms() -> Any:
    auth_err = _require_admin()
    if auth_err:
        return jsonify(auth_err[0]), auth_err[1]

    body = request.get_json(silent=True) or {}
    clean_mobile = msg91_service.normalize_indian_mobile(body.get("mobile", ""))
    farmer_name = str(body.get("farmer_name", "Admin Test")).strip() or "Admin Test"
    crop = str(body.get("crop", "Onion")).strip() or "Onion"
    district = str(body.get("district", "Gadag")).strip() or "Gadag"

    if not clean_mobile:
        return jsonify({"ok": False, "error": "Enter a valid 10-digit Indian mobile number."}), 400

    sched = db.get_scheduler_config()
    pred = prediction_engine.get_prediction_for_farmer(
        crop=crop,
        district=district,
        volatility_threshold_pct=float(sched["volatility_threshold_pct"]),
    )
    if pred is None:
        return jsonify({"ok": False, "error": f"No prediction found for {crop} in {district}."}), 404

    res = msg91_service.send_flow_sms(
        mobile=clean_mobile,
        farmer_name=farmer_name,
        crop=pred["crop"],
        predicted_price=pred["predicted_price"],
        market=pred["market"],
        trend=pred["trend"],
        prediction_date=pred["prediction_date"],
        alert_type="TEST",
    )

    farmer_row = db.get_farmer_by_mobile(clean_mobile)
    log_id = db.log_sms(
        farmer_id=farmer_row["id"] if farmer_row else None,
        farmer_name=farmer_name,
        mobile=clean_mobile,
        crop=pred["crop"],
        market=pred["market"],
        predicted_price=pred["predicted_price"],
        trend=pred["trend"],
        prediction_date=pred["prediction_date"],
        alert_type="TEST",
        status=res["status"],
        template_id=res["template_id"],
        request_id=res["request_id"],
        dedupe_key=None,  # Admins can run multiple test SMS checks
        error_message=res["error"],
        raw_response=res["raw_response"],
    )

    status_code = 200 if res["ok"] else 502
    return jsonify({"ok": res["ok"], "log_id": log_id, "prediction": pred, "msg91": res}), status_code


@app.post("/api/sms/run-daily")
def run_daily_sms() -> Any:
    auth_err = _require_admin()
    if auth_err:
        return jsonify(auth_err[0]), auth_err[1]
    summary = dispatch_daily_and_volatility_alerts(trigger_source="admin_manual")
    return jsonify({"ok": True, "summary": summary})


@app.get("/api/sms/stats")
def sms_stats() -> Any:
    auth_err = _require_admin()
    if auth_err:
        return jsonify(auth_err[0]), auth_err[1]
    return jsonify({"ok": True, "stats": db.get_sms_stats()})


@app.get("/api/sms/logs")
def sms_logs() -> Any:
    auth_err = _require_admin()
    if auth_err:
        return jsonify(auth_err[0]), auth_err[1]
    limit = min(500, max(1, int(request.args.get("limit", "100"))))
    return jsonify({"ok": True, "logs": db.get_sms_history(limit=limit)})


@app.route("/api/scheduler", methods=["GET", "POST"])
def scheduler_endpoint() -> Any:
    auth_err = _require_admin()
    if auth_err:
        return jsonify(auth_err[0]), auth_err[1]

    if request.method == "GET":
        return jsonify({"ok": True, "scheduler": db.get_scheduler_config()})

    body = request.get_json(silent=True) or {}
    enabled = bool(body.get("enabled", False))
    daily_hour = int(body.get("daily_hour", 7))
    daily_minute = int(body.get("daily_minute", 0))
    threshold = float(body.get("volatility_threshold_pct", 8.0))

    if not (0 <= daily_hour <= 23) or not (0 <= daily_minute <= 59):
        return jsonify({"ok": False, "error": "daily_hour must be 0-23 and daily_minute 0-59."}), 400
    if not (1.0 <= threshold <= 50.0):
        return jsonify({"ok": False, "error": "volatility_threshold_pct must be between 1.0 and 50.0."}), 400

    cfg = db.update_scheduler_config(enabled, daily_hour, daily_minute, threshold)
    return jsonify({"ok": True, "scheduler": cfg})


@app.post("/api/msg91/webhook")
def msg91_webhook() -> Any:
    """Receive MSG91 Delivery Report (DLR) webhook callbacks and update sms_logs."""
    payload = request.get_json(silent=True) or request.form.to_dict() or {}
    entries = payload if isinstance(payload, list) else [payload]

    updated_total = 0
    for item in entries:
        if not isinstance(item, dict):
            continue
        req_id = str(item.get("requestId") or item.get("request_id") or "").strip()
        mobile = str(item.get("telNum") or item.get("mobile") or item.get("mobiles") or "").strip()
        raw_status = item.get("status") or item.get("description") or ""
        canonical = msg91_service.map_msg91_dlr_status(raw_status)
        updated_total += db.update_delivery_status(
            request_id=req_id,
            mobile=mobile,
            status=canonical,
            dlr_code=str(raw_status),
            raw_payload=json.dumps(item),
        )

    return jsonify({"ok": True, "updated": updated_total})


if __name__ == "__main__":
    db.init_db()
    start_scheduler_thread()
    host = os.environ.get("BACKEND_HOST", "127.0.0.1")
    port = int(os.environ.get("BACKEND_PORT", "8000"))
    app.run(host=host, port=port, debug=False, use_reloader=False)
