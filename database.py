"""SQLite database layer for registered farmers, SMS logs, and scheduler config."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import sqlite3
from typing import Any, Iterator

from config import DB_PATH


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they do not already exist (idempotent)."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS farmers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                mobile TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL DEFAULT '',
                village TEXT NOT NULL DEFAULT '',
                district TEXT NOT NULL,
                selected_crop TEXT NOT NULL,
                sms_consent INTEGER NOT NULL DEFAULT 1,
                consent_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        # Preserve existing DB: add password_hash column if upgrading an older agsmart.db
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(farmers)").fetchall()}
        if "password_hash" not in cols:
            conn.execute("ALTER TABLE farmers ADD COLUMN password_hash TEXT NOT NULL DEFAULT ''")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS otp_verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mobile TEXT NOT NULL,
                otp_hash TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                resend_available_at TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 5,
                verified INTEGER NOT NULL DEFAULT 0,
                consumed INTEGER NOT NULL DEFAULT 0,
                request_id TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sms_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                farmer_id INTEGER,
                farmer_name TEXT NOT NULL,
                mobile TEXT NOT NULL,
                crop TEXT NOT NULL,
                market TEXT NOT NULL,
                predicted_price REAL NOT NULL,
                trend TEXT NOT NULL,
                prediction_date TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                dedupe_key TEXT UNIQUE,
                provider TEXT NOT NULL DEFAULT 'MSG91',
                template_id TEXT NOT NULL DEFAULT '',
                request_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL,
                dlr_code TEXT NOT NULL DEFAULT '',
                error_message TEXT NOT NULL DEFAULT '',
                raw_response TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (farmer_id) REFERENCES farmers (id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scheduler_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                enabled INTEGER NOT NULL DEFAULT 0,
                daily_hour INTEGER NOT NULL DEFAULT 7,
                daily_minute INTEGER NOT NULL DEFAULT 0,
                volatility_threshold_pct REAL NOT NULL DEFAULT 8.0,
                last_daily_run_date TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            )
            """
        )
        now = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            """
            INSERT OR IGNORE INTO scheduler_config (
                id, enabled, daily_hour, daily_minute, volatility_threshold_pct, last_daily_run_date, updated_at
            ) VALUES (1, 0, 7, 0, 8.0, '', ?)
            """,
            (now,),
        )
        conn.commit()


def sanitize_farmer(farmer: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a copy of farmer record without password_hash."""
    if farmer is None:
        return None
    cleaned = dict(farmer)
    cleaned.pop("password_hash", None)
    return cleaned


def upsert_farmer(
    name: str,
    mobile: str,
    village: str,
    district: str,
    selected_crop: str,
    sms_consent: bool,
    password_hash: str | None = None,
) -> dict[str, Any]:
    """Insert or update a registered farmer by normalized 10-digit mobile number."""
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    consent_int = 1 if sms_consent else 0
    consent_at = now if sms_consent else None
    pw_val = password_hash if password_hash is not None else ""

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO farmers (
                name, mobile, password_hash, village, district, selected_crop,
                sms_consent, consent_at, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(mobile) DO UPDATE SET
                name = excluded.name,
                password_hash = CASE
                    WHEN excluded.password_hash != '' THEN excluded.password_hash
                    ELSE farmers.password_hash
                END,
                village = excluded.village,
                district = excluded.district,
                selected_crop = excluded.selected_crop,
                sms_consent = excluded.sms_consent,
                consent_at = COALESCE(excluded.consent_at, farmers.consent_at),
                updated_at = excluded.updated_at
            """,
            (
                name.strip(),
                mobile.strip(),
                pw_val,
                village.strip(),
                district.strip(),
                selected_crop.strip(),
                consent_int,
                consent_at,
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM farmers WHERE mobile = ?", (mobile.strip(),)).fetchone()
        conn.commit()
    return sanitize_farmer(dict(row)) or {}


def list_farmers(consented_only: bool = False) -> list[dict[str, Any]]:
    init_db()
    query = (
        "SELECT id, name, mobile, village, district, selected_crop, sms_consent, "
        "consent_at, created_at, updated_at FROM farmers"
    )
    if consented_only:
        query += " WHERE sms_consent = 1"
    query += " ORDER BY updated_at DESC, id DESC"
    with get_connection() as conn:
        rows = conn.execute(query).fetchall()
    return [dict(r) for r in rows]


def get_farmer_by_mobile(mobile: str) -> dict[str, Any] | None:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM farmers WHERE mobile = ?", (mobile.strip(),)).fetchone()
    return dict(row) if row else None


def create_otp_record(
    mobile: str,
    otp_hash: str,
    expires_at: str,
    resend_available_at: str,
    request_id: str = "",
    max_attempts: int = 5,
) -> int:
    """Invalidate any prior unconsumed OTPs for this mobile and insert a fresh OTP record."""
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            "UPDATE otp_verifications SET consumed = 1, updated_at = ? WHERE mobile = ? AND consumed = 0",
            (now, mobile.strip()),
        )
        cur = conn.execute(
            """
            INSERT INTO otp_verifications (
                mobile, otp_hash, expires_at, resend_available_at,
                attempts, max_attempts, verified, consumed, request_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 0, ?, 0, 0, ?, ?, ?)
            """,
            (mobile.strip(), otp_hash, expires_at, resend_available_at, int(max_attempts), request_id, now, now),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_latest_otp(mobile: str) -> dict[str, Any] | None:
    """Return the most recent OTP verification record for a mobile number."""
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM otp_verifications WHERE mobile = ? ORDER BY id DESC LIMIT 1",
            (mobile.strip(),),
        ).fetchone()
    return dict(row) if row else None


def increment_otp_attempts(otp_id: int) -> int:
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            "UPDATE otp_verifications SET attempts = attempts + 1, updated_at = ? WHERE id = ?",
            (now, int(otp_id)),
        )
        row = conn.execute("SELECT attempts FROM otp_verifications WHERE id = ?", (int(otp_id),)).fetchone()
        conn.commit()
    return int(row["attempts"]) if row else 0


def mark_otp_verified(otp_id: int) -> None:
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            "UPDATE otp_verifications SET verified = 1, updated_at = ? WHERE id = ?",
            (now, int(otp_id)),
        )
        conn.commit()


def consume_otp_record(otp_id: int) -> None:
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            "UPDATE otp_verifications SET consumed = 1, updated_at = ? WHERE id = ?",
            (now, int(otp_id)),
        )
        conn.commit()


def was_alert_sent(dedupe_key: str) -> bool:
    """Check whether a non-failed SMS with this dedupe_key was already logged."""
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id FROM sms_logs WHERE dedupe_key = ? AND status != 'FAILED'",
            (dedupe_key,),
        ).fetchone()
    return row is not None


def log_sms(
    farmer_id: int | None,
    farmer_name: str,
    mobile: str,
    crop: str,
    market: str,
    predicted_price: float,
    trend: str,
    prediction_date: str,
    alert_type: str,
    status: str,
    template_id: str = "",
    request_id: str = "",
    dedupe_key: str | None = None,
    error_message: str = "",
    raw_response: str = "",
) -> int:
    """Persist an SMS dispatch attempt and its result into sms_logs."""
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        if dedupe_key:
            # Replace only if an earlier attempt with this dedupe_key failed
            conn.execute("DELETE FROM sms_logs WHERE dedupe_key = ? AND status = 'FAILED'", (dedupe_key,))
        cur = conn.execute(
            """
            INSERT INTO sms_logs (
                farmer_id, farmer_name, mobile, crop, market, predicted_price, trend,
                prediction_date, alert_type, dedupe_key, provider, template_id,
                request_id, status, dlr_code, error_message, raw_response, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'MSG91', ?, ?, ?, '', ?, ?, ?, ?)
            """,
            (
                farmer_id,
                farmer_name,
                mobile,
                crop,
                market,
                predicted_price,
                trend,
                prediction_date,
                alert_type,
                dedupe_key,
                template_id,
                request_id,
                status,
                error_message,
                raw_response,
                now,
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_delivery_status(
    request_id: str,
    mobile: str,
    status: str,
    dlr_code: str,
    raw_payload: str,
) -> int:
    """Update SMS log status from an MSG91 delivery report webhook."""
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    clean_mobile = mobile[-10:] if len(mobile) >= 10 else mobile
    with get_connection() as conn:
        if request_id and clean_mobile:
            cur = conn.execute(
                """
                UPDATE sms_logs
                SET status = ?, dlr_code = ?, raw_response = ?, updated_at = ?
                WHERE request_id = ? AND mobile = ?
                """,
                (status, dlr_code, raw_payload, now, request_id, clean_mobile),
            )
            if cur.rowcount == 0:
                cur = conn.execute(
                    """
                    UPDATE sms_logs
                    SET status = ?, dlr_code = ?, raw_response = ?, updated_at = ?
                    WHERE request_id = ?
                    """,
                    (status, dlr_code, raw_payload, now, request_id),
                )
        elif request_id:
            cur = conn.execute(
                """
                UPDATE sms_logs
                SET status = ?, dlr_code = ?, raw_response = ?, updated_at = ?
                WHERE request_id = ?
                """,
                (status, dlr_code, raw_payload, now, request_id),
            )
        else:
            return 0
        conn.commit()
        return int(cur.rowcount)


def get_sms_stats() -> dict[str, Any]:
    """Return aggregate counts for farmers and SMS delivery status."""
    init_db()
    with get_connection() as conn:
        farmer_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_farmers,
                COALESCE(SUM(CASE WHEN sms_consent = 1 THEN 1 ELSE 0 END), 0) AS consented_farmers
            FROM farmers
            """
        ).fetchone()
        sms_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_requests,
                COALESCE(SUM(CASE WHEN status IN ('SENT', 'DELIVERED') THEN 1 ELSE 0 END), 0) AS successful_count,
                COALESCE(SUM(CASE WHEN status = 'DELIVERED' THEN 1 ELSE 0 END), 0) AS delivered_count,
                COALESCE(SUM(CASE WHEN status IN ('FAILED', 'NDNC', 'REJECTED', 'BLOCKED') THEN 1 ELSE 0 END), 0) AS failed_count
            FROM sms_logs
            """
        ).fetchone()
        breakdown_rows = conn.execute(
            "SELECT status, COUNT(*) AS count FROM sms_logs GROUP BY status ORDER BY count DESC"
        ).fetchall()

    return {
        "total_farmers": int(farmer_row["total_farmers"]),
        "consented_farmers": int(farmer_row["consented_farmers"]),
        "total_requests": int(sms_row["total_requests"]),
        "successful_count": int(sms_row["successful_count"]),
        "delivered_count": int(sms_row["delivered_count"]),
        "failed_count": int(sms_row["failed_count"]),
        "status_breakdown": [dict(r) for r in breakdown_rows],
    }


def get_sms_history(limit: int = 100) -> list[dict[str, Any]]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, farmer_name, mobile, crop, market, predicted_price, trend,
                   prediction_date, alert_type, request_id, status, dlr_code,
                   error_message, created_at, updated_at
            FROM sms_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_scheduler_config() -> dict[str, Any]:
    init_db()
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM scheduler_config WHERE id = 1").fetchone()
    return dict(row)


def update_scheduler_config(
    enabled: bool,
    daily_hour: int,
    daily_minute: int,
    volatility_threshold_pct: float,
) -> dict[str, Any]:
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE scheduler_config
            SET enabled = ?, daily_hour = ?, daily_minute = ?, volatility_threshold_pct = ?, updated_at = ?
            WHERE id = 1
            """,
            (1 if enabled else 0, int(daily_hour), int(daily_minute), float(volatility_threshold_pct), now),
        )
        row = conn.execute("SELECT * FROM scheduler_config WHERE id = 1").fetchone()
        conn.commit()
    return dict(row)


def mark_daily_run_completed(run_date: str) -> None:
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            "UPDATE scheduler_config SET last_daily_run_date = ?, updated_at = ? WHERE id = 1",
            (run_date, now),
        )
        conn.commit()
