"""Accessible, mobile-first Farmer Portal Login component for AgriPredict AI.

Designed with high-contrast outdoor-readable colors (#1B4332 deep forest green,
#FAF6ED warm cream/earth backdrop, crisp #FFFFFF card container), inline field
validation, +91 prefix badge, password Show/Hide toggle, loading spinner, and
a clean handleLogin(form_data) hook for backend integration.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

import streamlit as st
import streamlit.components.v1 as components


INDIAN_MOBILE_REGEX = re.compile(r"^[6-9]\d{9}$")


def validate_login_fields(farmer_name: str, contact_number: str, password: str) -> dict[str, str]:
    """Validate Farmer's Full Name, 10-digit Indian Contact Number, and Password."""
    errors: dict[str, str] = {}

    clean_name = farmer_name.strip()
    if not clean_name:
        errors["farmerName"] = "Farmer's full name is required."
    elif len(clean_name) < 2:
        errors["farmerName"] = "Full name must be at least 2 characters long."

    clean_phone = contact_number.strip()
    if not clean_phone:
        errors["contactNumber"] = "10-digit Indian contact number is required."
    elif not clean_phone.isdigit() or len(clean_phone) != 10:
        errors["contactNumber"] = "Enter exactly 10 digits (numbers only, without +91)."
    elif not INDIAN_MOBILE_REGEX.match(clean_phone):
        errors["contactNumber"] = "Enter a valid Indian mobile number starting with 6, 7, 8, or 9."

    if not password:
        errors["password"] = "Password is required."
    elif len(password) < 6:
        errors["password"] = "Password must be at least 6 characters long."

    return errors


def handleLogin(
    form_data: dict[str, str],
    on_authenticated: Callable[[dict[str, str]], tuple[bool, str]] | None = None,
) -> tuple[bool, str]:
    """Placeholder login handler ready for backend API wiring.

    Logs { farmerName, contactNumber, password } to the browser developer console
    and delegates to the backend/session callback when provided.
    """
    payload = {
        "farmerName": form_data.get("farmerName", "").strip(),
        "contactNumber": form_data.get("contactNumber", "").strip(),
        "password": form_data.get("password", ""),
    }

    # Log payload to browser DevTools console for easy debugging / API wiring
    components.html(
        f"<script>console.log('handleLogin(formData):', {json.dumps(payload)});</script>",
        height=0,
        width=0,
    )

    if on_authenticated is not None:
        return on_authenticated(payload)

    return True, f"Welcome, {payload['farmerName']}! Login validated for +91-{payload['contactNumber']}."


def _inject_login_styles() -> None:
    """Apply high-contrast outdoor-readable theme (#1B4332 + warm cream + white card)."""
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 10% 10%, rgba(45, 106, 79, 0.09), transparent 35%),
                radial-gradient(circle at 90% 90%, rgba(27, 67, 50, 0.08), transparent 35%),
                #FAF6ED;
            color: #1B4332;
        }
        .block-container {
            max-width: 520px !important;
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            margin: 0 auto !important;
        }
        .farmer-login-header {
            background: #FFFFFF;
            border: 1.5px solid #D8E2DC;
            border-top: 6px solid #1B4332;
            border-radius: 18px;
            padding: 24px 22px 18px 22px;
            box-shadow: 0 12px 30px rgba(27, 67, 50, 0.09);
            margin-bottom: 14px;
            text-align: center;
        }
        .farmer-portal-badge {
            display: inline-block;
            background: #E8F5E9;
            color: #1B4332;
            border: 1px solid #95D5B2;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 10px;
        }
        .farmer-login-title {
            color: #1B4332;
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 6px 0;
        }
        .farmer-login-subtitle {
            color: #374151;
            font-size: 0.94rem;
            line-height: 1.45;
            margin: 0;
        }
        .field-label {
            display: block;
            font-size: 0.94rem;
            font-weight: 700;
            color: #1B4332;
            margin: 10px 0 4px 0;
        }
        .field-required {
            color: #B91C1C;
            font-weight: 800;
        }
        .prefix-badge {
            background: #EDF2EF;
            border: 1.5px solid #95D5B2;
            color: #1B4332;
            font-weight: 800;
            font-size: 1rem;
            border-radius: 10px;
            height: 46px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-top: 1px;
        }
        .inline-field-error {
            background: #FEF2F2;
            border-left: 4px solid #DC2626;
            color: #991B1B;
            font-size: 0.84rem;
            font-weight: 600;
            padding: 6px 10px;
            border-radius: 6px;
            margin: 4px 0 8px 0;
        }
        .stTextInput input {
            min-height: 46px !important;
            font-size: 1rem !important;
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border: 1.5px solid #95D5B2 !important;
            border-radius: 10px !important;
        }
        .stTextInput input:focus {
            border-color: #1B4332 !important;
            box-shadow: 0 0 0 2px rgba(27, 67, 50, 0.2) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1.5px solid #D8E2DC !important;
            border-radius: 18px !important;
            padding: 18px 20px !important;
            box-shadow: 0 12px 28px rgba(27, 67, 50, 0.08);
        }
        button[kind="primary"] {
            background-color: #1B4332 !important;
            border-color: #1B4332 !important;
            color: #FFFFFF !important;
            min-height: 50px !important;
            font-size: 1.05rem !important;
            font-weight: 700 !important;
            border-radius: 12px !important;
        }
        button[kind="primary"]:hover {
            background-color: #2D6A4F !important;
            border-color: #2D6A4F !important;
        }
        button[kind="secondary"] {
            min-height: 44px !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            color: #1B4332 !important;
            border-color: #B7E4C7 !important;
            background-color: #F7FBF8 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_login_page(
    all_districts: list[str] | None = None,
    all_commodities: list[str] | None = None,
    on_authenticated: Callable[[dict[str, str]], tuple[bool, str]] | None = None,
    on_register: Callable[[str, str, str, str, str, str, bool], tuple[bool, str]] | None = None,
) -> None:
    """Render the accessible, mobile-first Farmer Portal Login page."""
    _inject_login_styles()

    if "show_login_password" not in st.session_state:
        st.session_state.show_login_password = False
    if "login_subview" not in st.session_state:
        st.session_state.login_subview = "login"
    if "login_field_errors" not in st.session_state:
        st.session_state.login_field_errors = {}

    st.markdown(
        """
        <header class="farmer-login-header" role="banner">
            <div class="farmer-portal-badge">🌾 Agricultural Supply-Demand &amp; Price Engine</div>
            <h1 class="farmer-login-title">Farmer Portal Login</h1>
            <p class="farmer-login-subtitle">
                Welcome back! Sign in to access real-time Karnataka mandi prices, volatility alerts, and market forecasts.
            </p>
        </header>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.login_subview == "register":
        with st.container(border=True):
            st.markdown("#### 🌱 New Farmer Registration")
            st.caption("Create or update your farmer profile using your 10-digit Indian mobile number.")
            dists = all_districts or ["Gadag", "Dharwad (Hubballi)", "Haveri"]
            crops = all_commodities or ["Onion", "Tomato", "Tur / Arhar (Red Gram)"]

            with st.form("new_farmer_register_form"):
                r_name = st.text_input("Farmer's Full Name", placeholder="e.g., Ramesh Patil")
                r_mobile = st.text_input("Contact Number (+91)", placeholder="10-digit mobile number", max_chars=10)
                r_pw = st.text_input("Create Password (min 6 characters)", type="password")
                rc1, rc2 = st.columns(2)
                with rc1:
                    r_village = st.text_input("Village / Town", placeholder="e.g., Hulkoti")
                    r_dist = st.selectbox("Home District", dists, index=dists.index("Gadag") if "Gadag" in dists else 0)
                with rc2:
                    r_crop = st.selectbox("Primary Crop", crops, index=crops.index("Onion") if "Onion" in crops else 0)
                    r_consent = st.checkbox("Consent to SMS price alerts", value=True)

                reg_btn = st.form_submit_button("Create Farmer Account", type="primary", width="stretch")
                if reg_btn:
                    errs = validate_login_fields(r_name, r_mobile, r_pw)
                    if errs:
                        for msg in errs.values():
                            st.error(msg)
                    elif on_register is not None:
                        ok_r, msg_r = on_register(
                            r_name.strip(),
                            r_mobile.strip(),
                            r_pw,
                            r_village.strip(),
                            r_dist,
                            r_crop,
                            bool(r_consent),
                        )
                        if ok_r:
                            st.session_state.prefill_farmer_name = r_name.strip()
                            st.session_state.prefill_contact_number = r_mobile.strip()
                            st.success(f"{msg_r} You can now log in.")
                        else:
                            st.error(msg_r)
                    else:
                        st.success("Registration validated! Please return to Login.")

            if st.button("← Back to Farmer Portal Login", width="stretch", key="btn_back_to_login"):
                st.session_state.login_subview = "login"
                st.rerun()
        return

    with st.container(border=True):
        errors: dict[str, str] = st.session_state.get("login_field_errors", {})

        # 1. Farmer's Full Name
        st.markdown(
            '<label class="field-label" for="farmer_name_input">'
            'Farmer\'s Full Name <span class="field-required" aria-hidden="true">*</span>'
            "</label>",
            unsafe_allow_html=True,
        )
        farmer_name = st.text_input(
            "Farmer's Full Name",
            value=st.session_state.get("prefill_farmer_name", ""),
            placeholder="e.g., Ramesh Patil",
            label_visibility="collapsed",
            key="farmer_name_input",
        )
        if "farmerName" in errors:
            st.markdown(
                f'<div class="inline-field-error" role="alert" aria-live="polite">{errors["farmerName"]}</div>',
                unsafe_allow_html=True,
            )

        # 2. Contact Number (+91 prefix + 10-digit validation)
        st.markdown(
            '<label class="field-label" for="contact_number_input">'
            'Contact Number <span class="field-required" aria-hidden="true">*</span>'
            "</label>",
            unsafe_allow_html=True,
        )
        prefix_col, phone_col = st.columns([0.22, 0.78], gap="small")
        with prefix_col:
            st.markdown('<div class="prefix-badge" aria-label="India country code +91">+91</div>', unsafe_allow_html=True)
        with phone_col:
            contact_number = st.text_input(
                "Contact Number",
                value=st.session_state.get("prefill_contact_number", ""),
                placeholder="10-digit mobile number",
                max_chars=10,
                label_visibility="collapsed",
                key="contact_number_input",
            )
        if "contactNumber" in errors:
            st.markdown(
                f'<div class="inline-field-error" role="alert" aria-live="polite">{errors["contactNumber"]}</div>',
                unsafe_allow_html=True,
            )

        # 3. Password with Show/Hide eye icon toggle
        st.markdown(
            '<label class="field-label" for="farmer_password_input">'
            'Password <span class="field-required" aria-hidden="true">*</span>'
            "</label>",
            unsafe_allow_html=True,
        )
        pw_col, eye_col = st.columns([0.82, 0.18], gap="small")
        with pw_col:
            password_type = "default" if st.session_state.show_login_password else "password"
            password = st.text_input(
                "Password",
                type=password_type,
                placeholder="Minimum 6 characters",
                label_visibility="collapsed",
                key="farmer_password_input",
            )
        with eye_col:
            eye_icon = "🙈" if st.session_state.show_login_password else "👁️"
            eye_help = "Hide password" if st.session_state.show_login_password else "Show password"
            if st.button(eye_icon, help=eye_help, width="stretch", key="btn_toggle_pw"):
                st.session_state.show_login_password = not st.session_state.show_login_password
                st.rerun()
        if "password" in errors:
            st.markdown(
                f'<div class="inline-field-error" role="alert" aria-live="polite">{errors["password"]}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

        # Primary Login Submit Button with Loading Spinner State
        if st.button("Login", type="primary", width="stretch", key="btn_farmer_portal_login"):
            validation_errors = validate_login_fields(farmer_name, contact_number, password)
            st.session_state.login_field_errors = validation_errors

            if validation_errors:
                st.rerun()
            else:
                with st.spinner("Signing in to Farmer Portal..."):
                    time.sleep(0.35)
                    form_data = {
                        "farmerName": farmer_name.strip(),
                        "contactNumber": contact_number.strip(),
                        "password": password,
                    }
                    ok_login, status_msg = handleLogin(form_data, on_authenticated=on_authenticated)

                if ok_login:
                    st.success(status_msg)
                    st.rerun()
                else:
                    st.error(status_msg)

        st.markdown("<div style='height: 6px'></div>", unsafe_allow_html=True)

        # Secondary Links: Forgot Password? & New Farmer? Register Here
        link_c1, link_c2 = st.columns(2, gap="small")
        with link_c1:
            if st.button("Forgot Password?", width="stretch", key="btn_forgot_password"):
                st.session_state.show_forgot_help = not st.session_state.get("show_forgot_help", False)
        with link_c2:
            if st.button("New Farmer? Register Here", width="stretch", key="btn_new_farmer_reg"):
                st.session_state.login_field_errors = {}
                st.session_state.login_subview = "register"
                st.rerun()

        if st.session_state.get("show_forgot_help", False):
            st.info(
                "To reset your password, click **New Farmer? Register Here**, enter your registered "
                "10-digit mobile number, and set a new password (no duplicate account is created)."
            )
