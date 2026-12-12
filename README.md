# AgriPredict AI — Karnataka Supply-Demand Mismatch & Volatility Engine

## Run in VS Code

1. Extract or open this folder in **VS Code** (`File -> Open Folder...`).
2. Install Python dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Configure MSG91 environment variables:
   - Copy `.env.example` to `.env`
   - Fill in `MSG91_AUTHKEY` and `MSG91_TEMPLATE_ID` (and optional `MSG91_SENDER_ID`, `MSG91_VOLATILITY_TEMPLATE_ID`).
4. Start the **MSG91 Flask Backend** (Terminal 1 or VS Code `Run Task -> Run MSG91 Backend Server`):
   ```bash
   python backend_server.py
   ```
5. Start the **Streamlit Dashboard** (Terminal 2, or press **`F5`**):
   ```bash
   python -m streamlit run app.py
   ```
6. Open `http://127.0.0.1:8501`, log in/register, switch to **FPO / Wholesaler Command Center**, scroll to **MSG91 Admin SMS Management & Automated Daily Alerts**, and test with your own mobile number using **Send Test SMS via MSG91** before enabling the daily schedule.

## Key Project Files
- `app.py` — Streamlit dashboard (Farmer Login/Registration Gate, FPO Command Center + Admin SMS panel, Farmer Mobile-First View).
- `backend_server.py` — Secure Flask backend (`/api/farmers/register`, `/api/sms/test`, `/api/sms/run-daily`, `/api/sms/stats`, `/api/sms/logs`, `/api/scheduler`, `/api/msg91/webhook`) with built-in daily scheduler thread.
- `msg91_service.py` — Official MSG91 v5 Flow API client (`https://control.msg91.com/api/v5/flow`) and DLR mapper.
- `prediction_engine.py` — Ridge regression next-day crop price & volatility predictor backed by `processed_data/karnataka_31districts_clean.csv`.
- `database.py` — SQLite persistence (`agsmart.db`) for registered farmers, deduplicated SMS logs, and scheduler config.
- `config.py` & `.env.example` — Environment credential loader (`MSG91_AUTHKEY` never exposed to frontend).
