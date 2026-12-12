# AgriPredict AI — Karnataka Supply-Demand Mismatch & Volatility Engine

## Run in VS Code

1. Extract this ZIP folder and open the extracted folder in **VS Code** (`File -> Open Folder...`).
2. Open the integrated terminal (`Ctrl + ~`) and install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Launch the Streamlit dashboard using either option:
   - Press **`F5`** (uses `.vscode/launch.json`), **or**
   - Run in terminal:
     ```bash
     python -m streamlit run app.py
     ```
4. Open the URL printed in the terminal (default: `http://localhost:8501`).

## Included Files
- `app.py` — Main Streamlit application (Login Gate, FPO / Wholesaler Command Center, Farmer Mobile-First View).
- `processed_data/karnataka_31districts_clean.csv` — Active 31-district, 45-commodity dataset used by `app.py`.
- `generate_31districts_data.py` — Script to regenerate `processed_data/karnataka_31districts_clean.csv`.
- `generate_multicrop_data.py` & `generate_onion_data.py` — Earlier dataset generators and CSVs in `processed_data/`.
- `.streamlit/config.toml` — Streamlit theme and server configuration.
- `.vscode/launch.json` & `.vscode/tasks.json` — VS Code one-click run and task configurations.
