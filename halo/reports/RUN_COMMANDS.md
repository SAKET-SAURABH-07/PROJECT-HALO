# PROJECT HALO — CWC (India) Run Commands

Run these commands in **PowerShell** from `F:\MINOR PROJECT` (or the specified subdirectory).

## 1. Launch Live Dashboard (Browser UI)
Starts the FastAPI + WebSocket server on `http://127.0.0.1:8000`:
```powershell
cd "F:\MINOR PROJECT\halo\app"
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000` in your browser and test switching streams:
1. Default CAMELS **Event #80 (High Water)**
2. Any Indian river under **CWC India (Subarnarekha / Burhabalang)** (e.g. **CWC: Adityapur**)
3. Switch back to **Event #80 (High Water)**

## 2. Automated Dashboard Stream-Switching Verification
Tests `CAMELS -> CWC Adityapur -> CWC Jamsholaghat -> CAMELS`, verifying thresholds, checkpoints, and bit-exact CAMELS MSE reproducibility:
```powershell
python -u "F:\MINOR PROJECT\halo\scripts\test_dashboard_fast.py"
```

## 3. Data Preprocessing & Evaluation Scripts (Reproducibility)
- **Original preprocessing (`mad_floor = 0.15 m`):**
  ```powershell
  python "F:\MINOR PROJECT\halo\scripts\preprocess_cwc.py"
  ```
- **Main Mode A & Mode B evaluation + plots:**
  ```powershell
  python "F:\MINOR PROJECT\halo\scripts\eval_cwc_complete.py"
  ```
- **Refined Mode A (2025 slice, True Zero-Shot, Macro-Avg, Tau Forensics):**
  ```powershell
  python "F:\MINOR PROJECT\halo\scripts\eval_cwc_refined.py"
  ```
- **Sensitivity follow-ups (`mad_floor = 0.05 m` & 7-vs-5 station sensitivity):**
  ```powershell
  python -u "F:\MINOR PROJECT\halo\scripts\eval_sensitivity_followups.py"
  ```
