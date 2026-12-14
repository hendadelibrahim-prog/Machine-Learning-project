# Unified GUI

Needs Python 3.12. Windows: double-click `run_app.bat`.

Any system, from this folder:

    python -m venv .venv
    .venv\Scripts\activate        (macOS/Linux: source .venv/bin/activate)
    pip install -r app/requirements.txt
    streamlit run app/main.py

Installing packages needs internet. The stopword list is bundled.
The raw Fruits-360 images are not included and are not needed.
`app/export_metrics.py` regenerates the saved metrics (inference only).
