"""
Start the app with:   python run_app.py

The app opens in your web browser at http://localhost:8501.
Press Ctrl+C in the terminal to stop it. (In Thonny: open this file, press Run,
and use the red Stop button to stop.)

The libraries are imported here, in the main thread, before Streamlit starts.
On very new Python versions this avoids an import error inside Streamlit.
"""
import os
import sys

import numpy                  # noqa: F401
import plotly.graph_objects   # noqa: F401
try:
    import pandas             # noqa: F401  (used internally by Streamlit)
except Exception:
    pass
from streamlit.web import cli as stcli

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
sys.argv = ["streamlit", "run", os.path.join(here, "app.py"),
            "--browser.gatherUsageStats", "false"] + sys.argv[1:]
sys.exit(stcli.main())
