"""Streamlit entry point: `uv run ledgerlens ui` (the API must be running: `uv run ledgerlens serve`)."""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent

st.set_page_config(page_title="LedgerLens", page_icon=":material/receipt_long:", layout="wide")
st.navigation([st.Page(HERE / "ask_page.py", title="Ask", icon=":material/chat:", default=True),
               st.Page(HERE / "ops_page.py", title="Operations", icon=":material/monitoring:")]).run()
