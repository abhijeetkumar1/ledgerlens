"""Streamlit entry point: `uv run ledgerlens ui` (the API must be running: `uv run ledgerlens serve`).
UI_AUTH=google: sign-in first; Operations only for ADMIN_EMAILS (it shows every user's questions)."""
from pathlib import Path

import streamlit as st

from ledgerlens.ui import session

HERE = Path(__file__).parent

st.set_page_config(page_title="LedgerLens", page_icon=":material/receipt_long:", layout="wide")
if session.auth_on() and session.signed_in() is None:
    session.login_page()
    st.stop()
pages = [st.Page(HERE / "ask_page.py", title="Ask", icon=":material/chat:", default=True)]
if session.auth_on():
    pages.append(st.Page(HERE / "account_page.py", title="Account", icon=":material/person:"))
if session.is_admin():
    pages.append(st.Page(HERE / "ops_page.py", title="Operations", icon=":material/monitoring:"))
st.navigation(pages).run()
