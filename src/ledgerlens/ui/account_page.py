"""Account: who is signed in, their limits and today's usage (GET /me)."""
import httpx
import streamlit as st

from ledgerlens import config
from ledgerlens.ui import session
from ledgerlens.ui.client import APIError, Client

st.title("Account")
email = session.signed_in()
st.write(f"Signed in as **{email}** with Google.")
try:
    me = Client(config.UI_API_KEY, email=email).me()
except (APIError, httpx.HTTPError) as e:
    st.error(f"Couldn't load your usage: {getattr(e, 'message', type(e).__name__)}")
else:
    spent, limit = me["spent_today_usd"], me["daily_usd"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Used today", f"${spent:.4f}")
    c2.metric("Daily limit", f"${limit:.2f}")
    c3.metric("Questions per minute", f"{me['rpm']:g}")
    st.progress(min(1.0, spent / limit) if limit else 1.0, text="Today's usage (resets at midnight server time)")
st.button("Sign out", icon=":material/logout:", on_click=st.logout)
