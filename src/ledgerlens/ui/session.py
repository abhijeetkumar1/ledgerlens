"""Who is using the UI. UI_AUTH=google: visitors sign in with Google (Streamlit's OIDC login, configured in
.streamlit/secrets.toml) and the UI acts for their account with its own key; off: demo keys or UI_API_KEY."""
import streamlit as st

from ledgerlens import config


def logged_in() -> bool:
    return bool(st.user.get("is_logged_in", False))  # the attribute is missing when no [auth] is configured


def auth_on() -> bool:
    return config.UI_AUTH == "google"


def signed_in() -> str | None:
    """The signed-in, Google-verified email; None when signed out or UI_AUTH is off."""
    if not auth_on() or not logged_in():
        return None
    if st.user.get("email_verified") is False:
        return None
    email = st.user.get("email")
    return str(email).strip().lower() if email else None


def is_admin() -> bool:
    """May see Operations (every user's questions): anyone without auth (a local stack), else ADMIN_EMAILS."""
    return not auth_on() or signed_in() in config.ADMIN_EMAILS


def login_page() -> None:
    st.title("LedgerLens")
    st.write("Questions about SEC 10-K filings, answered from the filings, with every number checked against the "
             "cited passage.")
    if logged_in():  # signed in, but Google didn't verify the address
        st.error("Your Google account's email address isn't verified.")
        st.button("Sign out", on_click=st.logout)
        return
    st.button("Sign in with Google", icon=":material/login:", type="primary", on_click=st.login, args=("google",))
    st.caption(f"Free to use, within a daily limit per account (${config.ACCOUNT_DAILY_USD:.2f} of model usage, "
               f"{config.ACCOUNT_RPM:g} questions a minute). We keep your email address and the questions you ask.")
