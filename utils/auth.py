"""
InsightEd — Authentication Utilities
Wraps streamlit-authenticator for login gate and role-based access control.
"""

import os
import yaml
import streamlit as st
import streamlit_authenticator as stauth
from yaml.loader import SafeLoader

AUTH_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "auth_config.yaml")


def check_auth_config_exists():
    """Call this at the top of every page to show a helpful error if config is missing."""
    if not os.path.exists(AUTH_CONFIG_PATH):
        st.error(
            "❌ `auth_config.yaml` not found. "
            "Please run `python generate_auth_config.py` in the project root first."
        )
        st.code("python generate_auth_config.py", language="bash")
        st.stop()


@st.cache_data
def _load_auth_config() -> dict:
    """
    Load and cache the raw YAML config dict.
    Only the config dict is cached — NOT the Authenticate object,
    because stauth.Authenticate uses Streamlit widget commands internally
    and cannot live inside @st.cache_resource.
    """
    with open(AUTH_CONFIG_PATH) as f:
        return yaml.load(f, Loader=SafeLoader)


def get_authenticator():
    """
    Load auth config and return a fresh Authenticate instance + config dict.
    NOT cached — streamlit-authenticator uses CookieManager (a widget) internally,
    which raises CachedWidgetWarning if placed inside any cache decorator.
    """
    config = _load_auth_config()
    authenticator = stauth.Authenticate(
        config["credentials"],
        config["cookie"]["name"],
        config["cookie"]["key"],
        config["cookie"]["expiry_days"],
    )
    return authenticator, config


def get_role(username: str) -> str:
    """Return the role for a given username from the config."""
    if not username:
        return "counselor"
    config = _load_auth_config()
    try:
        return config["credentials"]["usernames"][username]["role"]
    except KeyError:
        return "counselor"


def require_role(username: str, required_role: str):
    """Stop execution if user doesn't have the required role."""
    role = get_role(username)
    if role != required_role:
        st.error(f"🔒 This page requires **{required_role}** access. You are logged in as **{role}**.")
        st.stop()


def render_logout(authenticator):
    """Render the logout button in the sidebar."""
    try:
        authenticator.logout(location="sidebar")
    except TypeError:
        authenticator.logout("Logout", "sidebar")
