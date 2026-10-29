"""Encrypted browser-cookie support for the community API session."""
from __future__ import annotations

import os
from typing import Any

import streamlit as st

# streamlit-cookies-manager 0.2.0 still references the removed st.cache API.
if not hasattr(st, "cache"):
    st.cache = st.cache_data

from streamlit_cookies_manager import EncryptedCookieManager


COOKIE_KEY = "violations_token"


def create_cookie_manager() -> Any | None:
    password = os.getenv("VIOLATIONS_COOKIE_PASSWORD", "").strip()
    if not password or password.startswith("replace-with-"):
        return None
    return EncryptedCookieManager(password=password, prefix="sanrakshanai_")


def load_token(cookies: Any) -> str | None:
    if cookies is None or not cookies.ready():
        return None
    return cookies.get(COOKIE_KEY)


def save_token(cookies: Any, token: str) -> None:
    if cookies is not None and cookies.ready():
        cookies[COOKIE_KEY] = token
        cookies.save()


def clear_token(cookies: Any) -> None:
    if cookies is not None and cookies.ready() and COOKIE_KEY in cookies:
        del cookies[COOKIE_KEY]
        cookies.save()
