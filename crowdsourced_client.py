"""Client for the crowdsourced environmental violations API."""
from __future__ import annotations

import os
from typing import Any

import requests


class ViolationsApiError(RuntimeError):
    """Raised when the violations API cannot complete a request."""


def _base_url() -> str:
    return os.getenv("VIOLATIONS_API_URL", "http://localhost:5000/api").rstrip("/")


def public_file_url(path: str) -> str:
    """Convert an API-relative upload path into a public API URL."""
    base_url = _base_url()
    api_root = base_url[:-4] if base_url.endswith("/api") else base_url
    return f"{api_root}{path if path.startswith('/') else '/' + path}"


def public_evidence_url(report_id: str) -> str:
    """Return the public URL for a report's evidence file."""
    return f"{_base_url()}/violations/{report_id}/evidence"


def fetch_evidence(report_id: str) -> tuple[bytes, str]:
    try:
        response = requests.get(public_evidence_url(report_id), timeout=10)
    except requests.RequestException as exc:
        raise ViolationsApiError(f"Evidence is unavailable: {exc}") from exc
    if not response.ok:
        raise ViolationsApiError(f"Evidence is unavailable (HTTP {response.status_code})")
    return response.content, response.headers.get("Content-Type", "application/octet-stream")


def _request(method: str, path: str, token: str | None = None, **kwargs: Any) -> dict[str, Any]:
    headers = kwargs.pop("headers", {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = requests.request(method, f"{_base_url()}{path}", headers=headers, timeout=10, **kwargs)
    except requests.RequestException as exc:
        raise ViolationsApiError(f"Violations API is unavailable: {exc}") from exc
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not response.ok:
        detail = payload.get("message") or f"HTTP {response.status_code}"
        if payload.get("errors"):
            detail += ": " + "; ".join(payload["errors"])
        raise ViolationsApiError(detail)
    return payload


def health() -> bool:
    return _request("GET", "/health").get("status") == "ok"


def register(name: str, email: str, password: str) -> dict[str, Any]:
    return _request("POST", "/auth/register", json={"name": name, "email": email, "password": password})


def login(email: str, password: str) -> dict[str, Any]:
    return _request("POST", "/auth/login", json={"email": email, "password": password})


def current_user(token: str) -> dict[str, Any]:
    return _request("GET", "/auth/me", token=token)


def logout(token: str) -> None:
    _request("POST", "/auth/logout", token=token)


def list_violations(category: str | None = None, token: str | None = None, mine: bool = False) -> list[dict[str, Any]]:
    params = {}
    if category and category != "all":
        params["category"] = category
    if mine:
        params["mine"] = "true"
    return _request("GET", "/violations", token=token, params=params).get("violations", [])


def create_violation(
    report: dict[str, Any],
    token: str,
    evidence: Any = None,
) -> dict[str, Any]:
    files = None
    if evidence:
        files = {"evidence": (evidence.name, evidence.getvalue(), evidence.type)}
    return _request("POST", "/violations", token=token, data=report, files=files)


def update_violation(report_id: str, report: dict[str, Any], token: str) -> dict[str, Any]:
    return _request("PATCH", f"/violations/{report_id}", token=token, json=report)


def delete_violation(report_id: str, token: str) -> None:
    _request("DELETE", f"/violations/{report_id}", token=token)
