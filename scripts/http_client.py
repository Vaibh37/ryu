"""Authenticated, local-only HTTP client. Never sends secrets via redirects or proxies."""
import json
import os
import re
import urllib.parse
import urllib.request

_DEFAULT = object()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def credential():
    value = os.environ.get("RYU_API_TOKEN", "")
    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Set RYU_API_TOKEN to a 64-character lowercase hex credential")
    return value


def request_json(url, data=None, timeout=90, *, token=_DEFAULT):
    dest = urllib.parse.urlsplit(url)
    if (dest.scheme != "http" or dest.hostname not in ("127.0.0.1", "::1")
            or dest.username is not None or dest.password is not None
            or dest.port is None or dest.query or dest.fragment
            or dest.path not in ("/health","/v1/stats","/v1/execute",
                                 "/v1/execute/python","/v1/execute/numpy","/v1/execute/torch")):
        raise ValueError("Use an explicit loopback HTTP Ryū endpoint")
    if token is _DEFAULT:
        token = credential()
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    payload = None if data is None else json.dumps(data, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=timeout) as res:
        raw = res.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("Ryū response exceeded one MiB")
    return json.loads(raw)
