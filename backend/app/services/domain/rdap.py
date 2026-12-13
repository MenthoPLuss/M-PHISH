"""Domain registration age from public RDAP registry data. Off unless DOMAIN_AGE_LOOKUP=true.

RDAP is the registries' standard replacement for WHOIS. The lookup sends only the
registry-level domain (``example.com`` for ``login.example.com``, and ``pages.dev`` for
``x.pages.dev``) to that TLD's registry, found in IANA's RDAP bootstrap file. TLDs missing
from the file go through the public redirector ``rdap.org``, which rate-limits bursts. The
target site itself is never contacted. Results are cached for a day.
"""

from __future__ import annotations

import ipaddress
import json
import os
import threading
import time
from datetime import UTC, datetime
from functools import lru_cache

import httpx

RDAP_URL = "https://rdap.org/domain/{}"
BOOTSTRAP_URL = "https://data.iana.org/rdap/dns.json"
_bootstrap: dict[str, str] | None = None
MAX_BYTES = 1_000_000
CACHE_SECONDS = 24 * 3600
CACHE_SIZE = 10_000
_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()


def enabled() -> bool:
    return os.getenv("DOMAIN_AGE_LOOKUP", "").lower() == "true"


@lru_cache(maxsize=1)
def _extractor():
    import tldextract

    return tldextract.TLDExtract(
        suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True
    )


def registry_domain(host: str) -> str | None:
    """The domain a registry holds a record for; None for IPs and unknown suffixes."""
    host = (host or "").strip().rstrip(".").lower()
    try:
        ipaddress.ip_address(host.strip("[]"))
        return None
    except ValueError:
        pass
    try:
        domain = _extractor()(host).top_domain_under_registry_suffix
    except ImportError:
        return None
    return domain or None


def registration_date(record: dict) -> datetime | None:
    for event in record.get("events") or []:
        if event.get("eventAction") == "registration" and event.get("eventDate"):
            value = str(event["eventDate"]).replace("Z", "+00:00")
            try:
                date = datetime.fromisoformat(value)
            except ValueError:
                return None
            return date if date.tzinfo else date.replace(tzinfo=UTC)
    return None


def _servers() -> dict[str, str]:
    """TLD -> RDAP base URL from IANA's bootstrap file (fetched once; empty if unreachable)."""
    global _bootstrap
    with _lock:
        if _bootstrap is not None:
            return _bootstrap
    mapping: dict[str, str] = {}
    try:
        response = httpx.get(BOOTSTRAP_URL, timeout=10, trust_env=False)
        for tlds, urls in response.json()["services"]:
            https = [u for u in urls if u.startswith("https://")]
            if https:
                mapping.update({tld.lower(): https[0] for tld in tlds})
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        mapping = {}
    with _lock:
        _bootstrap = mapping
    return mapping


def rdap_url(domain: str) -> str:
    base = _servers().get(domain.rsplit(".", 1)[-1])
    return base.rstrip("/") + "/domain/" + domain if base else RDAP_URL.format(domain)


def _unavailable(reason: str, domain: str | None = None) -> dict:
    return {"availability": "unavailable", "reason": reason, "domain": domain}


def _fetch(domain: str, timeout: float) -> dict:
    try:
        with (
            httpx.Client(
                timeout=timeout, follow_redirects=True, max_redirects=3, trust_env=False
            ) as client,
            client.stream(
                "GET",
                rdap_url(domain),
                headers={"Accept": "application/rdap+json, application/json"},
            ) as response,
        ):
            if response.url.scheme != "https":
                return _unavailable("insecure_redirect", domain)
            if response.status_code == 404:
                return _unavailable("not_found", domain)
            if response.status_code == 429:
                return _unavailable("rate_limited", domain)
            if response.status_code != 200:
                return _unavailable(f"http_{response.status_code}", domain)
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                if len(body) > MAX_BYTES:
                    return _unavailable("response_size_limit", domain)
        registered = registration_date(json.loads(body))
    except (httpx.HTTPError, ValueError):
        return _unavailable("lookup_failed", domain)
    if registered is None:
        return _unavailable("no_registration_date", domain)
    age = (datetime.now(UTC) - registered).days
    return {
        "availability": "available",
        "domain": domain,
        "registered": registered.date().isoformat(),
        "age_days": max(0, age),
        "source": "rdap",
    }


def lookup(host: str, timeout: float = 8.0) -> dict:
    """Registration date and age of the host's registry domain, or why it is unavailable."""
    if not enabled():
        return _unavailable("provider_not_configured")
    domain = registry_domain(host)
    if not domain:
        return _unavailable("no_registry_domain")
    now = time.monotonic()
    with _lock:
        hit = _cache.get(domain)
        if hit and now - hit[0] < CACHE_SECONDS:
            return hit[1]
    result = _fetch(domain, timeout)
    if result["availability"] == "available" or result["reason"] == "not_found":
        with _lock:
            if len(_cache) >= CACHE_SIZE:
                _cache.pop(next(iter(_cache)))
            _cache[domain] = (now, result)
    return result
