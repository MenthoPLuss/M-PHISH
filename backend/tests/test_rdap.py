from datetime import UTC, datetime, timedelta

from backend.app.services.domain import rdap


def test_registry_domain_uses_the_icann_registry_level():
    assert rdap.registry_domain("login.example.co.uk") == "example.co.uk"
    # Private suffixes (hosting platforms) are looked up at the platform's own domain.
    assert rdap.registry_domain("phish.pages.dev") == "pages.dev"
    assert rdap.registry_domain("192.0.2.1") is None
    assert rdap.registry_domain("") is None


def test_registration_date_reads_the_registration_event():
    record = {
        "events": [
            {"eventAction": "last changed", "eventDate": "2026-01-01T00:00:00Z"},
            {"eventAction": "registration", "eventDate": "1997-09-15T04:00:00Z"},
        ]
    }
    assert rdap.registration_date(record) == datetime(1997, 9, 15, 4, tzinfo=UTC)
    assert rdap.registration_date({"events": []}) is None
    assert rdap.registration_date({}) is None


def test_lookup_is_off_unless_enabled(monkeypatch):
    monkeypatch.delenv("DOMAIN_AGE_LOOKUP", raising=False)
    calls = []
    monkeypatch.setattr(rdap, "_fetch", lambda *a: calls.append(a))
    assert rdap.lookup("example.com")["reason"] == "provider_not_configured"
    assert not calls


def test_lookup_caches_answers_but_not_transient_failures(monkeypatch):
    monkeypatch.setenv("DOMAIN_AGE_LOOKUP", "true")
    monkeypatch.setattr(rdap, "_cache", {})
    answers = {
        "young-site.com": {"availability": "available", "domain": "young-site.com", "age_days": 3},
        "busy-site.org": {"availability": "unavailable", "reason": "rate_limited"},
    }
    calls = []

    def fetch(domain, timeout):
        calls.append(domain)
        return answers[domain]

    monkeypatch.setattr(rdap, "_fetch", fetch)
    assert rdap.lookup("www.young-site.com")["age_days"] == 3
    assert rdap.lookup("mail.young-site.com")["age_days"] == 3
    assert rdap.lookup("busy-site.org")["reason"] == "rate_limited"
    assert rdap.lookup("busy-site.org")["reason"] == "rate_limited"
    assert calls == ["young-site.com", "busy-site.org", "busy-site.org"]


def test_registry_server_comes_from_the_iana_bootstrap(monkeypatch):
    monkeypatch.setattr(rdap, "_bootstrap", {"com": "https://rdap.verisign.com/com/v1/"})
    assert rdap.rdap_url("example.com") == "https://rdap.verisign.com/com/v1/domain/example.com"
    # TLDs missing from the bootstrap go through the rdap.org redirector.
    assert rdap.rdap_url("example.zz") == "https://rdap.org/domain/example.zz"


def test_fetch_parses_an_rdap_answer(monkeypatch):
    import httpx

    monkeypatch.setattr(rdap, "_bootstrap", {})

    registered = (datetime.now(UTC) - timedelta(days=5)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def handler(request):
        assert request.url.host == "rdap.org"
        return httpx.Response(
            200, json={"events": [{"eventAction": "registration", "eventDate": registered}]}
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        rdap.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    result = rdap._fetch("young-site.com", 5)
    assert result["availability"] == "available" and result["age_days"] in (4, 5)


def _fake_lookup(age):
    def lookup(host):
        return {
            "availability": "available",
            "domain": "fresh-domain.com",
            "registered": "2026-12-01",
            "age_days": age,
            "source": "rdap",
        }

    return lookup


def test_young_domain_is_noted_but_does_not_change_the_verdict(monkeypatch):
    from backend.app import analysis

    baseline = analysis.build_report("https://fresh-domain.com/", remote=True)
    monkeypatch.setattr(analysis.rdap, "lookup", _fake_lookup(5))
    report = analysis.build_report("https://fresh-domain.com/", remote=True)
    notes = [e for e in report["evidence"] if e["title"] == "Recently registered domain"]
    assert len(notes) == 1 and notes[0]["category"] == "CONTEXT"
    assert report["classification"] == baseline["classification"]
    assert report["risk_score"] == baseline["risk_score"]
    assert report["domain_analysis"]["age_days"] == 5
    assert report["domain_analysis"]["registration"]["registered"] == "2026-12-01"


def test_old_domain_adds_no_evidence(monkeypatch):
    from backend.app import analysis

    monkeypatch.setattr(analysis.rdap, "lookup", _fake_lookup(analysis.NEW_DOMAIN_DAYS))
    report = analysis.build_report("https://fresh-domain.com/", remote=True)
    assert "Recently registered domain" not in [e["title"] for e in report["evidence"]]
    assert report["domain_analysis"]["age_days"] == analysis.NEW_DOMAIN_DAYS


def test_offline_reports_never_look_up_the_registry(monkeypatch):
    from backend.app import analysis

    calls = []
    monkeypatch.setattr(analysis.rdap, "lookup", lambda host: calls.append(host))
    analysis.build_report("https://fresh-domain.com/", remote=False)
    assert not calls


def test_disabled_lookup_leaves_reports_unchanged(monkeypatch):
    from backend.app import analysis

    report = analysis.build_report("https://fresh-domain.com/", remote=True)
    assert report["domain_analysis"]["registration"]["reason"] == "provider_not_configured"
    assert "Recently registered domain" not in [e["title"] for e in report["evidence"]]
