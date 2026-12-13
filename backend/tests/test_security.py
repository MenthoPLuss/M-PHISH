import socket
import time

import pytest

from backend.app.collector import Target, collect, fetch
from backend.app.core.network import TargetRejected, parse_target, resolve_public


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1",
        "http://localhost",
        "http://m-phish.local",
        "http://169.254.169.254",
        "http://[::1]",
        "http://[::ffff:127.0.0.1]",
        "http://224.0.0.1",
        "http://0.0.0.0",
        "https://user:pass@example.com",
        "https://example.com:8443",
        "file:///etc/passwd",
        "http://example.com\\@127.0.0.1",
    ],
)
def test_private_and_ambiguous_targets(url):
    with pytest.raises(TargetRejected):
        parse_target(url)


def test_mixed_dns_answers_blocked(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda *a, **kw: [
            (2, 1, 6, "", ("93.184.216.34", 443)),
            (2, 1, 6, "", ("10.0.0.2", 443)),
        ],
    )
    with pytest.raises(TargetRejected):
        resolve_public("https://example.com")


def test_redirect_to_private_is_blocked_before_second_fetch(monkeypatch):
    from backend.app import collector

    calls = []

    def redirect(url, deadline):
        calls.append(url)
        return None, "http://127.0.0.1/secret", {}

    monkeypatch.setattr(collector, "fetch", redirect)
    result = collect(Target(url="https://example.com"))
    assert result["availability"] == "unavailable"
    assert len(calls) == 1


def test_connection_peer_mismatch_and_numeric_pin(monkeypatch):
    from backend.app import collector

    monkeypatch.setattr(
        collector,
        "resolve_public",
        lambda _: (
            parse_target("https://example.com")[0],
            "example.com",
            ["93.184.216.34"],
        ),
    )

    class Socket:
        def getpeername(self):
            return ("127.0.0.1", 443)

        def close(self):
            pass

    destinations = []

    def connect(destination, **kw):
        destinations.append(destination)
        return Socket()

    monkeypatch.setattr(socket, "create_connection", connect)
    with pytest.raises(TargetRejected):
        fetch("https://example.com", time.monotonic() + 10)
    assert destinations == [("93.184.216.34", 443)]


def test_oversized_request(signed):
    response = signed.post(
        "/api/v1/investigations",
        content=b"x" * 40000,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413


@pytest.mark.parametrize("chunked", [False, True])
def test_fetch_reads_a_complete_page_from_a_real_socket(monkeypatch, chunked):
    """The body ends when http.client closes the socket; that must not crash the read loop."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from backend.app import collector

    page = b"<html><title>Sign in</title><form><input type=password></form></html>"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Connection", "close")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(page), page))
            else:
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    port = server.server_address[1]
    monkeypatch.setattr(
        collector,
        "resolve_public",
        lambda _: (parse_target("http://example.com")[0], "example.com", ["127.0.0.1"]),
    )
    real_connect = socket.create_connection
    monkeypatch.setattr(
        collector.socket,
        "create_connection",
        lambda address, timeout=None: real_connect(("127.0.0.1", port), timeout=timeout),
    )
    try:
        html, location, observations = fetch("http://example.com", time.monotonic() + 10)
    finally:
        server.server_close()
    assert html == page.decode()
    assert location is None
    assert observations["addresses"] == ["127.0.0.1"]


def test_collector_subprocess_output_is_utf8_whatever_the_console_code_page(monkeypatch):
    import io
    import json

    from backend.app import collector

    title = "Connexion ✓ Вход \U0001f512"
    monkeypatch.setattr(collector, "collect", lambda target: {"title": title})
    out = io.BytesIO()
    collector.main(io.BytesIO(b'{"url": "https://example.com"}'), out)
    assert json.loads(out.getvalue().decode("utf-8")) == {"title": title}


def test_collector_tls_context_verifies_and_trusts_the_bundled_roots():
    import ssl

    from backend.app.collector import tls_context

    context = tls_context()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert context.cert_store_stats()["x509_ca"] > 100
