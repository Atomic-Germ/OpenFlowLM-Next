# Run against an idle `oflm serve` instance; no loaded model is required.
import http.client
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request

import pytest

BASE = os.environ.get("OFLM_TEST_BASE_URL", "http://localhost:52625").rstrip("/")


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as response:
        return response.read()


def server_up():
    try:
        get("/api/metrics")
        return True
    except (OSError, urllib.error.URLError):
        return False


pytestmark = pytest.mark.skipif(not server_up(), reason=f"no metrics server at {BASE}")


def snapshot():
    return json.loads(get("/api/metrics"))["oflm"]


def test_loaded_model_sentinel_is_not_exposed():
    assert snapshot()["live"].get("loaded_model") != "model-faker"
    assert b'model="model-faker"' not in get("/metrics")


def test_oversized_request_is_counted_once_with_bounded_label():
    before = snapshot()
    url = urllib.parse.urlsplit(BASE)
    assert url.scheme == "http", "this test requires a direct HTTP connection"
    with socket.create_connection((url.hostname, url.port or 80), timeout=5) as sock:
        sock.sendall(b"POST /metrics-test-arbitrary-path HTTP/1.1\r\n"
                     b"Host: localhost\r\nContent-Length: 999999999999\r\n\r\n")
        response = http.client.HTTPResponse(sock)
        response.begin()
        assert response.status == 413
        response.read()
    after = snapshot()
    assert after["http_requests_total"] - before["http_requests_total"] == 1
    assert after["http_errors_total"] - before["http_errors_total"] == 1
    assert after["requests_by_route"]["rejected"] - before["requests_by_route"].get("rejected", 0) == 1
    assert not any("metrics-test-arbitrary-path" in route for route in after["requests_by_route"])


def test_bad_request_is_counted_once():
    before = snapshot()
    request = urllib.request.Request(BASE + "/api/generate", data=b"{",
                                     headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=5)
    assert error.value.code == 400
    after = snapshot()
    assert after["http_requests_total"] - before["http_requests_total"] == 1
    assert after["http_errors_total"] - before["http_errors_total"] == 1
    route = "POST /api/generate"
    assert after["requests_by_route"][route] - before["requests_by_route"].get(route, 0) == 1
