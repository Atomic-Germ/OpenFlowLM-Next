"""Run against an idle server with OFLM_TEST_MODEL set to a loaded chat model."""
import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid

import pytest

BASE = os.environ.get("OFLM_TEST_BASE_URL", "http://localhost:52625").rstrip("/")
MODEL = os.environ.get("OFLM_TEST_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="set OFLM_TEST_MODEL for live generation tests")


def request(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def metrics():
    status, body = request("/api/metrics")
    assert status == 200
    return json.loads(body)["oflm"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", ["/api/generate", "/api/chat", "/v1/chat/completions", "/v1/completions"])
def test_generation_duration(path, stream):
    before = metrics()
    previous = before["models"].get(MODEL, {})
    prompt = "Reply hello."
    payload = {"model": MODEL, "stream": stream, "max_tokens": 8, "temperature": 0}
    if path == "/api/chat":
        payload["options"] = {"num_predict": 8, "temperature": 0}
    if path in ("/api/chat", "/v1/chat/completions"):
        payload["messages"] = [{"role": "user", "content": prompt}]
    else:
        payload["prompt"] = prompt
    status, body = request(path, payload)
    assert status == 200, body
    if path.startswith("/api/"):
        frames = [json.loads(line) for line in body.splitlines() if line.strip()]
        assert frames[-1]["done"] is True
        response_ns = frames[-1]["total_duration"]
        assert isinstance(response_ns, int) and response_ns > 0
    elif stream:
        assert "data: [DONE]" in body
    else:
        assert json.loads(body)["choices"]

    after = metrics()
    current = after["models"][MODEL]
    assert after["live"]["loaded_model"] == MODEL
    assert after["http_requests_total"] - before["http_requests_total"] == 1
    assert after["http_errors_total"] == before["http_errors_total"]
    assert current["generation_requests_total"] - previous.get("generation_requests_total", 0) == 1
    elapsed = current["total_duration_seconds_total"] - previous.get("total_duration_seconds_total", 0)
    assert elapsed > 0
    if path.startswith("/api/"):
        assert abs(elapsed - response_ns / 1e9) < 1e-6
    status, prom = request("/metrics")
    assert status == 200
    prefix = f'oflm_total_duration_seconds_total{{model="{MODEL}"}} '
    line = next(line for line in prom.splitlines() if line.startswith(prefix))
    assert abs(float(line[len(prefix):]) - current["total_duration_seconds_total"]) < 1e-6


def test_invalid_model_does_not_record_generation():
    before = metrics()
    status, _ = request("/v1/chat/completions", {
        "model": "oflm-no-such-model:0b", "messages": [{"role": "user", "content": "Hi"}]
    })
    assert status == 400
    after = metrics()
    assert after["http_requests_total"] - before["http_requests_total"] == 1
    assert after["http_errors_total"] - before["http_errors_total"] == 1
    assert after["models"] == before["models"]
    assert after["live"]["loaded_model"] == MODEL


def test_streaming_cancellation_is_not_double_counted():
    before = metrics()
    request_id = "duration-cancel-" + uuid.uuid4().hex
    payload = json.dumps({
        "model": MODEL, "request_id": request_id, "stream": True, "max_tokens": 256,
        "messages": [{"role": "user", "content": "Count from 1 to 1000, showing every number."}],
    })
    url = urllib.parse.urlsplit(BASE)
    assert url.scheme == "http"
    conn = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 200
        assert response.readline().startswith(b"data: ")
        status, body = request("/api/cancel", {"request_id": request_id})
        assert status == 200
        if not json.loads(body)["cancelled"]:
            pytest.skip("generation finished before the cancellation was delivered")
        response.read()
    finally:
        conn.close()
    after = metrics()
    previous_count = before["models"].get(MODEL, {}).get("generation_requests_total", 0)
    assert after["models"][MODEL]["generation_requests_total"] - previous_count == 1
    assert after["http_requests_total"] - before["http_requests_total"] == 2
    assert after["http_errors_total"] == before["http_errors_total"]
