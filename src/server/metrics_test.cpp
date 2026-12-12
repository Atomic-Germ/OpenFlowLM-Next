/// \file metrics_test.cpp
/// \brief Unit tests for Prometheus text exposition and the JSON summary.
#include <cstdio>
#include <string>
#include <thread>

#include "server/metrics.hpp"
#include "server/model_residency.hpp"
#include "server/generation_duration.hpp"

static int failures = 0;
static int checks = 0;

static void ok(bool cond, const std::string& what) {
    ++checks;
    if (cond) {
        std::printf("ok    %s\n", what.c_str());
    } else {
        ++failures;
        std::printf("FAIL  %s\n", what.c_str());
    }
}

static void contains(const std::string& haystack, const std::string& needle, const std::string& what) {
    ok(haystack.find(needle) != std::string::npos,
       what + (haystack.find(needle) != std::string::npos ? "" : "  (missing \"" + needle + "\")"));
}

static void test_prometheus_exposition() {
    std::printf("\n-- prometheus exposition --\n");
    oflm::metrics::Collector col;
    col.record_http_request("POST /v1/chat/completions", 200);
    col.record_http_request("POST /v1/chat/completions", 400);
    col.record_generation("qwen3:1.7b", 120, 45, 250'000'000ULL, 1'500'000'000ULL, 50'000'000ULL, 1'800'000'000ULL);
    col.record_embeddings("embed-gemma:300m", 32);

    oflm::metrics::LiveState live;
    live.active_connections = 3;
    live.active_requests = 1;
    live.npu_available = false;
    live.npu_active_requests = 1;
    live.npu_queued_requests = 2;
    live.loaded_model = "qwen3:1.7b";

    const auto snap = col.snapshot(live, 1700000000000000000ULL);
    const std::string prom = oflm::metrics::render_prometheus(snap);

    contains(prom, "# TYPE oflm_active_connections gauge\noflm_active_connections 3\n", "active connections gauge");
    contains(prom, "oflm_npu_available 0\n", "npu busy is 0");
    contains(prom, "oflm_npu_queued_requests 2\n", "npu queue gauge");
    contains(prom, "oflm_loaded_model_info{model=\"qwen3:1.7b\"} 1\n", "loaded model info metric");
    contains(prom, "oflm_http_requests_total 2\n", "total http requests counter");
    contains(prom, "oflm_http_errors_total 1\n", "total http errors counter");
    contains(prom, "oflm_tokens_prompt_total{model=\"qwen3:1.7b\"} 120\n", "prompt tokens counter");
    contains(prom, "oflm_tokens_generated_total{model=\"qwen3:1.7b\"} 45\n", "generated tokens counter");
    contains(prom, "oflm_prefill_duration_seconds_total{model=\"qwen3:1.7b\"} 0.250000\n", "prefill duration in seconds");
    contains(prom, "oflm_decoding_duration_seconds_total{model=\"qwen3:1.7b\"} 1.500000\n", "decoding duration in seconds");
    contains(prom, "oflm_total_duration_seconds_total{model=\"qwen3:1.7b\"} 1.800000\n", "total duration in seconds");
    contains(prom, "oflm_embeddings_tokens_total{model=\"embed-gemma:300m\"} 32\n", "embedding tokens counter");
}

static void test_json_summary() {
    std::printf("\n-- json summary --\n");
    oflm::metrics::Collector col;
    col.record_http_request("POST /v1/chat/completions", 200);
    col.record_http_request("unmatched", 404);
    col.record_generation("llama3.2:1b", 64, 128, 100'000'000ULL, 800'000'000ULL, 0ULL, 900'000'000ULL);

    oflm::metrics::LiveState live;
    live.active_connections = 1;
    live.npu_available = true;
    live.loaded_model = "llama3.2:1b";

    const auto snap = col.snapshot(live, 1700000000000000000ULL);
    const auto j = oflm::metrics::render_json_summary(snap);

    ok(j.contains("oflm") && j["oflm"].is_object(), "top-level oflm object exists");
    ok(!j.contains("resourceMetrics"), "not an OTLP payload");
    const auto& summary = j["oflm"];
    ok(summary["http_requests_total"] == 2, "http_requests_total is 2");
    ok(summary["http_errors_total"] == 1, "http_errors_total counts the 404");
    ok(summary["requests_by_route"]["unmatched"] == 1, "unmatched paths are bucketed");
    ok(summary["live"]["npu_available"] == true, "npu_available is true");
    ok(summary["live"]["loaded_model"] == "llama3.2:1b", "loaded model is reported");
    const auto& model = summary["models"]["llama3.2:1b"];
    ok(model["generation_requests_total"] == 1, "generation requests counter");
    ok(model["tokens_prompt_total"] == 64, "prompt tokens counter");
    ok(model["total_duration_seconds_total"] == 0.9, "total duration rendered in seconds");
}

static void test_stream_outcome_accounting() {
    std::printf("\n-- streaming outcome accounting --\n");
    // Issue 1: a streaming failure must be recorded as a failure, and each
    // request exactly once. The outcome is reported by the handler; the frame
    // inspector is the backstop for in-band errors. The collector is a
    // singleton, so deltas are measured, not absolutes.
    const uint64_t req0 = oflm::metrics::Collector::instance().snapshot(oflm::metrics::LiveState{}).http_requests_total;
    const uint64_t err0 = oflm::metrics::Collector::instance().snapshot(oflm::metrics::LiveState{}).http_errors_total;
    const auto route0 = oflm::metrics::Collector::instance().snapshot(oflm::metrics::LiveState{}).requests_by_route;

    bool recorded = false;
    auto& col = oflm::metrics::Collector::instance();
    // A successful NDJSON stream: recorded once, as a success.
    ok(col.record_stream_outcome(recorded, "POST /api/generate", false),
       "successful stream is recorded");
    ok(!col.record_stream_outcome(recorded, "POST /api/generate", false),
       "a repeated terminal frame does not double count");
    ok(!col.record_stream_outcome(recorded, "POST /api/generate", true),
       "...nor does a later cleanup path, even one that reports a failure");
    // A failed SSE stream: recorded once, as a failure.
    recorded = false;
    ok(col.record_stream_outcome(recorded, "POST /v1/chat/completions", true),
       "failed stream is recorded");
    ok(!col.record_stream_outcome(recorded, "POST /v1/chat/completions", true),
       "the failed stream is not counted twice");

    const auto snap = oflm::metrics::Collector::instance().snapshot(oflm::metrics::LiveState{});
    ok(snap.http_requests_total - req0 == 2, "two streams are two requests");
    ok(snap.http_errors_total - err0 == 1, "only the failed stream is an error");
    const auto get = [&](const std::string& r) -> int64_t {
        auto it = snap.requests_by_route.find(r);
        auto it0 = route0.find(r);
        const int64_t now = it == snap.requests_by_route.end() ? 0 : it->second;
        const int64_t before = it0 == route0.end() ? 0 : it0->second;
        return now - before;
    };
    ok(get("POST /api/generate") == 1, "NDJSON success is under its route");
    ok(get("POST /v1/chat/completions") == 1, "SSE failure is under its route");
}

static void test_response_accounting_once() {
    oflm::metrics::Collector col;
    bool recorded = false;
    ok(col.record_request_once(recorded, "POST /test", 400), "response is recorded");
    ok(!col.record_request_once(recorded, "POST /test", 500), "exception after response is not counted twice");
    const auto snap = col.snapshot({});
    ok(snap.http_requests_total == 1 && snap.http_errors_total == 1,
       "response and later exception count as one error request");
}

static void test_generation_duration() {
    using namespace std::chrono;
    const oflm::server::GenerationClock::time_point start{};
    const auto first = oflm::server::generation_duration_ns(start, start + milliseconds(1250));
    const auto second = oflm::server::generation_duration_ns(start, start + milliseconds(750));
    ok(first == 1'250'000'000 && second == 750'000'000, "elapsed time is measured in integer nanoseconds");
    ok(oflm::server::generation_duration_ns(start, start - nanoseconds(1)) == 0,
       "a reversed interval cannot wrap to an enormous duration");
    oflm::metrics::Collector col;
    col.record_generation("timed", 1, 1, 1, 1, 0, first);
    col.record_generation("timed", 1, 1, 1, 1, 0, second);
    const auto snap = col.snapshot({});
    ok(snap.by_model.at("timed").total_duration_ns == 2'000'000'000, "collector accumulates nanoseconds");
    ok(snap.by_model.at("timed").generation_requests == 2, "two completed generations are counted once each");
    contains(oflm::metrics::render_prometheus(snap),
             "oflm_total_duration_seconds_total{model=\"timed\"} 2.000000", "Prometheus exports seconds");
    const auto json = oflm::metrics::render_json_summary(snap);
    ok(json["oflm"]["models"]["timed"]["total_duration_seconds_total"] == 2.0,
       "JSON exports the same seconds");
}

static void test_chat_residency() {
    struct FakeEngine {};
    std::mutex mutex;
    std::unique_ptr<FakeEngine> engine;
    std::string selected = "model-faker";
    auto resident = [&] {
        auto tag = oflm::server::resident_chat_tag(mutex, engine, selected);
        return oflm::metrics::is_model_sentinel(tag) ? std::string{} : tag;
    };
    auto verify = [&](const std::string& expected, const std::string& label) {
        oflm::metrics::LiveState live;
        live.loaded_model = resident();
        const auto snap = oflm::metrics::Collector().snapshot(live);
        const auto prom = oflm::metrics::render_prometheus(snap);
        const auto summary = oflm::metrics::render_json_summary(snap);
        const auto& json_live = summary["oflm"]["live"];
        ok(expected.empty() ? prom.find("oflm_loaded_model_info{") == std::string::npos
                            : prom.find("oflm_loaded_model_info{model=\"" + expected + "\"} 1") != std::string::npos,
           label + " Prometheus");
        ok(expected.empty() ? !json_live.contains("loaded_model")
                            : json_live.contains("loaded_model") && json_live["loaded_model"] == expected,
           label + " JSON");
    };
    verify("", "no model");
    oflm::server::replace_chat_engine(mutex, engine, std::make_unique<FakeEngine>());
    verify("", "sentinel and not-yet-loaded engine");
    { std::lock_guard<std::mutex> lock(mutex); selected.clear(); }
    verify("", "empty selected tag");
    { std::lock_guard<std::mutex> lock(mutex); selected = "chat:1b"; }
    verify("chat:1b", "loaded chat");
    ok(oflm::server::evict_chat_for_image(mutex, engine, false), "swap mode evicts chat");
    verify("", "image swap before image initialization");
    ok(selected == "chat:1b", "image swap preserves the selected model for reload");
    ok(!oflm::server::evict_chat_for_image(mutex, engine, false), "no chat engine remains after swap");
    { std::lock_guard<std::mutex> lock(mutex); selected = "model-faker"; }
    oflm::server::replace_chat_engine(mutex, engine, std::make_unique<FakeEngine>());
    verify("", "reload in progress");
    { std::lock_guard<std::mutex> lock(mutex); selected = "chat:1b"; }
    verify("chat:1b", "chat reload");
    ok(!oflm::server::evict_chat_for_image(mutex, engine, true), "persistent image mode keeps chat");
    verify("chat:1b", "persistent image engine keeps resident chat");
    { std::lock_guard<std::mutex> lock(mutex); selected = "model-faker"; }
    oflm::server::replace_chat_engine(mutex, engine, std::unique_ptr<FakeEngine>{});
    verify("", "failed chat initialization");

    { std::lock_guard<std::mutex> lock(mutex); selected = "chat:1b"; }
    std::atomic<bool> bad{false};
    std::thread reader([&] {
        for (int i = 0; i < 10000; ++i) {
            const auto tag = resident();
            if (!tag.empty() && tag != "chat:1b") bad = true;
        }
    });
    for (int i = 0; i < 10000; ++i) {
        oflm::server::replace_chat_engine(mutex, engine, std::make_unique<FakeEngine>());
        oflm::server::replace_chat_engine(mutex, engine, std::unique_ptr<FakeEngine>{});
    }
    reader.join();
    ok(!bad && resident().empty(), "concurrent snapshots remain valid after completed unload");
}

static void test_stream_frame_error_detection() {
    std::printf("\n-- stream frame error detection --\n");
    using oflm::metrics::stream_frame_reports_error;
    // The old check was `data.is_object() && data.contains("error")`. An
    // in-stream error is a serialized STRING, so it missed every one of these.
    const oflm::metrics::json success_frame = {{"response", "hello"}, {"done", false}};
    const oflm::metrics::json error_frame = {{"error", "model not found"}};
    ok(!stream_frame_reports_error(success_frame),
       "a successful NDJSON chunk is not an error");
    ok(stream_frame_reports_error(error_frame),
       "an error OBJECT frame is an error");
    // Ollama NDJSON error: {"error": "<text>"} serialized to a string.
    ok(stream_frame_reports_error(std::string("{\"error\": \"boom\"}\n")),
       "a serialized NDJSON error string is an error");
    // OpenAI SSE error event, then the [DONE] terminator.
    ok(stream_frame_reports_error(std::string("data: {\"error\":{\"message\":\"boom\",\"type\":\"server_error\",\"code\":500}}\n\n")),
       "an SSE error event is an error");
    ok(!stream_frame_reports_error(std::string("data: [DONE]\n\n")),
       "the SSE [DONE] terminator is not an error");
    ok(!stream_frame_reports_error(std::string("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")),
       "a successful SSE chunk is not an error");
    const oflm::metrics::json done_frame = {{"done", true}};
    ok(!stream_frame_reports_error(done_frame),
       "a done-only final frame is not an error");
    ok(!stream_frame_reports_error(std::string("not json at all")),
       "an unparseable string is not an error");
}

static void test_model_sentinel() {
    std::printf("\n-- loaded model sentinel --\n");
    // Issue 2: the sentinel must never be reported as a loaded model.
    ok(oflm::metrics::is_model_sentinel("model-faker"), "\"model-faker\" is the sentinel");
    ok(oflm::metrics::is_model_sentinel(""), "the empty tag is not a model either");
    ok(!oflm::metrics::is_model_sentinel("qwen3:1.7b"), "a real tag is not the sentinel");
    ok(!oflm::metrics::is_model_sentinel("llama3.2:1b"), "...nor any other real tag");

    // The renderers agree with the predicate: a sentinel live state renders as
    // if no model were loaded, in both formats.
    oflm::metrics::LiveState sentinel;
    sentinel.loaded_model = oflm::metrics::is_model_sentinel("model-faker") ? std::string{} : std::string("model-faker");
    oflm::metrics::LiveState real;
    real.loaded_model = "qwen3:1.7b";

    const auto snap_s = oflm::metrics::Collector().snapshot(sentinel, 1700000000000000000ULL);
    const auto snap_r = oflm::metrics::Collector().snapshot(real, 1700000000000000000ULL);
    const std::string prom_s = oflm::metrics::render_prometheus(snap_s);
    const std::string prom_r = oflm::metrics::render_prometheus(snap_r);
    // The TYPE/HELP header is always present; what must not appear is a sample.
    ok(prom_s.find("oflm_loaded_model_info{") == std::string::npos,
       "the sentinel is not exposed in Prometheus output");
    ok(prom_r.find("oflm_loaded_model_info{model=\"qwen3:1.7b\"} 1") != std::string::npos,
       "a real model is exposed in Prometheus output");
    const auto json_s = oflm::metrics::render_json_summary(snap_s);
    const auto json_r = oflm::metrics::render_json_summary(snap_r);
    ok(!json_s["oflm"]["live"].contains("loaded_model"),
       "the sentinel is not exposed in the JSON summary");
    ok(json_r["oflm"]["live"]["loaded_model"] == "qwen3:1.7b",
       "a real model is exposed in the JSON summary");
}

static void test_rejected_route_label() {
    std::printf("\n-- rejected request accounting --\n");
    // Issue 3: an HTTP 413 body-limit rejection is recorded under one bounded
    // label, never under the arbitrary target. The collector is a singleton,
    // so deltas are measured, not absolutes.
    ok(oflm::metrics::rejected_route_label() == "rejected",
       "the rejected route label is fixed");
    const auto before = oflm::metrics::Collector::instance().snapshot(oflm::metrics::LiveState{});
    const auto rejected_before = [&before] {
        auto it = before.requests_by_route.find("rejected");
        return it == before.requests_by_route.end() ? int64_t(0) : it->second;
    }();
    oflm::metrics::Collector::instance().record_http_request(oflm::metrics::rejected_route_label(), 413);
    const auto snap = oflm::metrics::Collector::instance().snapshot(oflm::metrics::LiveState{});
    ok(snap.http_requests_total - before.http_requests_total == 1, "the 413 is a request");
    ok(snap.http_errors_total - before.http_errors_total == 1, "the 413 is an error");
    const auto it = snap.requests_by_route.find("rejected");
    ok(it != snap.requests_by_route.end() && it->second - rejected_before == 1,
       "the 413 is under the bounded label");
}

static void test_content_negotiation() {
    std::printf("\n-- content negotiation --\n");
    using oflm::metrics::wants_json;
    ok(!wants_json("/metrics", "*/*"), "GET /metrics defaults to Prometheus text");
    ok(!wants_json("/metrics", "text/plain; version=0.0.4"), "GET /metrics with text/plain is Prometheus text");
    ok(wants_json("/metrics", "application/json"), "GET /metrics with Accept: application/json is the JSON summary");
    ok(wants_json("/metrics?format=json", "*/*"), "GET /metrics?format=json is the JSON summary");
    ok(wants_json("/api/metrics", "*/*"), "GET /api/metrics defaults to the JSON summary");
    ok(!wants_json("/api/metrics?format=prometheus", "application/json"),
       "query ?format=prometheus overrides path and Accept");
    ok(!wants_json("/metrics?format=prometheus", "application/json"),
       "query ?format=prometheus overrides Accept on /metrics");
}

int main() {
    test_prometheus_exposition();
    test_json_summary();
    test_stream_outcome_accounting();
    test_response_accounting_once();
    test_generation_duration();
    test_chat_residency();
    test_stream_frame_error_detection();
    test_model_sentinel();
    test_rejected_route_label();
    test_content_negotiation();
    std::printf("\n%d/%d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}
