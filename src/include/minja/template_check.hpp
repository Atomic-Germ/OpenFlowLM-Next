// OFLM addition (not upstream minja): generic chat-template geometry probes.
//
// A chat template is measured the way a kernel geometry is: by what it
// demonstrably does, not by which model it arrived with. Two probe sets:
//
//   * dialect features -- tiny templates, one per Jinja construct, rendered
//     through this engine. The engine is its own oracle: render or throw.
//     Results are keyed by feature name, so any template using the same
//     construct reuses the same verdict.
//   * message shapes -- the template under test rendered against synthetic
//     conversations of different shapes (system/multi-turn/list content/
//     unicode/tool history) carrying unique sentinels. A shape classifies
//     as renders (every sentinel survives), partial (some dropped), or
//     throws. Classification is not gatekeeping: a partial shape is a
//     catalogued limitation, not a failure.
//
// Feature probes render with polyfills off (the construct itself is on
// trial); shape probes render with the server's defaults (polyfills on),
// because that is the path a served request takes.
//
// No device, no weights, no network. `oflm template check` is the
// user-facing command; chat_template_test exercises the same code.
#pragma once

#include "chat-template.hpp"

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace minja::template_check {

struct feature_probe {
    std::string name;
    std::string source;
    std::string expect; // substring the render must contain
};

struct feature_result {
    std::string name;
    bool supported = false;
    std::string error;
};

struct shape_result {
    std::string name;
    std::string status; // "renders" | "partial" | "throws"
    std::vector<std::string> missing;
    std::string error;
};

struct report {
    bool parse_ok = false;
    std::string parse_error;
    chat_template_caps caps;
    std::vector<feature_result> features;
    std::vector<shape_result> shapes;
    bool generation_prompt_changes_output = false;
    bool generation_prompt_checked = false;
    std::string geometry_key;

    // True when the template parses and the basic conversation shapes
    // (user only, system+user, multi-turn) render without throwing.
    bool basic_shapes_ok() const {
        if (!parse_ok) return false;
        for (const auto& s : shapes) {
            if (s.name == "user_only" || s.name == "system_user" || s.name == "multiturn") {
                if (s.status == "throws") return false;
            }
        }
        return true;
    }

    nlohmann::ordered_json to_json() const {
        nlohmann::ordered_json caps_j;
        caps_j["supports_tools"] = caps.supports_tools;
        caps_j["supports_tool_calls"] = caps.supports_tool_calls;
        caps_j["supports_tool_responses"] = caps.supports_tool_responses;
        caps_j["supports_system_role"] = caps.supports_system_role;
        caps_j["supports_parallel_tool_calls"] = caps.supports_parallel_tool_calls;
        caps_j["supports_tool_call_id"] = caps.supports_tool_call_id;
        caps_j["requires_object_arguments"] = caps.requires_object_arguments;
        caps_j["requires_non_null_content"] = caps.requires_non_null_content;
        caps_j["requires_typed_content"] = caps.requires_typed_content;

        nlohmann::ordered_json dialect = nlohmann::ordered_json::object();
        for (const auto& f : features) dialect[f.name] = f.supported;

        nlohmann::ordered_json shapes_j = nlohmann::ordered_json::object();
        for (const auto& s : shapes) {
            shapes_j[s.name] = {
                {"status", s.status},
                {"missing", s.missing},
                {"error", s.error},
            };
        }

        return {
            {"parse_ok", parse_ok},
            {"parse_error", parse_error},
            {"caps", caps_j},
            {"dialect", dialect},
            {"shapes", shapes_j},
            {"add_generation_prompt_changes_output", generation_prompt_changes_output},
            {"basic_shapes_ok", basic_shapes_ok()},
            {"geometry_key", geometry_key},
        };
    }
};

// ---------------------------------------------------------------------------
// Dialect feature probes
// ---------------------------------------------------------------------------

inline const std::vector<feature_probe>& feature_probes() {
    static const std::vector<feature_probe> probes = {
        {"namespace_set",
         "{% set ns = namespace(x = 1) %}{% set ns.x = 2 %}{{ ns.x }}", "2"},
        {"append_method",
         "{% set a = [] %}{% set _ = a.append('z') %}{{ a|join(',') }}", "z"},
        {"loop_messages",
         "{% for m in messages %}{{ m.role }};{% endfor %}", "user;"},
        {"ternary",
         "{{ 'yes' if messages is defined else 'no' }}", "yes"},
        {"is_string",
         "{% if messages[0].content is string %}S{% endif %}", "S"},
        {"is_mapping",
         "{% if messages[0] is mapping %}M{% endif %}", "M"},
        {"is_iterable",
         "{% if messages is iterable %}I{% endif %}", "I"},
        {"is_defined",
         "{% if nope_probe is defined %}D{% else %}U{% endif %}", "U"},
        {"is_undefined",
         "{% if nope_probe is undefined %}U{% endif %}", "U"},
        {"in_string",
         "{% if 'ell' in 'hello' %}Y{% endif %}", "Y"},
        {"in_mapping",
         "{% if 'role' in messages[0] %}Y{% endif %}", "Y"},
        {"join_filter",
         "{{ [1, 2, 3]|join('-') }}", "1-2-3"},
        {"length_filter",
         "{{ messages|length }}", "1"},
        {"string_filter",
         "{{ 42|string }}", "42"},
        {"whitespace_trim",
         "a\n{%- if true %}b{% endif -%}\nc", "abc"},
        {"comment",
         "a{# a note #}b", "ab"},
        {"macro",
         "{% macro hi(n) %}Hi{{ n }}{% endmacro %}{{ hi('x') }}", "Hix"},
        {"dict_function",
         "{% set d = dict(a = 1) %}{{ d.a }}", "1"},
        {"set_capture",
         "{% set x %}cap{% endset %}{{ x }}", "cap"},
        {"default_filter",
         "{{ messages[0].missing_key|default('dflt') }}", "dflt"},
        {"range_function",
         "{% for i in range(2) %}{{ i }}{% endfor %}", "01"},
        {"tojson_filter",
         "{{ dict(a = 1)|tojson }}", "\"a\""},
    };
    return probes;
}

inline std::vector<feature_result> run_feature_probes() {
    std::vector<feature_result> results;
    const nlohmann::ordered_json probe_messages =
        nlohmann::ordered_json::array({{{"role", "user"}, {"content", "probe-text"}}});
    for (const auto& probe : feature_probes()) {
        feature_result r;
        r.name = probe.name;
        try {
            chat_template tmpl(probe.source, "", "");
            chat_template_inputs in;
            in.messages = probe_messages;
            in.now = std::chrono::system_clock::from_time_t(0);
            chat_template_options opts;
            opts.apply_polyfills = false;
            const std::string out = tmpl.apply(in, opts);
            r.supported = out.find(probe.expect) != std::string::npos;
            if (!r.supported) r.error = "rendered without expected output: " + out;
        } catch (const std::exception& e) {
            r.supported = false;
            r.error = e.what();
        }
        results.push_back(std::move(r));
    }
    return results;
}

// ---------------------------------------------------------------------------
// Message-shape probes
// ---------------------------------------------------------------------------

namespace detail {

inline std::string fnv1a_hex(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    const char* digits = "0123456789abcdef";
    std::string out;
    for (int shift = 60; shift >= 0; shift -= 4) out.push_back(digits[(h >> shift) & 0xf]);
    return out;
}

struct shape_case {
    std::string name;
    nlohmann::ordered_json messages;
    nlohmann::ordered_json tools;
    std::vector<std::string> sentinels; // each must survive the render
};

inline std::vector<shape_case> shape_cases() {
    using nlohmann::ordered_json;
    const std::string sys = "SYS_SENTINEL", usr1 = "USR1_SENTINEL",
                      asst = "ASST_SENTINEL", usr2 = "USR2_SENTINEL";
    std::vector<shape_case> cases;
    cases.push_back({"user_only",
                     ordered_json::array({{{"role", "user"}, {"content", usr1}}}),
                     {}, {usr1}});
    cases.push_back({"system_user",
                     ordered_json::array({{{"role", "system"}, {"content", sys}},
                                          {{"role", "user"}, {"content", usr1}}}),
                     {}, {sys, usr1}});
    cases.push_back({"multiturn",
                     ordered_json::array({{{"role", "system"}, {"content", sys}},
                                          {{"role", "user"}, {"content", usr1}},
                                          {{"role", "assistant"}, {"content", asst}},
                                          {{"role", "user"}, {"content", usr2}}}),
                     {}, {sys, usr1, asst, usr2}});
    cases.push_back({"list_content",
                     ordered_json::array({{{"role", "user"},
                                           {"content", ordered_json::array({
                                               {{"type", "text"}, {"text", "LIST_TEXT_SENTINEL"}},
                                               {{"type", "image_url"},
                                                {"image_url", {{"url", "data:image/png;base64,AA=="}}}},
                                           })}}}),
                     {}, {"LIST_TEXT_SENTINEL"}});
    cases.push_back({"empty_content",
                     ordered_json::array({{{"role", "user"}, {"content", ""}}}),
                     {}, {}});
    cases.push_back({"unicode_content",
                     ordered_json::array({{{"role", "user"},
                                           {"content", "UNICODE_\xf0\x9f\xa6\x8a_SENTINEL"}}}),
                     {}, {"UNICODE_\xf0\x9f\xa6\x8a_SENTINEL"}});
    cases.push_back({"tool_history",
                     ordered_json::parse(R"JMPL([
                         {"role": "user", "content": "TOOL_USR_SENTINEL"},
                         {"role": "assistant", "content": "",
                          "tool_calls": [{"id": "call_1", "type": "function",
                                            "function": {"name": "get_weather", "arguments": {}}}]},
                         {"role": "tool", "name": "get_weather", "tool_call_id": "call_1",
                          "content": "TOOL_RESULT_SENTINEL"}
                     ])JMPL"),
                     ordered_json::parse(R"JMPL([
                         {"type": "function",
                          "function": {"name": "get_weather",
                                       "description": "Get the weather.",
                                       "parameters": {"type": "object",
                                                      "properties": {"city": {"type": "string"}}}}}
                     ])JMPL"),
                     {"TOOL_USR_SENTINEL", "TOOL_RESULT_SENTINEL"}});
    return cases;
}

} // namespace detail

inline report check_template(const std::string& source, const std::string& bos_token = "",
                             const std::string& eos_token = "") {
    report rep;
    rep.features = run_feature_probes();

    std::unique_ptr<chat_template> tmpl;
    try {
        tmpl = std::make_unique<chat_template>(source, bos_token, eos_token);
    } catch (const std::exception& e) {
        rep.parse_ok = false;
        rep.parse_error = e.what();
    }
    if (tmpl) {
        rep.parse_ok = true;
        rep.caps = tmpl->original_caps();

        for (const auto& c : detail::shape_cases()) {
            shape_result r;
            r.name = c.name;
            try {
                chat_template_inputs in;
                in.messages = c.messages;
                in.tools = c.tools;
                in.now = std::chrono::system_clock::from_time_t(0);
                const std::string out = tmpl->apply(in, chat_template_options());
                for (const auto& s : c.sentinels) {
                    if (out.find(s) == std::string::npos) r.missing.push_back(s);
                }
                r.status = r.missing.empty() ? "renders" : "partial";
            } catch (const std::exception& e) {
                r.status = "throws";
                r.error = e.what();
            }
            rep.shapes.push_back(std::move(r));
        }

        try {
            const auto cases = detail::shape_cases();
            chat_template_inputs on_in, off_in;
            on_in.messages = off_in.messages = cases.front().messages;
            on_in.now = off_in.now = std::chrono::system_clock::from_time_t(0);
            off_in.add_generation_prompt = false;
            rep.generation_prompt_changes_output =
                tmpl->apply(on_in, chat_template_options()) !=
                tmpl->apply(off_in, chat_template_options());
            rep.generation_prompt_checked = true;
        } catch (const std::exception&) {
            rep.generation_prompt_checked = false;
        }
    }

    std::string key;
    for (const auto& f : rep.features) key += f.name + (f.supported ? "=1;" : "=0;");
    for (const auto& s : rep.shapes) key += s.name + "=" + s.status + ";";
    key += "caps=";
    key += rep.caps.supports_tools ? "1" : "0";
    key += rep.caps.supports_tool_calls ? "1" : "0";
    key += rep.caps.supports_tool_responses ? "1" : "0";
    key += rep.caps.supports_system_role ? "1" : "0";
    key += rep.caps.supports_parallel_tool_calls ? "1" : "0";
    key += rep.caps.supports_tool_call_id ? "1" : "0";
    key += rep.caps.requires_object_arguments ? "1" : "0";
    key += rep.caps.requires_non_null_content ? "1" : "0";
    key += rep.caps.requires_typed_content ? "1" : "0";
    key += rep.generation_prompt_checked && rep.generation_prompt_changes_output ? ";gen=1" : ";gen=0";
    rep.geometry_key = detail::fnv1a_hex(key);
    return rep;
}

} // namespace minja::template_check
