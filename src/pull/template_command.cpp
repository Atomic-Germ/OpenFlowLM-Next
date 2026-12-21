/// \file template_command.cpp
/// \brief `oflm template check`: measure a chat template's geometry.
///
/// The check is keyed on what the template demonstrably does -- which
/// dialect constructs this engine renders, and which message shapes the
/// template survives without throwing or dropping content -- never on
/// which model the template arrived with. A shape that drops content is
/// reported as partial (a catalogued limitation); the exit code is
/// non-zero only when the template does not parse or a basic shape
/// throws, i.e. when serving with it would refuse requests outright.
#include "template_command.hpp"

#include "minja/template_check.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace template_command {
namespace fs = std::filesystem;

namespace {

void print_usage() {
    std::cerr << "usage: oflm template check <template.jinja|model-dir> [--json]\n"
                 "\n"
                 "Renders the template through OFLM's own chat-template engine and\n"
                 "reports its geometry: dialect features supported, message shapes\n"
                 "handled, and the capabilities OFLM measures for it. A model\n"
                 "directory is read like a shipped model (chat_template.jinja, else\n"
                 "the chat_template in tokenizer_config.json, with its bos/eos).\n"
                 "\n"
                 "  --json   print the report as JSON instead of text\n"
                 "\n"
                 "Exit code is non-zero only if the template does not parse or a\n"
                 "basic conversation shape throws.\n";
}

bool read_file(const fs::path& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

std::string token_text(const nlohmann::ordered_json& cfg, const char* key) {
    if (!cfg.contains(key) || cfg[key].is_null()) return "";
    const auto& v = cfg[key];
    if (v.is_string()) return v.get<std::string>();
    if (v.is_object() && v.contains("content") && v["content"].is_string()) {
        return v["content"].get<std::string>();
    }
    return "";
}

// Load a template source (and bos/eos) from a .jinja file or a model dir.
bool load_template(const fs::path& path, std::string& source, std::string& bos, std::string& eos,
                   std::string& error) {
    if (fs::is_directory(path)) {
        const fs::path jinja = path / "chat_template.jinja";
        std::string cfg_text;
        nlohmann::ordered_json cfg;
        if (read_file(path / "tokenizer_config.json", cfg_text)) {
            try {
                cfg = nlohmann::ordered_json::parse(cfg_text);
            } catch (const std::exception&) {
                cfg = nlohmann::ordered_json::object();
            }
        }
        bos = token_text(cfg, "bos_token");
        eos = token_text(cfg, "eos_token");
        if (read_file(jinja, source)) return true;
        if (cfg.contains("chat_template") && cfg["chat_template"].is_string()) {
            source = cfg["chat_template"].get<std::string>();
            return true;
        }
        error = "no chat_template.jinja and no chat_template in tokenizer_config.json under " +
                path.string();
        return false;
    }
    if (read_file(path, source)) return true;
    error = "cannot read " + path.string();
    return false;
}

void print_report(const minja::template_check::report& rep, const std::string& what) {
    std::cout << "template: " << what << "\n";
    if (!rep.parse_ok) {
        std::cout << "parse:    FAIL (" << rep.parse_error << ")\n";
        return;
    }
    std::cout << "parse:    ok\n";
    const auto& c = rep.caps;
    std::cout << "caps:     tools=" << c.supports_tools
              << " tool_calls=" << c.supports_tool_calls
              << " tool_responses=" << c.supports_tool_responses
              << " system_role=" << c.supports_system_role
              << " parallel_tool_calls=" << c.supports_parallel_tool_calls
              << " object_arguments=" << c.requires_object_arguments
              << " typed_content=" << c.requires_typed_content << "\n";
    std::cout << "dialect (this engine):\n";
    for (const auto& f : rep.features) {
        std::cout << "  " << (f.supported ? "ok   " : "FAIL ") << f.name;
        if (!f.supported && !f.error.empty()) std::cout << "  (" << f.error << ")";
        std::cout << "\n";
    }
    std::cout << "shapes (this template):\n";
    for (const auto& s : rep.shapes) {
        std::cout << "  " << s.name << ": " << s.status;
        if (s.status == "partial") {
            std::cout << " (dropped:";
            for (const auto& m : s.missing) std::cout << " " << m;
            std::cout << " )";
        }
        if (s.status == "throws") std::cout << " (" << s.error << ")";
        std::cout << "\n";
    }
    if (rep.generation_prompt_checked) {
        std::cout << "add_generation_prompt changes output: "
                  << (rep.generation_prompt_changes_output ? "yes" : "no") << "\n";
    }
    std::cout << "geometry: " << rep.geometry_key << "\n";
    std::cout << "verdict:  " << (rep.basic_shapes_ok() ? "usable" : "UNUSABLE (basic shape throws)") << "\n";
}

} // namespace

int run(int argc, char* argv[]) {
    if (argc < 2 || std::string(argv[0]) != "check") {
        print_usage();
        return 2;
    }
    bool json_out = false;
    std::string path_arg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json") {
            json_out = true;
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "unknown option: " << arg << "\n";
            print_usage();
            return 2;
        } else if (path_arg.empty()) {
            path_arg = arg;
        } else {
            std::cerr << "unexpected argument: " << arg << "\n";
            print_usage();
            return 2;
        }
    }
    if (path_arg.empty()) {
        print_usage();
        return 2;
    }

    std::string source, bos, eos, error;
    if (!load_template(fs::path(path_arg), source, bos, eos, error)) {
        std::cerr << "template check: " << error << "\n";
        return 2;
    }

    const auto rep = minja::template_check::check_template(source, bos, eos);
    if (json_out) {
        std::cout << rep.to_json().dump(2) << "\n";
    } else {
        print_report(rep, path_arg);
    }
    return rep.basic_shapes_ok() ? 0 : 1;
}

} // namespace template_command
