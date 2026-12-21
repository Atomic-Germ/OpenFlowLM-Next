/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file rest_handler.cpp
 * \brief RestHandler class and related declarations
 * \author OpenFlowLM Team
 * \date 2025-08-05
 *  \version 0.9.24
 */
#include "rest_handler.hpp"
#include "wstream_buf.hpp"
#include "streaming_ostream.hpp"
#include "streaming_ostream_openai.hpp"
#include "image/image_reader.hpp"
#include "config/settings_resolver.hpp"
#include <sstream>
#include <iostream>
#include <thread>
#include <chrono>
#include <iomanip>
#include <locale>
#include <random>
#include <cstdio>
#include <ctime>
#include <cctype>
#include <filesystem>
#include "server.hpp"
#include "base64.hpp"
#include "open_diffusion/engine.hpp"
#include "open_diffusion/prompt.hpp"
#include "open_diffusion/reference.hpp"
#include "tokenizer/tokenizer.hpp"

///@brief Report a handler's error on the transport the client is actually reading (#64)
///@param stream what the handler's stream callback has already sent
///@param wire the streaming format, used only once the stream is open
///@param message the error text for an in-stream frame
///@param body the error body to send when nothing is on the wire yet
///@param send_response the non-streaming transport
///@param sink the handler's own stream callback -- the one that updates `stream`
///@note Which route applies is openai_compat::error_route(), unit-tested there.
template <class FrameSink>
static void send_error(const openai_compat::StreamState& stream,
                       openai_compat::StreamWire wire,
                       const std::string& message,
                       const json& body,
                       const std::function<void(const json&)>& send_response,
                       FrameSink& sink) {
    switch (openai_compat::error_route(stream)) {
        case openai_compat::ErrorRoute::Body:
            send_response(body);
            return;
        case openai_compat::ErrorRoute::Frame: {
            const std::vector<std::string> frames = openai_compat::stream_error_frames(wire, message);
            for (size_t i = 0; i < frames.size(); ++i) {
                sink(frames[i], i + 1 == frames.size());
            }
            return;
        }
        case openai_compat::ErrorRoute::Unreportable:
            header_print("OFLM", "Error after the stream ended; the client cannot be told: " + message);
            return;
    }
}

///@brief Log a caught exception and return the fixed body the client gets (#135)
///@param where the handler, for the log line
///@param e the exception; its text goes to the server log only
static json exception_error(const char* where, const std::exception& e) {
    header_print("ERROR", std::string(where) + ": " + e.what());
    return openai_compat::exception_body(e);
}

/// The loaded chat template's measured capabilities as a JSON object, for
/// /api/show and /api/ps. A client that does not find a capability here must
/// assume it is absent: a template nobody probed (caps all false) earns no
/// claim, whatever family the model belongs to.
static json chat_template_caps_json(const minja::chat_template_caps& caps) {
    return json{
        {"supports_tools", caps.supports_tools},
        {"supports_tool_calls", caps.supports_tool_calls},
        {"supports_tool_responses", caps.supports_tool_responses},
        {"supports_system_role", caps.supports_system_role},
        {"supports_parallel_tool_calls", caps.supports_parallel_tool_calls},
        {"supports_tool_call_id", caps.supports_tool_call_id},
        {"requires_object_arguments", caps.requires_object_arguments},
    };
}

/// The Ollama-style capability names for a loaded chat model: a tool claim
/// only when the template both accepts tool schemas and renders tool calls.
static json chat_capability_names(const minja::chat_template_caps& caps) {
    json names = json::array({"completion", "chat"});
    if (caps.supports_tools && caps.supports_tool_calls)
        names.push_back("tools");
    return names;
}

///@brief Normalize messages by merging consecutive user messages (like Ollama does)
///@param messages the original messages
///@return normalized messages with consecutive user messages merged
static json normalize_messages(json messages) {
    if (messages.empty()) return messages;

    json normalized = nlohmann::ordered_json::array();

    for (size_t i = 0; i < messages.size(); i++) {
        auto current_msg = messages[i];
        std::string role = current_msg.value("role", "");

        if (role == "user") {
            json merged_content_array = json::array();

            // Merge all consecutive user messages into array format
            while (i < messages.size() && messages[i].value("role", "") == "user") {
                if (messages[i].contains("content")) {
                    if (messages[i]["content"].is_array()) {
                        for (auto& item : messages[i]["content"]) {
                            merged_content_array.push_back(item);
                        }
                    }
                    else if (messages[i]["content"].is_string()) {
                        std::string text = messages[i]["content"].get<std::string>();
                        if (!text.empty()) {
                            nlohmann::ordered_json text_item;
                            text_item["type"] = "text";
                            text_item["text"] = text;
                            merged_content_array.push_back(text_item);
                        }
                    }
                }
                if (i + 1 < messages.size() && messages[i + 1].value("role", "") == "user") i++;
                else break;
            }

            current_msg["content"] = merged_content_array;
        }
        else if (role == "system") {
            json merged_content_array = json::array();

            // Merge all consecutive system messages into array format
            while (i < messages.size() && messages[i].value("role", "") == "system") {
                if (messages[i].contains("content")) {
                    if (messages[i]["content"].is_array()) {
                        for (auto& item : messages[i]["content"]) {
                            merged_content_array.push_back(item);
                        }
                    }
                    else if (messages[i]["content"].is_string()) {
                        std::string text = messages[i]["content"].get<std::string>();
                        if (!text.empty()) {
                            json text_item;
                            text_item["type"] = "text";
                            text_item["text"] = text;
                            merged_content_array.push_back(text_item);
                        }
                    }
                }
                if (i + 1 < messages.size() && messages[i + 1].value("role", "") == "system") i++;
                else break;
            }

            current_msg["content"] = merged_content_array;
        }
        else if (role == "assistant") {
            // Strip prior assistant "thinking" / reasoning fields so they are not
            // fed back into the model on subsequent turns.
            if (current_msg.contains("thinking")) {
                current_msg.erase("thinking");
            }
            if (current_msg.contains("reasoning")) {
                current_msg.erase("reasoning");
            }
            if (current_msg.contains("reasoning_content")) {
                current_msg.erase("reasoning_content");
            }
            // Also strip <think>...</think> blocks from string content if present.
            // if (current_msg.contains("content") && current_msg["content"].is_string()) {
            //     std::string text = current_msg["content"].get<std::string>();
            //     size_t start = text.find("<think>");
            //     while (start != std::string::npos) {
            //         size_t end = text.find("</think>", start);
            //         if (end == std::string::npos) {
            //             text.erase(start);
            //             break;
            //         }
            //         text.erase(start, (end + std::string("</think>").size()) - start);
            //         start = text.find("<think>");
            //     }
            //     // Trim leading whitespace/newlines left after removal.
            //     size_t first = text.find_first_not_of(" \t\r\n");
            //     if (first == std::string::npos) text.clear();
            //     else if (first > 0) text.erase(0, first);
            //     current_msg["content"] = text;
            // }
        }
        normalized.push_back(current_msg);
    }

    return normalized;
}

static json normalize_template(json messages) {
    json template_message = json::array();

    for (auto& message : messages) {
        json new_message = message;
        std::string merged_text;
        nlohmann::ordered_json::array_t merged_images;
        nlohmann::ordered_json::array_t merged_audio;

        if (message["content"].is_string()) {
            // Simple format: just text
            merged_text = message["content"].get<std::string>();
        }
        else if (message["content"].is_array()) {
            // Structured format: extract text and image URLs
            for (auto& contentItem : message["content"]) {
                if (contentItem.contains("type") && contentItem["type"] == "text") {
                    merged_text += contentItem["text"].get<std::string>();
                }
                else if (contentItem.contains("type") && contentItem["type"] == "image_url") {
                    std::string image_url = contentItem["image_url"]["url"].get<std::string>();
                    const std::vector<std::string> prefixes = {
                        "data:image/png;base64,",
                        "data:image/jpeg;base64,",
                        "data:image/jpg;base64,"
                    };
                    for (const auto& prefix : prefixes) {
                        if (image_url.substr(0, prefix.length()) == prefix) {
                            image_url = image_url.substr(prefix.length());
                            break;
                        }
                    }
                    if (image_url.substr(0, 5) == "data:") {
                        header_print("Warning", "Unsupported image format, skipping this image.");
                        continue;
                    }
                    if (image_url.empty()) {
                        header_print("Warning", "Empty image, skipping this image.");
                        continue;
                    }
                    merged_images.push_back(image_url);
                }
                else if (contentItem.contains("type") && contentItem["type"] == "input_audio") {
                    std::string audio_base64 = contentItem["input_audio"]["data"].get<std::string>();
                    if (audio_base64.empty()) {
                        header_print("Warning", "Empty audio, skipping this audio.");
                        continue;
                    }
                    merged_audio.push_back(audio_base64);
                }
            }
        }

        //new_message["role"] = message["role"];
        new_message["content"] = merged_text;
        if (!merged_images.empty()) {
            new_message["images"] = merged_images;
        }
        if (!merged_audio.empty()) {
            new_message["audios"] = merged_audio;
        }
        

        template_message.push_back(new_message);
    }

    return template_message;
}


///@brief Try to parse a JSON value from a string, returning the original string on failure.
static json try_parse_json_value(const std::string& s) {
    try {
        return json::parse(s);
    }
    catch (...) {
        return json(s);
    }
}

///@brief Convert OpenAI-style assistant tool_calls + following tool messages into the
/// Gemma4 chat-template format, which expects a single assistant message containing
/// both `tool_calls` and `tool_responses` (with `{name, response}` entries).
static json convert_tool_responses_gemma4(json messages) {
    json converted_messages = json::array();

    size_t i = 0;
    while (i < messages.size()) {
        const auto& msg = messages[i];

        if (msg.value("role", "") != "assistant" || !msg.contains("tool_calls") ||
            !msg.at("tool_calls").is_array() || msg.at("tool_calls").empty()) {
            converted_messages.push_back(msg);
            i++;
            continue;
        }

        // Normalize tool_calls: ensure function.arguments is a JSON object (not a string).
        json normalized_tool_calls = json::array();
        // Map tool_call_id -> function name, for matching tool responses below.
        std::unordered_map<std::string, std::string> id_to_name;
        // Preserve call order so unmatched tool responses can fall back positionally.
        std::vector<std::string> call_names_in_order;

        for (const auto& tc : msg.at("tool_calls")) {
            json new_tc = tc;
            std::string name;
            if (new_tc.contains("function") && new_tc["function"].is_object()) {
                auto& fn = new_tc["function"];
                if (fn.contains("name") && fn["name"].is_string()) {
                    name = fn["name"].get<std::string>();
                }
                if (fn.contains("arguments") && fn["arguments"].is_string()) {
                    fn["arguments"] = try_parse_json_value(fn["arguments"].get<std::string>());
                }
            }
            if (new_tc.contains("id") && new_tc["id"].is_string()) {
                id_to_name[new_tc["id"].get<std::string>()] = name;
            }
            call_names_in_order.push_back(name);
            normalized_tool_calls.push_back(new_tc);
        }

        // Collect consecutive following "tool" role messages as tool_responses.
        json tool_responses = json::array();
        size_t j = i + 1;
        size_t response_index = 0;
        while (j < messages.size() && messages[j].value("role", "") == "tool") {
            const auto& tool_msg = messages[j];

            // Resolve the function name: prefer matching by tool_call_id, then by
            // an explicit name field, then by positional order of the tool_calls.
            std::string name;
            if (tool_msg.contains("tool_call_id") && tool_msg["tool_call_id"].is_string()) {
                auto it = id_to_name.find(tool_msg["tool_call_id"].get<std::string>());
                if (it != id_to_name.end()) name = it->second;
            }
            if (name.empty() && tool_msg.contains("name") && tool_msg["name"].is_string()) {
                name = tool_msg["name"].get<std::string>();
            }
            if (name.empty() && response_index < call_names_in_order.size()) {
                name = call_names_in_order[response_index];
            }

            // Parse content into a JSON value if possible.
            json response_value;
            if (tool_msg.contains("content")) {
                const auto& content = tool_msg.at("content");
                if (content.is_string()) {
                    response_value = try_parse_json_value(content.get<std::string>());
                }
                else {
                    response_value = content;
                }
            }
            else {
                response_value = nullptr;
            }

            tool_responses.push_back({
                {"name", name},
                {"response", response_value},
            });

            response_index++;
            j++;
        }

        json merged = {
            {"role", "assistant"},
            {"tool_calls", normalized_tool_calls},
        };
        if (!tool_responses.empty()) {
            merged["tool_responses"] = tool_responses;
        }
        if (msg.contains("content") && !msg.at("content").is_null()) {
            merged["content"] = msg.at("content");
        }
        if (msg.contains("reasoning_content") && !msg.at("reasoning_content").is_null()) {
            merged["reasoning_content"] = msg.at("reasoning_content");
        }

        converted_messages.push_back(merged);
        i = j;
    }

    return converted_messages;
}

///@brief RestHandler constructor
///@param models the model list
///@param downloader the downloader
///@param default_tag the default tag
///@param asr whether to enable asr
///@param embed whether to enable embedding

///@return the rest handler
RestHandler::RestHandler(model_list& models, ModelDownloader& downloader, program_args_t& args)
    : supported_models(models), downloader(downloader), default_model_tag(args.model_tag), modelscope(args.modelscope), asr(args.asr), asr_model_tag(args.asr_model.empty() ? std::string("whisper-v3:turbo") : args.asr_model), embed(args.embed), embedding_model_tag(args.embedding_model), image_resident(args.image_resident), image_model_tag(args.image_model.empty() ? std::string("flux2-klein:4b") : args.image_model), img_pre_resize(args.img_pre_resize), preemption(args.preemption), args(args){
    this->npu_device_inst = oflm_rt::device(0);

    // The command line's values, and -1 for "not given". The value in effect
    // for the model being served is resolved per model: a request may name a
    // model other than the one on the command line, and that model has its
    // own settings.
    if (args.ctx_length != -1) {
        this->ctx_length = args.ctx_length >= 512 ? args.ctx_length : 512;
    } else {
        this->ctx_length = -1;
    }
    if (args.prefill_chunk_len != -1) {
        this->prefill_chunk_len = args.prefill_chunk_len >= 512 ? args.prefill_chunk_len : 512;
    }
    else {
        this->prefill_chunk_len = -1;
    }
    
    // Initialize chat bot with default model
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
    if (this->asr) {
        std::string whisper_tag = this->asr_model_tag;
        ensure_asr_model_loaded(whisper_tag);
    }
    if (this->embed) {
        // --embeddingmodel, defaulting to the historical tag so an
        // existing `--embed 1` command line is unchanged. An unknown
        // tag is an error from get_auto_embedding_model(), not a
        // silent fallback: serving one model's embeddings under
        // another's name produces a correctly shaped, correctly normed
        // vector that nothing downstream can tell is wrong.
        std::string embed_tag = this->embedding_model_tag.empty()
                                    ? std::string("embed-gemma:300m")
                                    : this->embedding_model_tag;
        ensure_embed_model_loaded(embed_tag);
    }
#else
    if (this->asr) {
        header_print("Error", "ASR models are not supported in this build");
    }
    if (this->embed) {
        header_print("Error", "Embedding models are not supported in this build");
    }
#endif

    // The primary slot is the positional model, loaded exactly as the single
    // engine always was. Every --role is one more slot beside it, loaded the
    // same way; a role the operator named explicitly fails startup when its
    // model cannot load (the --imagemodel rule), because a server that quietly
    // runs without the voice it was told to keep beside the primary is worse
    // than no server at all.
    {
        // Slots hold a mutex and never move: construct them in the map.
        ChatSlot& primary_slot = chat_slots.try_emplace("primary").first->second;
        primary_slot.name = "primary";
        primary_slot.startup_tag = default_model_tag;
        primary_slot.prefill_chunk_len = this->prefill_chunk_len;
        if (default_model_tag != "model-faker") {
            if (!supported_models.is_model_supported(default_model_tag)) {
                header_print("Warning", "Default model tag '" << default_model_tag << "' is not supported. Falling back to 'llama3.2:1b'.");
                this->default_model_tag = "llama3.2:1b";
                primary_slot.startup_tag = default_model_tag;
            }
            if (ensure_model_loaded(primary_slot, default_model_tag) != ModelLoad::Ok) {
                header_print("Error", "Failed to load default model: " << default_model_tag);
            }
        }
        else {
            set_slot_tag(primary_slot, "model-faker");
        }
    }
    for (const std::string& role_spec : args.chat_roles) {
        const size_t eq = role_spec.find('=');
        const std::string role_name = eq == std::string::npos ? "" : role_spec.substr(0, eq);
        const std::string role_tag = eq == std::string::npos ? "" : role_spec.substr(eq + 1);
        auto role_fail = [&role_spec](const std::string& why) {
            header_print("ERROR", "--role '" << role_spec << "': " << why);
            exit(EXIT_FAILURE);
        };
        if (role_name.empty() || role_tag.empty())
            role_fail("expected --role name=model_tag");
        if (role_name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos ||
            !std::isalpha(static_cast<unsigned char>(role_name.front())))
            role_fail("role names are [a-z][a-z0-9_-]*");
        if (chat_slots.count(role_name))
            role_fail("role name already in use ('primary' is reserved for the positional model)");
        if (supported_models.is_model_supported(supported_models.cut_tag(role_name)))
            role_fail("role name collides with a model tag; requests could not tell them apart");
        const std::string canonical = supported_models.is_model_supported(supported_models.cut_tag(role_tag))
            ? supported_models.rectify_model_tag(supported_models.cut_tag(role_tag))
            : role_tag;
        if (!supported_models.is_model_supported(canonical) || !is_chat_model(canonical, supported_models))
            role_fail("'" + role_tag + "' is not a supported chat model");
        ChatSlot& slot = chat_slots.try_emplace(role_name).first->second;
        slot.name = role_name;
        slot.startup_tag = canonical;
        slot.prefill_chunk_len = this->prefill_chunk_len;
        if (ensure_model_loaded(slot, canonical) != ModelLoad::Ok)
            role_fail("failed to load '" + canonical + "'");
        header_print("OFLM", "role '" << role_name << "' -> '" << canonical << "' (resident beside primary)");
    }

    // --imagemodel is checked at startup whether or not it loads now: a typo should stop
    // the server, not surface as a 400 on the first image request.
    {
        std::string resolved;
        json err = resolve_image_model(json{{"model", this->image_model_tag}}, &resolved);
        if (!err.is_null()) {
            header_print("ERROR", "--imagemodel: " + err["error"]["message"].get<std::string>());
            if (this->image_resident || !args.image_model.empty()) exit(EXIT_FAILURE);
        } else {
            this->image_model_tag = resolved;
        }
    }
    // --imagegen 1 (SERVER-IMAGES-RESIDENCY): loaded now, beside the chat model, and kept.
    if (this->image_resident) {
        if (std::string why = ensure_image_engine_loaded(this->image_model_tag); !why.empty()) {
            header_print("ERROR", "--imagegen 1: " + why);
            exit(EXIT_FAILURE);
        }
    }
}

///@brief RestHandler destructor
///@return the rest handler
RestHandler::~RestHandler() = default;

///@brief Ensure the model is loaded
///@param model_tag the model tag
RestHandler::ModelLoad RestHandler::ensure_model_loaded(ChatSlot& slot, const std::string& model_tag,
                                                        bool model_field_present) {
    // This slot's tag as the rest of the function knew it when there was one
    // engine: a snapshot is enough, this route runs on the NPU queue.
    const std::string current_model_tag = slot_loaded_tag(slot);
    // Normalise FIRST, because both the comparison and the lookup below are exact.
    // Clients send three spellings of one model -- "granite", "granite:3b" and
    // "Ollama/granite:3b" -- and all_tags holds the first two only, while
    // current_model_tag always holds the resolved "granite:3b". The prefixed form was
    // therefore refused as unknown, and a bare "granite" compared unequal to the
    // "granite:3b" it had itself just loaded: every bare-tag request after the first
    // took the switch path below, evicted the model and reloaded it from disk. The
    // only symptom was latency.
    //
    // rectify_model_tag() indexes config["models"][type], so it is only safe once the
    // type is known to exist -- hence the support check around it rather than after.
    std::string ensure_tag = this->supported_models.cut_tag(model_tag);
    if (this->supported_models.is_model_supported(ensure_tag)) {
        ensure_tag = this->supported_models.rectify_model_tag(ensure_tag);
    }
    // "model-faker" is the sentinel for `oflm serve` started without a chat model,
    // and the handlers default `model` to current_model_tag -- so a request naming no
    // model arrives here as the sentinel. Say so, rather than looking it up and
    // reporting it as a typo.
    switch (openai_compat::preflight(model_field_present, ensure_tag, current_model_tag,
                                     slot.engine != nullptr)) {
        case openai_compat::Preflight::Ok:      return ModelLoad::Ok;
        case openai_compat::Preflight::NoModel: return ModelLoad::NoModel;
        case openai_compat::Preflight::BadModelValue:
            header_print("ERROR", "request set 'model' to '" + ensure_tag +
                                  "', which is not a model name -- refusing");
            return ModelLoad::Unknown;
        case openai_compat::Preflight::NeedsLoad: break;
    }
    {
        // Checked BEFORE anything is unloaded. The old order reset the engine first
        // and only then resolved the tag, so a request for a model that does not
        // exist evicted the served one and was answered by the substitute.
        if (!this->supported_models.is_model_supported(ensure_tag)) {
            header_print("ERROR", "unknown model '" + ensure_tag + "' -- refusing; '" +
                                  current_model_tag + "' stays loaded");
            return ModelLoad::Unknown;
        }
        // ... and the same question one level down. `embed-gemma:300m` and
        // `whisper-v3:turbo` ARE in the model list, so the check above passes them;
        // the factory can only refuse them by returning null, and it is called after
        // the loaded engine has already been reset. Asking here keeps the promise the
        // comment above makes -- nothing is unloaded for a request that cannot be served.
        if (!is_chat_model(ensure_tag, this->supported_models)) {
            header_print("ERROR", "model '" + ensure_tag + "' is not a chat model -- refusing; '" +
                                  current_model_tag + "' stays loaded");
            return ModelLoad::NotChatModel;
        }
        // One request naming another model evicts the loaded one, and may pull it first.
        // That is the intended behaviour, but it used to happen with no output at all --
        // a typo in a client's model field took the served model off the NPU and cost a
        // full reload, and the operator's only evidence was the latency.
        if (slot.engine != nullptr && !current_model_tag.empty() && current_model_tag != "model-faker") {
            header_print("OFLM", "request asked for '" + ensure_tag + "' while '" +
                                 current_model_tag + "' is loaded -- switching; the "
                                 "previous model leaves the NPU and must be reloaded");
        } else if (slot.engine == nullptr && ensure_tag == current_model_tag) {
            header_print("OFLM", "reloading '" + ensure_tag + "' (an image request had the NPU)");
        }
        // swap mode: the image engine leaves the NPU for the chat model (SERVER-IMAGES-RESIDENCY)
        release_image_engine_for_chat();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        // Clear the tag before the engine goes: GET /api/ps reads it from another
        // thread, and between the two it would report a model that is not loaded.
        set_slot_tag(slot, "model-faker");
        if (slot.engine != nullptr) {
            slot.engine.reset();
        }
        // The settings of the model being loaded have to be in the environment
        // BEFORE the engine is built: the engine reads the env-var-delivered
        // ones in its constructor. They are resolved here rather than at
        // startup because a request may name a model other than the one on
        // the command line, and the ones in effect for that one are its own.
        nlohmann::json model_settings;
        {
            auto [tag_for_settings, info_for_settings] = supported_models.get_model_info(ensure_tag);
            if (oflm::config::g_effective_config) {
                model_settings = oflm::config::resolve_settings(*oflm::config::g_effective_config,
                                                                tag_for_settings, this->args);
                oflm::config::apply_settings(model_settings);
            }
        }

        std::pair<std::string, std::unique_ptr<AutoModel>> auto_model = get_auto_model(ensure_tag, this->supported_models, &this->npu_device_inst);
        slot.engine = std::move(auto_model.second);
        ensure_tag = auto_model.first;
        if (slot.engine == nullptr) {
            // The factory's contract is null-on-failure and this was the one caller that
            // did not honour it -- configure_parameter() below is a dereference. It was
            // unreachable while null meant only "unsupported tag" (checked above); it
            // stopped being unreachable the moment null also meant "not a chat model".
            header_print("ERROR", "no engine for '" + ensure_tag + "'; nothing is loaded now");
            set_slot_tag(slot, "model-faker");
            return ModelLoad::NotChatModel;
        }
        // A request may name a model that is in the list but not on disk, or one an update
        // has left behind - pull it before loading rather than failing the request.
        switch (downloader.is_model_downloaded(ensure_tag)) {
            case ModelDownloader::ModelStatus::Ready:
                break;
            case ModelDownloader::ModelStatus::Outdated:
            case ModelDownloader::ModelStatus::Missing:
                downloader.pull_model(ensure_tag, this->modelscope);
                break;
            case ModelDownloader::ModelStatus::Incompatible:
                header_print("ERROR", "model '" + ensure_tag + "' is not compatible with this "
                                      "version of OpenFlowLM; nothing is loaded now");
                slot.engine.reset();
                set_slot_tag(slot, "model-faker");
                return ModelLoad::LoadFailed;
        }
        auto [new_ensure_tag, model_info] = supported_models.get_model_info(ensure_tag);
        slot.engine->configure_parameter("img_pre_resize", this->img_pre_resize);

        // The command line wins; otherwise the model's own setting; otherwise
        // the registry's.
        int model_ctx_length = this->ctx_length;
        if (model_ctx_length == -1 && model_settings.contains("ctx_len")) {
            model_ctx_length = model_settings["ctx_len"].get<int>();
        }
        int model_prefill_chunk_len = this->prefill_chunk_len;
        if (model_prefill_chunk_len == -1 && model_settings.contains("prefill_chunk_len")) {
            model_prefill_chunk_len = model_settings["prefill_chunk_len"].get<int>();
        } else if (model_prefill_chunk_len == -1) {
            model_prefill_chunk_len = model_info.value("max_prefill_len", 4096);
        }

        // Say which settings are in effect for this model: a server can serve
        // several, and the ones in effect for one are not the ones for another.
        {
            std::string summary;
            for (const auto& def : oflm::config::settings_registry()) {
                auto v = get_setting_value(*oflm::config::g_effective_config, new_ensure_tag, def.key, this->args);
                if (!v) continue;
                if (!summary.empty()) summary += " ";
                summary += def.key + "=" + v->value;
            }
            if (!summary.empty()) {
                header_print("OFLM", "settings for '" + new_ensure_tag + "': " + summary);
            }
        }

        try {
            slot.engine->load_model(supported_models.get_model_path(new_ensure_tag), model_info, model_ctx_length, preemption);
            slot.engine->snapshot_request_defaults();
        }
        catch (const std::exception& e) {
            header_print("ERROR", "Failed to load model: " + std::string(e.what()));
            slot.engine.reset();
            this->npu_device_inst.reset();
            this->npu_device_inst = oflm_rt::device(0);
            set_slot_tag(slot, "model-faker");
            return ModelLoad::LoadFailed;
        }

        slot.prefill_chunk_len = model_prefill_chunk_len;
        set_slot_tag(slot, ensure_tag);
    }
    return ModelLoad::Ok;
}

void RestHandler::set_slot_tag(ChatSlot& slot, const std::string& tag) {
    std::lock_guard<std::mutex> lock(slot.tag_mutex);
    slot.current_tag = tag;
}

std::string RestHandler::slot_loaded_tag(const ChatSlot& slot) const {
    std::lock_guard<std::mutex> lock(slot.tag_mutex);
    return slot.current_tag;
}

RestHandler::ChatSlot* RestHandler::slot_by_name(const std::string& name) {
    auto it = chat_slots.find(name);
    return it == chat_slots.end() ? nullptr : &it->second;
}

RestHandler::ChatSlot& RestHandler::resolve_chat_slot(const std::string& model_field) {
    const std::string key = supported_models.cut_tag(model_field);
    if (ChatSlot* by_name = slot_by_name(key))
        return *by_name;
    if (supported_models.is_model_supported(key)) {
        const std::string canonical = supported_models.rectify_model_tag(key);
        for (auto& [name, slot] : chat_slots) {
            const std::string startup = supported_models.is_model_supported(slot.startup_tag)
                ? supported_models.rectify_model_tag(supported_models.cut_tag(slot.startup_tag))
                : slot.startup_tag;
            if (startup == canonical || slot_loaded_tag(slot) == canonical)
                return slot;
        }
    }
    return chat_slots.at("primary");
}

std::string RestHandler::slot_model_tag(ChatSlot& slot) {
    const std::string loaded = slot_loaded_tag(slot);
    return (!loaded.empty() && loaded != "model-faker") ? loaded : slot.startup_tag;
}

std::string RestHandler::slot_request_model(ChatSlot& slot, const json& request) {
    if (request.contains("model")) {
        const std::string requested = request["model"].is_string() ? request["model"].get<std::string>() : "";
        if (slot_by_name(supported_models.cut_tag(requested)) != &slot)
            return requested;
    }
    return slot_model_tag(slot);
}

///@brief Ensure the asr model is loaded
///@param model_tag the model tag
void RestHandler::ensure_asr_model_loaded(const std::string& model_tag) {
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
    std::string ensure_tag = model_tag;
    // get_model_info() answers an unknown tag with llama3.2:1b, which would then be
    // pulled and handed to the Whisper loader. Refuse before anything is downloaded.
    if (this->supported_models.get_model_info(ensure_tag).first.rfind("whisper", 0) != 0) {
        header_print("ERROR", "--asrmodel " + ensure_tag + " is not a Whisper model in the registry");
        exit(EXIT_FAILURE);
    }
    switch (downloader.is_model_downloaded(ensure_tag)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Outdated:
        case ModelDownloader::ModelStatus::Missing:
            downloader.pull_model(ensure_tag, modelscope);
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            header_print("ERROR", "Whisper is incompatible with this version of OpenFlowLM, skipping... ");
            this->asr = false;
            return;
    }
    this->whisper_engine = std::make_unique<Whisper>(&this->npu_device_inst);
    auto [new_ensure_tag, whisper_model_info] = this->supported_models.get_model_info(ensure_tag);
    std::string whisper_model_path = this->supported_models.get_model_path(new_ensure_tag);
    try {
        this->whisper_engine->load_model(whisper_model_path, whisper_model_info, this->preemption);
    }
    catch (const std::exception& e) {
        header_print("ERROR", "Failed to load ASR model: " + std::string(e.what()));
        exit(EXIT_FAILURE);
    }
#else
    throw std::runtime_error("ASR models are not supported in this build");
#endif
}

///@brief Ensure the embed model is loaded
///@param model_tag the model tag
void RestHandler::ensure_embed_model_loaded(const std::string& model_tag) {
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
    std::string ensure_tag = model_tag;
    switch (this->downloader.is_model_downloaded(ensure_tag)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Outdated:
        case ModelDownloader::ModelStatus::Missing:
            this->downloader.pull_model(ensure_tag, this->modelscope);
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            header_print("ERROR", "EmbeddingGemma is incompatible with this version of OpenFlowLM, skipping... ");
            this->embed = false;
            return;
    }
    // `resolved_tag` rather than `embedding_model_tag`: the latter is now a
    // member (the --embeddingmodel value), and shadowing it here would compile
    // fine while making the two impossible to tell apart at a glance.
    // The entry first: it decides the backend (npue_design_family), so an
    // installed embedding model under any honest tag routes correctly.
    auto [new_embedding_model_tag, embedding_model_info] = this->supported_models.get_model_info(ensure_tag);
    auto [resolved_tag, auto_embedding_engine] = get_auto_embedding_model(
        new_embedding_model_tag, &this->npu_device_inst, &embedding_model_info);
    this->auto_embedding_engine = std::move(auto_embedding_engine);
    std::string embedding_model_path = this->supported_models.get_model_path(new_embedding_model_tag);
    try {
        this->auto_embedding_engine->load_model(embedding_model_path, embedding_model_info, this->preemption);
    }
    catch (const std::exception& e) {
        header_print("ERROR", "Failed to load embedding model: " + std::string(e.what()));
        exit(EXIT_FAILURE);
    }
#else
    throw std::runtime_error("Embedding models are not supported in this build");
#endif
}

///@brief Configure chat engine parameters from options and request
///@param options the options JSON object
///@param request the request JSON object
void RestHandler::configure_chat_engine_parameters(ChatSlot& slot, const json& options, const json& request) {
    // a field the request leaves out means the model default, not the previous request's value
    slot.engine->reset_request_defaults();
    if (request.contains("temperature")) {
        float temperature = request["temperature"];
        slot.engine->set_temperature(temperature);
    }
    if (request.contains("top_p")) {
        float top_p = request["top_p"];
        slot.engine->set_topp(top_p);
    }
    if (request.contains("top_k")) {
        int top_k = request["top_k"];
        slot.engine->set_topk(top_k);
    }
    if (request.contains("min_p")) {
        int min_p = request["min_p"];
        slot.engine->set_minp(min_p);
    }
    if (request.contains("presence_penalty")) {
        float presence_penalty = request["presence_penalty"];
        slot.engine->set_presence_penalty(presence_penalty);
    }
    if (request.contains("frequency_penalty")) {
        float frequency_penalty = request["frequency_penalty"];
        slot.engine->set_frequency_penalty(frequency_penalty);
    }
    if (request.contains("repetition_penalty")) {
        float repetition_penalty = request["repetition_penalty"];
        slot.engine->set_repetition_penalty(repetition_penalty);
    }
    
    // The default for "think" comes from the settings of the model being
    // served -- not from the ones resolved at startup, which belong to the
    // model named on the command line.
    bool default_think = true;
    if (oflm::config::g_effective_config) {
        auto model_settings = oflm::config::resolve_settings(*oflm::config::g_effective_config,
                                                             slot_loaded_tag(slot), this->args);
        if (model_settings.contains("think")) {
            default_think = model_settings["think"].get<bool>();
        }
    }

    if (request.contains("think")) {
        bool enable_thinking = request["think"];
        slot.engine->configure_parameter("enable_think", enable_thinking);
    } else {
        // Use resolved setting as default
        slot.engine->configure_parameter("enable_think", default_think);
    }
    
    if (request.contains("reasoning_effort")) {
        std::string reasoning_effort = request["reasoning_effort"];
        slot.engine->configure_parameter("reasoning_effort", reasoning_effort);
    }

    if (request.contains("image-max-tokens")) {
        int image_max_tokens = request["image-max-tokens"];
        slot.engine->configure_parameter("image_max_tokens", image_max_tokens);
    }
}

json RestHandler::build_nstream_response(ChatSlot& slot, std::string response_text,
                                         stop_reason_t stop_reason) {
    // Get tool info
    NonStreamResult result = slot.engine->parse_nstream_content(response_text);

    json message;
    message["role"] = "assistant";

    bool is_reasoning = !result.reasoning_content.empty();
    bool is_tool_call = !result.tool_calls_list.empty() || !result.tool_name.empty();

    if (is_reasoning) {
        message["reasoning_content"] = result.reasoning_content;
    }

    if (is_tool_call) {
        json tool_calls_json = json::array();
        if (!result.tool_calls_list.empty()) {
            int idx = 0;
            for (const auto& tc : result.tool_calls_list) {
                tool_calls_json.push_back({
                    {"index", idx++},
                    {"id", "call_" + std::to_string(std::time(nullptr)) + "_" + std::to_string(idx)},
                    {"type", "function"},
                    {"function", {
                        {"name", tc.first},
                        {"arguments", tc.second}
                    }}
                });
            }
        } else {
            tool_calls_json.push_back({
                {"index", 0},
                {"id", "call_" + std::to_string(std::time(nullptr))},
                {"type", "function"},
                {"function", {
                    {"name", result.tool_name},
                    {"arguments", result.tool_args}
                }}
            });
        }
        message["tool_calls"] = tool_calls_json;
        if (!result.content.empty()) {
            message["content"] = result.content;
        }
    }
    else {
        message["content"] = result.content;
    }


    // Construct the final choice object
    return json::array({
        {
            {"index", 0},
            {"message", message},
            {"logprobs", nullptr},
            {"finish_reason", is_tool_call ? "tool_calls"
                                           : openai_compat::finish_reason(stop_reason)}
        }
    });
}

///@brief Handle the show request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_show(const json& request,
    std::function<void(const json&)> send_response,
    StreamResponseCallback send_streaming_response) {
    try {
        // Checked before reading: POST /api/show {} killed the server (#70).
        if (json err = openai_compat::require_field(request, "model", openai_compat::FieldType::String);
            !err.is_null()) {
            send_response(err);
            return;
        }
        std::string model = request["model"].get<std::string>();
        json info = {
            {"modelfile", ""},
            {"parameters", ""},
            {"template", ""},
            {"details", {
                {"parent_model", ""},
                {"format", ""},
                {"family", ""},
                {"families", {""}},
                {"parameter_size", ""},
                {"quantization_level", ""}
                }
            },
            {"model_info", {
                {"general.architecture", "oflm" }
            }},
            // No loaded engine probed this template, so nothing beyond the
            // plain completion/chat pair is claimed (see chat_capability_names).
            {"capabilities", json::array({"completion", "chat"})},
            {"chat_template", chat_template_caps_json(minja::chat_template_caps{})},
        };

        // Registry facts (family/quant/size) are known without loading; the
        // template capabilities are not, so they are reported only for the
        // model that is actually loaded. get_model_info() is only safe for a
        // supported tag (the /api/ps guard), and the tag is read under the
        // same lock slot_loaded_tag() uses (#135).
        ChatSlot& slot = resolve_chat_slot(model);
        const bool role_named = slot_by_name(supported_models.cut_tag(model)) == &slot;
        if (role_named)
            info["role"] = slot.name;
        const std::string shown_tag = role_named ? slot_model_tag(slot) : model;
        if (supported_models.is_model_supported(shown_tag)) {
            auto [canonical, model_info] = supported_models.get_model_info(shown_tag);
            if (model_info.contains("details"))
                info["details"] = model_info["details"];
            const std::string loaded = slot_loaded_tag(slot);
            if (canonical == loaded && slot.engine) {
                const minja::chat_template_caps caps = slot.engine->chat_template_capabilities();
                info["capabilities"] = chat_capability_names(caps);
                info["chat_template"] = chat_template_caps_json(caps);
                info["model_info"]["context_length"] = slot.engine->get_max_length();
            }
            else if (model_info.contains("default_context_length")) {
                info["model_info"]["context_length"] = model_info["default_context_length"];
            }
        }

        send_response(info);
    }
    catch (const std::exception& e) {
        send_response(exception_error("handle_show", e));
    }
}

///@brief Handle the generate request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_generate(const json& request,
                                 std::function<void(const json&)> send_response,
                                 StreamResponseCallback send_streaming_response,
                                 std::shared_ptr<CancellationToken> cancellation_token) {
    // A client disconnect or POST /api/cancel sets the token; prefill and decode
    // both poll it, so a cancelled request stops using the NPU (#135).
    auto is_cancelled = [&cancellation_token] { return cancellation_token && cancellation_token->cancelled(); };
    // Every frame goes through this, so an error knows whether the stream is open.
    openai_compat::StreamState stream_state;
    auto ndjson_stream_callback = [&send_streaming_response, &stream_state](const json& data, bool is_final) {
        openai_compat::send_tracked(stream_state, is_final, [&] { send_streaming_response(data, is_final); });
        };
    try {
        // Checked before reading: POST /api/generate {} killed the server (#70).
        if (json err = openai_compat::require_field(request, "prompt", openai_compat::FieldType::String);
            !err.is_null()) {
            send_response(err);
            return;
        }
        std::string prompt = request["prompt"].get<std::string>();
        bool stream = request.value("stream", true);
        ChatSlot& slot = resolve_chat_slot(request.value("model", std::string("")));
        std::string model = slot_request_model(slot, request);
        json options = request.value("options", json::object());
       
        int length_limit = request.value("max_tokens", 4096);
        auto load_start_time = time_utils::now();
        // TODO: Use Another Check Function avoid loading again
        if (const ModelLoad why = ensure_model_loaded(slot, model, request.contains("model")); why != ModelLoad::Ok) {
            send_response(openai_compat::model_error(why, model));
            return;
        }
        auto load_end_time = time_utils::now();
      
        chat_meta_info_t meta_info;
        lm_uniform_input_t uniformed_input;
        meta_info.max_prefill_len = slot.prefill_chunk_len;
        meta_info.load_duration = (uint64_t)time_utils::duration_ns(load_start_time, load_end_time).first;
        header_print("OFLM", "Start generating...");
        
        if (stream) {
            // Streaming response using streaming_ostream
            auto total_start_time = time_utils::now();
            streaming_ostream ostream(model, ndjson_stream_callback, false);
            uniformed_input.prompt = prompt;
            try {
                bool success = slot.engine->insert(meta_info, uniformed_input, is_cancelled);
                if (!success && (meta_info.stop_reason == CANCEL_DETECTED || is_cancelled())) {
                    // Nothing to decode. The response below still goes out: it is
                    // what releases the NPU queue.
                    meta_info.stop_reason = CANCEL_DETECTED;
                    header_print("❌ ", "Prefill Cancelled!");
                } else if (!success) {
                    json error_response = {{"error", {
                        {"message", "the prompt does not fit this model's context window"},
                        {"type", "invalid_request_error"},
                        {"param", "messages"},
                        {"code", "context_length_exceeded"}
                    }}};
                    send_response(error_response);
                    slot.engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_generate", e));
                slot.engine->clear_context();
                return;
            }
            try {
                if (meta_info.stop_reason != CANCEL_DETECTED) {
                    slot.engine->generate(meta_info, length_limit, ostream, is_cancelled);
                }
            } catch (const std::exception& e) {
                const json error_response = exception_error("handle_generate", e);
                // Tokens may already be on the wire, and then only a frame reaches the client.
                send_error(stream_state, openai_compat::StreamWire::Ndjson, error_response["error"]["message"].get<std::string>(),
                           error_response, send_response, ndjson_stream_callback);
                slot.engine->clear_context();
                return;
            }
            auto total_end_time = time_utils::now();
            auto history = slot.engine->get_history();
            // std::cout << "history: " << history.first << std::endl;
            meta_info.total_duration = (uint64_t)time_utils::duration_ns(total_start_time, total_end_time).first;
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Request cancelled; clearing its context");
                slot.engine->clear_context();
            }
            ostream.finalize_generate(meta_info, history.second);
        } else {
            // Non-streaming response
            std::stringstream ss;
            wstream_buf obuf(ss);
            std::ostream ostream(&obuf);
            uniformed_input.prompt = prompt;
            try {
                bool success = slot.engine->insert(meta_info, uniformed_input, is_cancelled);
                if (!success && (meta_info.stop_reason == CANCEL_DETECTED || is_cancelled())) {
                    // Nothing to decode. The response below still goes out: it is
                    // what releases the NPU queue.
                    meta_info.stop_reason = CANCEL_DETECTED;
                    header_print("❌ ", "Prefill Cancelled!");
                } else if (!success) {
                    json error_response = {{"error", {
                        {"message", "the prompt does not fit this model's context window"},
                        {"type", "invalid_request_error"},
                        {"param", "messages"},
                        {"code", "context_length_exceeded"}
                    }}};
                    send_response(error_response);
                    slot.engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_generate", e));
                slot.engine->clear_context();
                return;
            }
            try {
                if (meta_info.stop_reason != CANCEL_DETECTED) {
                    slot.engine->generate(meta_info, length_limit, ostream, is_cancelled);
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_generate", e));
                slot.engine->clear_context();
                return;
            }
            std::string response_text = ss.str();
            auto history = slot.engine->get_history();
            json response = {
                {"model", model},
                {"response", response_text},
                {"context", history.second},
                {"done", true},
                {"prompt_eval_count", meta_info.prompt_tokens},
                {"eval_count", meta_info.generated_tokens},
                {"total_duration", meta_info.total_duration},
                {"load_duration", meta_info.load_duration},
                {"prompt_eval_duration", meta_info.prefill_duration},
                {"eval_duration", meta_info.decoding_duration},
                {"done_reason", stop_reason_to_string(meta_info.stop_reason)}
            };
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Request cancelled; clearing its context");
                slot.engine->clear_context();
            }
            // std::cout << "history: " << history.first << std::endl;
            send_response(response);
        }
    } catch (const std::exception& e) {
        const json error_response = exception_error("handle_generate", e);
        send_error(stream_state, openai_compat::StreamWire::Ndjson, error_response["error"]["message"].get<std::string>(),
                   error_response, send_response, ndjson_stream_callback);
    }
}

///@brief Handle the chat request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_chat(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response,
                             std::shared_ptr<CancellationToken> cancellation_token) {
    // A client disconnect or POST /api/cancel sets the token; prefill and decode
    // both poll it, so a cancelled request stops using the NPU (#135).
    auto is_cancelled = [&cancellation_token] { return cancellation_token && cancellation_token->cancelled(); };
    // Every frame goes through this, so an error knows whether the stream is open.
    openai_compat::StreamState stream_state;
    auto ndjson_stream_callback = [&send_streaming_response, &stream_state](const json& data, bool is_final) {
        openai_compat::send_tracked(stream_state, is_final, [&] { send_streaming_response(data, is_final); });
        };
    try {
        // Checked before reading, like the other handlers (#70).
        if (json err = openai_compat::require_field(request, "messages", openai_compat::FieldType::Array);
            !err.is_null()) {
            send_response(err);
            return;
        }
        nlohmann::ordered_json messages = request["messages"];
        bool stream = request.value("stream", false);
        ChatSlot& slot = resolve_chat_slot(request.value("model", std::string("")));
        std::string model = slot_request_model(slot, request);
        json options = request.value("options", json::object());
        int length_limit = options.value("num_predict", 4096);

        auto load_start_time = time_utils::now();
        if (const ModelLoad why = ensure_model_loaded(slot, model, request.contains("model")); why != ModelLoad::Ok) {
            send_response(openai_compat::model_error(why, model));
            return;
        }
        auto load_end_time = time_utils::now();
       
        configure_chat_engine_parameters(slot, options, request);

        // messages = normalize_messages(messages);
        
        chat_meta_info_t meta_info;
        lm_uniform_input_t uniformed_input;
        meta_info.load_duration = (uint64_t)time_utils::duration_ns(load_start_time, load_end_time).first;
        meta_info.max_prefill_len = slot.prefill_chunk_len;
        header_print("OFLM", "Start generating...");
        if (stream) {
            // Streaming response using streaming_ostream
            auto total_start_time = time_utils::now();
            streaming_ostream ostream(model, ndjson_stream_callback, true);  // true for chat format
            uniformed_input.messages = messages;
            try {
                bool success = slot.engine->insert(meta_info, uniformed_input, is_cancelled);
                if (!success && (meta_info.stop_reason == CANCEL_DETECTED || is_cancelled())) {
                    // Nothing to decode. The response below still goes out: it is
                    // what releases the NPU queue.
                    meta_info.stop_reason = CANCEL_DETECTED;
                    header_print("❌ ", "Prefill Cancelled!");
                } else if (!success) {
                    json error_response = {{"error", {
                        {"message", "the prompt does not fit this model's context window"},
                        {"type", "invalid_request_error"},
                        {"param", "messages"},
                        {"code", "context_length_exceeded"}
                    }}};
                    send_response(error_response);
                    slot.engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_chat", e));
                slot.engine->clear_context();
                return;
            }
            // This used to be a second insert() and no generate() (#134): the second
            // insert matched the whole prompt against the history the first had just
            // written, erased every token and sampled an empty logits buffer.
            try {
                if (meta_info.stop_reason != CANCEL_DETECTED) {
                    slot.engine->generate(meta_info, length_limit, ostream, is_cancelled);
                }
            } catch (const std::exception& e) {
                const json error_response = exception_error("handle_chat", e);
                // Tokens may already be on the wire, and then only a frame reaches the client.
                send_error(stream_state, openai_compat::StreamWire::Ndjson, error_response["error"]["message"].get<std::string>(),
                           error_response, send_response, ndjson_stream_callback);
                slot.engine->clear_context();
                return;
            }
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Generation Cancelled!");
            }
            auto total_end_time = time_utils::now();
            meta_info.total_duration = (uint64_t)time_utils::duration_ns(total_start_time, total_end_time).first;
            
            ostream.finalize_chat(meta_info);
            // auto history = this->chat_engine->get_history();
            // std::cout << "history: " << history.first << std::endl;
            slot.engine->clear_context();
        } else {
            // Non-streaming response
            uniformed_input.messages = messages;
            auto total_start_time = time_utils::now();
            nullstream nstream;
            //std::string response_text = slot.engine->generate_with_prompt(meta_info, uniformed_input, length_limit, std::cout);
            std::string response_text;
            try {
                // generate_with_prompt, not insert() + generate(): some models write
                // their own framing around the decode (GPT-OSS, the thinking models).
                response_text = slot.engine->generate_with_prompt(meta_info, uniformed_input, length_limit, nstream, is_cancelled);
            } catch (const std::exception& e) {
                send_response(exception_error("handle_chat", e));
                slot.engine->clear_context();
                return;
            }
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Request cancelled");
            }
            //std::string response_text = chat_engine->generate_with_prompt(meta_info, prompts, length_limit, std::cout, payload);
            auto total_end_time = time_utils::now();
            meta_info.total_duration = (uint64_t)time_utils::duration_ns(total_start_time, total_end_time).first;
            
            json response = {
                {"model", model},
                {"message", {
                    {"role", "assistant"},
                    {"content", response_text},
                    {"images", nullptr}
                }},
                {"done", true},
                {"prompt_eval_count", meta_info.prompt_tokens},
                {"eval_count", meta_info.generated_tokens},
                {"total_duration", meta_info.total_duration},
                {"load_duration", meta_info.load_duration},
                {"prompt_eval_duration", meta_info.prefill_duration},
                {"eval_duration", meta_info.decoding_duration},
                {"done_reason", stop_reason_to_string(meta_info.stop_reason)}
            };
            send_response(response);
            
            // auto history = this->chat_engine->get_history();
            // std::cout << "history: " << history.first << std::endl;
            slot.engine->clear_context();
        }
    } catch (const std::exception& e) {
        const json error_response = exception_error("handle_chat", e);
        send_error(stream_state, openai_compat::StreamWire::Ndjson, error_response["error"]["message"].get<std::string>(),
                   error_response, send_response, ndjson_stream_callback);
    }
}

///@brief Handle the embeddings request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_embeddings(const json& request,
                                   std::function<void(const json&)> send_response,
                                   StreamResponseCallback send_streaming_response) {
    try {
        // VALIDATE `input` FIRST, and read every other field through a checked
        // accessor. `std::string model = request["model"]` used to be the first
        // statement here, on a `const json&`, with nothing checking that the key
        // existed -- so `POST /v1/embeddings {}` did not answer the 400 the guard
        // below promises. It KILLED THE SERVER PROCESS, after logging
        // "NPU Locked!", i.e. while holding the NPU access lock. Reproduced at
        // exit 139. The input guard was written for exactly that request and sat
        // below the line that crashed before reaching it.
        if (!request.is_object()) {
            send_response(json{{"error", {
                {"message", "the request body must be a JSON object."},
                {"type", "invalid_request_error"},
                {"param", ""},
                {"code", "invalid_value"}}}});
            return;
        }
        if (!request.contains("input")) {
            send_response(json{{"error", {
                {"message", "input is required: a string, or an array of strings."},
                {"type", "invalid_request_error"},
                {"param", "input"},
                {"code", "missing_required_parameter"}}}});
            return;
        }
        std::vector<std::string> inputs;

        // `model` is OPTIONAL on this endpoint and stays that way: the mismatch
        // check below is written as `!model.empty() && ...`, i.e. an absent model
        // means "whatever this server loaded". What was missing was the type
        // check and the presence check, not the field.
        std::string model;
        // `contains()` alone, deliberately: an explicit `null` is neither a
        // string nor omitted, and the message below says so. The previous
        // version skipped null before the type check, which accepted it and
        // contradicted its own error text. A caller that means "whatever is
        // loaded" omits the field.
        if (request.contains("model")) {
            if (!request["model"].is_string()) {
                send_response(json{{"error", {
                    {"message", "model must be a string naming the loaded embedding "
                                "model, or be omitted."},
                    {"type", "invalid_request_error"},
                    {"param", "model"},
                    {"code", "invalid_value"}}}});
                return;
            }
            model = request["model"].get<std::string>();
            // specs/server-api: an explicit "" is refused, as on the chat
            // endpoints; only an omitted field means "whatever is loaded".
            if (model.empty()) {
                send_response(json{{"error", {
                    {"message", "model is empty. Name the loaded embedding model, or "
                                "omit the field to use it."},
                    {"type", "invalid_request_error"},
                    {"param", "model"},
                    {"code", "model_not_found"}}}});
                return;
            }
        }

        // THE `model` FIELD USED TO BE ECHOED AND OTHERWISE IGNORED, which is
        // the worst version of a wrong answer: the response ASSERTED it was
        // something it was not.
        //
        // One embedding model is loaded per server (the engine's geometry is
        // process-wide). A request naming any other one was served by the
        // loaded model anyway, and the reply came back labelled with the tag
        // that had been ASKED for -- so a client comparing response.model to
        // its request saw agreement. Measured on a server started with
        // --embeddingmodel bge-base:en-v1.5: asking for gte-multilingual:base
        // returned bge-base's vectors, byte for byte, under the name
        // "gte-multilingual:base". A RAG deployment embedding documents with
        // one model and queries with another, against one oflm, would retrieve
        // nonsense with no signal anywhere.
        //
        // It refuses now, and names what IS loaded. An unknown model is an
        // error every OpenAI client already understands.
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
        if (this->auto_embedding_engine) {
            const std::string loaded = this->auto_embedding_engine->get_current_model();
            if (!model.empty() && !loaded.empty() && model != loaded) {
                json err = { {"error", {
                    {"message", "this server has '" + loaded + "' loaded, not '" +
                                model + "'. One embedding model is loaded per "
                                "server; start another with --embeddingmodel " +
                                model + " to serve it."},
                    {"type", "invalid_request_error"},
                    {"param", "model"},
                    {"code", "model_not_found"}
                }} };
                send_response(err);
                return;
            }
        }
#endif

        // The task prompt. nomic-embed-text and friends prepend a per-task prefix, and
        // which one is chosen changes the vector materially -- measured on this server,
        // search_query against search_document on the same text is cosine 0.914, not 1.
        // This handler used to pass task_query unconditionally and ignore the request, so
        // every DOCUMENT was embedded as a QUERY and no caller could tell: the vector is
        // correctly shaped, correctly normed and deterministic either way.
        // The task prompt. nomic-embed-text and friends prepend a per-task prefix, and
        // which one is chosen changes the vector materially -- measured on this server,
        // search_query against search_document on the same text is cosine 0.914, not 1.
        // This handler used to pass task_query unconditionally and ignore the request, so
        // every DOCUMENT was embedded as a QUERY and no caller could tell.
        embedding_task_type_t task_type = embedding_task_type_t::task_query;
        const std::string accepted = openai_compat::task_names_csv();
        std::vector<std::string> declared;
        bool supports_prompts = false;
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
        if (this->auto_embedding_engine) {
            declared = this->auto_embedding_engine->prompt_names();
            supports_prompts = this->auto_embedding_engine->supports_task_prompts();
        }
#endif
        const openai_compat::TaskResolution tr = openai_compat::resolve_task(request);
        using TRS = openai_compat::TaskResolution::Status;

        const openai_compat::TaskPolicy policy =
            openai_compat::task_policy(supports_prompts, !declared.empty(), tr.status != TRS::Absent);
        if (policy == openai_compat::TaskPolicy::NotSupported) {
            // prompt_for() returns an empty prefix for a model with no prompt table,
            // so this used to answer 200 with an UNPREFIXED vector -- correctly
            // shaped, correctly normed, and not what was asked for.
            // src/open_npue_adapter/README.md: "model has no prompts, a prompt is
            // given | error".
            send_response(json{{"error", {
                {"message", "model '" + model + "' has no task prompts; remove '" + tr.field +
                            "'. Passing one would be ignored, and the vector would come back "
                            "correctly shaped and unprefixed with nothing to show it."},
                {"type", "invalid_request_error"}, {"param", tr.field}, {"code", "invalid_value"}}}});
            return;
        }
        if (policy == openai_compat::TaskPolicy::Required) {
            std::string names;
            for (const auto& n : declared) names += (names.empty() ? "" : ", ") + n;
            // Quote the REST vocabulary, not `declared`: the validator only accepts
            // the former, so naming the latter sent clients to values it refuses.
            json err = { {"error", {
                {"message", "this model requires a task prompt: pass 'prompt_name' as "
                            "one of [" + accepted + "] (this model declares the prompts [" +
                            names + "], which those names map onto). Refusing to pick one -- "
                            "the prefix changes the vector (search_query against "
                            "search_document on the same text is cosine 0.914 here), and the "
                            "result is correctly shaped, correctly normed and deterministic "
                            "either way, so nothing downstream can tell the wrong one was used."},
                {"type", "invalid_request_error"},
                {"param", "prompt_name"},
                {"code", "missing_required_parameter"}
            }} };
            send_response(err);
            return;
        }
        if (tr.status == TRS::NotAString) {
            send_response(json{{"error", {
                {"message", "'" + tr.field + "' must be a string, one of [" + accepted + "]"},
                {"type", "invalid_request_error"}, {"param", tr.field}, {"code", "invalid_value"}}}});
            return;
        }
        if (tr.status == TRS::Unknown) {
            send_response(json{{"error", {
                {"message", "unknown " + tr.field + " '" + tr.value + "'. Known: [" + accepted +
                            "]. Refusing to substitute one: an embedding under the wrong task "
                            "prompt is correctly shaped and correctly normed, so nothing "
                            "downstream can tell it is wrong."},
                {"type", "invalid_request_error"}, {"param", tr.field}, {"code", "invalid_value"}}}});
            return;
        }
        if (tr.status == TRS::Conflict) {
            send_response(json{{"error", {
                {"message", "'prompt_name' and 'task_type' are aliases and disagree "
                            "('task_type' says '" + tr.value + "'). Send one, or send the same "
                            "task in both."},
                {"type", "invalid_request_error"}, {"param", tr.field}, {"code", "invalid_value"}}}});
            return;
        }
        if (tr.status == TRS::Ok) task_type = tr.task;

        const json& input_field = request.at("input");
        if (input_field.is_string()) {
            inputs.push_back(input_field.get<std::string>());
        }
        else if (input_field.is_array()) {
            for (size_t i = 0; i < input_field.size(); ++i) {
                if (!input_field[i].is_string()) {
                    send_response(json{{"error", {
                        {"message", "input[" + std::to_string(i) + "] is not a string."
                                    " input must be a string, or an array of strings."},
                        {"type", "invalid_request_error"},
                        {"param", "input[" + std::to_string(i) + "]"},
                        {"code", "invalid_value"}}}});
                    return;
                }
                inputs.push_back(input_field[i].get<std::string>());
            }
        }
        else {
            // An empty ARRAY is deliberately still 200 with an empty list: that
            // request is well formed and its answer is correct. This branch is
            // for null, numbers, booleans and objects, which are not.
            send_response(json{{"error", {
                {"message", "input must be a string, or an array of strings."},
                {"type", "invalid_request_error"},
                {"param", "input"},
                {"code", "invalid_value"}}}});
            return;
        }

        json response;
        // -1 means the backend did not report a count; see the usage field below.
        int64_t prompt_tokens = -1;
        if (this->embed) {
            json embedding_data = json::array();
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
            try {
                // ONE call for the whole array, not one per input.
                //
                // AutoEmbeddingModel::embed_batch() defaults to exactly the loop
                // this replaces, so a backend that does not override it behaves
                // identically. NpueEmbedding does override it and encodes a whole
                // tier of sequences per dispatch: measured 5-10x faster on all six
                // of its models, peaking at 10.3x
                // (docs/docs/benchmarks/embeddings_results.md).
                //
                // The vectors are BIT-IDENTICAL either way. Batching is a
                // scheduling choice, not an arithmetic one, which is precisely why
                // nothing here could ever have flagged the loop: no accuracy check,
                // cosine or byte comparison can tell the slow path from the fast
                // one. The only symptom was time, and the endpoint measured none.
                if (!inputs.empty()) {
                    const std::vector<float> flat =
                        this->auto_embedding_engine->embed_batch(inputs, task_type,
                                                                &prompt_tokens);
                    // The vectors come back concatenated. A mis-split returns
                    // correctly shaped, correctly normed, deterministic vectors for
                    // the wrong inputs, which nothing downstream can see, so the
                    // result is checked against the backend's own width: exactly
                    // one vector per input. A backend that reports no width
                    // (embedding_dim() == 0) only gets the divisibility check.
                    // Shared with bench-embed; tested in benchmark_embed_test.cpp.
                    const size_t dim = openai_compat::embedding_batch_dim(
                        flat.size(), inputs.size(),
                        this->auto_embedding_engine->embedding_dim());
                    for (size_t i = 0; i < inputs.size(); ++i) {
                        embedding_data.push_back({
                            {"object", "embedding"},
                            {"embedding", std::vector<float>(
                                 flat.begin() + static_cast<std::ptrdiff_t>(i * dim),
                                 flat.begin() + static_cast<std::ptrdiff_t>((i + 1) * dim))},
                            {"index", i}
                        });
                    }
                    // One line, not one per input with the text echoed back. The
                    // old print put the full text of every request on the console.
                    header_print("OFLM", "embedded " + std::to_string(inputs.size()) +
                                         " input(s), " + std::to_string(dim) + " dims");
                }
            } catch (const TaskPromptUnavailable& e) {
                // The model has prompts but none serves this task -- README.md:288's
                // "model has prompts, task maps to none of them | error naming what the
                // model does offer". The engine refuses on purpose; this used to reach
                // the function-level catch as {"error": <string>} and go out as 200.
                send_response(json{{"error", {
                    {"message", std::string(e.what())},
                    {"type", "invalid_request_error"},
                    {"param", tr.field.empty() ? std::string("prompt_name") : tr.field},
                    {"code", "invalid_value"}}}});
                return;
            }
#else
            throw std::runtime_error("Embedding models are not supported in this build");
#endif

            // WHICH MODEL PRODUCED THESE VECTORS. `model` is empty when the
            // request omitted the field, and echoing "" tells a client nothing
            // -- while this handler exists to stop a response asserting
            // something it is not. An omitted model means "whatever is
            // loaded", so name it rather than leaving the field blank.
            std::string response_model = model;
            if (response_model.empty() && this->auto_embedding_engine)
                response_model = this->auto_embedding_engine->get_current_model();

            response = {
                {"object", "list"},
                {"data", embedding_data},
                {"model", response_model},
                {"usage", {
                    // A real count when the backend reports one. 0 still means
                    // NOT REPORTED -- which is what every request got before this,
                    // on both backends. embed_batch() yields -1 rather than 0 for a
                    // backend that does not count, because a zero there would read
                    // as a real number.
                    {"prompt_tokens", prompt_tokens < 0 ? 0 : prompt_tokens},
                    {"total_tokens",  prompt_tokens < 0 ? 0 : prompt_tokens}
                }}
            };
        }
        else {
            header_print("Warning", "No embedding model loaded");
            // Was a 200 with an empty body.
            response = {{"error", {
                {"message", "no embedding model is loaded: this server was started "
                            "without one. Start oflm serve with --embed 1, and "
                            "--embeddingmodel TAG to choose which."},
                {"type", "invalid_request_error"},
                {"param", "model"},
                {"code", "model_not_found"}}}};
        }
        send_response(response);
    }
    catch (const std::exception& e) {
        send_response(exception_error("handle_embeddings", e));
    }
}

///@brief Handle the models request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_models(const json& request,
                               std::function<void(const json&)> send_response,
                               StreamResponseCallback send_streaming_response) {
    try {
        json models = supported_models.get_all_models_ollama();
        send_response(models);
    } catch (const std::exception& e) {
        send_response(exception_error("handle_models", e));
    }
}

///@brief Handle the version request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_version(const json& request,
                                std::function<void(const json&)> send_response,
                                StreamResponseCallback send_streaming_response) {
    std::string version = __OFLM_VERSION__;
    
    json response = {{"version", version}};
    send_response(response);
}

///@brief Handle the models request (open ai)
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_models_openai(const json& request,
    std::function<void(const json&)> send_response,
    StreamResponseCallback send_streaming_response) {
    try {
        json models = supported_models.get_all_models_openai();
        send_response(models);
    }
    catch (const std::exception& e) {
        send_response(exception_error("handle_models_openai", e));
    }
}

///@brief Handle the ps request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_ps(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    try {
        // Generate expires_at timestamp (1 hour from now)
        auto now = std::chrono::system_clock::now();
        auto expires_time = now + std::chrono::hours(1);
        auto expires_time_t = std::chrono::system_clock::to_time_t(expires_time);
        auto expires_tp = std::chrono::system_clock::from_time_t(expires_time_t);
        auto fractional_seconds = std::chrono::duration_cast<std::chrono::microseconds>(expires_time - expires_tp).count();
        
        // Get local time and timezone offset
        std::tm* local_tm = std::localtime(&expires_time_t);
        std::tm* utc_tm = std::gmtime(&expires_time_t);
        
        // Calculate timezone offset in minutes
        int offset_minutes = (local_tm->tm_hour - utc_tm->tm_hour) * 60 + (local_tm->tm_min - utc_tm->tm_min);
        if (local_tm->tm_mday != utc_tm->tm_mday) {
            offset_minutes += (local_tm->tm_mday > utc_tm->tm_mday) ? 1440 : -1440;
        }
        
        std::stringstream expires_ss;
        expires_ss.imbue(std::locale::classic()); // Use C locale to avoid commas
        expires_ss << std::put_time(local_tm, "%Y-%m-%dT%H:%M:%S");
        expires_ss << "." << std::setfill('0') << std::setw(5) << (fractional_seconds / 40); // 5 decimal places
        
        // Format timezone offset
        int offset_hours = offset_minutes / 60;
        int offset_mins = abs(offset_minutes % 60);
        expires_ss << (offset_minutes >= 0 ? "+" : "-") 
                  << std::setfill('0') << std::setw(2) << abs(offset_hours)
                  << ":" << std::setfill('0') << std::setw(2) << offset_mins;
        
        std::string expires_at = expires_ss.str();
        
        json models = json::array();
        // A copy taken under the lock: ensure_model_loaded() writes the tag on the
        // NPU thread while this route runs unqueued (#135). With no chat model it
        // is the "model-faker" sentinel -- also during a load, since the tag is set
        // only once the engine is up -- and get_model_info() is only safe for a
        // supported tag: rectify_model_tag() indexes the model list by it.
        // One entry per loaded slot, primary first: the tags are copies taken
        // under each slot's lock, for the reason above.
        std::vector<ChatSlot*> ordered_slots;
        if (ChatSlot* primary = slot_by_name("primary"))
            ordered_slots.push_back(primary);
        for (auto& [name, slot] : chat_slots)
            if (name != "primary")
                ordered_slots.push_back(&slot);
        for (ChatSlot* slot : ordered_slots) {
            const std::string chat_tag = slot_loaded_tag(*slot);
            if (!supported_models.is_model_supported(chat_tag))
                continue;
            auto [new_chat_tag, model_info] = supported_models.get_model_info(chat_tag);
            // This entry exists because the model is loaded, so its template
            // has really been probed: report what it can do, measured.
            minja::chat_template_caps caps{};
            int ctx_len = model_info.value("default_context_length", 0);
            if (slot->engine) {
                caps = slot->engine->chat_template_capabilities();
                ctx_len = slot->engine->get_max_length();
            }
            models.push_back({
                {"name", chat_tag},
                {"model", chat_tag},
                {"role", slot->name},
                {"size", model_info["size"]},
                {"details", model_info["details"]},
                {"capabilities", chat_capability_names(caps)},
                {"chat_template", chat_template_caps_json(caps)},
                {"context_length", ctx_len},
                {"expires_at", expires_at},
            });
        }
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
        // Like Ollama, list every loaded model, the embedding model included. It is
        // loaded once, in the constructor, so reading it here does not race.
        if (this->embed && this->auto_embedding_engine) {
            const std::string embedding_tag = this->auto_embedding_engine->get_current_model();
            if (supported_models.is_model_supported(embedding_tag)) {
                auto [new_embedding_tag, embedding_info] = supported_models.get_model_info(embedding_tag);
                models.push_back({
                    {"name", embedding_tag},
                    {"model", embedding_tag},
                    {"size", embedding_info["size"]},
                    {"details", embedding_info["details"]},
                    {"expires_at", expires_at},
                });
            }
        }
#endif
        json response = {{"models", models}};
        // std::cout << "response: " << response.dump(4) << std::endl;
        send_response(response);
    } catch (const std::exception& e) {
        send_response(exception_error("handle_ps", e));
    }
}

///@brief Handle the pull request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_pull(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Pull operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the push request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_push(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Push operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the delete request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_delete(const json& request,
                               std::function<void(const json&)> send_response,
                               StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Delete operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the copy request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_copy(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Copy operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the create request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_create(const json& request,
                               std::function<void(const json&)> send_response,
                               StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Create operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the openai chat completion request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_chat_completion(const json& request,
                                               std::function<void(const json&)> send_response,
                                               StreamResponseCallback send_streaming_response,
                                               std::shared_ptr<CancellationToken> cancellation_token) {
    // Every frame goes through this, so an error knows whether the stream is open.
    openai_compat::StreamState stream_state;
    // Passes the pre-formatted SSE string directly
    auto openai_stream_callback = [&send_streaming_response, &stream_state](const std::string& data, bool is_final) {
        json data_json = data;
        openai_compat::send_tracked(stream_state, is_final, [&] { send_streaming_response(data_json, is_final); });
        };
    try {
        // Checked before reading, like the other handlers (#70).
        if (json err = openai_compat::require_field(request, "messages", openai_compat::FieldType::Array);
            !err.is_null()) {
            send_response(err);
            return;
        }
        // Extract OpenAI-style parameters
        json current_messages = request["messages"];
        ChatSlot& slot = resolve_chat_slot(request.value("model", std::string("")));
        std::string model = slot_request_model(slot, request);
        bool stream = request.value("stream", false);
        int length_limit = request.value("max_tokens", request.value("max_completion_tokens", 4096));
        json tools = request.value("tools", json::array());
        json options = request.value("options", json::object());

        auto load_start_time = time_utils::now();
        if (const ModelLoad why = ensure_model_loaded(slot, model, request.contains("model")); why != ModelLoad::Ok) {
            send_response(openai_compat::model_error(why, model));
            return;
        }
        auto load_end_time = time_utils::now();

        configure_chat_engine_parameters(slot, options, request);

        current_messages = normalize_messages(current_messages);
        current_messages = normalize_template(current_messages);

        // see if we can use prompt cache
        chat_meta_info_t meta_info;
        bool can_use_prompt_cache = false;
        if (model != slot.last_model) { // switch models will clear context
            slot.prompt_cache.update_message_checksum(current_messages);
            slot.prompt_cache.update_tool_checksum(tools);
            slot.last_model = model;
        }
        else {
            cache_match_info_t cache_info;
            can_use_prompt_cache = slot.prompt_cache.can_use_cache(current_messages, slot.engine->get_chat_template_type(), tools, cache_info);
            if (can_use_prompt_cache) {
                meta_info.restore_allowed = true;
                header_print("OFLM", "Use cached prompt!");
                header_print("OFLM", "Matched " + std::to_string(cache_info.matched_rounds) +
                    " out of " + std::to_string(cache_info.total_rounds) + " messages (" +
                    std::to_string(cache_info.total_rounds - cache_info.matched_rounds) + " new to prefill).");
            }
            else {
                // cannot use cache, clear and re-insert all
                header_print("OFLM", "Prompt cache miss.");
                header_print("OFLM", "Clearing context...");
                slot.engine->clear_context();
            }
        }

        if (model.starts_with("gemma4-it")) {
            current_messages = convert_tool_responses_gemma4(current_messages);
        }

        // std::cout << "OFLM current_messages: \n" << current_messages.dump(4) << std::endl;

        lm_uniform_input_t uniformed_input;
        uniformed_input.messages = current_messages;
        uniformed_input.tools = tools;
        meta_info.load_duration = (uint64_t)time_utils::duration_ns(load_start_time, load_end_time).first;
        meta_info.max_prefill_len = slot.prefill_chunk_len;
        if (stream){
            cancellation_token->reset();
            slot.engine->reset_parser();
            streaming_ostream_openai_chat ostream(model, slot.engine.get(), openai_stream_callback);  // streaming in chat completion format

            header_print("OFLM", "Start prefill...");
            try {
                bool success = slot.engine->insert(meta_info, uniformed_input, [&] { return cancellation_token->cancelled(); });
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || cancellation_token->cancelled()) {
                        meta_info.stop_reason = CANCEL_DETECTED;
                        header_print("❌ ", "Prefill Cancelled!");
                        ostream.finalize(meta_info);
                        slot.engine->clear_context();
                        slot.prompt_cache.reset();
                        return;
                    }

                    json error_response = {
                        {"error", {
                        {"message", "Max length reached!"},
                        {"type", "model_error"},
                        {"code", 400}
                        }}
                    };
                    send_response(error_response);
                    slot.engine->clear_context();
                    slot.prompt_cache.reset();
                    return;
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_openai_chat_completion", e));
                slot.engine->clear_context();
                slot.prompt_cache.reset();
                return;
            }
            header_print("OFLM", "Start generating...");
            try {
                slot.engine->generate(meta_info, length_limit, ostream, [&] { return cancellation_token->cancelled(); });
            } catch (const std::exception& e) {
                const json error_response = exception_error("handle_openai_chat_completion", e);
                // Tokens may already be on the wire, and then only a frame reaches the client.
                send_error(stream_state, openai_compat::StreamWire::Sse, error_response["error"]["message"].get<std::string>(),
                           error_response, send_response, openai_stream_callback);
                slot.engine->clear_context();
                slot.prompt_cache.reset();
                return;
            }
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Generation Cancelled!");
                slot.prompt_cache.reset();
            }
                        
            ostream.finalize(meta_info);
        }
        else {
            nullstream nstream;
            json response;
            std::string response_text;
            header_print("OFLM", "Start prefill...");
            try {
                bool success = slot.engine->insert(meta_info, uniformed_input, [&] { return cancellation_token->cancelled(); });
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || cancellation_token->cancelled()) {
                        meta_info.stop_reason = CANCEL_DETECTED;
                        header_print("❌ ", "Prefill Cancelled!");
                        send_response(response);
                        slot.engine->clear_context();
                        slot.prompt_cache.reset();
                        return;
                    }
                    json error_response = {
                        {"error", {
                        {"message", "Max length reached!"},
                        {"type", "model_error"},
                        {"code", 400}
                        }}
                    };
                    send_response(error_response);
                    slot.engine->clear_context();
                    slot.prompt_cache.reset();
                    return;
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_openai_chat_completion", e));
                slot.engine->clear_context();
                slot.prompt_cache.reset();
                return;
            }
            header_print("OFLM", "Start generating...");
            try {
                response_text = slot.engine->generate(meta_info, length_limit, nstream, [&] { return cancellation_token->cancelled(); });
            } catch (const std::exception& e) {
                send_response(exception_error("handle_openai_chat_completion", e));
                slot.engine->clear_context();
                slot.prompt_cache.reset();
                return;
            }
            // check response_text
            // meta_info.stop_reason is MAX_LENGTH_REACHED when generation stopped at
            // max_tokens. It was computed and then dropped, so every truncated answer
            // reported finish_reason "stop" and no client could see the cut.
            json choices = build_nstream_response(slot, response_text, meta_info.stop_reason);
            response = {
                {"id", "openflowlm-chat-completion"},
                {"object", "chat.completion"},
                {"created", static_cast<long long>(std::time(nullptr))},
                {"model", model},
                {"choices", choices},
                {"usage", {
                    {"prompt_tokens", meta_info.prompt_tokens},
                    {"completion_tokens", meta_info.generated_tokens},
                    {"total_tokens", meta_info.prompt_tokens + meta_info.generated_tokens},
                    {"kv_token_occupancy_rate_percentage", (float)slot.engine->get_current_context_length() / (float)slot.engine->get_max_length() * 100},
                    {"load_duration", static_cast<double>(meta_info.load_duration) / 1'000'000'000},
                    {"prefill_duration_ttft", static_cast<double>(meta_info.prefill_duration) / 1'000'000'000},
                    {"decoding_duration", static_cast<double>(meta_info.decoding_duration) / 1'000'000'000},
                    {"prefill_speed_tps", static_cast<double>(meta_info.prompt_tokens) / static_cast<double>(meta_info.prefill_duration) * 1'000'000'000},
                    {"decoding_speed_tps", static_cast<double>(meta_info.generated_tokens) / static_cast<double>(meta_info.decoding_duration) * 1'000'000'000},
                }},
                {"service_tier", "default"}
            };
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Generation Cancelled!");
                slot.prompt_cache.reset();
            }
            send_response(response);
        }

    } catch (const std::exception& e) {
        const json error_response = exception_error("handle_openai_chat_completion", e);
        send_error(stream_state, openai_compat::StreamWire::Sse, error_response["error"]["message"].get<std::string>(),
                   error_response, send_response, openai_stream_callback);
    }
}

///@brief Handle the openai audio transcriptions request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_audio_transcriptions(const json& request,
                                        std::function<void(const json&)> send_response,
                                        StreamResponseCallback send_streaming_response,
                                        std::shared_ptr<CancellationToken> cancellation_token) {
    try {
        // Checked before reading (#70).
        for (const char* field : {"model", "file"}) {
            if (json err = openai_compat::require_field(request, field, openai_compat::FieldType::String);
                !err.is_null()) {
                send_response(err);
                return;
            }
        }
        std::string model = request["model"].get<std::string>();
        std::string file_content = request["file"].get<std::string>();
        if (file_content.empty()) {
            send_response(json{{"error", {
                {"message", "file is required and must contain the audio to transcribe."},
                {"type", "invalid_request_error"}, {"param", "file"},
                {"code", "invalid_value"}}}});
            return;
        }
        std::vector<uint8_t> audio_raw(file_content.begin(), file_content.end());
        bool stream = request.value("stream", false);
        json response;
        if (this->asr) {
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
            // task 0180 Part B: request-level timers, host wall clock (rule 1:
            // not an NPU performance claim). audio_decode covers ffmpeg
            // demux+decode+resample to 16kHz mono s16le (modeling_whisper_audio.cpp's
            // _load_audio) -- not further split, see the task report for why.
            const auto t_req0 = std::chrono::steady_clock::now();
            this->whisper_engine->load_audio(audio_raw);
            const auto t_audio_decoded = std::chrono::steady_clock::now();
            header_print("OFLM", "Transforming audio to text...");
            // Show text
            std::cout << "Audio content: " << std::flush;
            std::pair<std::string, std::string> audio_result = this->whisper_engine->generate(Whisper::whisper_task_type_t::e_transcribe, true, false, std::cout);
            std::string audio_context = audio_result.first;
            std::cout << std::endl;
            const auto t_generated = std::chrono::steady_clock::now();
            const double audio_decode_ms =
                std::chrono::duration<double, std::milli>(t_audio_decoded - t_req0).count();
            const double generate_ms =
                std::chrono::duration<double, std::milli>(t_generated - t_audio_decoded).count();
            std::printf("[oflm] request stages (host wall clock; NOT an NPU perf claim): "
                        "audio_decode=%.1fms generate=%.1fms (generate breaks down into the "
                        "'[oflm] hf request stages' line above, under OFLM_WHISPER_PROTOCOL=hf)\n",
                        audio_decode_ms, generate_ms);
            std::fflush(stdout);
#else
            throw std::runtime_error("ASR models are not supported in this build");
            std::string audio_context;
#endif

            response = {
                {"model", model},
                {"text", audio_context}
                //{"usage", {
                //    {"type", "tokens"},
                //    {"input_tokens", 0},
                //    {"input_tokens_details", json::array({
                //        {
                //            {"text_tokens", 0},
                //            {"audio_tokens", 0}
                //        }
                //    })},
                //    {"output_tokens", 0},
                //    {"total_tokens", 0}
                //}}
            };
        }
        else {
            header_print("Warning", "No asr model loaded, cannot load audio file");
            // Was a 200 with an empty body.
            response = {{"error", {
                {"message", "no speech model is loaded: this server was started without "
                            "one. Start oflm serve with --asr 1."},
                {"type", "invalid_request_error"},
                {"param", "model"},
                {"code", "model_not_found"}}}};
        }
        send_response(response);
        //this->whisper_engine->clear_context();
    }
    catch (const std::exception& e) {
        const json error_response = exception_error("handle_openai_audio_transcriptions", e);
        send_response(error_response);
    }
}

///@brief Handle the openai completion request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_completion(const json& request,
    std::function<void(const json&)> send_response,
    StreamResponseCallback send_streaming_response,
    std::shared_ptr<CancellationToken> cancellation_token) {
    // A client disconnect or POST /api/cancel sets the token; prefill and decode
    // both poll it, so a cancelled request stops using the NPU (#135).
    auto is_cancelled = [&cancellation_token] { return cancellation_token && cancellation_token->cancelled(); };
    // Every frame goes through this, so an error knows whether the stream is open.
    openai_compat::StreamState stream_state;
    // Passes the pre-formatted SSE string directly
    auto openai_stream_callback = [&send_streaming_response, &stream_state](const std::string& data, bool is_final) {
        json data_json = data;
        openai_compat::send_tracked(stream_state, is_final, [&] { send_streaming_response(data_json, is_final); });
        };
    try {
        // Checked before reading: POST /v1/completions {} killed the server (#70).
        if (json err = openai_compat::require_field(request, "prompt", openai_compat::FieldType::String);
            !err.is_null()) {
            send_response(err);
            return;
        }
        // Extract OpenAI-style parameters
        std::string prompt = request["prompt"].get<std::string>();
        ChatSlot& slot = resolve_chat_slot(request.value("model", std::string("")));
        std::string model = slot_request_model(slot, request);
        std::string reasoning_effort = request.value("reasoning_effort", "medium");
        bool stream = request.value("stream", false);
        json options = request.value("options", json::object());

        // The is_model_supported() throw that used to sit here ran BEFORE
        // ensure_model_loaded(), so /v1/completions never reached the structured
        // model_not_found response below -- the outer catch turned an unknown model
        // into a generic server_error. ensure_model_loaded() asks the same question
        // and answers it properly.

        int length_limit = request.value("max_tokens", 4096);

         if (const ModelLoad why = ensure_model_loaded(slot, model, request.contains("model")); why != ModelLoad::Ok) {
            send_response(openai_compat::model_error(why, model));
            return;
        }

        configure_chat_engine_parameters(slot, options, request);

        chat_meta_info_t meta_info;
        meta_info.max_prefill_len = slot.prefill_chunk_len;
        lm_uniform_input_t uniformed_input;
        header_print("OFLM", "Start generating...");

        if (stream) {
            streaming_ostream_openai ostream(model, openai_stream_callback);  // streaming in completion format
            uniformed_input.prompt = prompt;
            try {
                bool success = slot.engine->insert(meta_info, uniformed_input, is_cancelled);
                if (!success && (meta_info.stop_reason == CANCEL_DETECTED || is_cancelled())) {
                    // Nothing to decode. The response below still goes out: it is
                    // what releases the NPU queue.
                    meta_info.stop_reason = CANCEL_DETECTED;
                    header_print("❌ ", "Prefill Cancelled!");
                } else if (!success) {
                    json error_response = {{"error", {
                        {"message", "the prompt does not fit this model's context window"},
                        {"type", "invalid_request_error"},
                        {"param", "messages"},
                        {"code", "context_length_exceeded"}
                    }}};
                    send_response(error_response);
                    slot.engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_openai_completion", e));
                slot.engine->clear_context();
                return;
            }
            try {
                if (meta_info.stop_reason != CANCEL_DETECTED) {
                    slot.engine->generate(meta_info, length_limit, ostream, is_cancelled);
                }
            } catch (const std::exception& e) {
                const json error_response = exception_error("handle_openai_completion", e);
                // Tokens may already be on the wire, and then only a frame reaches the client.
                send_error(stream_state, openai_compat::StreamWire::Sse, error_response["error"]["message"].get<std::string>(),
                           error_response, send_response, openai_stream_callback);
                slot.engine->clear_context();
                return;
            }
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Generation Cancelled!");
            }
            ostream.finalize(meta_info);

            slot.engine->clear_context();
        }
        else {
            std::stringstream ss;
            wstream_buf obuf(ss);
            std::ostream ostream(&obuf);
            uniformed_input.prompt = prompt;
            try {
                bool success = slot.engine->insert(meta_info, uniformed_input, is_cancelled);
                if (!success && (meta_info.stop_reason == CANCEL_DETECTED || is_cancelled())) {
                    // Nothing to decode. The response below still goes out: it is
                    // what releases the NPU queue.
                    meta_info.stop_reason = CANCEL_DETECTED;
                    header_print("❌ ", "Prefill Cancelled!");
                } else if (!success) {
                    json error_response = {{"error", {
                        {"message", "the prompt does not fit this model's context window"},
                        {"type", "invalid_request_error"},
                        {"param", "messages"},
                        {"code", "context_length_exceeded"}
                    }}};
                    send_response(error_response);
                    slot.engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_openai_completion", e));
                slot.engine->clear_context();
                return;
            }
            try {
                if (meta_info.stop_reason != CANCEL_DETECTED) {
                    slot.engine->generate(meta_info, length_limit, ostream, is_cancelled);
                }
            } catch (const std::exception& e) {
                send_response(exception_error("handle_openai_completion", e));
                slot.engine->clear_context();
                return;
            }
            std::string response_text = ss.str();
            auto history = slot.engine->get_history();

            json response = {
                {"id", "openflowlm-chat-completion"},
                {"object", "text_completion"},
                {"created", (int)std::time(nullptr)},
                {"model", model},
                {"choices", json::array({
                    {
                        {"text", response_text},
                        {"index", 0},
                        {"logprobs", nullptr},
                        {"finish_reason", openai_compat::finish_reason(meta_info.stop_reason)}
                    }
                })},
                {"usage", {
                    {"prompt_tokens", meta_info.prompt_tokens},
                    {"completion_tokens", meta_info.generated_tokens},
                    {"total_tokens", meta_info.prompt_tokens + meta_info.generated_tokens}
                }}
            };
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Request cancelled; clearing its context");
                slot.engine->clear_context();
            }
            send_response(response);
        }
    }
    catch (const std::exception& e) {
        const json error_response = exception_error("handle_openai_completion", e);
        send_error(stream_state, openai_compat::StreamWire::Sse, error_response["error"]["message"].get<std::string>(),
                   error_response, send_response, openai_stream_callback);
    }
}

// ------------------------------------------------------------------ the Images API
// specs/server-api/spec.md: SERVER-IMAGES-*. The engine is src/open_diffusion.

///@brief Resolve an image request's model before anything is unloaded
///@param request the request
///@param tag the resolved tag, on success
///@return an empty json, or the 400 to send
json RestHandler::resolve_image_model(const json& request, std::string* tag) {
    std::string want = this->image_model_tag;
    if (request.is_object() && request.contains("model") && !request["model"].is_null()) {
        if (!request["model"].is_string())
            return openai_compat::invalid_param("model", "model must be a string.");
        want = request["model"].get<std::string>();
        // an explicit "" is not a request for the default (SERVER-MODEL-IDENTITY)
        if (want.empty() || want == "model-faker")
            return openai_compat::model_error(ModelLoad::Unknown, want);
    }
    std::string resolved = this->supported_models.cut_tag(want);
    if (!this->supported_models.is_model_supported(resolved))
        return openai_compat::model_error(ModelLoad::Unknown, want);
    resolved = this->supported_models.rectify_model_tag(resolved);
    // get_model_info's llama3.2:1b fallback cannot apply: the tag is in the list
    auto [info_tag, info] = this->supported_models.get_model_info(resolved);
    if (!info.value("image", false)) return openai_compat::not_image_model_error(want);
    *tag = info_tag;
    return json();
}

///@brief Take the image engine off the NPU before a chat model loads (swap mode)
void RestHandler::release_image_engine_for_chat() {
    if (this->image_engine && !this->image_resident) {
        header_print("OFLM", "swapping the image engine ('" + this->image_engine_tag + "') off the NPU "
                             "for the chat model (--imagegen 1 keeps both)");
        unload_image_engine();
    }
}

void RestHandler::unload_image_engine() {
    this->image_engine.reset();
    this->image_tokenizer.reset();
    this->image_engine_tag.clear();
}

///@brief Load the image engine for a tag unless it is loaded
///@param tag a resolved image model tag
///@return empty on success, else why it failed
std::string RestHandler::ensure_image_engine_loaded(const std::string& tag) {
    namespace fs = std::filesystem;
    if (std::string why; !open_diffusion::available(&why)) return why;
    if (this->image_engine && this->image_engine_tag == tag) return {};
    if (this->image_engine) {
        header_print("OFLM", "request asked for image model '" + tag + "' while '" + this->image_engine_tag +
                             "' is loaded -- switching");
        unload_image_engine();
    }
    if (!this->image_resident) {
        // Every slot's tag stays: a chat request naming it (or naming nothing)
        // reloads that slot -- only the engines leave the NPU, all of them.
        for (auto& [name, chat_slot] : chat_slots) {
            if (!chat_slot.engine)
                continue;
            header_print("OFLM", "swapping chat role '" + name + "' ('" + slot_loaded_tag(chat_slot) + "') off the NPU "
                                 "for the image engine (--imagegen 1 keeps both)");
            chat_slot.engine.reset();
        }
    }
    switch (this->downloader.is_model_downloaded(tag)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Missing:
        case ModelDownloader::ModelStatus::Outdated:
            header_print("OFLM", "Model not present or outdated -- pulling '" + tag + "'");
            if (!this->downloader.pull_model(tag, this->modelscope))
                return "failed to pull '" + tag + "'; run `oflm pull " + tag + "`";
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            return "'" + tag + "' is not compatible with this version of OpenFlowLM";
    }
    const std::string model_dir = this->supported_models.get_model_path(tag);
    std::string how;
    std::string kernels = open_diffusion::find_kernels(
        model_dir, utils::getenv_oflm("OFLM_DIFFUSION_KERNELS_DIR"), utils::xclbin_roots(), &how);
    if (kernels.empty())
        return "no kernel set for " + tag + ": looked for open_kernels beside the model and under every "
               "xclbins root; set OFLM_DIFFUSION_KERNELS_DIR";
    // Tokenizer's constructor exits the process on a missing file: check first
    if (!fs::is_regular_file(fs::path(model_dir) / "tokenizer.json"))
        return (fs::path(model_dir) / "tokenizer.json").string() + " is missing; run `oflm pull " + tag +
               " --force`";
    header_print("OFLM", "Loading image model '" + tag + "' (kernels " + how + ": " + kernels + ")");
    const auto t0 = std::chrono::steady_clock::now();
    try {
        this->image_tokenizer = std::make_unique<Tokenizer>(model_dir);
        this->image_engine = std::make_unique<open_diffusion::Engine>(model_dir, kernels, &this->npu_device_inst);
        if (this->image_resident) {
            // resident means every configuration's activations are held from the start, so a
            // server that cannot hold them says so now rather than on some later request
            for (int s : this->image_engine->sizes()) this->image_engine->select(s);
            for (int s : this->image_engine->edit_sizes()) this->image_engine->select(s, 0, true);
        }
    }
    catch (const std::exception& e) {
        unload_image_engine();
        return std::string("failed to load '") + tag + "': " + e.what();
    }
    this->image_engine_tag = tag;
    char line[96];
    std::snprintf(line, sizeof line, "Image model loaded in %.1f s",
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    header_print("OFLM", std::string(line));
    return {};
}

///@brief Handle the openai images generations request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_images_generations(const json& request,
                                                   std::function<void(const json&)> send_response,
                                                   StreamResponseCallback send_streaming_response,
                                                   std::shared_ptr<CancellationToken> cancellation_token) {
    bool engine_used = false;
    try {
        // Everything is checked before the NPU is touched: a refused request unloads nothing.
        std::string tag;
        if (json err = resolve_image_model(request, &tag); !err.is_null()) {
            send_response(err);
            return;
        }
        auto [info_tag, info] = this->supported_models.get_model_info(tag);
        std::vector<int> sizes = info.value("image_sizes", std::vector<int>{});
        std::sort(sizes.begin(), sizes.end());
        if (sizes.empty()) {
            send_response(json{{"error", {{"message", "'" + tag + "' lists no image sizes in the model list"},
                                          {"type", "server_error"}, {"param", "model"}, {"code", 500}}}});
            return;
        }
        // "auto" is the largest size the model has (1024x1024 for klein)
        openai_compat::ImagesRequest ir;
        if (json err = openai_compat::images_request(request, sizes, sizes.back(), ir); !err.is_null()) {
            send_response(err);
            return;
        }
        if (std::string why; !open_diffusion::available(&why)) {
            send_response(json{{"error", {{"message", why}, {"type", "not_implemented_error"},
                                          {"param", nullptr}, {"code", 501}}}});
            return;
        }
        if (std::string why = ensure_image_engine_loaded(tag); !why.empty()) {
            header_print("ERROR", why);
            send_response(json{{"error", {{"message", why}, {"type", "server_error"}, {"param", "model"},
                                          {"code", "model_load_failed"}}}});
            return;
        }
        if (!ir.ignored.empty()) {
            std::string names;
            for (const auto& f : ir.ignored) names += (names.empty() ? "" : ", ") + f;
            header_print("OFLM", "ignoring " + names + ": '" + tag + "' is guidance-distilled (no CFG)");
        }
        uint64_t seed = ir.seed;
        if (!ir.seeded) {
            std::random_device rd;
            seed = (static_cast<uint64_t>(rd()) << 32) | rd();
        }
        open_diffusion::Engine& eng = *this->image_engine;
        engine_used = true;
        eng.select(ir.size, ir.steps);
        const std::vector<int64_t> ids =
            open_diffusion::prompt_ids(*this->image_tokenizer, eng.prompt_template(), ir.prompt, eng.max_tokens());
        json data = json::array();
        for (int k = 0; k < ir.n; ++k) {
            if (cancellation_token && cancellation_token->cancelled()) {
                header_print("OFLM", "client gone -- stopping after " + std::to_string(k) + " of " +
                                     std::to_string(ir.n) + " images");
                break;
            }
            const uint64_t seed_k = seed + static_cast<uint64_t>(k);
            eng.set_tokens(ids);
            eng.set_noise(eng.seeded_noise(seed_k));
            open_diffusion::Timing t = eng.run();
            std::vector<uint8_t> bytes = eng.encode(ir.output_format, ir.jpeg_quality);
            char line[160];
            std::snprintf(line, sizeof line, "Image %d/%d: %dx%d, %d steps, seed %llu, %.1f s on the NPU",
                          k + 1, ir.n, ir.size, ir.size, eng.steps(),
                          static_cast<unsigned long long>(seed_k), t.total_s);
            header_print("OFLM", std::string(line));
            data.push_back(json{{"b64_json", base64::encode_into<std::string>(bytes.begin(), bytes.end())},
                                {"seed", seed_k}});
        }
        const std::string size = std::to_string(ir.size) + "x" + std::to_string(ir.size);
        send_response(json{{"created", static_cast<long long>(std::time(nullptr))},
                           {"data", data},
                           {"model", tag},
                           {"output_format", ir.output_format},
                           {"size", size}});
    }
    catch (const std::exception& e) {
        if (engine_used) {
            // a failed run can leave its context unusable: the next request loads a fresh one
            header_print("OFLM", "unloading the image engine after a failed request");
            unload_image_engine();
        }
        json error_response = {
            {"error", {
                {"message", e.what()},
                {"type", "server_error"},
                {"code", 500}
            }}
        };
        send_response(error_response);
    }
}

///@brief Handle the openai images edits request: one reference image, edited as the prompt says
///       (klein's reference-token edit; specs/open-diffusion/plans/edits.md). A mask (inpainting)
///       or a second image is refused, naming it as not implemented.
///@param fields the form's text fields
///@param uploads the form's file parts
///@param cancellation_token stops an n > 1 request after the current image
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_images_edits(const json& fields, const std::vector<ImageUpload>& uploads,
                                             std::shared_ptr<CancellationToken> cancellation_token,
                                             std::function<void(const json&)> send_response,
                                             StreamResponseCallback send_streaming_response) {
    // an edit's reference, well under the 256 MB body limit (a 64 MP PNG fits)
    constexpr size_t kMaxReferenceBytes = 32u << 20;
    bool engine_used = false;
    try {
        size_t images = 0, masks = 0;
        const ImageUpload* ref = nullptr;
        for (const auto& u : uploads) {
            const bool is_mask = u.field == "mask";
            if (u.bytes == 0)
                return send_response(openai_compat::invalid_param(u.field, u.field + " is an empty file."));
            if (is_mask && ++masks > 1)
                return send_response(openai_compat::invalid_param("mask", "at most one mask may be sent."));
            if (!is_mask && ++images == 1) ref = &u;
        }
        if (images == 0)
            return send_response(json{{"error", {
                {"message", "image is required: one or more image files (image or image[])."},
                {"type", "invalid_request_error"}, {"param", "image"}, {"code", "missing_required_parameter"}}}});
        if (images > 16)
            return send_response(openai_compat::invalid_param("image", "at most 16 images may be sent."));
        if (masks)
            return send_response(openai_compat::invalid_param(
                "mask", "mask (inpainting) is not implemented: edits take one reference image and a prompt.",
                "not_implemented"));
        if (images > 1)
            return send_response(openai_compat::invalid_param(
                "image", "editing from " + std::to_string(images) + " reference images is not implemented: "
                         "send one image.", "not_implemented"));
        if (ref->bytes > kMaxReferenceBytes)
            return send_response(openai_compat::invalid_param(
                "image", "the image is " + std::to_string(ref->bytes >> 20) + " MB; at most " +
                         std::to_string(kMaxReferenceBytes >> 20) + " MB."));

        std::string tag;
        if (json err = resolve_image_model(fields, &tag); !err.is_null()) return send_response(err);
        auto [info_tag, info] = this->supported_models.get_model_info(tag);
        std::vector<int> sizes = info.value("image_edit_sizes", std::vector<int>{});
        std::sort(sizes.begin(), sizes.end());
        if (sizes.empty())
            return send_response(openai_compat::invalid_param(
                "model", "'" + tag + "' has no edit configurations; image edits are not implemented for it.",
                "not_implemented"));
        // "auto" (OpenAI's edit default) follows the reference: the largest size not above its
        // shorter side
        const auto* data = reinterpret_cast<const uint8_t*>(ref->data.data());
        int w = 0, h = 0;
        int auto_size = open_diffusion::reference_dims(data, ref->data.size(), &w, &h)
                            ? open_diffusion::default_edit_size(w, h, sizes) : sizes.front();
        openai_compat::ImagesRequest ir;
        if (json err = openai_compat::images_request(fields, sizes, auto_size, ir); !err.is_null())
            return send_response(err);
        open_diffusion::Reference prepared;
        try {
            prepared = open_diffusion::prepare_reference(data, ref->data.size(), ir.size);
        }
        catch (const open_diffusion::ReferenceError& e) {
            return send_response(openai_compat::invalid_param("image", e.what()));
        }
        if (std::string why; !open_diffusion::available(&why))
            return send_response(json{{"error", {{"message", why}, {"type", "not_implemented_error"},
                                                 {"param", nullptr}, {"code", 501}}}});
        if (std::string why = ensure_image_engine_loaded(tag); !why.empty()) {
            header_print("ERROR", why);
            return send_response(json{{"error", {{"message", why}, {"type", "server_error"}, {"param", "model"},
                                                 {"code", "model_load_failed"}}}});
        }
        if (!ir.ignored.empty()) {
            std::string names;
            for (const auto& f : ir.ignored) names += (names.empty() ? "" : ", ") + f;
            header_print("OFLM", "ignoring " + names + ": '" + tag + "' is guidance-distilled (no CFG)");
        }
        header_print("OFLM", prepared.describe());
        uint64_t seed = ir.seed;
        if (!ir.seeded) {
            std::random_device rd;
            seed = (static_cast<uint64_t>(rd()) << 32) | rd();
        }
        open_diffusion::Engine& eng = *this->image_engine;
        engine_used = true;
        eng.select(ir.size, ir.steps, true);
        const std::vector<int64_t> ids =
            open_diffusion::prompt_ids(*this->image_tokenizer, eng.prompt_template(), ir.prompt, eng.max_tokens());
        eng.set_reference(prepared.rgb);
        json out = json::array();
        for (int k = 0; k < ir.n; ++k) {
            if (cancellation_token && cancellation_token->cancelled()) {
                header_print("OFLM", "client gone -- stopping after " + std::to_string(k) + " of " +
                                     std::to_string(ir.n) + " images");
                break;
            }
            const uint64_t seed_k = seed + static_cast<uint64_t>(k);
            eng.set_tokens(ids);
            eng.set_noise(eng.seeded_noise(seed_k));
            open_diffusion::Timing t = eng.run();
            std::vector<uint8_t> bytes = eng.encode(ir.output_format, ir.jpeg_quality);
            char line[160];
            std::snprintf(line, sizeof line, "Edit %d/%d: %dx%d, %d steps, seed %llu, %.1f s on the NPU",
                          k + 1, ir.n, ir.size, ir.size, eng.steps(),
                          static_cast<unsigned long long>(seed_k), t.total_s);
            header_print("OFLM", std::string(line));
            out.push_back(json{{"b64_json", base64::encode_into<std::string>(bytes.begin(), bytes.end())},
                               {"seed", seed_k}});
        }
        const std::string size = std::to_string(ir.size) + "x" + std::to_string(ir.size);
        send_response(json{{"created", static_cast<long long>(std::time(nullptr))},
                           {"data", out},
                           {"model", tag},
                           {"output_format", ir.output_format},
                           {"size", size}});
    }
    catch (const std::exception& e) {
        if (engine_used) {
            // a failed run can leave its context unusable: the next request loads a fresh one
            header_print("OFLM", "unloading the image engine after a failed request");
            unload_image_engine();
        }
        send_response(json{{"error", {{"message", e.what()}, {"type", "server_error"}, {"code", 500}}}});
    }
}
