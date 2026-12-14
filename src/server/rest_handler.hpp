/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file rest_handler.hpp
 * \brief RestHandler class and related declarations
 * \author OpenFlowLM Team
 * \date 2025-06-24
 *  \version 0.9.24
 */
#pragma once

#include "AutoModel/all_models.hpp"
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
#include "whisper/modeling_whisper.hpp"
#include "AutoEmbeddingModel/all_embedding_model.hpp"
#endif
#include "model_list.hpp"
#include "program_args.hpp"


#include "model_downloader.hpp"
#include <nlohmann/json.hpp>
#include <string>
#include <map>
#include <memory>
#include <functional>
#include <mutex>
#include "prompt_cache.hpp"

using json = nlohmann::ordered_json;

// Forward declaration
struct CancellationToken;
class Tokenizer;
namespace open_diffusion { class Engine; }

///@brief One file part of a /v1/images/edits form (`image`, `image[]` or `mask`)
struct ImageUpload {
    std::string field;
    std::string filename;
    std::string content_type;
    size_t bytes = 0;
    std::string data;            // the file's bytes (an edit's reference is decoded from them)
};

///@brief Stream callback type for sending streaming responses
using StreamResponseCallback = std::function<void(const json&, bool)>; // data, is_final

#include "server/openai_compat.hpp"
class RestHandler {
public:
    RestHandler(model_list& models, ModelDownloader& downloader, program_args_t& args);
    ~RestHandler();

    void handle_show(const json& request,
        std::function<void(const json&)> send_response,
        StreamResponseCallback send_streaming_response);

    void handle_generate(const json& request, 
                        std::function<void(const json&)> send_response,
                        StreamResponseCallback send_streaming_response,
                        std::shared_ptr<CancellationToken> cancellation_token = nullptr);

    void handle_chat(const json& request,
                    std::function<void(const json&)> send_response, 
                    StreamResponseCallback send_streaming_response,
                    std::shared_ptr<CancellationToken> cancellation_token = nullptr);
    

    void handle_embeddings(const json& request,
                          std::function<void(const json&)> send_response,
                          StreamResponseCallback send_streaming_response);
    

    void handle_models(const json& request,
                      std::function<void(const json&)> send_response,
                      StreamResponseCallback send_streaming_response);
    
    void handle_models_openai(const json& request,
                            std::function<void(const json&)> send_response,
                            StreamResponseCallback send_streaming_response);

    void handle_ps(const json& request,
                    std::function<void(const json&)> send_response,
                    StreamResponseCallback send_streaming_response);
    
    void handle_version(const json& request,
                       std::function<void(const json&)> send_response,
                       StreamResponseCallback send_streaming_response);
    
    // Placeholder handlers for unimplemented endpoints
    void handle_pull(const json& request,
                    std::function<void(const json&)> send_response,
                    StreamResponseCallback send_streaming_response);
    
    void handle_push(const json& request,
                    std::function<void(const json&)> send_response,
                    StreamResponseCallback send_streaming_response);
    
    void handle_delete(const json& request,
                      std::function<void(const json&)> send_response,
                      StreamResponseCallback send_streaming_response);
    
    void handle_copy(const json& request,
                    std::function<void(const json&)> send_response,
                    StreamResponseCallback send_streaming_response);
    
    void handle_create(const json& request,
                      std::function<void(const json&)> send_response,
                      StreamResponseCallback send_streaming_response);

    void handle_openai_chat_completion(const json& request,
                                      std::function<void(const json&)> send_response,
                                      StreamResponseCallback send_streaming_response,
                                      std::shared_ptr<CancellationToken> cancellation_token = nullptr);
    void handle_openai_audio_transcriptions(const json& request,
                                      std::function<void(const json&)> send_response,
                                      StreamResponseCallback send_streaming_response,
                                      std::shared_ptr<CancellationToken> cancellation_token = nullptr);
    void handle_openai_completion(const json& request,
        std::function<void(const json&)> send_response,
        StreamResponseCallback send_streaming_response,
        std::shared_ptr<CancellationToken> cancellation_token = nullptr);
    // specs/server-api: SERVER-IMAGES-*
    void handle_openai_images_generations(const json& request,
        std::function<void(const json&)> send_response,
        StreamResponseCallback send_streaming_response,
        std::shared_ptr<CancellationToken> cancellation_token = nullptr);
    /// \param fields the form's text fields (openai_compat::images_form_json)
    /// \param uploads its file parts
    void handle_openai_images_edits(const json& fields, const std::vector<ImageUpload>& uploads,
                                    std::shared_ptr<CancellationToken> cancellation_token,
        std::function<void(const json&)> send_response,
        StreamResponseCallback send_streaming_response);

private:
    /// One resident chat engine under a name a request can address. A slot
    /// carries exactly the state that used to be the handler's one engine:
    /// the engine itself, the tag it is loaded for, its prompt cache, the
    /// prefill chunk length resolved for that model, and the model the cache
    /// was last primed for. "primary" is the positional serve model and the
    /// slot every request that names no role lands on, so a server with no
    /// --role behaves exactly as it did with one engine.
    struct ChatSlot {
        std::string name;
        std::string startup_tag;
        std::unique_ptr<AutoModel> engine;
        std::string current_tag;
        mutable std::mutex tag_mutex;
        PromptCache prompt_cache;
        int prefill_chunk_len = -1;
        std::string last_model = "model-faker";
    };
    using ModelLoad = openai_compat::ModelLoad;
    /// \param model_field_present the request carried a "model" key. Without it an
    ///        omitted field and an explicit "" are the same string -- see
    ///        openai_compat::preflight().
    ModelLoad ensure_model_loaded(ChatSlot& slot, const std::string& model_tag, bool model_field_present = false);
    /// The slot a request's model field addresses: a role name ("voice",
    /// "decision", "primary") selects that slot, a model tag selects the slot
    /// serving it (its startup or currently loaded tag), anything else --
    /// including no model field -- the primary slot.
    ChatSlot& resolve_chat_slot(const std::string& model_field);
    ChatSlot* slot_by_name(const std::string& name);
    /// The tag a role-named or model-less request should ensure-load: the
    /// slot's loaded tag, or its startup tag when nothing is loaded (after an
    /// image swap the tag is cleared but the startup model is the intent).
    std::string slot_model_tag(ChatSlot& slot);
    /// The model tag for a request routed to `slot`: the request's own model
    /// field when it names a model, the slot's tag when it names the role or
    /// no model at all.
    std::string slot_request_model(ChatSlot& slot, const json& request);
    void set_slot_tag(ChatSlot& slot, const std::string& tag);
    std::string slot_loaded_tag(const ChatSlot& slot) const;
    void ensure_asr_model_loaded(const std::string& model_tag);
    void ensure_embed_model_loaded(const std::string& model_tag);
    /// A slot's current_tag is written by ensure_model_loaded() on the
    /// NPU-queued routes and read by GET /api/ps, which is not queued.
    /// set_slot_tag()/slot_loaded_tag() are the only way either side touches
    /// it across threads (#135).
    /// The tag an image request names (or --imagemodel's, when it names none), resolved
    /// and checked BEFORE anything is unloaded. Empty json and *tag set, or the 400.
    json resolve_image_model(const json& request, std::string* tag);
    /// Load the image engine for `tag` unless it is loaded. Without --imagegen 1 this swaps
    /// the chat model off the NPU first (SERVER-IMAGES-RESIDENCY). Empty on success,
    /// else why it failed.
    std::string ensure_image_engine_loaded(const std::string& tag);
    /// Take the image engine off the NPU before a chat model loads, unless it is resident.
    void release_image_engine_for_chat();
    void unload_image_engine();
    void configure_chat_engine_parameters(ChatSlot& slot, const json& options, const json& request);
    json build_nstream_response(ChatSlot& slot, std::string response_text,
                                stop_reason_t stop_reason = EOT_DETECTED);

    // The resident chat engines by role name; "primary" always exists.
    std::map<std::string, ChatSlot> chat_slots;
    // The open diffusion engine and its prompt tokenizer.
    std::unique_ptr<open_diffusion::Engine> image_engine;
    std::unique_ptr<Tokenizer> image_tokenizer;
    std::string image_engine_tag;       // what image_engine was loaded for
    bool image_resident;                // --imagegen 1: loaded at startup, never swapped out
    std::string image_model_tag;        // --imagemodel: the model a request naming none gets
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
    std::unique_ptr<Whisper> whisper_engine;
    std::unique_ptr<AutoEmbeddingModel> auto_embedding_engine;
#endif
    oflm_rt::device npu_device_inst;
    model_list& supported_models;
    ModelDownloader& downloader;
    std::string default_model_tag;
    bool modelscope;
    bool asr;
    std::string asr_model_tag;
    bool embed;
    // Which embedding model --embed loads, from --embeddingmodel.
    // Empty means embed-gemma:300m, so an existing command line keeps
    // its behaviour exactly.
    std::string embedding_model_tag;
    // The command line's --prefill-chunk-len, or -1 when it was not given.
    // The value in effect for the model being served is resolved per model
    // from the settings, not from here: a request may name a model other
    // than the one on the command line, and that model has its own.
    int prefill_chunk_len;
    int generate_context_id;
    int chat_context_id;
    // The command line's --ctx-len, or -1 when it was not given. Same
    // per-model resolution as prefill_chunk_len.
    int ctx_length;
    int img_pre_resize;
    std::string last_question;
    bool preemption;
    // The command line, kept so the settings can be resolved again for
    // whichever model a request asks for.
    program_args_t args;
};