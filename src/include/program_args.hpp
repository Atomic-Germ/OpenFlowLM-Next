/// \file options.hpp
/// \brief options file for the OpenFlowLM project
/// \author OpenFlowLM Team
/// \date 2026-02-24
/// \version 0.9.26
/// \note This file contains a struct for passing all user arguments from command line
/// \note This is to avoid keep add arguments to runner and serve
#pragma once

#include <string>
#include <vector>

struct program_args_t {
    // common commands
    std::string command = "version";
    std::string model_tag = "model-faker";
    std::string power_mode = "performance";
    bool preemption = false;
    bool asr = false;
    bool embed = false;
    // Which embedding model --embed loads. Empty means the historical
    // default, embed-gemma:300m, so an existing command line is
    // unchanged. See all_embedding_model.hpp for the registry.
    std::string embedding_model = "";
    // Resident chat roles for serve: each "name=model_tag" loads one more
    // chat engine beside the primary (the positional model), addressable by
    // name in a request's model field -- e.g. --role voice=<tag> serves the
    // second voice a companion client keeps beside its main model, without
    // the two evicting each other on every switch.
    std::vector<std::string> chat_roles = {};
    // Which Whisper model --asr loads. Empty means whisper-v3:turbo, the
    // only one the registry has always carried.
    std::string asr_model = "";
    bool json_output = false;
    int ctx_length = -1; // let model decide
    bool fit = false;   // pick ctx_length from currently free RAM + the kernel set's geometry
    int prefill_chunk_len = -1; // let model decide
    std::string prefill_mode = ""; // fast | lean | bfp16; empty leaves OFLM_OPEN_PREFILL_MODE as it is
    std::string prefill_precision = ""; // paired | weight_high | single; empty leaves OFLM_OPEN_PREFILL_PRECISION as it is
    bool speculative = false;     // use the model's draft (Uno) pass; false leaves OFLM_SPECULATIVE as it is

    // handling input file
    std::string input_file_name = "";
    int iterations = 2;

    // for bench-embed: the largest batch the sweep reaches. The sweep doubles
    // 1, 2, 4 ... max_batch, so this picks the number of stages as well as the
    // last one -- one run gives a curve, not a point.
    int max_batch = 128;
    // Which task prompt bench-embed applies, by its REST name (see
    // openai_compat::task_names()). Empty means "query", which is what
    // /v1/embeddings resolves to for a model that declares no prompts.
    std::string prompt_name = "";

    // specific commands
    int img_pre_resize = 3;

    // for image command: `oflm image <tag> "<prompt>"`
    std::string image_prompt = "";
    std::string image_out = "";       // empty: oflm-<seed>.png in the current directory
    int image_size = 1024;
    bool image_size_given = false;    // --size was on the command line (an edit's default follows the reference)
    std::string image_seed = "";      // empty: a random 64-bit seed, printed
    int image_steps = 0;              // --steps: 0 = the bundle's own count (1..50 otherwise)
    std::string image_ref = "";       // --image: edit this reference image (.png or .jpg)

    // for serve command's image endpoints (/v1/images/*)
    bool image_resident = false;      // --imagegen 1: load the image engine at startup and keep it
    std::string image_model = "";     // --imagemodel; empty means flux2-klein:4b

    // for list command
    std::string list_filter = "all";

    // for pull command
    bool force_redownload = false;
    
    // for download related command
    bool modelscope = false;

    // for serve command
    std::string host = "127.0.0.1";
    size_t max_socket_connections = 10;
    size_t max_npu_queue = 10;
    int port = -1; // default port
    bool cors = false;
    bool sub_process_mode = false;
    
    // Config command fields
    std::string config_key;
    std::string config_value;
    std::string config_model;
    bool config_accept_shipped = false;
    bool config_keep_all = false;
    
    program_args_t() {}
};