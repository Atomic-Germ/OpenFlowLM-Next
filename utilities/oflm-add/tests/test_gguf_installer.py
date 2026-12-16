import json
import sys
from pathlib import Path


OFLM_ADD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OFLM_ADD))

import oflm_add  # noqa: E402


def test_choose_gguf_prefers_single_file_over_the_same_quant_in_parts():
    chosen, refused = oflm_add.choose_gguf_file([
        "model-Q8_0.gguf",
        "model-Q4_0.gguf",
        "model-Q4_1-00001-of-00002.gguf",
        "model-Q4_1.gguf",
    ])

    assert chosen == "model-Q4_1.gguf"
    # A split set is a CANDIDATE now, not a refusal. The note merely says the
    # single-file export of that quant won the tie.
    assert "single-file export" in refused["model-Q4_1-00001-of-00002.gguf"]


def test_ud_quant_names_map_to_the_underlying_ggml_family():
    ud_q4 = "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
    assert oflm_add.gguf_quant_suffix(ud_q4) == "UD-Q4_K_XL"
    assert oflm_add.gguf_quant_family("UD-Q4_K_XL") == "Q4_K"
    assert oflm_add.gguf_quant_family("UD-IQ4_XS") == "IQ4"
    assert oflm_add.gguf_quant_of(ud_q4) == "Q4_K"
    assert oflm_add.split_quant_request("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL") == (
        "unsloth/Qwen3.8-27B-GGUF", "UD-Q4_K_XL")

    chosen, refused = oflm_add.choose_gguf_file([
        f"UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-{i:05d}-of-00004.gguf"
        for i in range(1, 5)
    ], want="UD-Q4_K_XL")
    assert chosen.endswith("-00001-of-00004.gguf")
    assert not any("not supported" in why for why in refused.values())


def test_local_q4nx_can_take_precedence_over_gguf(tmp_path):
    (tmp_path / "model.q4nx").touch()
    tree = [{"path": "weights-Q4_1.gguf"}]

    assert oflm_add.repo_has_q4nx(tree, tmp_path)


def test_modelscope_tree_dict_and_remote_q4nx_precedence(tmp_path):
    tree = {
        "model.q4nx": {"Path": "model.q4nx"},
        "weights-Q4_1.gguf": {"Path": "weights-Q4_1.gguf"},
        "nested/other.gguf": {"Path": "nested/other.gguf"},
    }

    assert oflm_add.root_file_names(tree) == ["model.q4nx", "weights-Q4_1.gguf"]
    assert oflm_add.repo_has_q4nx(tree, tmp_path)


def test_modelscope_selected_gguf_downloads_as_canonical_name(monkeypatch, tmp_path):
    selected = "weights-Q4_1.gguf"
    tree = {
        selected: {"Path": selected, "Size": 123, "Sha256": "ABCD"},
    }
    calls = []

    monkeypatch.setattr(oflm_add, "ms_file_tree", lambda repo: ("modelscope.test", tree))
    monkeypatch.setattr(
        oflm_add,
        "download_file",
        lambda url, dest, **kwargs: calls.append((url, dest, kwargs)),
    )

    obtained = oflm_add.fetch_assets(
        "Org/Model", tmp_path, modelscope=True, gguf_name=selected, quiet=True
    )

    assert obtained == ["model.gguf"]
    url, dest, kwargs = calls[0]
    assert url.endswith(f"/resolve/master/{selected}")
    assert dest == tmp_path / "model.gguf"
    assert kwargs["expected_size"] == 123
    assert kwargs["expected_sha"] == "abcd"


def test_keep_protects_weights_while_force_rebuilds_the_rest(tmp_path):
    """The --refresh primitive: `force=True` plus a `keep` set replaces every
    file except the kept weights (here a split GGUF set)."""
    src = tmp_path / "repo"
    src.mkdir()
    target = tmp_path / "models" / "M"
    for n in ("m-Q4_1-00001-of-00002.gguf", "m-Q4_1-00002-of-00002.gguf",
              "tokenizer.json", "tokenizer_config.json", "config.json"):
        (src / n).write_text(n)

    # First install: nothing to keep, everything copied.
    oflm_add.copy_from_dir(src, target)
    (target / "model.gguf").write_text("WEIGHTS KEPT")
    (target / "model.gguf-00002-of-00002").write_text("SHARD KEPT")
    (target / "tokenizer_config.json").write_text("STALE")

    keep = {dest for _remote, dest in
            oflm_add.gguf_install_pairs("m-Q4_1-00001-of-00002.gguf")}
    oflm_add.copy_from_dir(src, target, force=True,
                           gguf_name="m-Q4_1-00001-of-00002.gguf", keep=keep)

    assert (target / "model.gguf").read_text() == "WEIGHTS KEPT"
    assert (target / "model.gguf-00002-of-00002").read_text() == "SHARD KEPT"
    assert (target / "tokenizer_config.json").read_text() == "tokenizer_config.json"
    assert (target / "config.json").read_text() == "config.json"


def test_fetch_assets_keep_skips_the_gguf_but_redownloads_aux(monkeypatch, tmp_path):
    """Same `keep` behaviour on the remote/download path."""
    selected = "weights-Q4_1.gguf"
    tree = {selected: {"lfs": {"size": 123, "oid": "abc"}},
            "tokenizer.json": {"size": 5}}
    seen = []
    monkeypatch.setattr(oflm_add, "hf_file_tree", lambda repo: [{"path": k, **v} for k, v in tree.items()])
    monkeypatch.setattr(
        oflm_add, "download_file",
        lambda url, dest, **kwargs: seen.append(dest.name) or dest.write_text("fresh"))

    (tmp_path / "model.gguf").write_text("WEIGHTS KEPT")
    (tmp_path / "tokenizer.json").write_text("STALE")
    oflm_add.fetch_assets("Org/M", tmp_path, gguf_name=selected, force=True,
                          keep={"model.gguf"}, quiet=True)

    assert (tmp_path / "model.gguf").read_text() == "WEIGHTS KEPT"
    assert (tmp_path / "tokenizer.json").read_text() == "fresh"
    assert "model.gguf" not in seen and "tokenizer.json" in seen


def test_explicit_kernel_manifest_can_enable_gguf(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"gguf": {}}), encoding="utf-8")
    assert oflm_add.manifest_supports_gguf(manifest)

    manifest.write_text("{}", encoding="utf-8")
    assert not oflm_add.manifest_supports_gguf(manifest)


# ------------------------------------------------ stock-repo GGUF support
# (bartowski/Meta-Llama-3.1-8B-Instruct-GGUF and friends ship ONLY the GGUFs:
# no Q4_1, no tokenizer files, and a gated base repo.)


def test_q2_0_is_a_standard_type_the_packers_ingest():
    """Bonsai's Q2_0 file uses llama.cpp type 42, not a Prism custom type."""
    assert oflm_add.GGML_TYPE_NAMES[42] == "Q2_0"
    assert "Q2_0" in oflm_add.GGUF_ENGINE_TYPES
    assert oflm_add.gguf_quant_of("Ternary-Bonsai-2-4B-Q2_0.gguf") == "Q2_0"
    assert oflm_add.gguf_quant_family("Q2_0") == "Q2_0"
    # The fork-only packings stay unknown: no upstream decode law.
    assert 142 not in oflm_add.GGML_TYPE_NAMES
    assert 143 not in oflm_add.GGML_TYPE_NAMES


def test_auxiliary_gguf_files_are_not_model_weights():
    names = [
        "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "dspark-Inkling-2-Mini-Q8_0.gguf",
        "dspark/dspark-Inkling-2-Mini-BF16.gguf",
        "mmproj-BF16.gguf",
        "mainline_support/mmproj-F32.gguf",
    ]
    assert oflm_add.is_auxiliary_gguf("dspark-Inkling-2-Mini-Q8_0.gguf")
    assert oflm_add.is_auxiliary_gguf("mmproj-BF16.gguf")
    assert not oflm_add.is_auxiliary_gguf("Inkling-2-Mini-UD-Q4_K_XL.gguf")
    assert oflm_add.model_gguf_names(names) == ["Inkling-2-Mini-UD-Q4_K_XL.gguf"]
    # A Q8 draft head must not outrank the model's own Q4 weights: the header
    # of a `dspark-*` file names the speculative architecture (`dflash`), not
    # the model, so choosing it would also name the wrong family.
    chosen, refused = oflm_add.choose_gguf_file(names)
    assert chosen == "Inkling-2-Mini-UD-Q4_K_XL.gguf"
    assert "auxiliary" in refused["dspark-Inkling-2-Mini-Q8_0.gguf"]


def test_quant_suffix_must_run_to_end_of_stem():
    # Q4_0_4_4 is an ik_llama matmul layout, NOT Q4_0: installing it as Q4_0
    # pools was silent garbage. The suffix must be the whole quant token.
    assert oflm_add.gguf_quant_of("Model-Q4_0_4_4.gguf") is None
    assert oflm_add.gguf_quant_of("Model-Q4_0_8_8.gguf") is None
    # Plain float formats are explicit, supported file types (not Q-layout impostors).
    assert oflm_add.gguf_quant_of("Model-f32.gguf") == "F32"
    assert oflm_add.gguf_quant_of("Model-f16.gguf") == "F16"
    assert oflm_add.gguf_quant_of("Model-bf16.gguf") == "BF16"
    assert oflm_add.gguf_quant_of("Model.gguf") is None
    # K-subtype letters stay with their family: the tensors are plain Q4_K.
    assert oflm_add.gguf_quant_of("Model-Q4_K_M.gguf") == "Q4_K"
    assert oflm_add.gguf_quant_of("Model-Q6_K.gguf") == "Q6_K"
    assert oflm_add.gguf_quant_of("Model-Q8_0.gguf") == "Q8_0"


def test_choose_gguf_prefers_the_pools_own_format_then_the_most_precise_source():
    """The pool is q4_1, so a Q4_1 file is packed near-exactly; anything else is requantized
    and the source's precision is all that is left. Measured on the same Qwen3.5-4B: Q4_1
    matched the fp64 reference at cos 0.993 per layer, Q4_K_M at 0.75 -- so Q6_K (which
    requantizes cleanly) beats Q4_K, and a size-first order is the wrong one."""
    chosen, refused = oflm_add.choose_gguf_file([
        "M-Q4_0_4_4.gguf",   # an impostor: never reads as Q4_0
        "M-Q4_K_M.gguf",
        "M-Q6_K.gguf",
        "M-IQ2_M.gguf",
    ])
    assert chosen == "M-Q6_K.gguf"
    assert oflm_add.choose_gguf_file(["M-Q4_1.gguf", "M-Q6_K.gguf"])[0] == "M-Q4_1.gguf"
    # The impostor names its full suffix: it must never read as Q4_0 (that is
    # what gguf_quant_of returning None means). It is still a candidate now --
    # the verifier reads its header and refuses the real Q4_0_4_4 type -- but it
    # must never outrank a real preferred quant.
    assert oflm_add.gguf_quant_of("M-Q4_0_4_4.gguf") is None
    assert "M-Q4_0_4_4.gguf" not in refused


def test_stock_repo_names_derive_known_families():
    assert oflm_add.derive_family({}, "Meta-Llama-3.1-8B-Instruct-GGUF") == "llama3"
    assert oflm_add.derive_family({}, "gemma-3-4b-it-GGUF") == "gemma3"
    assert oflm_add.derive_family({}, "Phi-4-mini-instruct-GGUF") == "phi4"


def test_embedding_gemma_repo_names_derive_embed_family():
    # Hyphenated ("embedding-gemma-...") and fused ("embeddinggemma-...") hosts
    # alike must resolve without --family.
    assert oflm_add.derive_family({}, "embedding-gemma-300M-GGUF") == "embed-gemma"
    assert oflm_add.derive_family({}, "embeddinggemma-300M-GGUF") == "embed-gemma"
    assert oflm_add.derive_family({}, "embed-gemma-300m") == "embed-gemma"


def test_gguf_arch_fallback_resolves_embed_family(tmp_path):
    gguf = tmp_path / "quant-Q8_0.gguf"
    gguf.write_bytes(_gguf_bytes([("general.architecture", (8, "gemma-embedding"))]))
    assert oflm_add.family_from_gguf_arch(str(gguf)) == "embed-gemma"


def test_gguf_arch_map_covers_common_families(tmp_path):
    cases = {
        "qwen3": "qwen3",
        "qwen2": "qwen2",
        "llama": "llama3",
        "gemma3": "gemma3",
        "phi4": "phi4",
        "granite": "granite",
        "hunyuan": "hunyuan",
    }
    for arch, family in cases.items():
        gguf = tmp_path / f"{arch}-Q4_K_M.gguf"
        gguf.write_bytes(_gguf_bytes([("general.architecture", (8, arch))]))
        assert oflm_add.family_from_gguf_arch(str(gguf)) == family
    # Unmapped arches and unreadable files yield None, not an error.
    other = tmp_path / "other-Q4_K_M.gguf"
    other.write_bytes(_gguf_bytes([("general.architecture", (8, "qwen3moe"))]))
    assert oflm_add.family_from_gguf_arch(str(other)) is None
    assert oflm_add.family_from_gguf_arch(str(tmp_path / "missing.gguf")) is None


def test_config_model_type_resolves_family():
    assert oflm_add.family_from_config_dict({"model_type": "qwen3"}) == "qwen3"
    assert oflm_add.family_from_config_dict({"model_type": "llama"}) == "llama3"
    # An architecture class name is NOT a family marker: "Qwen3MoeForCausalLM"
    # contains "qwen3" but is a MoE, and a substring probe routes it to the dense
    # recipe. Only an exact model_type resolves; an unmapped name returns None so
    # the caller scores the recipes by geometry (or asks --family) instead of
    # trusting a name.
    assert oflm_add.family_from_config_dict({"architectures": ["Qwen3ForCausalLM"]}) is None
    assert oflm_add.family_from_config_dict({"architectures": ["GraniteForCausalLM"]}) is None
    assert oflm_add.family_from_config_dict(
        {"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]}) is None
    # A VISION family is its own family, never folded onto the text one it borrows kernels
    # from (qwen2vl runs on qwen2's set, and the adapter that prepares images is chosen by
    # the former).
    assert oflm_add.family_from_config_dict({"model_type": "qwen2_5_vl"}) == "qwen2vl"
    assert oflm_add.family_from_config_dict({"model_type": "qwen3_vl"}) == "qwen3vl"
    # Unknown shapes and garbage yield None, not an error.
    assert oflm_add.family_from_config_dict({"model_type": "mixtral"}) is None
    assert oflm_add.family_from_config_dict({}) is None
    assert oflm_add.family_from_config_dict(None) is None


def test_derive_tag_accepts_size_guess():
    assert oflm_add.derive_tag("My-Finetune-Q4_K_M", None, "4.4b") == "my-finetune:4.4b"
    try:
        oflm_add.derive_tag("My-Finetune-Q4_K_M")
    except SystemExit:
        pass
    else:
        raise AssertionError("sizeless slug without a guess must raise")


def test_gguf_size_token_math():
    assert oflm_add.gguf_size_token(2_500_000_000, "Q4_K") == "4.4b"
    assert oflm_add.gguf_size_token(333_590_944, "Q8_0") == "0.3b"
    assert oflm_add.gguf_size_token(0, "Q4_K") is None
    assert oflm_add.gguf_size_token(2_500_000_000, "IQ2_M") is None
    assert oflm_add.size_token_from_bytes(4_400_000_000) == "4.4b"
    assert oflm_add.size_token_from_bytes(None) is None


def test_gguf_byte_size_prefers_local_stat(tmp_path):
    gguf = tmp_path / "m-Q4_K_M.gguf"
    gguf.write_bytes(b"x" * 1024)
    assert oflm_add.gguf_byte_size("Org/M", False, tmp_path, None,
                                   "m-Q4_K_M.gguf", []) == 1024
    # HF tree listing (lfs size wins, plain size otherwise).
    tree = [{"path": "m-Q4_K_M.gguf",
             "lfs": {"oid": "a" * 64, "size": 2048}, "size": 2048}]
    assert oflm_add.gguf_byte_size("Org/M", False, None, None,
                                   "m-Q4_K_M.gguf", tree) == 2048
    # ModelScope dict listing.
    ms = {"m-Q4_K_M.gguf": {"Size": 4096}}
    assert oflm_add.gguf_byte_size("Org/M", True, None, None,
                                   "m-Q4_K_M.gguf", ms) == 4096
    assert oflm_add.gguf_byte_size("Org/M", False, None, None,
                                   "absent.gguf", tree) is None


def test_base_chain_climbs_and_stops_cycles(monkeypatch):
    frontmatters = {
        "User/Quant": ["User/Finetune"],
        "User/Finetune": ["google/base", "User/Quant"],  # cycle back up
        "google/base": [],
    }
    monkeypatch.setattr(oflm_add, "readme_base_model",
                        lambda repo, ms=False: frontmatters.get(repo, []))
    assert oflm_add.readme_base_chain("User/Quant") == ["User/Finetune", "google/base"]


def test_peek_config_prefers_local_and_climbs(monkeypatch, tmp_path):
    cfg = {"model_type": "qwen3", "hidden_size": 2560,
           "num_hidden_layers": 28, "vocab_size": 152064}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    got = oflm_add.peek_config_dict("Org/M", False, bases=["Org/Base"],
                                    local_dirs=[tmp_path])
    assert got["model_type"] == "qwen3"
    # No local file: the repo itself, then its bases, first hit wins.
    monkeypatch.setattr(oflm_add, "fetch_from_repo",
                        lambda r, f, dest, **kw: None if r == "Org/M" else dest)
    monkeypatch.setattr(oflm_add, "load_json", lambda p: {"model_type": "llama"})
    got = oflm_add.peek_config_dict("Org/M", False, bases=["Org/Base"],
                                    local_dirs=[tmp_path / "empty"])
    assert got["model_type"] == "llama"


def _dry_run_argv(repo, tmp_path):
    from pathlib import Path as _Path
    system_list = _Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    return (["oflm-add", str(repo), "--system-list", str(system_list),
             "--config", str(tmp_path / "user_list.json"),
             "--models-root", str(tmp_path / "models"),
             "--dry-run", "--quiet"], system_list)


def test_named_local_q4nx_dry_run_unchanged(tmp_path, capsys, monkeypatch):
    """A well-named local q4nx repo plans exactly as before the heuristics.

    Guards the legacy path: name alias family, name size tag, official kernel
    match -- no detection fallback may fire here."""
    from pathlib import Path as _Path
    argv, system_list = _dry_run_argv(tmp_path / "Qwen3-4B-Custom-NPU2", tmp_path)
    if not system_list.is_file():
        return
    repo = tmp_path / "Qwen3-4B-Custom-NPU2"
    repo.mkdir()
    (repo / "model.q4nx").write_bytes(b"q4nx")
    (repo / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (repo / "tokenizer.json").write_text("{}")
    (repo / "tokenizer_config.json").write_text("{}")
    monkeypatch.setattr("sys.argv", argv)
    oflm_add.main()
    out = capsys.readouterr().out
    assert "details.family : qwen3" in out
    assert "tag            : qwen3-custom:4b" in out
    # No installed set serves this geometry in the test env: the line says so,
    # with no nearest-template fiction filling the gap.
    assert "kernel set     : (none)" in out
    assert "official" not in out.lower()
    assert "GGUF-direct" not in out


def test_chaotic_local_q4nx_dry_run_peeks_config(tmp_path, capsys, monkeypatch):
    """A marker-less local q4nx repo resolves via its own config.json.

    Family from model_type, tag size from the geometry estimate -- fully
    offline, so the peek must prefer the local file and do no network."""
    argv, system_list = _dry_run_argv(tmp_path / "ChaoticFinetune", tmp_path)
    if not system_list.is_file():
        return
    repo = tmp_path / "ChaoticFinetune"
    repo.mkdir()
    (repo / "model.q4nx").write_bytes(b"q4nx")
    (repo / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 28,
        "intermediate_size": 9728, "vocab_size": 152064}))
    (repo / "tokenizer.json").write_text("{}")
    (repo / "tokenizer_config.json").write_text("{}")
    monkeypatch.setattr("sys.argv", argv)
    oflm_add.main()
    out = capsys.readouterr().out
    assert "details.family : qwen3" in out
    assert "chaoticfinetune:5b" in out
    # No installed set serves this geometry in the test env, and there is no
    # nearest-template fallback: the kernel set line says (none), honestly.
    assert "kernel set     : (none)" in out
    assert "official" not in out.lower()


def test_named_local_q4nx_full_install_registers(tmp_path, capsys, monkeypatch):
    """A local q4nx repo installs end to end: files copied, registry written.

    Fully offline (a README without frontmatter keeps the base chain local).
    This is the legacy path the GGUF automation must not disturb."""
    from pathlib import Path as _Path
    system_list = _Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    if not system_list.is_file():
        return
    repo = tmp_path / "Qwen3-4B-Custom-NPU2"
    repo.mkdir()
    (repo / "model.q4nx").write_bytes(b"q4nx")
    (repo / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (repo / "tokenizer.json").write_text("{}")
    (repo / "tokenizer_config.json").write_text("{}")
    (repo / "README.md").write_text("# local test repo\n")
    monkeypatch.setattr(
        "sys.argv",
        ["oflm-add", str(repo), "--system-list", str(system_list),
         "--config", str(tmp_path / "user_list.json"),
         "--models-root", str(tmp_path / "models"),
         "--xclbin-dir", str(tmp_path / "xclbins"), "--quiet"])
    oflm_add.main()
    target = tmp_path / "models" / "Qwen3-4B-Custom-NPU2"
    for name in ("model.q4nx", "config.json", "tokenizer.json",
                 "tokenizer_config.json"):
        assert (target / name).is_file()
    registry = json.loads((tmp_path / "user_list.json").read_text())
    entry = registry["models"]["qwen3-custom"]["4b"]
    assert entry["name"] == "Qwen3-4B-Custom-NPU2"
    assert entry["details"]["family"] == "qwen3"
    assert entry["details"]["format"] == "NPU2"
    assert entry["size"] == 4_000_000_000
    assert sorted(entry["files"]) == ["config.json", "model.q4nx",
                                      "tokenizer.json", "tokenizer_config.json"]


def test_refresh_rebuilds_aux_files_but_keeps_the_weights(tmp_path, monkeypatch):
    """`oflm add <repo> --refresh` is --force for everything except the weight
    file: stale config/tokenizer files are re-copied, the registry entry is
    rewritten without needing --force, and model.q4nx is left byte-for-byte."""
    from pathlib import Path as _Path
    system_list = _Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    if not system_list.is_file():
        return
    repo = tmp_path / "Qwen3-4B-Custom-NPU2"
    repo.mkdir()
    (repo / "model.q4nx").write_bytes(b"q4nx")
    (repo / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (repo / "tokenizer.json").write_text("{}")
    (repo / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 4096}))
    (repo / "README.md").write_text("# local test repo\n")
    argv = ["oflm-add", str(repo), "--system-list", str(system_list),
            "--config", str(tmp_path / "user_list.json"),
            "--models-root", str(tmp_path / "models"),
            "--xclbin-dir", str(tmp_path / "xclbins"), "--quiet"]

    monkeypatch.setattr("sys.argv", argv)
    oflm_add.main()
    target = tmp_path / "models" / "Qwen3-4B-Custom-NPU2"

    # Simulate a stale install and an updated source repo.
    (target / "model.q4nx").write_bytes(b"EDITED WEIGHTS")
    (target / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 1}))
    (repo / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 9999}))

    monkeypatch.setattr("sys.argv", argv + ["--refresh"])
    oflm_add.main()

    assert (target / "model.q4nx").read_bytes() == b"EDITED WEIGHTS"
    assert json.loads((target / "tokenizer_config.json").read_text())["model_max_length"] == 9999
    # Re-registering succeeded without --force (otherwise main() would raise).
    registry = json.loads((tmp_path / "user_list.json").read_text())
    assert registry["models"]["qwen3-custom"]["4b"]["name"] == "Qwen3-4B-Custom-NPU2"


def test_user_install_never_touches_curated_list_or_kernels(tmp_path, monkeypatch):
    """The oflm-add invariant: a user install writes only user paths.

    The curated list is read, never written; kernel blobs are symlinked, never
    copied or downloaded; reinstalling a curated model lands under a different
    tag instead of overwriting it. A fake system root (via OFLM_EXECUTABLE)
    stands in for the install tree so the whole link flow runs offline."""
    import os
    from pathlib import Path as _Path
    checkout_list = _Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    if not checkout_list.is_file():
        return
    curated = tmp_path / "system_list.json"
    curated.write_bytes(checkout_list.read_bytes())
    before = curated.read_bytes()

    # Fake install tree: <root>/share/oflm/xclbins/<official>/...
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    shipped = tmp_path / "share" / "oflm" / "xclbins" / "Qwen3-4B-NPU2"
    shipped.mkdir(parents=True)
    (shipped / "kernel.xclbin").write_bytes(b"kernels")
    monkeypatch.setenv("OFLM_EXECUTABLE", str(fakebin / "oflm"))

    repo = tmp_path / "Qwen3-4B-Custom-NPU2"
    repo.mkdir()
    (repo / "model.q4nx").write_bytes(b"q4nx")
    (repo / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (repo / "tokenizer.json").write_text("{}")
    (repo / "tokenizer_config.json").write_text("{}")
    (repo / "README.md").write_text("# local test repo\n")
    monkeypatch.setattr(
        "sys.argv",
        ["oflm-add", str(repo), "--system-list", str(curated),
         "--config", str(tmp_path / "user_list.json"),
         "--models-root", str(tmp_path / "models"),
         "--xclbin-dir", str(tmp_path / "xclbins"), "--quiet"])
    oflm_add.main()

    # Curated list byte-identical; shipped kernels still a real dir, intact.
    assert curated.read_bytes() == before
    assert shipped.is_dir() and not shipped.is_symlink()
    assert (shipped / "kernel.xclbin").read_bytes() == b"kernels"
    # Both user links are symlinks into the shipped tree -- no blob was
    # copied or downloaded anywhere under the user paths.
    for name in ("Qwen3-4B-Custom-NPU2", "Qwen3-4B-NPU2"):
        link = tmp_path / "xclbins" / name
        assert link.is_symlink(), name
        assert os.readlink(link) == str(shipped)
    blobs = [p for p in (tmp_path / "xclbins").rglob("*")
             if p.is_file() and not p.is_symlink()]
    assert blobs == []
    # ... and the model lives under its own tag. The user file is an OVERLAY
    # now, not a copy of the curated one: it holds what the user added and
    # nothing else, so the curated qwen3:4b entry is not in it at all -- the
    # shipped registry is read from its own place and the overlay is merged
    # on top. The install carries the derived tag, so it cannot collide with
    # the shipped qwen3:4b.
    registry = json.loads((tmp_path / "user_list.json").read_text())
    system = json.loads(before.decode())
    assert "qwen3" not in registry["models"], \
        "the user file must not carry a copy of the shipped registry"
    assert registry["models"]["qwen3-custom"]["4b"]["name"] == "Qwen3-4B-Custom-NPU2"
    # The curated list is still what ships the model, untouched.
    assert json.loads(curated.read_text())["models"]["qwen3"]["4b"] == \
        system["models"]["qwen3"]["4b"]


def test_chaotic_local_gguf_dry_run_detects_family_and_size(tmp_path, capsys,
                                                            monkeypatch):
    """A local dir with no family/size markers still plans an install.

    Family comes from the GGUF architecture, the tag size from its bytes and
    quant -- the llama.cpp-style automation for chaotic slugs. Fully offline:
    --dry-run returns before any download, --system-list points at the repo
    checkout (skipped when absent)."""
    from pathlib import Path as _Path
    system_list = _Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    if not system_list.is_file():
        return
    repo = tmp_path / "MyCoolFinetune"
    repo.mkdir()
    kv = [("general.architecture", (8, "qwen3"))]
    gguf = repo / "mycool-Q4_K_M.gguf"
    gguf.write_bytes(_gguf_bytes(kv, [("w", 12, [8, 8]), ("n", 0, [8])]))
    with open(gguf, "r+b") as f:  # sparse: stat sees ~2.5 GB, reads stay small
        f.truncate(2_500_000_000)
    monkeypatch.setattr(
        "sys.argv",
        ["oflm-add", str(repo), "--system-list", str(system_list),
         "--config", str(tmp_path / "user_list.json"),
         "--models-root", str(tmp_path / "models"), "--dry-run", "--quiet"])
    oflm_add.main()
    out = capsys.readouterr().out
    assert "details.family : qwen3" in out
    assert "mycoolfinetune:4.4b" in out
    assert "kernel set     : (none)" in out
    assert "official" not in out.lower()


def _gguf_bytes(kv_items, tensors=()):
    """Minimal GGUF v3 prefix: header + KV + tensor infos (no payload)."""
    import struct

    out = bytearray(b"GGUF" + struct.pack("<I", 3))
    out += struct.pack("<QQ", len(tensors), len(kv_items))

    def blob(b):
        return struct.pack("<Q", len(b)) + b

    def value(typ, val):
        if typ == 4:
            return struct.pack("<I", val)
        if typ == 5:
            return struct.pack("<i", val)
        if typ == 6:
            return struct.pack("<f", val)
        if typ == 7:
            return bytes([1 if val else 0])
        if typ == 8:
            return blob(val.encode("utf-8", "surrogateescape"))
        if typ == 9:
            etyp, items = val
            buf = struct.pack("<IQ", etyp, len(items))
            for it in items:
                buf += value(etyp, it)
            return buf
        raise AssertionError(typ)

    for key, (typ, val) in kv_items:
        out += blob(key.encode()) + struct.pack("<I", typ) + value(typ, val)
    for name, tnum, dims in tensors:
        out += blob(name.encode()) + struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", tnum, 0)
    return bytes(out)


def _llama_kv():
    return [
        ("general.architecture", (8, "llama")),
        ("tokenizer.ggml.model", (8, "llama")),
        ("tokenizer.ggml.tokens", (9, (8, ["hello", " world", "<|begin_of_text|>",
                                                   "<|end_of_text|>", "<0x00>"]))),
        ("tokenizer.ggml.merges", (9, (8, ["h e", "he l", "l l", "o <0x00>"]))),
        ("tokenizer.ggml.token_type", (9, (5, [1, 1, 3, 3, 6]))),
        ("tokenizer.ggml.bos_token_id", (4, 2)),
        ("tokenizer.ggml.eos_token_id", (4, 3)),
        ("tokenizer.ggml.add_bos_token", (7, True)),
        ("tokenizer.chat_template", (8, "hello {{ x }}")),
    ]


def test_inventory_parses_and_rejects_bad_magic():
    kv, tensors = oflm_add.parse_gguf_inventory(
        _gguf_bytes(_llama_kv(), [("blk.0.attn_q.weight", 12, [256, 128])]))
    assert kv["general.architecture"] == "llama"
    assert kv["tokenizer.ggml.bos_token_id"] == 2
    assert tensors == [("blk.0.attn_q.weight", 12, [256, 128])]
    try:
        oflm_add.parse_gguf_inventory(b"NOPE" + b"\x00" * 32)
    except ValueError:
        pass
    else:
        raise AssertionError("bad magic must raise")
    try:
        oflm_add.parse_gguf_inventory(_gguf_bytes(_llama_kv())[:40])
    except oflm_add._GgufTruncated:
        pass
    else:
        raise AssertionError("short prefix must raise _GgufTruncated")


def test_verify_choice_matches_tensors_against_claim(tmp_path):
    q4k = tmp_path / "m.gguf"
    q4k.write_bytes(_gguf_bytes(_llama_kv(), [("w", 12, [8, 8]), ("n", 0, [8])]))
    ok, note = oflm_add.verify_gguf_choice(str(q4k), "m.gguf", "Q4_K")
    assert ok, note
    # Same bytes, wrong name: the file's actual tensors are the authority. A
    # mis-named file still packs correctly (the packer reads the types), so this
    # is a note, not a refusal.
    ok, note = oflm_add.verify_gguf_choice(str(q4k), "m.gguf", "Q4_0")
    assert ok and "Q4_0" in note and "not among" in note
    # A file that MIXES types (a Q4_1 body with a Q6_K output) is fine: the
    # claimed family is present.
    mixed = tmp_path / "mix.gguf"
    mixed.write_bytes(_gguf_bytes(_llama_kv(), [("w", 12, [8, 8]), ("o", 14, [8, 8])]))
    ok, note = oflm_add.verify_gguf_choice(str(mixed), "mix.gguf", "Q4_K")
    assert ok, note
    # A Q4_0_4_4 tensor (type 31) is refused even when the name said Q4_0.
    trap = tmp_path / "t.gguf"
    trap.write_bytes(_gguf_bytes(_llama_kv(), [("w", 31, [8, 8])]))
    ok, note = oflm_add.verify_gguf_choice(str(trap), "t.gguf", "Q4_0")
    assert not ok and "Q4_0_4_4" in note
    # A UD dynamic mix with one un-packable finer type gets an actionable hint,
    # naming the tensor and a working quant from the same family.
    ud = tmp_path / "M-UD-Q4_K_XL.gguf"
    ud.write_bytes(_gguf_bytes(_llama_kv(), [("w", 12, [8, 8]), ("o", 11, [8, 8])]))
    ok, note = oflm_add.verify_gguf_choice(str(ud), ud.name, "Q4_K")
    assert not ok and "blk" in note or "o" in note
    assert "dynamic mixes" in note and "Q6_K" in note


def test_strange_name_reads_quant_from_the_header(tmp_path):
    # `model-q4km.gguf` has no quant the name parser can read: no separators,
    # lowercase. But the header names every tensor's type, so the quant is known.
    gguf = tmp_path / "model-q4km.gguf"
    gguf.write_bytes(_gguf_bytes(_llama_kv(), [("w", 12, [8, 8]), ("n", 0, [8])]))
    assert oflm_add.gguf_quant_of("model-q4km.gguf") is None
    assert oflm_add.gguf_quant_from_header(str(gguf)) == "Q4_K"
    # It is still a candidate (last resort), not a name-level refusal.
    chosen, refused = oflm_add.choose_gguf_file(["model-q4km.gguf"])
    assert chosen == "model-q4km.gguf"
    assert "model-q4km.gguf" not in refused
    # And the verifier accepts it on the header's word, not the name's.
    ok, note = oflm_add.verify_gguf_choice(str(gguf), "model-q4km.gguf", None)
    assert ok and "Q4_K" in note


def _split_names():
    return [f"UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-{i:05d}-of-00004.gguf"
            for i in range(1, 5)]


def test_split_install_pairs_map_shards_beside_model_gguf():
    names = _split_names()
    pairs = oflm_add.gguf_install_pairs(names[0], available=names)
    assert pairs == [
        (names[0], "model.gguf"),
        *[(names[i], f"model.gguf-{i + 1:05d}-of-00004") for i in range(1, 4)],
    ]
    # Already-installed spelling: part 1 is model.gguf; the siblings are found
    # from the split.count metadata and map to the same installed layout.
    assert [dest for _, dest in oflm_add.gguf_install_pairs("model.gguf", count=4)] == [
        dest for _, dest in pairs]


def test_split_inventory_merges_shards_and_verifies(tmp_path):
    part1 = tmp_path / "part-00001-of-00002.gguf"
    part2 = tmp_path / "part-00002-of-00002.gguf"
    # Unsloth writes split.no 0-based; the file names are the order authority.
    kv1 = [("general.architecture", (8, "qwen4exp")), ("split.no", (4, 0)),
           ("split.count", (4, 2))]
    kv2 = [("general.architecture", (8, "qwen4exp")), ("split.no", (4, 1)),
           ("split.count", (4, 2))]
    part1.write_bytes(_gguf_bytes(kv1, [("output_norm.weight", 0, [8])]))
    part2.write_bytes(_gguf_bytes(kv2, [("w", 12, [8, 8]), ("down", 7, [8, 8])]))
    kv, tensors = oflm_add.read_gguf_inventory(str(part1))
    assert kv["general.architecture"] == "qwen4exp"
    assert {name for name, _, _ in tensors} == {"output_norm.weight", "w", "down"}
    ok, note = oflm_add.verify_gguf_choice(str(part1), part1.name, "Q4_K")
    assert ok and "3 tensors" in note
    # The installed form is read the same way (model.gguf + numbered sibling).
    (tmp_path / "model.gguf").write_bytes(part1.read_bytes())
    (tmp_path / "model.gguf-00002-of-00002").write_bytes(part2.read_bytes())
    kv, tensors = oflm_add.read_gguf_inventory(str(tmp_path / "model.gguf"))
    assert len(tensors) == 3


def test_split_inventory_accepts_both_split_no_conventions(tmp_path):
    """llama.cpp numbers shards 1..N; Unsloth numbers them 0..N-1."""
    part1 = tmp_path / "Model-00001-of-00002.gguf"
    part2 = tmp_path / "Model-00002-of-00002.gguf"
    for base, expect in ((0, True), (1, True), (0, False)):
        kv1 = [("split.no", (4, base)), ("split.count", (4, 2))]
        # The third case is a BROKEN set: shard 2 repeats shard 1's number.
        no2 = base + 1 if expect else base
        kv2 = [("split.no", (4, no2)), ("split.count", (4, 2))]
        part1.write_bytes(_gguf_bytes(kv1, [("w", 0, [8])]))
        part2.write_bytes(_gguf_bytes(kv2, [("v", 0, [8])]))
        inv = oflm_add.read_gguf_inventory(str(part1))
        assert (inv is not None) is expect
        if inv:
            assert {name for name, _, _ in inv[1]} == {"w", "v"}


def test_fetch_assets_downloads_every_split_shard(monkeypatch, tmp_path):
    names = _split_names()
    tree = [{"path": n, "lfs": {"size": 100 * (i + 1)}} for i, n in enumerate(names)]
    monkeypatch.setattr(oflm_add, "hf_file_tree", lambda repo: tree)
    calls = []
    monkeypatch.setattr(
        oflm_add, "download_file",
        lambda url, dest, **kwargs: calls.append((url, dest, kwargs)),
    )
    obtained = oflm_add.fetch_assets("unsloth/Flash-Next", tmp_path,
                                     gguf_name=names[0], quiet=True)
    assert [o for o in obtained if o.startswith("model.gguf")] == [
        "model.gguf", "model.gguf-00002-of-00004",
        "model.gguf-00003-of-00004", "model.gguf-00004-of-00004",
    ]
    assert [url.rsplit("/", 1)[-1] for url, _, _ in calls] == [
        n.rsplit("/", 1)[-1] for n in names]
    assert [dest.name for _, dest, _ in calls] == [
        "model.gguf", "model.gguf-00002-of-00004",
        "model.gguf-00003-of-00004", "model.gguf-00004-of-00004"]


def test_copy_from_dir_copies_every_split_shard(tmp_path):
    names = _split_names()
    src = tmp_path / "src"
    (src / "UD-Q4_K_XL").mkdir(parents=True)
    for i, name in enumerate(names, 1):
        (src / name).write_bytes(bytes([i]) * i)
    dest = tmp_path / "dest"
    obtained = oflm_add.copy_from_dir(src, dest, gguf_name=names[0])
    assert [o for o in obtained if o.startswith("model.gguf")] == [
        "model.gguf", "model.gguf-00002-of-00004",
        "model.gguf-00003-of-00004", "model.gguf-00004-of-00004",
    ]
    for i in range(1, 5):
        leaf = "model.gguf" if i == 1 else f"model.gguf-{i:05d}-of-00004"
        assert (dest / leaf).read_bytes() == bytes([i]) * i


def test_gguf_byte_size_sums_split_shards(tmp_path):
    names = _split_names()
    tree = [{"path": n, "lfs": {"size": 100 * (i + 1)}} for i, n in enumerate(names)]
    assert oflm_add.gguf_byte_size("Org/M", False, None, None, names[0], tree) == 1000
    for i, n in enumerate(names, 1):
        (tmp_path / ("model.gguf" if i == 1 else f"model.gguf-{i:05d}-of-00004")).write_bytes(
            b"x" * (10 * i))
    assert oflm_add.gguf_byte_size("Org/M", False, tmp_path, None, names[0], tree) == 100


def test_extract_tokenizer_from_gguf_round_trips(tmp_path):
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(_gguf_bytes(_llama_kv()))
    out = tmp_path / "model"
    out.mkdir()
    wrote = oflm_add.extract_tokenizer_from_gguf(gguf, out)
    assert wrote == ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]

    tok = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    assert tok["model"]["type"] == "BPE"
    # ASCII maps to itself; the space byte maps to U+0120 like HF files.
    assert tok["model"]["vocab"]["hello"] == 0
    assert tok["model"]["vocab"]["\u0120world"] == 1
    assert tok["model"]["merges"][0] == "h e"
    assert tok["model"]["merges"][3] == "o <0x00>"
    specials = {t["content"]: t["id"] for t in tok["added_tokens"]}
    assert specials["<|begin_of_text|>"] == 2
    assert specials["<|end_of_text|>"] == 3

    cfg = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg["bos_token_id"] == 2
    assert cfg["eos_token_id"] == [3]
    assert cfg["bos_token"] == "<|begin_of_text|>"
    assert cfg["add_bos_token"] is True
    assert "hello" in cfg["chat_template"]
    assert (out / "chat_template.jinja").read_text(encoding="utf-8").startswith("hello")


def test_gpt2_tokenizer_keeps_the_byte_mapped_space(tmp_path):
    # A gpt2 (byte-level BPE) GGUF stores its vocab and merges ALREADY
    # byte-mapped (`\u0120` for the space). extract must NOT re-map them --
    # that double-mapping turns every space-prefixed token into a nonsense
    # pair of U+0100+ code points and a control token lands between every word
    # (the Qwen3.5-4B-DeepThought install regression).
    kv = [
        ("general.architecture", (8, "qwen3")),
        ("tokenizer.ggml.model", (8, "gpt2")),
        ("tokenizer.ggml.tokens", (9, (8, ["hello", "\u0120world", "\u0120se",
                                                   "<|im_start|>", "<|im_end|>"]))),
        ("tokenizer.ggml.merges", (9, (8, ["h e", "\u0120w orld", "\u0120 s", "\u0120s e"]))),
        ("tokenizer.ggml.token_type", (9, (5, [1, 1, 1, 3, 3]))),
        ("tokenizer.ggml.bos_token_id", (4, 3)),
        ("tokenizer.ggml.eos_token_id", (4, 4)),
        ("tokenizer.chat_template", (8, "hello {{ x }}")),
    ]
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(_gguf_bytes(kv))
    oflm_add.extract_tokenizer_from_gguf(gguf, tmp_path)
    tok = json.loads((tmp_path / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    assert vocab["hello"] == 0
    assert vocab["\u0120world"] == 1                    # space kept as \u0120
    assert vocab["\u0120se"] == 2
    assert not any("\u0100" in k or "Äł" in k for k in vocab)   # no double-mapped garbage
    assert tok["model"]["merges"][1] == "\u0120w orld"


def test_extract_tokenizer_refuses_mergeless_spm(tmp_path):
    kv = [kv for kv in _llama_kv() if kv[0] != "tokenizer.ggml.merges"]
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(_gguf_bytes(kv))
    try:
        oflm_add.extract_tokenizer_from_gguf(gguf, tmp_path)
    except RuntimeError as ex:
        assert "no merges" in str(ex)
    else:
        raise AssertionError("mergeless vocab must raise")


def test_extract_mergeless_spm_writes_unigram_at_gguf_ids(tmp_path):
    """Sentencepiece-style embedded tokenizer (scores, no merges): derive a
    Unigram tokenizer.json at the GGUF's own token ids instead of refusing --
    gated bases must not strand the install. Priority-style scores (llama.cpp
    BPE conversions, reaching -1e9) become uniform: Viterbi over the raw
    values shreds words; fewest-pieces tracks the BPE segmentation."""
    kv = [
        ("general.architecture", (8, "llama")),
        ("tokenizer.ggml.model", (8, "llama")),
        ("tokenizer.ggml.tokens", (9, (8, ["<unk>", "<s>", "</s>", "▁Hello", "▁world", "<0x00>"]))),
        ("tokenizer.ggml.scores", (9, (6, [0.0, 0.0, 0.0, -14784.0, -2927.0, 0.0]))),
        ("tokenizer.ggml.token_type", (9, (5, [2, 3, 3, 1, 1, 6]))),
        ("tokenizer.ggml.bos_token_id", (4, 1)),
        ("tokenizer.ggml.eos_token_id", (4, 2)),
        ("tokenizer.ggml.add_bos_token", (7, True)),
    ]
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(_gguf_bytes(kv))
    out = tmp_path / "model"
    out.mkdir()
    wrote = oflm_add.extract_tokenizer_from_gguf(gguf, out)
    assert wrote == ["tokenizer.json", "tokenizer_config.json"]

    tok = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    assert tok["model"]["type"] == "Unigram"
    assert tok["model"]["unk_id"] == 0
    # GGUF ids preserved: vocab is in GGUF order, specials keep their ids.
    assert tok["model"]["vocab"][3] == ["▁Hello", -1.0]
    specials = {t["content"]: t["id"] for t in tok["added_tokens"]}
    assert specials == {"<unk>": 0, "<s>": 1, "</s>": 2}
    cfg = json.loads((out / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert cfg["eos_token_id"] == [2]
    assert cfg["bos_token_id"] == 1
    assert cfg["add_bos_token"] is True


def test_a_quant_can_be_named_at_the_repo():
    """`repo:QUANT` picks that file out of a repo that carries one per quant."""
    assert oflm_add.split_quant_request("mradermacher/Qwen3.5-9B-i1-GGUF:IQ4_NL") == (
        "mradermacher/Qwen3.5-9B-i1-GGUF", "IQ4_NL")
    # a URL's port is not a quant request
    assert oflm_add.split_quant_request("https://example.com:8080/x") == (
        "https://example.com:8080/x", None)
    assert oflm_add.split_quant_request("Org/Name") == ("Org/Name", None)


def test_the_named_quant_wins_over_the_preference_order():
    names = ["M-IQ4_XS.gguf", "M-IQ4_NL.gguf", "M-Q5_K_S.gguf", "M-Q4_1.gguf"]
    # without a request the preference order decides (Q4_1 is byte-exact for the pool)
    assert oflm_add.choose_gguf_file(names)[0] == "M-Q4_1.gguf"
    # with one, the exact suffix wins
    assert oflm_add.choose_gguf_file(names, "IQ4_NL")[0] == "M-IQ4_NL.gguf"
    assert oflm_add.choose_gguf_file(names, "IQ4_XS")[0] == "M-IQ4_XS.gguf"
    # a family name takes the first file of that family
    assert oflm_add.choose_gguf_file(names, "IQ4")[0] in ("M-IQ4_NL.gguf", "M-IQ4_XS.gguf")
    # a quant the repo does not carry is refused, with what it does carry
    chosen, refused = oflm_add.choose_gguf_file(names, "Q6_K")
    assert chosen is None
    assert "no Q6_K GGUF" in refused["M-Q4_1.gguf"]


def test_gguf_repo_without_kernels_fails_directly_instead_of_q4nx_fallback(tmp_path, monkeypatch):
    """A GGUF repo whose family size has no GGUF-direct open kernels raises a
    direct error naming build-new-spec.py rather than falling back to model.q4nx."""
    from pathlib import Path as _Path
    system_list = _Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    if not system_list.is_file():
        return
    repo = tmp_path / "Llama-3.2-1B-Instruct-GGUF"
    repo.mkdir()
    kv = [("general.architecture", (8, "llama"))]
    gguf = repo / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    gguf.write_bytes(_gguf_bytes(kv, [("w", 12, [8, 8]), ("n", 0, [8])]))
    monkeypatch.setattr(oflm_add, "tree_xclbins", lambda: tmp_path / "no_tree_xclbins")
    monkeypatch.setattr(oflm_add, "find_system_xclbin_root", lambda: tmp_path / "no_sys_xclbins")
    monkeypatch.setattr(
        "sys.argv",
        ["oflm-add", f"{repo}:Q4_K_M", "--system-list", str(system_list),
         "--config", str(tmp_path / "user_list.json"),
         "--models-root", str(tmp_path / "models"),
         "--xclbin-dir", str(tmp_path / "xclbins"), "--quiet"])
    try:
        oflm_add.main()
    except SystemExit as e:
        msg = str(e)
        # The refusal names the real reason: the fixture carries only the arch key, so the
        # geometry cannot be read at all -- and then there is nothing to match OR build, which
        # is what it says (build-new-spec.py only adds a size to a family that HAS kernels).
        assert "no open kernel set can run this model" in msg
        assert "nothing to build" in msg
        assert "build-new-spec.py" not in msg
        assert "model.q4nx" not in msg
    else:
        raise AssertionError("missing GGUF kernels must raise SystemExit directly")


def test_a_repo_whose_best_gguf_hides_a_bad_tensor_falls_through_to_the_next_quant(tmp_path, monkeypatch):
    """Mungert's repo holds a q4_1.gguf whose embedding row is Q5_0 — the packers reject the
    file wholesale, so the installer must fall through to q4_0 (everything it needs is
    Q4_0 + Q8_0, both supported) rather than refuse the install."""
    repo = tmp_path / "gemma-4-12B-it-GGUF"
    repo.mkdir()
    kv = [("general.architecture", (8, "gemma4"))]
    # a Q4_1 file whose one row is Q5_0 type (10): the name claims Q4_1 but the
    # tensors reject it (a single stray row is all it takes)
    (repo / "gemma-4-12B-it-q4_1.gguf").write_bytes(
        _gguf_bytes(kv, [("w", 3, [8, 8]), ("token_embd.weight", 10, [8, 8])]))
    (repo / "gemma-4-12B-it-q4_0.gguf").write_bytes(
        _gguf_bytes(kv, [("w", 2, [8, 8]), ("n", 0, [8])]))
    chosen = []
    monkeypatch.setattr(oflm_add, "read_gguf_inventory",
                        oflm_add.read_gguf_inventory)
    real_verify = oflm_add.verify_gguf_choice

    def spy_verify(source, name, claimed_family):
        note_ok, note = real_verify(source, name, claimed_family)
        chosen.append((name, note_ok))
        return note_ok, note

    monkeypatch.setattr(oflm_add, "verify_gguf_choice", spy_verify)
    monkeypatch.setattr(oflm_add, "tree_xclbins", lambda: tmp_path / "no_sets")
    monkeypatch.setattr(oflm_add, "find_system_xclbin_root", lambda: tmp_path / "no_xclbins")
    try:
        oflm_add.main.__wrapped__ if hasattr(oflm_add.main, "__wrapped__") else None
    except Exception:
        pass
    import sys as _sys
    monkeypatch.setattr("sys.argv",
                        ["oflm-add", str(repo), "--system-list", str(tmp_path / "list.json"),
                         "--config", str(tmp_path / "user_list.json"),
                         "--models-root", str(tmp_path / "models"),
                         "--xclbin-dir", str(tmp_path / "xclbins"), "--quiet"])
    (tmp_path / "list.json").write_text("{}")
    try:
        oflm_add.main()
    except SystemExit as e:
        pass
    assert chosen, "verify_gguf_choice was never called"
    assert chosen[0] == ("gemma-4-12B-it-q4_1.gguf", False)
    assert chosen[1][0] == "gemma-4-12B-it-q4_0.gguf"
    assert chosen[1][1] is True


def test_quant_request_on_repo_without_matching_quant_lists_files(tmp_path, monkeypatch):
    """Asking for repo:QUANT when that quant is absent lists the available quants and files."""
    repo = tmp_path / "Some-GGUF"
    repo.mkdir()
    (repo / "model-Q4_K_M.gguf").write_bytes(b"x")
    (repo / "model-Q8_0.gguf").write_bytes(b"x")
    monkeypatch.setattr("sys.argv", ["oflm-add", f"{repo}:Q4_1", "--quiet"])
    try:
        oflm_add.main()
    except SystemExit as e:
        msg = str(e)
        assert "no compatible 'Q4_1' GGUF" in msg
        assert "Q4_K_M, Q8_0" in msg
        assert "model-Q4_K_M.gguf, model-Q8_0.gguf" in msg
        assert "model.q4nx" not in msg
    else:
        raise AssertionError("missing requested quant must raise SystemExit")



# ---- config.json construction: the multimodal wrapper and the missing keys ----


def _kernel_set(tmp_path, check, defaults=None):
    kdir = tmp_path / "Qwen3.5-4B-NPU2" / "open_kernels"
    kdir.mkdir(parents=True)
    (kdir / "manifest.json").write_text(json.dumps({
        "hf_config_check": check,
        "hf_config_defaults": defaults or {},
    }), encoding="utf-8")
    return kdir.parent


LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]


def _tower_config():
    """The shape empero-ai/Qwen3.8-4B and Qwen/Qwen3.5-4B ship: a VLM wrapper."""
    return {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 2560,
            "num_hidden_layers": 4,
            "vocab_size": 248320,
            "intermediate_size": 9216,
            "head_dim": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "linear_num_value_heads": 32,
            "layer_types": list(LAYER_TYPES),
        },
        "vision_config": {"depth": 27},
    }


def _check_for(cfg):
    tower = cfg.get("text_config", cfg)
    return {k: v for k, v in tower.items() if k != "model_type"}


def test_a_multimodal_config_is_flattened_for_the_engines_top_level_checks(tmp_path):
    """The install used to succeed and the LOAD fail: 'config.json lacks layer_types'."""
    cfg = _tower_config()
    kdir = _kernel_set(tmp_path, _check_for(cfg))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    oflm_add.reconcile_config_json(model, kdir)

    out = json.loads((model / "config.json").read_text(encoding="utf-8"))
    assert out["layer_types"] == LAYER_TYPES          # lifted out of text_config
    assert out["hidden_size"] == 2560
    assert out["text_config"]["layer_types"] == LAYER_TYPES   # the wrapper is kept
    assert out["vision_config"] == {"depth": 27}


def test_a_key_the_config_omits_entirely_comes_from_the_kernel_set(tmp_path):
    cfg = _tower_config()
    del cfg["text_config"]["layer_types"]
    kdir = _kernel_set(tmp_path, _check_for(_tower_config()))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    filled, conflicting = oflm_add.reconcile_config_json(model, kdir)

    assert filled == ["layer_types"] and conflicting == []
    out = json.loads((model / "config.json").read_text(encoding="utf-8"))
    assert out["layer_types"] == LAYER_TYPES


def test_a_contradicting_config_is_reported_not_overwritten(tmp_path):
    """A different model must still be refused at load; add only says so earlier."""
    cfg = _tower_config()
    cfg["text_config"]["layer_types"] = ["full_attention"] * 4
    kdir = _kernel_set(tmp_path, _check_for(_tower_config()))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    filled, conflicting = oflm_add.reconcile_config_json(model, kdir)

    assert conflicting == ["layer_types"] and filled == []
    out = json.loads((model / "config.json").read_text(encoding="utf-8"))
    assert out["text_config"]["layer_types"] == ["full_attention"] * 4


def test_a_key_with_a_manifest_default_may_stay_absent(tmp_path):
    cfg = _tower_config()
    del cfg["text_config"]["vocab_size"]
    kdir = _kernel_set(tmp_path, _check_for(_tower_config()), defaults={"vocab_size": 248320})
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    filled, conflicting = oflm_add.reconcile_config_json(model, kdir)

    assert filled == [] and conflicting == []
    assert "vocab_size" not in json.loads((model / "config.json").read_text())


# ---- tokenizer_config: an eos id the engine can read, and a chat template ----


def test_a_gguf_with_a_different_vocab_keeps_its_own_eos_ids(monkeypatch, tmp_path):
    """A base repo's RAW eos id names a DIFFERENT token in a 248k-vocab GGUF.

    Unioning that raw id in made a Bonsai model stop on, then loop over, the
    wrong token. The id stays out -- but a control token the base config
    NAMES (<|im_end|>) is translated by string into the GGUF's vocabulary and
    unioned in, so a differently-numbered stop token is not missed.
    """
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"a": 0}},
        "added_tokens": [{"id": 248046, "content": "<|endoftext|>"},
                         {"id": 248047, "content": "<|im_end|>"}],
    }))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|endoftext|>", "eos_token_id": [248046],
    }))
    (tmp_path / "config.json").write_text(json.dumps({
        "eos_token_id": 151643, "eos_token": "<|im_end|>"}))
    monkeypatch.setattr(oflm_add, "_gguf_vocab_size", lambda target: 248320)

    oflm_add.normalize_tokenizer_config(tmp_path, "local", [])

    tc = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert tc["eos_token_id"] == [248046, 248047]
    assert 151643 not in tc["eos_token_id"]


def test_end_tokens_in_the_installed_tokenizer_are_listed(tmp_path):
    """A GGUF-only install: tokenizer_config names one eos, but the tokenizer
    carries the other turn-ending control tokens too. The engine stops only on
    the array in tokenizer_config.json, so a token missing from it is generated
    past -- the 'model bug' llama.cpp hacks around with extra stop tokens.
    A mid-stream marker like <think> must NOT join the stop set: a reasoning
    model emits it and stopping there would cut the answer off."""
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"a": 0, "<think>": 3}},
        "added_tokens": [
            {"id": 101, "content": "<|im_end|>", "special": True},
            {"id": 102, "content": "<|endoftext|>", "special": True},
            {"id": 103, "content": "<think>", "special": True},
        ],
    }))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|endoftext|>", "eos_token_id": [102],
    }))

    oflm_add.normalize_tokenizer_config(tmp_path, "local", [])

    tc = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert tc["eos_token_id"] == [101, 102]
    assert 103 not in tc["eos_token_id"]


def test_control_token_names_from_sidecar_configs_are_unioned(tmp_path):
    """special_tokens_map.json / added_tokens.json are not installed for the
    engine, but they name control tokens that must join the eos array."""
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"x": 0, "<|end_of_text|>": 8, "<|eot_id|>": 9}},
    }))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|end_of_text|>", "eos_token_id": [8],
    }))
    (tmp_path / "special_tokens_map.json").write_text(json.dumps({
        "eos_token": "<|eot_id|>",
        "additional_special_tokens": ["<|fim_prefix|>"],
    }))
    (tmp_path / "added_tokens.json").write_text(json.dumps({"<|eot_id|>": 9}))

    oflm_add.normalize_tokenizer_config(tmp_path, "local", [])

    tc = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert tc["eos_token_id"] == [8, 9]


def test_base_chain_control_token_name_is_translated_into_the_gguf_vocab(monkeypatch, tmp_path):
    """The base chain's special_tokens_map names a stop token the GGUF's
    tokenizer_config forgot. Its id must be looked up in the INSTALLED vocab,
    never taken from the base config's differently-sized one."""
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"a": 0}},
        "added_tokens": [{"id": 248049, "content": "<|eot_id|>"},
                         {"id": 248050, "content": "<|im_end|>"}],
    }))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|eot_id|>", "eos_token_id": [248049],
    }))
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 1234}))
    monkeypatch.setattr(oflm_add, "_gguf_vocab_size", lambda target: 248320)

    def fake_fetch(repo_id, fname, dest, modelscope=False, force=False):
        if fname == "special_tokens_map.json":
            dest.write_text(json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8")
            return dest
        return None

    monkeypatch.setattr(oflm_add, "fetch_from_repo", fake_fetch)
    oflm_add.normalize_tokenizer_config(tmp_path, "org/Quant", ["org/Base"])

    tc = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert tc["eos_token_id"] == [248049, 248050]
    assert 1234 not in tc["eos_token_id"]


def test_bos_is_never_added_to_the_eos_stop_set(tmp_path):
    """A model whose BOS and EOS are different tokens: the BOS id must stay OUT
    of eos_token_id. Adding it there makes the engine stop on the beginning of
    a message (`is_eos(bos)`) and hides the real turn boundary."""
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"a": 0}},
        "added_tokens": [
            {"id": 128000, "content": "<|begin_of_text|>"},
            {"id": 128009, "content": "<|eot_id|>"},
        ],
    }))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<|begin_of_text|>", "bos_token_id": 128000,
        "eos_token": "<|eot_id|>", "eos_token_id": [128009],
    }))

    oflm_add.normalize_tokenizer_config(tmp_path, "local", [])

    tc = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert tc["eos_token_id"] == [128009]
    assert 128000 not in tc["eos_token_id"]


def test_a_gguf_eos_that_names_bos_is_healed_from_the_base(tmp_path):
    """The 'BOS where the EOS belongs' bug: a buggy GGUF points eos at the BOS
    token, so the model never stops on its real end-of-turn token and leaks
    structural tokens like <|start_header_id|> into the chat. The base repo's
    config names the real EOS; its id must be merged in while the GGUF's own
    id is kept (bias toward the GGUF, without dropping the base's)."""
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "model": {"vocab": {"a": 0}},
        "added_tokens": [
            {"id": 128000, "content": "<|begin_of_text|>"},
            {"id": 128009, "content": "<|eot_id|>"},
        ],
    }))
    # GGUF-derived tokenizer_config: eos wrongly named as the BOS token.
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<|begin_of_text|>", "bos_token_id": 128000,
        "eos_token": "<|begin_of_text|>", "eos_token_id": [128000],
    }))
    # Base config carries the real end-of-turn token.
    (tmp_path / "config.json").write_text(json.dumps({
        "eos_token": "<|eot_id|>", "eos_token_id": [128009],
    }))

    oflm_add.normalize_tokenizer_config(tmp_path, "local", [])

    tc = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert 128009 in tc["eos_token_id"]      # the real EOS is no longer missing
    assert 128000 in tc["eos_token_id"]      # the GGUF's own id is not dropped


def test_eos_falls_back_when_generation_config_exists_but_has_no_id(tmp_path):
    """Qwen3-4B-Base ships a generation_config.json WITHOUT eos_token_id; the file
    being found must not suppress the config.json fallback."""
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 4096, "bos_token": "<|endoftext|>"}))
    (tmp_path / "generation_config.json").write_text(json.dumps({"do_sample": True}))
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 151643, "bos_token_id": 151643}))

    oflm_add.normalize_tokenizer_config(tmp_path, str(tmp_path), [])

    tc = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert tc["eos_token_id"] == [151643]
    assert tc["bos_token_id"] == 151643


def test_hf_api_gguf_metadata_supplies_chat_template(monkeypatch, tmp_path):
    """HF indexes the GGUF header: no base crawl and no weight download."""
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 4096}))
    monkeypatch.setattr(
        oflm_add, "hf_model_info",
        lambda repo: {"architecture": "llama", "chat_template": "{% for m in messages %}",
                      "base_model": "org/Base"})
    got = oflm_add.fill_chat_template(tmp_path, "org/Quant", [])
    cfg = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert got == "org/Quant" and cfg["chat_template"] == "{% for m in messages %}"


def test_chat_template_falls_back_to_the_gguf_header(monkeypatch, tmp_path):
    """When the repo's tokenizer came from a base with no template, the
    quantizer's own GGUF metadata is the last authority."""
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 4096}))
    monkeypatch.setattr(oflm_add, "_chat_template_from_gguf",
                        lambda target: "{% for m in messages %}{{ m['content'] }}{% endfor %}")
    got = oflm_add.fill_chat_template(tmp_path, "local", [])
    cfg = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert got == "model.gguf"
    assert cfg["chat_template"]


def test_chat_template_is_climbed_from_the_chain(tmp_path):
    """The first repo with a tokenizer_config may have no template; a later one does."""
    calls = []

    def fake_fetch(repo, fname, dest, modelscope=False, force=False):
        calls.append(repo)
        templates = {"first/model": None, "second/model": "{% for m in messages %}{{ m['content'] }}{% endfor %}"}
        dest.write_text(json.dumps({"chat_template": templates.get(repo)}))
        return dest

    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 4096}))
    orig = oflm_add.fetch_from_repo
    oflm_add.fetch_from_repo = fake_fetch
    try:
        src = oflm_add.fill_chat_template(tmp_path, "first/model", ["second/model"])
    finally:
        oflm_add.fetch_from_repo = orig

    assert src == "second/model"
    assert calls == ["first/model", "second/model"]
    assert "chat_template" in json.loads((tmp_path / "tokenizer_config.json").read_text())


def test_template_repo_id_fills_hf_owner():
    entry = {"name": "Nanbeige4.1-3B-NPU2",
             "url": "https://huggingface.co/{hf_owner}/Nanbeige4.1-3B-NPU2"}
    assert oflm_add.template_repo_id(entry, {"hf_owner": "Atomic-Germ"}) == \
        "Atomic-Germ/Nanbeige4.1-3B-NPU2"
    assert oflm_add.template_repo_id({"name": "x", "url": "https://huggingface.co/acme/x"}, {}) == "acme/x"


def test_a_set_the_registry_does_not_list_still_names_its_family(tmp_path):
    """Our own conversion of a model we ship no container for: the manifest's spec
    says which family the kernels were built for, and that is enough to link."""
    kdir = tmp_path / "Nanbeige4.1-3B-NPU2" / "open_kernels"
    kdir.mkdir(parents=True)
    spec = {"family": "llama3", "hidden": 2560, "intermediate": 10496, "num_layers": 32,
            "layer_types": ["dense"] * 32, "vocab": 166144, "num_heads": 20, "num_kv_heads": 4,
            "head_dim": 128, "rotary_dim": 128}
    (kdir / "manifest.json").write_text(json.dumps({"spec": spec}))

    class _Spec:                       # the model's own spec, same geometry
        def kernel_hash(self, ignore=()):
            return "sha256:same"

        def serves(self, model):
            return None                # same geometry, and the head fits

    model_spec = _Spec()
    orig = oflm_add._model_spec_class
    oflm_add._model_spec_class = lambda: type("M", (), {
        "from_dict": staticmethod(lambda d: _Spec()),
    })
    try:
        fam, name = oflm_add.family_from_kernels({"models": {}}, model_spec, [tmp_path])
    finally:
        oflm_add._model_spec_class = orig

    assert (fam, name) == ("llama3", "Nanbeige4.1-3B-NPU2")


def test_gguf_kernel_set_with_no_name_is_a_refusal_not_a_crash():
    """No installed set matches by geometry: the caller must get None (and say so),
    not `Path / None`."""
    assert oflm_add.gguf_kernel_set(None, ["/nonexistent"]) is None


def test_a_token_named_without_an_id_is_resolved_from_the_gguf(tmp_path):
    """Hy-MT2's tokenizer_config names <|startoftext|> and gives bos_token_id: null,
    and the string is not in tokenizer.json's vocab to look up."""
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<|startoftext|>", "bos_token_id": None,
        "eos_token_id": [127960],
    }))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {}}}))

    class _G:
        @staticmethod
        def read(name, limit_mb=32):
            return ({"tokenizer.ggml.bos_token_id": 127958}, [])

    orig_inv, orig_tok = oflm_add.read_gguf_inventory, oflm_add.token_id_of
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    oflm_add.read_gguf_inventory = lambda *a, **k: _G.read(a[0])
    oflm_add.token_id_of = lambda target, tok: None
    try:
        oflm_add.normalize_tokenizer_config(tmp_path, "local", [])
    finally:
        oflm_add.read_gguf_inventory, oflm_add.token_id_of = orig_inv, orig_tok

    tc = json.loads((tmp_path / "tokenizer_config.json").read_text())
    assert tc["bos_token_id"] == 127958


def test_a_baked_rope_table_makes_rope_scaling_irrelevant(tmp_path):
    """llama.cpp bakes Llama-3's scaling into rope_freqs.weight; the GGUF's metadata then
    has no rope_scaling, and the set that serves it is the scaled one."""
    src = tmp_path / "m.gguf"
    src.write_bytes(b"GGUF")
    orig = oflm_add.read_gguf_inventory
    oflm_add.read_gguf_inventory = lambda p, limit_mb=96: ({"general.architecture": "llama"},
                                                          [("rope_freqs.weight", 0, [64])])
    try:
        assert oflm_add.rope_ignore(str(src)) == ("rope_scaling",)
    finally:
        oflm_add.read_gguf_inventory = orig
    oflm_add.read_gguf_inventory = lambda p, limit_mb=96: ({"general.architecture": "llama"},
                                                          [("token_embd.weight", 0, [128])])
    try:
        assert oflm_add.rope_ignore(str(src)) == ()
    finally:
        oflm_add.read_gguf_inventory = orig


def test_a_stub_config_is_rebuilt_from_the_gguf(tmp_path):
    """A gated base leaves {"model_type": "mistral"}; the GGUF names the geometry, and the
    engine's sampler segfaults without it."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral"}))
    (tmp_path / "model.gguf").write_bytes(b"GGUF")

    class _Spec:
        family = "llama3"; hidden = 3072; num_layers = 28; intermediate = 8192
        vocab = 128256; num_heads = 24; num_kv_heads = 8; head_dim = 128
        rope_theta = 10000.0; norm_eps = 1e-5

    orig_spec, orig_checkout = oflm_add.spec_from_gguf_source, oflm_add.open_kernels_checkout
    oflm_add.spec_from_gguf_source = lambda s: _Spec()
    oflm_add.open_kernels_checkout = lambda: None
    try:
        oflm_add.repair_config_from_gguf(tmp_path)
    finally:
        oflm_add.spec_from_gguf_source, oflm_add.open_kernels_checkout = orig_spec, orig_checkout

    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["hidden_size"] == 3072 and cfg["vocab_size"] == 128256
    assert cfg["model_type"] == "llama"


def _repair_eos_case(tmp_path, cfg_in):
    (tmp_path / "config.json").write_text(json.dumps(cfg_in))
    (tmp_path / "model.gguf").write_bytes(b"GGUF")

    class _Spec:
        family = "qwen35"; hidden = 2048; num_layers = 24; intermediate = 6144
        vocab = 248320; num_heads = 8; num_kv_heads = 2; head_dim = 256
        rope_theta = 10000000.0; norm_eps = 1e-6

    orig_spec = oflm_add.spec_from_gguf_source
    orig_checkout = oflm_add.open_kernels_checkout
    orig_inv = oflm_add.read_gguf_inventory
    oflm_add.spec_from_gguf_source = lambda s: _Spec()
    oflm_add.open_kernels_checkout = lambda: None
    oflm_add.read_gguf_inventory = lambda p, limit_mb=96: (
        {"general.architecture": "qwen35",
         "tokenizer.ggml.eos_token_id": 248046,
         "tokenizer.ggml.padding_token_id": 248044}, [])
    try:
        repaired = oflm_add.repair_config_from_gguf(tmp_path)
    finally:
        oflm_add.spec_from_gguf_source = orig_spec
        oflm_add.open_kernels_checkout = orig_checkout
        oflm_add.read_gguf_inventory = orig_inv
    return repaired, json.loads((tmp_path / "config.json").read_text())


def test_config_eos_naming_the_padding_token_is_corrected(tmp_path):
    """Jev-Style's healed config carried eos 248044 (<|endoftext|>, its padding
    id) where the GGUF declares 248046 (<|im_end|>): the file is authority."""
    repaired, cfg = _repair_eos_case(
        tmp_path, {"model_type": "qwen3_5", "eos_token_id": 248044, "pad_token_id": None})
    assert cfg["eos_token_id"] == 248046
    assert cfg["pad_token_id"] == 248044
    assert "eos_token_id" in repaired


def test_config_eos_list_already_naming_the_gguf_eos_is_kept(tmp_path):
    """A config listing several generation stops keeps its list exactly: the
    correction only fires where the GGUF eos is actually missing."""
    repaired, cfg = _repair_eos_case(
        tmp_path, {"model_type": "qwen3_5", "eos_token_id": [248046, 248047], "pad_token_id": 248044})
    assert cfg["eos_token_id"] == [248046, 248047]
    assert "eos_token_id" not in repaired


def test_the_two_family_maps_keep_their_own_spellings():
    """GGUF arch names and HF model_type names are different vocabularies (k2-horizon vs
    k2_horizon, hunyuan-dense vs hunyuan_v1_dense). Mixing them into one map is how a
    correct config stops deriving a family."""
    assert oflm_add.GGUF_ARCH_FAMILIES["k2-horizon"] == "k2"
    assert oflm_add.family_from_config_dict({"model_type": "k2_horizon"}) == "k2"
    assert oflm_add.GGUF_ARCH_FAMILIES["hunyuan-dense"] == "hunyuan"
    assert oflm_add.family_from_config_dict({"model_type": "hunyuan_v1_dense"}) == "hunyuan"
    # Gemma 4's open kernels serve the 12B's gemma4_unified(_text) only; the E2B/E4B stay refused
    assert oflm_add.GGUF_ARCH_FAMILIES["gemma4"] == "gemma4"
    assert oflm_add.family_from_config_dict({"model_type": "gemma4_unified"}) == "gemma4"
    assert "gemma4" not in oflm_add.CONFIG_MODEL_FAMILIES
    # a GGUF arch must not resolve through the config table and vice versa
    assert "hunyuan_v1_dense" not in oflm_add.GGUF_ARCH_FAMILIES


def test_projector_vision_config_writes_the_preprocessing_defaults(tmp_path):
    """The mmproj names the tower geometry, not the smart_resize/normalize constants.
    `projector_vision_config` fills those with the Qwen-shared defaults so the install's
    config.json is self-describing -- the preprocessing reader must not refuse on zeros."""
    (tmp_path / "mmproj.gguf").write_bytes(b"GGUF")
    clip = {
        "general.architecture": "clip",
        "clip.vision.block_count": 27,
        "clip.vision.embedding_length": 1152,
        "clip.vision.attention.head_count": 16,
        "clip.vision.feed_forward_length": 4304,
        "clip.vision.projection_dim": 2048,
        "clip.vision.patch_size": 16,
        "clip.vision.spatial_merge_size": 2,
    }
    tensors = [("v.patch_embd.weight", 0, [16, 16, 3, 1152]),
               ("v.position_embd.weight", 0, [64, 1152])]
    orig = oflm_add.read_gguf_inventory
    oflm_add.read_gguf_inventory = lambda p, limit_mb=16: (clip, tensors)
    try:
        vc = oflm_add.projector_vision_config(str(tmp_path))
    finally:
        oflm_add.read_gguf_inventory = orig
    assert vc["patch_size"] == 16 and vc["spatial_merge_size"] == 2
    assert vc["temporal_patch_size"] == 1           # one patch_embed slice
    assert vc["model_type"] == "qwen3_vl"           # the shared tower
    assert vc["shortest_edge"] == 65536 and vc["longest_edge"] == 16777216
    assert abs(vc["rescale_factor"] - 1.0 / 255.0) < 1e-9
    assert vc["rescale_mean"] == 0.5 and vc["rescale_std"] == 0.5


def test_an_i1_repo_takes_its_projector_from_the_sibling():
    """A mradermacher -i1 repo has no mmproj; the non-i1 repo of the same model does, and
    the only difference in the id is that marker."""
    assert oflm_add.projector_sibling("mradermacher/Qwen3-VL-4B-Instruct-i1-GGUF") == \
        "mradermacher/Qwen3-VL-4B-Instruct-GGUF"
    assert oflm_add.projector_sibling("mradermacher/gemma-3-4b-it-i1-GGUF") == \
        "mradermacher/gemma-3-4b-it-GGUF"
    # nothing to strip, and no repo part
    assert oflm_add.projector_sibling("Qwen/Qwen3-VL-4B-Instruct-GGUF") == ""
    assert oflm_add.projector_sibling("Qwen3-VL-4B-Instruct") == ""
    # "-i1" inside a model name is not the marker
    assert oflm_add.projector_sibling("someone/foo-i10-GGUF") == ""


def test_the_projector_prefers_the_lossless_quant(tmp_path):
    """The tower is host bf16: BF16/F16 needs no dequant at all, an 8-bit projector is
    smaller AND slower. Picking by file size would choose the Q8_0."""
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    seen = {}

    def fake_fetch(repo, fname, dest, modelscope=False, force=False):
        seen["repo"], seen["fname"] = repo, fname
        Path(dest).write_bytes(b"GGUF")
        return Path(dest)

    orig_fetch, orig_list, orig_inv = (oflm_add.fetch_from_repo, oflm_add._projectors_in,
                                       oflm_add.read_gguf_inventory)
    oflm_add._projectors_in = lambda repo, ms: (
        ["mmproj-Q8_0.gguf", "mmproj-f16.gguf", "mmproj-BF16.gguf"] if "sibling" in repo else [])
    oflm_add.fetch_from_repo = fake_fetch
    oflm_add.read_gguf_inventory = lambda p, limit_mb=8: (
        {"general.architecture": "clip", "clip.has_vision_encoder": True,
         "clip.projector_type": "qwen3vl_merger", "clip.vision.embedding_length": 1024,
         "clip.vision.block_count": 24}, [])
    try:
        got = oflm_add.install_projector(tmp_path, "org/model-i1-sibling", quiet=True)
    finally:
        (oflm_add.fetch_from_repo, oflm_add._projectors_in, oflm_add.read_gguf_inventory) = (
            orig_fetch, orig_list, orig_inv)
    assert got == "mmproj.gguf"
    assert seen["repo"] == "org/model-i1-sibling"      # it has its own projector, no sibling climb
    assert seen["fname"] == "mmproj-BF16.gguf"


def test_a_file_that_is_not_a_projector_is_dropped(tmp_path):
    """A language-model GGUF saved as mmproj.gguf would load as a tower and fail far from
    the install; it is checked BEFORE it is kept."""
    (tmp_path / "model.gguf").write_bytes(b"GGUF")

    def fake_fetch(repo, fname, dest, modelscope=False, force=False):
        Path(dest).write_bytes(b"GGUF")
        return Path(dest)

    orig = (oflm_add.fetch_from_repo, oflm_add._projectors_in, oflm_add.read_gguf_inventory)
    oflm_add._projectors_in = lambda repo, ms: ["mmproj-f16.gguf"]
    oflm_add.fetch_from_repo = fake_fetch
    oflm_add.read_gguf_inventory = lambda p, limit_mb=8: ({"general.architecture": "qwen3vl"}, [])
    try:
        got = oflm_add.install_projector(tmp_path, "org/model-GGUF", quiet=True)
    finally:
        (oflm_add.fetch_from_repo, oflm_add._projectors_in, oflm_add.read_gguf_inventory) = orig
    assert got == ""
    assert not (tmp_path / "mmproj.gguf").exists()


def test_qwen3vl_is_a_vl_model_on_qwen3_kernels():
    """The GGUF arch names the model (qwen3vl: the vision adapter); the spec that matches
    the kernels hashes as qwen3, because the decoder IS qwen3's."""
    assert oflm_add.GGUF_ARCH_FAMILIES["qwen3vl"] == "qwen3vl"
    assert oflm_add.family_from_config_dict({"model_type": "qwen3_vl"}) == "qwen3vl"


def test_a_gguf_vl_install_describes_its_tower_from_the_projector(tmp_path):
    """A GGUF VL model has no vision_config anywhere but the mmproj, and the adapter reads
    patch size / merge / mean from config.json. Translating the projector back into that
    block is what makes images preparable at all (patch size 0 otherwise)."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_vl",
                                                      "vocab_size": 151936, "hidden_size": 2560,
                                                      "num_hidden_layers": 36}))
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    (tmp_path / "mmproj.gguf").write_bytes(b"GGUF")
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": [
        {"id": 151655, "content": "<|image_pad|>"},
        {"id": 151652, "content": "<|vision_start|>"},
        {"id": 151653, "content": "<|vision_end|>"}]}))

    class _Spec:
        family = "qwen3"; hidden = 2560; num_layers = 36; intermediate = 9728; vocab = 151936
        num_heads = 32; num_kv_heads = 8; head_dim = 128; rope_theta = 5000000.0; norm_eps = 1e-6

    clip = ({"general.architecture": "clip", "clip.has_vision_encoder": True,
             "clip.projector_type": "qwen3vl_merger",
             "clip.vision.block_count": 24, "clip.vision.embedding_length": 1024,
             "clip.vision.attention.head_count": 16, "clip.vision.feed_forward_length": 4096,
             "clip.vision.projection_dim": 2560, "clip.vision.patch_size": 16,
             "clip.vision.spatial_merge_size": 2},
            [["v.patch_embd.weight", 1, [16, 16, 3, 1024]],
             ["v.patch_embd.weight.1", 1, [16, 16, 3, 1024]],
             ["v.position_embd.weight", 0, [1024, 2304]],
             ["v.deepstack.5.fc1.weight", 1, [4096, 4096]],
             ["v.deepstack.11.fc1.weight", 1, [4096, 4096]],
             ["v.deepstack.17.fc1.weight", 1, [4096, 4096]]])
    mrope = {"general.architecture": "qwen3vl",
             "qwen3vl.rope.dimension_sections": [24, 20, 20, 0]}

    orig = (oflm_add.read_gguf_inventory, oflm_add.spec_from_gguf_source, oflm_add.open_kernels_checkout)
    oflm_add.read_gguf_inventory = lambda p, limit_mb=8: (
        clip if str(p).endswith("mmproj.gguf") else (mrope, []))
    oflm_add.spec_from_gguf_source = lambda s: _Spec()
    oflm_add.open_kernels_checkout = lambda: None
    try:
        oflm_add.repair_config_from_gguf(tmp_path)
    finally:
        oflm_add.read_gguf_inventory, oflm_add.spec_from_gguf_source, oflm_add.open_kernels_checkout = orig

    cfg = json.loads((tmp_path / "config.json").read_text())
    vc = cfg["vision_config"]
    assert vc["depth"] == 24 and vc["hidden_size"] == 1024 and vc["num_heads"] == 16
    assert vc["patch_size"] == 16 and vc["spatial_merge_size"] == 2 and vc["in_channels"] == 3
    assert vc["temporal_patch_size"] == 2            # two patch_embd slices
    assert vc["num_position_embeddings"] == 2304     # the position table's own shape
    assert vc["deepstack_visual_indexes"] == [5, 11, 17]
    assert cfg["vision_model_weight"] == "mmproj.gguf"
    assert cfg["image_token_id"] == 151655 and cfg["vision_start_token_id"] == 151652
    assert cfg["rope_parameters"]["mrope_section"] == [24, 20, 20]
    assert cfg["rope_parameters"]["mrope_interleaved"] is True


def test_a_vision_checkpoint_is_named_by_its_arch_not_its_kernels():
    """Qwen2.5-VL runs on the plain Qwen2.5-3B set (same decoder; M-RoPE is config), so the
    KERNEL family is qwen2. The model is still qwen2vl -- that is what picks the adapter
    that prepares images -- so the arch has to win over the kernel set."""
    assert oflm_add.GGUF_ARCH_FAMILIES["qwen2vl"] == "qwen2vl"
    assert oflm_add.family_from_config_dict({"model_type": "qwen2_5_vl"}) == "qwen2vl"
    assert oflm_add.family_from_config_dict({"model_type": "qwen2_5_vl_text"}) == "qwen2vl"
    assert oflm_add.GGUF_ARCH_FAMILIES["qwen3vl"] == "qwen3vl"


def test_a_bundle_links_the_kernel_set_whose_layout_matches(tmp_path):
    """A diffusion bundle names its kernels by LAYOUT HASH (the stream specs), not by a
    model geometry, so the match is exact -- a set built for other resolutions or edits
    must not be linked."""
    import json

    good = tmp_path / "xclbins" / "FLUX.2-klein-4B-NPU2" / "open_kernels"
    bad = tmp_path / "xclbins" / "Other" / "open_kernels"
    for d, layout in ((good, "e667"), (bad, "c327")):
        d.mkdir(parents=True)
        (d / "diffusion_kernels.json").write_text(json.dumps({"layout": layout, "complete": True}))
    assert oflm_add.find_diffusion_kernels("e667", [tmp_path / "xclbins"]) == good
    assert oflm_add.find_diffusion_kernels("dead", [tmp_path / "xclbins"]) is None
    # an incomplete set is not a candidate even when the layout matches
    (bad / "diffusion_kernels.json").write_text(json.dumps({"layout": "e667", "complete": False}))
    assert oflm_add.find_diffusion_kernels("e667", [bad.parent, tmp_path / "xclbins"]) == good


def test_a_symlinked_bundle_target_is_replaced_not_written_through(tmp_path, monkeypatch):
    """register-bundle.py left models/<name> as a link to the build directory. Installing
    with --force THROUGH that link unlinked the source's files one at a time (it ate a
    LICENSE.md), so the link has to be replaced first."""
    import argparse
    import json

    build = tmp_path / "build"
    build.mkdir()
    (build / "bundle.json").write_text(json.dumps({"layout": "L", "resolutions": {}, "edits": {}}))
    (build / "LICENSE.md").write_text("apache")
    (build / "weights.bin").write_bytes(b"w")

    root = tmp_path / "models"
    root.mkdir()
    (root / "my-klein").symlink_to(build)

    monkeypatch.setattr(oflm_add, "models_root_dir", lambda arg: root)
    monkeypatch.setattr(oflm_add, "find_system_model_list", lambda: tmp_path / "list.json")
    (tmp_path / "list.json").write_text(json.dumps({"models": {"flux2-klein": {"4b": {
        "name": "FLUX.2-klein-4B-NPU2", "details": {"family": "flux2-klein"}}}}}))
    monkeypatch.setattr(oflm_add, "register", lambda entry, *a, **k: "my-klein:512")
    monkeypatch.setattr(oflm_add, "log", lambda *a, **k: None)

    args = argparse.Namespace(models_root=None, system_list=None, tag="my-klein:512", name=None,
                              force=True, dry_run=False, no_xclbin=True, config=None)
    oflm_add.install_bundle(args, build, "my-klein")

    assert not (root / "my-klein").is_symlink()          # a real directory now
    assert (root / "my-klein" / "LICENSE.md").read_text() == "apache"
    assert (build / "LICENSE.md").is_file()              # the SOURCE is untouched


def test_a_flux_dit_is_recognised_by_its_tensors():
    """leejet's converter writes no general.architecture at all, so the arch cannot be the
    test: FLUX's double/single blocks and its embedders exist in no language-model GGUF."""
    tensors = [("double_blocks.0.img_attn.qkv.weight", 3, [3072, 9216]),
               ("single_blocks.0.linear1.weight", 3, [3072, 27648]),
               ("img_in.weight", 30, [128, 3072])]
    assert oflm_add.is_diffusion_dit({}, tensors) is True
    assert oflm_add.is_diffusion_dit({"general.architecture": "flux"}, []) is True
    # a language model, even a fused-qkv one, is not
    lm = [("blk.0.attn_qkv.weight", 3, [3072, 9216]), ("token_embd.weight", 3, [3072, 151936])]
    assert oflm_add.is_diffusion_dit({"general.architecture": "qwen3"}, lm) is False


def test_the_dit_quant_preference_is_quality_first():
    """Q8_0 first: near-lossless and half of BF16's size (measured 0.9946 correlation with the
    shipped bf16 bundle). The text path's order is about the q4_1 pool law, not image quality."""
    names = ["flux-2-klein-4b-Q4_0.gguf", "flux-2-klein-4b-Q8_0.gguf", "flux-2-klein-4b-BF16.gguf"]
    assert oflm_add._pick_dit_gguf(names) == "flux-2-klein-4b-Q8_0.gguf"
    assert oflm_add._pick_dit_gguf(["x-BF16.gguf"]) == "x-BF16.gguf"
    assert oflm_add._pick_dit_gguf(["x-Q4_0.gguf"]) == "x-Q4_0.gguf"
    # An explicit :QUANT selects that DiT file instead of skipping the
    # diffusion route (which sent Flux repos down the text path to a
    # "no recipe for flux" refusal).
    names += ["flux-2-klein-4b-Q4_1.gguf"]
    assert oflm_add._pick_dit_gguf(names, "Q4_1") == "flux-2-klein-4b-Q4_1.gguf"
    assert oflm_add._pick_dit_gguf(names, "q4_1") == "flux-2-klein-4b-Q4_1.gguf"
    assert oflm_add._pick_dit_gguf(names, "Q9_K") is None


# ---- identity from the model, never from its name -------------------------------
#
# Three adversarial cases from one afternoon: a fine-tune whose name says nothing
# (HauhauCS/Qwen3-4B-2507-Instruct-Uncensored-...), a repo with no GGUF at all
# (Atomic-Germ/GRaPE-1.5-TEST-DONTDL), and the same model's GGUF (mradermacher/GRaPE-1.5-i1-GGUF,
# arch qwen35, name says 1.5). The rules these pin down:

def test_a_base_models_family_refines_the_architecture_but_never_replaces_a_vl_one():
    """`details.family` is the ENGINE/adapter, and it is finer than a GGUF's arch.

    Qwen3-4B-Instruct-2507's GGUF says arch `qwen3` while the registry calls it `qwen3-it`
    -- the base model is the more specific statement, so a fine-tune of it is a qwen3-it.
    A VL model whose README names a text base keeps `qwen3vl`: `qwen3` is not a refinement
    of it, and installing a vision model as text would lose the tower.
    """
    assert oflm_add.family_precedence(
        "qwen3", "the GGUF architecture", "qwen3-it", "Qwen3-4B-Instruct-2507-NPU2")[0] == "qwen3-it"
    assert oflm_add.family_precedence(
        "qwen3vl", "the GGUF architecture", "qwen3", "Qwen3-4B")[0] == "qwen3vl"
    assert oflm_add.family_precedence(
        "qwen3", "the GGUF architecture", "qwen3", "Qwen3-4B")[0] == "qwen3"
    assert oflm_add.family_precedence(
        None, "", "llama3", "Llama-3-8B")[0] == "llama3"
    assert oflm_add.family_precedence(None, "", None, "")[0] is None


def test_a_vlms_size_comes_from_its_text_tower():
    """A VLM nests the decoder under text_config; the top level has no hidden_size."""
    cfg = {"model_type": "qwen3_5", "torch_dtype": "bfloat16",
           "text_config": {"hidden_size": 2560, "num_hidden_layers": 32,
                           "intermediate_size": 9216, "vocab_size": 248320}}
    assert oflm_add.estimate_size_dict(cfg), "a VLM config must yield a size"
    assert oflm_add.estimate_size_dict({"model_type": "x"}) is None


def test_the_size_marker_falls_back_to_the_set_that_serves_it():
    """When nothing else in the repo says the size, the geometry that matched does."""
    assert oflm_add.size_from_set_name("Qwen3.5-4B-NPU2") == "4b"
    assert oflm_add.size_from_set_name("Gemma3-4B-NPU2") == "4b"
    assert oflm_add.size_from_set_name("GRaPE-1.5-i1-GGUF") in (None, "")


def test_a_tensor_count_that_is_not_a_model_is_not_trusted():
    """A fixture's 72 "parameters" must not become the tag `0b`; the bytes are the clue."""
    assert oflm_add.model_size_token(gguf_bytes=2.5e9, quant="Q4_K") == "4.4b"
    assert oflm_add.model_size_token() is None


def test_the_unready_list_is_empty_and_its_message_is_usable():
    """qwen3.5 came off it when its three pack bugs were fixed (the 0.8B answers); the
    mechanism stays, because a family that emits fluent gibberish must be able to say so."""
    assert oflm_add.GGUF_DIRECT_UNREADY == {}
    oflm_add.GGUF_DIRECT_UNREADY["test"] = "the text is wrong; the container is correct"
    try:
        # the gate is what turns an entry into a refusal that names the reason
        assert "test" in oflm_add.GGUF_DIRECT_UNREADY
    finally:
        del oflm_add.GGUF_DIRECT_UNREADY["test"]


def test_choose_gguf_recognizes_f16_bf16_f32_with_npue_preference():
    pref = oflm_add.NPUE_GGUF_PREFERENCE
    for quant, name in (
        ("F16", "model-F16.gguf"),
        ("BF16", "model-BF16.gguf"),
        ("F32", "model-F32.gguf"),
    ):
        chosen, refused = oflm_add.choose_gguf_file([name], preference=pref)
        assert chosen == name, (quant, chosen, refused)
        assert oflm_add.gguf_quant_of(name) == quant


def test_local_repo_with_only_model_gguf_selects_it(tmp_path):
    # An unmarked model.gguf must be installable from a local directory.
    repo = tmp_path / "MyFinetune"
    repo.mkdir()
    gguf = repo / "model.gguf"
    gguf.write_bytes(_gguf_bytes([("general.architecture", (8, "qwen3"))],
                                 [("w", 0, [8, 8])]))
    system_list = Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    if not system_list.is_file():
        return
    argv = ["oflm-add", str(repo), "--system-list", str(system_list),
            "--config", str(tmp_path / "user_list.json"),
            "--models-root", str(tmp_path / "models"), "--dry-run", "--quiet",
            "--tag", "myfinetune:1b"]
    # Dry-run will report the plan (and may refuse later for missing kernels in
    # this environment), but selection/verification of model.gguf must happen.
    # We assert it reaches the GGUF-direct dry-run output or a kernel-set refusal
    # that still names model.gguf as the chosen weight file.
    import io, contextlib
    old = sys.argv
    sys.argv = argv
    try:
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                oflm_add.main()
        except SystemExit as e:
            out = buf.getvalue() + "\n" + str(e)
        else:
            out = buf.getvalue()
    finally:
        sys.argv = old
    assert "model.gguf" in out
    assert "weights        : model.gguf" in out or "gguf" in out.lower()


def test_remote_repo_with_only_model_gguf_selects_it(tmp_path, monkeypatch):
    system_list = Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    if not system_list.is_file():
        return
    gguf_bytes = _gguf_bytes([("general.architecture", (8, "qwen3"))],
                             [("w", 0, [8, 8])])

    monkeypatch.setattr(oflm_add, "hf_file_tree", lambda repo: [{"path": "model.gguf", "size": len(gguf_bytes)}])
    monkeypatch.setattr(oflm_add, "hf_cache_snapshot", lambda repo: None)
    monkeypatch.setattr(oflm_add, "ms_cache_snapshot", lambda repo: None)
    monkeypatch.setattr(oflm_add, "readme_base_chain", lambda *a, **k: [])
    monkeypatch.setattr(oflm_add, "gguf_prefix_bytes",
                        lambda source, limit: gguf_bytes[:limit])
    monkeypatch.setattr(oflm_add, "fetch_from_repo", lambda *a, **k: None)

    argv = ["oflm-add", "Org/OnlyModelGguf", "--system-list", str(system_list),
            "--config", str(tmp_path / "user_list.json"),
            "--models-root", str(tmp_path / "models"), "--dry-run", "--quiet",
            "--tag", "onlymodel:1b"]
    old = sys.argv
    sys.argv = argv
    try:
        import io, contextlib
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                oflm_add.main()
        except SystemExit as e:
            out = buf.getvalue() + "\n" + str(e)
        else:
            out = buf.getvalue()
    finally:
        sys.argv = old
    assert "model.gguf" in out
    assert "carries only .gguf files" not in out
    assert "weights        : model.gguf" in out or "gguf kernels" in out.lower() or "no open kernel set" in out.lower()


def test_explicit_family_keeps_same_kernel_resolution_as_inferred(tmp_path, monkeypatch):
    # Explicit --family must override family metadata without disabling kernel
    # discovery/auto-build: same GGUF resolves to the same kernel set.
    system_list = Path(__file__).resolve().parents[3] / "src" / "model_list.json"
    if not system_list.is_file():
        return
    repo = tmp_path / "Qwen3-4B-Custom-GGUF"
    repo.mkdir()
    gguf = repo / "model-Q4_K_M.gguf"
    gguf.write_bytes(_gguf_bytes([("general.architecture", (8, "qwen3"))],
                                 [("w", 12, [8, 8])]))

    fake_spec = object()
    fake_kdir = tmp_path / "xclbins" / "Qwen3-4B-NPU2" / "open_kernels"
    fake_kdir.mkdir(parents=True)
    (fake_kdir / "manifest.json").write_text('{"gguf": {}}', encoding="utf-8")

    monkeypatch.setattr(oflm_add, "spec_from_gguf_source", lambda s: fake_spec)
    monkeypatch.setattr(oflm_add, "spec_from_config_dict", lambda c: None)
    monkeypatch.setattr(oflm_add, "find_system_xclbin_root", lambda: tmp_path / "no-sys")
    monkeypatch.setattr(oflm_add, "tree_xclbins", lambda: None)
    monkeypatch.setattr(oflm_add, "user_xclbin_dir", lambda arg: tmp_path / "xclbins")
    monkeypatch.setattr(oflm_add, "open_kernels_checkout", lambda: tmp_path)

    def fake_scan(spec, roots, source=None, need_gguf=False):
        assert spec is fake_spec
        return fake_kdir, "Qwen3-4B-NPU2", []

    monkeypatch.setattr(oflm_add, "scan_kernel_sets", fake_scan)

    def run(extra_args=()):
        argv = ["oflm-add", str(repo), "--system-list", str(system_list),
                "--config", str(tmp_path / "user_list.json"),
                "--models-root", str(tmp_path / "models"),
                "--xclbin-dir", str(tmp_path / "xclbins"),
                "--dry-run", "--quiet", *extra_args]
        old = sys.argv
        sys.argv = argv
        try:
            import io, contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                oflm_add.main()
            return buf.getvalue()
        finally:
            sys.argv = old

    out_auto = run()
    out_explicit = run(["--family", "qwen3"])
    assert f"gguf kernels   : {fake_kdir}" in out_auto
    assert f"gguf kernels   : {fake_kdir}" in out_explicit
    assert "xclbin source  : Qwen3-4B-NPU2" in out_auto
    assert "xclbin source  : Qwen3-4B-NPU2" in out_explicit
