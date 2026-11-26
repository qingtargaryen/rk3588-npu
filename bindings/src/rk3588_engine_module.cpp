#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#ifndef RK3588_ENGINE_SMOKE_TEST
#include "api/generation_config.h"
#include "api/llm_engine.h"
#include "ops/op_linear.h"
#endif

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

#ifndef RK3588_ENGINE_SMOKE_TEST
LinearBackend parse_linear_backend(const std::string& text) {
    std::string value = text;
    for (char& ch : value) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    if (value.empty() || value == "auto" || value == "npu") {
        return LinearBackend::NPU;
    }
    if (value == "cpu") {
        return LinearBackend::CPU;
    }
    if (value == "npu_single" || value == "single") {
        return LinearBackend::NPU_SINGLE;
    }
    if (value == "npu_sharded" || value == "sharded") {
        return LinearBackend::NPU_SHARDED;
    }
    throw std::invalid_argument("unsupported rk3588 backend: " + text);
}

// config.json 里解析出来的结构参数（Python 侧 model_spec.py 负责读文件和裁剪
// max_position）。缺省字段沿用 Qwen2Config 的默认值；传 None 就是纯默认。
Qwen2Config parse_qwen2_config(const py::object& value) {
    Qwen2Config cfg;
    if (value.is_none()) {
        return cfg;
    }
    const py::dict dict = value.cast<py::dict>();
    auto get_int = [&dict](const char* key, int& out) {
        if (dict.contains(key) && !dict[key].is_none()) {
            out = py::cast<int>(dict[key]);
        }
    };
    auto get_float = [&dict](const char* key, float& out) {
        if (dict.contains(key) && !dict[key].is_none()) {
            out = py::cast<float>(dict[key]);
        }
    };
    get_int("hidden_size", cfg.hidden_size);
    get_int("num_hidden_layers", cfg.num_hidden_layers);
    get_int("num_attention_heads", cfg.num_attention_heads);
    get_int("num_kv_heads", cfg.num_kv_heads);
    get_int("head_dim", cfg.head_dim);
    get_int("intermediate_size", cfg.intermediate_size);
    get_int("vocab_size", cfg.vocab_size);
    get_int("max_position", cfg.max_position);
    get_float("rms_norm_eps", cfg.rms_norm_eps);
    get_float("rope_theta", cfg.rope_theta);
    return cfg;
}
#endif

#ifdef RK3588_ENGINE_SMOKE_TEST
class PyRk3588Engine {
public:
    PyRk3588Engine() = default;

    void load(const std::string&, const std::string&, int, int, bool, bool) {}
    void reset() {}
    void destroy() {}
    std::vector<uint16_t> tokens_to_hidden(const std::vector<int>&) {
        throw std::runtime_error("rk3588 smoke test module: worker_core is disabled");
    }
    std::vector<uint16_t> hidden_forward(const std::vector<uint16_t>&, int, int) {
        throw std::runtime_error("rk3588 smoke test module: worker_core is disabled");
    }
    int hidden_to_token(const std::vector<uint16_t>&, int, int) {
        throw std::runtime_error("rk3588 smoke test module: worker_core is disabled");
    }
    py::dict generate(const std::vector<int>&, int, int, const std::vector<int>&) {
        throw std::runtime_error("rk3588 smoke test module: worker_core is disabled");
    }
};
#else
class PyRk3588Engine {
public:
    using KvState = LLMEngine::KvState;

    PyRk3588Engine() : engine_(std::make_unique<LLMEngine>()) {}

    void load(const std::string& model_dir,
              const std::string& backend,
              int layer_begin = 0,
              int layer_end = -1,
              bool include_embedding = true,
              bool include_final_norm_and_head = true,
              const py::object& config = py::none()) {
        const Qwen2Config cfg = parse_qwen2_config(config);
        std::fprintf(stderr,
                     "[bindings/rk3588_engine] load enter backend=%s model_dir=%s "
                     "hidden=%d layers=%d heads=%d/%d head_dim=%d inter=%d vocab=%d max_pos=%d\n",
                     backend.c_str(), model_dir.c_str(),
                     cfg.hidden_size, cfg.num_hidden_layers,
                     cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                     cfg.intermediate_size, cfg.vocab_size, cfg.max_position);
        const LinearBackend parsed = parse_linear_backend(backend);
        LLMEngine::PartitionConfig partition;
        partition.layer_begin = layer_begin;
        partition.layer_end = layer_end;
        partition.include_embedding = include_embedding;
        partition.include_final_norm_and_head = include_final_norm_and_head;
        if (!engine_->load(model_dir, parsed, partition, cfg)) {
            throw std::runtime_error("failed to load rk3588 worker model");
        }
        std::fprintf(stderr, "[bindings/rk3588_engine] load leave\n");
    }

    void reset() {
        engine_->reset();
    }

    void destroy() {
        engine_->destroy();
    }

    KvState snapshot_kv_state() const {
        return engine_->snapshot_kv_state();
    }

    void restore_kv_state(const KvState& state) {
        if (!engine_->restore_kv_state(state)) {
            throw std::runtime_error("restore_kv_state failed");
        }
    }

    std::vector<uint16_t> tokens_to_hidden(const std::vector<int>& input_ids) {
        std::vector<uint16_t> output;
        std::string error;
        if (!engine_->forward_tokens_to_hidden(input_ids, output, &error)) {
            throw std::runtime_error(error.empty() ? "tokens_to_hidden failed" : error);
        }
        return output;
    }

    std::vector<uint16_t> hidden_forward(const std::vector<uint16_t>& input_f16,
                                         int seq,
                                         int pos_base) {
        std::vector<uint16_t> output;
        std::string error;
        if (!engine_->forward_hidden_states(input_f16, seq, pos_base, output, &error)) {
            throw std::runtime_error(error.empty() ? "hidden_forward failed" : error);
        }
        return output;
    }

    int hidden_to_token(const std::vector<uint16_t>& input_f16,
                        int seq,
                        int pos_base) {
        int token_id = 0;
        std::string error;
        if (!engine_->forward_hidden_to_token(input_f16, seq, pos_base, token_id, &error)) {
            throw std::runtime_error(error.empty() ? "hidden_to_token failed" : error);
        }
        return token_id;
    }

    // 采样路径：temperature<=0 等价于 greedy；seed>=0 时按 (seed, 位置) 可复现。
    int hidden_to_token_sampled(const std::vector<uint16_t>& input_f16,
                                int seq,
                                int pos_base,
                                float temperature,
                                int top_k,
                                float top_p,
                                int64_t seed) {
        SamplingParams params;
        params.greedy = temperature <= 0.0f;
        params.temperature = temperature;
        params.top_k = top_k;
        params.top_p = top_p;
        params.seed = seed;
        int token_id = 0;
        std::string error;
        if (!engine_->forward_hidden_to_token_sampled(
                input_f16, seq, pos_base, params, token_id, &error)) {
            throw std::runtime_error(
                error.empty() ? "hidden_to_token_sampled failed" : error);
        }
        return token_id;
    }

    GenerationResult generate(const std::vector<int>& input_ids,
                              int max_new_tokens,
                              int repetition_window,
                              const std::vector<int>& stop_tokens) {
        std::fprintf(stderr,
                     "[bindings/rk3588_engine] generate enter input_tokens=%d max_new_tokens=%d\n",
                     static_cast<int>(input_ids.size()), max_new_tokens);
        GenerationConfig cfg;
        cfg.max_new_tokens = max_new_tokens;
        cfg.repetition_window = repetition_window;
        if (!stop_tokens.empty()) {
            cfg.stop_tokens = stop_tokens;
        }
        GenerationResult result = engine_->generate(input_ids, cfg, nullptr);
        std::fprintf(stderr,
                     "[bindings/rk3588_engine] generate leave output_tokens=%d\n",
                     static_cast<int>(result.output_ids.size()));
        return result;
    }

private:
    std::unique_ptr<LLMEngine> engine_;
};
#endif

}  // namespace

PYBIND11_MODULE(rk3588_engine, m) {
#ifdef RK3588_ENGINE_SMOKE_TEST
    m.doc() = "smoke test pybind11 binding for rk3588 module import";
    py::class_<PyRk3588Engine>(m, "Engine")
        .def(py::init<>())
        .def("load",
             &PyRk3588Engine::load,
             py::arg("model_dir"),
             py::arg("backend") = "npu",
             py::arg("layer_begin") = 0,
             py::arg("layer_end") = -1,
             py::arg("include_embedding") = true,
             py::arg("include_final_norm_and_head") = true)
        .def("reset", &PyRk3588Engine::reset)
        .def("destroy", &PyRk3588Engine::destroy)
        .def("tokens_to_hidden", &PyRk3588Engine::tokens_to_hidden)
        .def("hidden_forward", &PyRk3588Engine::hidden_forward)
        .def("hidden_to_token", &PyRk3588Engine::hidden_to_token)
        .def("generate",
             &PyRk3588Engine::generate,
             py::arg("input_ids"),
             py::arg("max_new_tokens") = 10,
             py::arg("repetition_window") = 6,
             py::arg("stop_tokens") = std::vector<int>{});
    m.def("ping", []() { return "rk3588_engine_smoke_ok"; });
#else
    m.doc() = "pybind11 binding for rk3588 worker LLMEngine";

    py::class_<KVCache::State>(m, "KvCacheState")
        .def(py::init<>())
        .def_readwrite("k_cache", &KVCache::State::k_cache)
        .def_readwrite("v_cache", &KVCache::State::v_cache)
        .def_readwrite("capacity", &KVCache::State::capacity)
        .def_readwrite("kv_dim", &KVCache::State::kv_dim)
        .def_readwrite("cur_pos", &KVCache::State::cur_pos);

    py::class_<Qwen2Model::KvState>(m, "KvState")
        .def(py::init<>())
        .def_readwrite("kv_cache", &Qwen2Model::KvState::kv_cache);

    py::class_<GenerationResult>(m, "GenerationResult")
        .def_readonly("output_ids", &GenerationResult::output_ids)
        .def_readonly("prefill_tokens", &GenerationResult::prefill_tokens)
        .def_readonly("decode_tokens", &GenerationResult::decode_tokens)
        .def_readonly("prefill_ms", &GenerationResult::prefill_ms)
        .def_readonly("decode_ms", &GenerationResult::decode_ms)
        .def_readonly("hit_stop", &GenerationResult::hit_stop)
        .def_readonly("hit_repetition", &GenerationResult::hit_repetition);

    py::class_<PyRk3588Engine>(m, "Engine")
        .def(py::init<>())
        .def("load",
             &PyRk3588Engine::load,
             py::arg("model_dir"),
             py::arg("backend") = "npu",
             py::arg("layer_begin") = 0,
             py::arg("layer_end") = -1,
             py::arg("include_embedding") = true,
             py::arg("include_final_norm_and_head") = true,
             py::arg("config") = py::none())
        .def("reset", &PyRk3588Engine::reset)
        .def("destroy", &PyRk3588Engine::destroy)
        .def("snapshot_kv_state", &PyRk3588Engine::snapshot_kv_state)
        .def("restore_kv_state", &PyRk3588Engine::restore_kv_state)
        .def("tokens_to_hidden", &PyRk3588Engine::tokens_to_hidden)
        .def("hidden_forward", &PyRk3588Engine::hidden_forward)
        .def("hidden_to_token", &PyRk3588Engine::hidden_to_token)
        .def("hidden_to_token_sampled",
             &PyRk3588Engine::hidden_to_token_sampled,
             py::arg("input_f16"),
             py::arg("seq"),
             py::arg("pos_base"),
             py::arg("temperature") = 1.0f,
             py::arg("top_k") = 0,
             py::arg("top_p") = 1.0f,
             py::arg("seed") = -1)
        .def("generate",
             &PyRk3588Engine::generate,
             py::arg("input_ids"),
             py::arg("max_new_tokens") = 10,
             py::arg("repetition_window") = 6,
             py::arg("stop_tokens") = std::vector<int>{});
#endif
}
