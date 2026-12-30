// ============================================================
// op_qkv_rope_rknn (RK3588): 用 RKNN-Toolkit2 编译的 .rknn 子图执行
// decode 的 QKV 投影 + bias + RoPE。
//
// 模型由 scripts/convert_qkv_rope_rknn.py 离线生成：
//   输入 x[1,hidden] / cos_row[1,head_dim/2] / sin_row[1,head_dim/2]
//   输出 q_out[1,hidden] / k_out[1,kv_dim] / v_out[1,kv_dim]
//
// 默认关闭；RKLLM_QKV_ROPE_RKNN=1（或 on/true）时启用，
// 文件缺失或初始化失败返回 nullptr，调用方回落原路径。
// ============================================================

#include "ops/op_qkv_rope_rknn.h"

#include "core/half.h"
#include "rknn_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool qkv_rope_rknn_enabled_by_env() {
    const char* v = std::getenv("RKLLM_QKV_ROPE_RKNN");
    if (!v || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 ||
           std::strcmp(v, "ON") == 0 || std::strcmp(v, "npu") == 0 ||
           std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0;
}

class RknnQkvRope final : public IQkvRopeRknn {
public:
    ~RknnQkvRope() override { destroy(); }

    bool init(const std::string& model_path) {
        int ret = rknn_init(&ctx_, const_cast<char*>(model_path.c_str()), 0, 0, nullptr);
        if (ret < 0) {
            std::fprintf(stderr, "[qkv-rope-rknn] rknn_init failed ret=%d path=%s\n",
                         ret, model_path.c_str());
            ctx_ = 0;
            return false;
        }

        rknn_input_output_num io_num{};
        ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
        if (ret < 0 || io_num.n_input != kNumInputs || io_num.n_output != kNumOutputs) {
            std::fprintf(stderr,
                         "[qkv-rope-rknn] unexpected io num ret=%d in=%u out=%u\n",
                         ret, io_num.n_input, io_num.n_output);
            destroy();
            return false;
        }

        for (uint32_t i = 0; i < kNumInputs; ++i) {
            std::memset(&input_attr_[i], 0, sizeof(rknn_tensor_attr));
            input_attr_[i].index = i;
            ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr_[i],
                             sizeof(rknn_tensor_attr));
            if (ret < 0) {
                std::fprintf(stderr, "[qkv-rope-rknn] query input %u failed ret=%d\n", i, ret);
                destroy();
                return false;
            }
        }
        for (uint32_t i = 0; i < kNumOutputs; ++i) {
            std::memset(&output_attr_[i], 0, sizeof(rknn_tensor_attr));
            output_attr_[i].index = i;
            ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attr_[i],
                             sizeof(rknn_tensor_attr));
            if (ret < 0) {
                std::fprintf(stderr, "[qkv-rope-rknn] query output %u failed ret=%d\n", i, ret);
                destroy();
                return false;
            }
        }

        hidden_ = static_cast<int>(input_attr_[0].n_elems);
        half_ = static_cast<int>(input_attr_[1].n_elems);
        kv_dim_ = static_cast<int>(output_attr_[1].n_elems);
        if (hidden_ <= 0 || half_ <= 0 || kv_dim_ <= 0 ||
            static_cast<int>(output_attr_[0].n_elems) != hidden_ ||
            static_cast<int>(output_attr_[2].n_elems) != kv_dim_) {
            std::fprintf(stderr,
                         "[qkv-rope-rknn] bad shapes hidden=%u half=%u kv_dim=%u\n",
                         input_attr_[0].n_elems, input_attr_[1].n_elems,
                         output_attr_[1].n_elems);
            destroy();
            return false;
        }

        in_x_buf_.resize(input_attr_[0].n_elems);
        in_cos_buf_.resize(input_attr_[1].n_elems);
        in_sin_buf_.resize(input_attr_[2].n_elems);
        raw_out_.resize(kNumOutputs);

        valid_ = true;
        std::fprintf(stderr,
                     "[qkv-rope-rknn] loaded %s hidden=%d half=%d kv_dim=%d\n",
                     model_path.c_str(), hidden_, half_, kv_dim_);
        return true;
    }

    bool forward(const uint16_t* x_f16,
                 const float* cos_row,
                 const float* sin_row,
                 float* q_out,
                 float* k_out,
                 float* v_out) override {
        if (!valid_ || !ctx_ || !x_f16 || !cos_row || !sin_row ||
            !q_out || !k_out || !v_out) {
            return false;
        }

        rknn_input inputs[kNumInputs]{};
        for (uint32_t i = 0; i < kNumInputs; ++i) {
            fill_input(i, x_f16, cos_row, sin_row, inputs);
        }
        int ret = rknn_inputs_set(ctx_, kNumInputs, inputs);
        if (ret < 0) {
            std::fprintf(stderr, "[qkv-rope-rknn] inputs_set failed ret=%d\n", ret);
            return false;
        }
        ret = rknn_run(ctx_, nullptr);
        if (ret < 0) {
            std::fprintf(stderr, "[qkv-rope-rknn] run failed ret=%d\n", ret);
            return false;
        }
        rknn_output outputs[kNumOutputs]{};
        for (uint32_t i = 0; i < kNumOutputs; ++i) {
            outputs[i].want_float = 1;
            outputs[i].is_prealloc = 0;
            outputs[i].index = i;
        }
        ret = rknn_outputs_get(ctx_, kNumOutputs, outputs, nullptr);
        if (ret < 0) {
            std::fprintf(stderr, "[qkv-rope-rknn] outputs_get failed ret=%d\n", ret);
            return false;
        }
        if (outputs[0].size < (uint32_t)hidden_ * sizeof(float) ||
            outputs[1].size < (uint32_t)kv_dim_ * sizeof(float) ||
            outputs[2].size < (uint32_t)kv_dim_ * sizeof(float)) {
            std::fprintf(stderr, "[qkv-rope-rknn] bad output size %u/%u/%u\n",
                         outputs[0].size, outputs[1].size, outputs[2].size);
            rknn_outputs_release(ctx_, kNumOutputs, outputs);
            return false;
        }
        std::memcpy(q_out, outputs[0].buf, (size_t)hidden_ * sizeof(float));
        std::memcpy(k_out, outputs[1].buf, (size_t)kv_dim_ * sizeof(float));
        std::memcpy(v_out, outputs[2].buf, (size_t)kv_dim_ * sizeof(float));
        rknn_outputs_release(ctx_, kNumOutputs, outputs);
        return true;
    }

    void destroy() override {
        if (ctx_) {
            rknn_destroy(ctx_);
            ctx_ = 0;
        }
        valid_ = false;
        hidden_ = 0;
        half_ = 0;
        kv_dim_ = 0;
    }

    int hidden() const { return hidden_; }
    int kv_dim() const { return kv_dim_; }
    int half_dim() const { return half_; }

private:
    static constexpr uint32_t kNumInputs = 3;
    static constexpr uint32_t kNumOutputs = 3;

    void fill_input(uint32_t index,
                    const uint16_t* x_f16,
                    const float* cos_row,
                    const float* sin_row,
                    rknn_input inputs[kNumInputs]) {
        const rknn_tensor_attr& attr = input_attr_[index];
        const bool want_f16 = (attr.type == RKNN_TENSOR_FLOAT16);
        void* buf = nullptr;
        uint32_t bytes = 0;
        if (index == 0) {
            if (want_f16) {
                if (in_x_buf_.size() != attr.n_elems) in_x_buf_.resize(attr.n_elems);
                std::memcpy(in_x_buf_.data(), x_f16, (size_t)attr.n_elems * sizeof(uint16_t));
                buf = in_x_buf_.data();
                bytes = attr.n_elems * 2;
            } else {
                if (in_f32_[0].size() != attr.n_elems) in_f32_[0].resize(attr.n_elems);
                for (uint32_t i = 0; i < attr.n_elems; ++i) {
                    in_f32_[0][i] = f16_to_f32(x_f16[i]);
                }
                buf = in_f32_[0].data();
                bytes = attr.n_elems * sizeof(float);
            }
        } else {
            const float* src = (index == 1) ? cos_row : sin_row;
            if (want_f16) {
                std::vector<uint16_t>& v = (index == 1) ? in_cos_buf_ : in_sin_buf_;
                if (v.size() != attr.n_elems) v.resize(attr.n_elems);
                for (uint32_t i = 0; i < attr.n_elems; ++i) v[i] = f32_to_f16(src[i]);
                buf = v.data();
                bytes = attr.n_elems * 2;
            } else {
                std::vector<float>& v = (index == 1) ? in_f32_[1] : in_f32_[2];
                if (v.size() != attr.n_elems) v.resize(attr.n_elems);
                std::memcpy(v.data(), src, (size_t)attr.n_elems * sizeof(float));
                buf = v.data();
                bytes = attr.n_elems * sizeof(float);
            }
        }
        inputs[index].index = index;
        inputs[index].buf = buf;
        inputs[index].size = bytes;
        inputs[index].pass_through = 0;
        inputs[index].type = want_f16 ? RKNN_TENSOR_FLOAT16 : RKNN_TENSOR_FLOAT32;
        inputs[index].fmt = RKNN_TENSOR_NHWC;
    }

    rknn_context ctx_ = 0;
    bool valid_ = false;
    int hidden_ = 0;
    int half_ = 0;
    int kv_dim_ = 0;
    rknn_tensor_attr input_attr_[kNumInputs]{};
    rknn_tensor_attr output_attr_[kNumOutputs]{};
    std::vector<uint16_t> in_x_buf_;
    std::vector<uint16_t> in_cos_buf_;
    std::vector<uint16_t> in_sin_buf_;
    std::vector<float> in_f32_[3];
    std::vector<void*> raw_out_;
};

}  // namespace

std::unique_ptr<IQkvRopeRknn> make_qkv_rope_rknn(const std::string& model_path) {
    if (!qkv_rope_rknn_enabled_by_env()) return nullptr;
    std::unique_ptr<RknnQkvRope> op(new RknnQkvRope());
    if (!op->init(model_path)) return nullptr;
    return op;
}
