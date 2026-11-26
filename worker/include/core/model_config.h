#pragma once

// ============================================================
// 模型结构参数
// 目前只描述 Qwen2 系列；新增模型时可在同目录下加 xxx_config.h
// ============================================================

struct Qwen2Config {
    // Qwen2.5-3B-Instruct: hidden 2048, 36 层, 16 heads, intermediate 11008
    int   hidden_size          = 2048;
    int   num_hidden_layers    = 36;
    int   num_attention_heads  = 16;
    int   num_kv_heads         = 2;
    int   head_dim             = 128;   // hidden_size / num_attention_heads
    int   intermediate_size    = 11008;
    int   vocab_size           = 151936;
    float rms_norm_eps         = 1e-6f;
    float rope_theta           = 1000000.0f;  // config.json: rope_theta=1000000
    // 32768 时 board1 的 KV cache 要 0.6GB，板子只有 8GB，降到 16384 省一半
    int   max_position         = 16384;

    // 便捷派生量
    int kv_dim() const { return num_kv_heads * head_dim; }
};
