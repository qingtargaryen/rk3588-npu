cmake_minimum_required(VERSION 3.10)
project(rk3588_core CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 板端与 PC 共用的算子 / KV 实现。backend、model、api 仍留在各自外壳里。
add_library(core_common STATIC
    src/ops/op_rmsnorm.cpp
    src/ops/op_softmax.cpp
    src/ops/op_cast.cpp
    src/ops/op_embedding.cpp
    src/ops/op_attention.cpp
    src/model/kv_cache.cpp
    src/model/weight_loader.cpp
)

target_include_directories(core_common PUBLIC include)
target_link_libraries(core_common PUBLIC m pthread)
set_target_properties(core_common PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(core_common PRIVATE
        -O3 -ffast-math -funroll-loops -march=armv8.2-a+fp16)
else()
    target_compile_options(core_common PRIVATE -O3 -ffast-math -funroll-loops)
endif()
