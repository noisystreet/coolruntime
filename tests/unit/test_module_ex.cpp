// SPDX-FileCopyrightText: 2026 COOLRuntime contributors
// SPDX-License-Identifier: MIT

/*
 * coolModuleLoadDataEx（TODO B.4）：带 JIT 选项的模块载入。
 *
 * 重点不是「能载入」，而是四条边界都**指向正确的错**：
 *   1. 零选项路径等价 coolModuleLoadData（能载入、能卸载）；
 *   2. options 与 optionValues 只给一个 → InvalidValue，且**不写** *module
 *      （静默忽略会掩盖调用方的 bug）；
 *   3. module / image 为 NULL → InvalidValue；
 *   4. 真带 coolJitOptimizationLevel 时驱动接受该选项（不是「收了参数但不生效」）。
 *
 * 用一段最小 PTX 自给自足，不依赖 EDG / hacc 的产物 —— 这条测的是 coolrt 的接口语义。
 */
#include <cstdint>

#include "cool/cool_runtime_api.h"

#include "support/check.hpp"

namespace {

/* 最小可 JIT 的 PTX：一个空 kernel。sm_80 的 PTX 在更高架构上由驱动 JIT。 */
constexpr const char* kMinimalPtx = R"(
.version 7.0
.target sm_80
.address_size 64

.visible .entry k_empty_kernel() {
    ret;
}
)";

}  // namespace

int main() {
    /* 1) 零选项：numOptions=0 且两者为 NULL，等价 coolModuleLoadData。 */
    coolModule_t m0 = nullptr;
    COOL_CHECK_EQ(coolModuleLoadDataEx(&m0, kMinimalPtx, 0, nullptr, nullptr), coolSuccess);
    COOL_CHECK(m0 != nullptr);
    COOL_CHECK_EQ(coolModuleUnload(m0), coolSuccess);

    /* 2) 只给 options、不给 optionValues：InvalidValue，且不写 *module。 */
    coolJitOption onlyOption = coolJitOptimizationLevel;
    coolModule_t m1 = reinterpret_cast<coolModule_t>(std::uintptr_t{0x1});
    COOL_CHECK_EQ(coolModuleLoadDataEx(&m1, kMinimalPtx, 1, &onlyOption, nullptr),
                  coolErrorInvalidValue);
    COOL_CHECK_EQ(reinterpret_cast<std::uintptr_t>(m1), std::uintptr_t{0x1});

    /* 3) 反向：只给 optionValues。 */
    void* onlyValue[1] = {nullptr};
    COOL_CHECK_EQ(coolModuleLoadDataEx(&m1, kMinimalPtx, 1, nullptr, onlyValue),
                  coolErrorInvalidValue);
    COOL_CHECK_EQ(reinterpret_cast<std::uintptr_t>(m1), std::uintptr_t{0x1});

    /* 4) 空指针。 */
    COOL_CHECK_EQ(coolModuleLoadDataEx(nullptr, kMinimalPtx, 0, nullptr, nullptr),
                  coolErrorInvalidValue);
    COOL_CHECK_EQ(coolModuleLoadDataEx(&m0, nullptr, 0, nullptr, nullptr), coolErrorInvalidValue);

    /* 5) 真带一个选项：optLevel=0（关优化）。整数型选项按 Driver 语义用低比特传值。 */
    coolJitOption opts[1] = {coolJitOptimizationLevel};
    void* values[1] = {reinterpret_cast<void*>(std::uintptr_t{0})};
    coolModule_t m2 = nullptr;
    COOL_CHECK_EQ(coolModuleLoadDataEx(&m2, kMinimalPtx, 1, opts, values), coolSuccess);
    COOL_CHECK(m2 != nullptr);
    COOL_CHECK_EQ(coolModuleUnload(m2), coolSuccess);

    /*
     * 6) 选项**真的转发给驱动**了：非法选项必须由驱动拒绝。
     * 这条专抓「收了参数但不生效」——如果实现把 options 丢掉、退回 cuModuleLoadData，
     * 这里会返回 coolSuccess（绿），而这正是最难看出的假实现。
     * 不用 info log / wall time 做判据：JIT 命中缓存时它们可能为空/0，会 flaky。
     */
    coolJitOption badOptions[1] = {static_cast<coolJitOption>(9999)};
    void* badValues[1] = {nullptr};
    coolModule_t m3 = nullptr;
    COOL_CHECK_EQ(coolModuleLoadDataEx(&m3, kMinimalPtx, 1, badOptions, badValues),
                  coolErrorInvalidValue);

    return cooltest::summary("test_module_ex");
}
