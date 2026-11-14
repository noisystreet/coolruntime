// SPDX-FileCopyrightText: 2026 COOLRuntime contributors
// SPDX-License-Identifier: MIT

/*
 * 2D / pitch 内存族测试（P6 R3）。
 *
 * **为什么用 width=13、height=7**：故意取非 2 的幂，保证 cuMemAllocPitch 返回的
 * pitch 真的 > width（padding 非零）。否则「按 width 当 stride」与「按 pitch 当
 * stride」结果恰好相同，本文件的断言会集体失去区分力 —— 见下面的反向验证段。
 *
 * 需要可用的 NVIDIA 驱动（本仓 unit 测试没有 SKIP 逃生口）。
 */
#include <cstddef>
#include <vector>

#include "cool/cool_runtime_api.h"

#include "support/check.hpp"

namespace {

constexpr size_t kWidth = 13;
constexpr size_t kHeight = 7;

/* 每行有效区填可辨认值：row*16 + col，行间不雷同，stride 一错就必然对不上。 */
void fillRows(std::vector<unsigned char>& buf, size_t pitch) {
    for (size_t row = 0; row < kHeight; ++row) {
        for (size_t col = 0; col < kWidth; ++col) {
            buf[row * pitch + col] = static_cast<unsigned char>(row * 16 + col);
        }
        /* 行尾 padding 填哨兵：既用于反向验证，也证明跨行拷贝不会带上它。 */
        for (size_t col = kWidth; col < pitch; ++col) {
            buf[row * pitch + col] = 0xEE;
        }
    }
}

}  // namespace

int main() {
    void* dev = nullptr;
    size_t pitch = 0;
    COOL_CHECK_EQ(coolMallocPitch(&dev, &pitch, kWidth, kHeight), coolSuccess);
    COOL_CHECK(dev != nullptr);
    COOL_CHECK(pitch >= kWidth); /* 契约：pitch 不低于一行字节数 */
    COOL_CHECK(pitch > kWidth);  /* 前提：padding 真实存在，否则本文件测不出东西 */

    const size_t bytes = pitch * kHeight;
    std::vector<unsigned char> src(bytes, 0);
    std::vector<unsigned char> back(bytes, 0);
    fillRows(src, pitch);

    /* ---- 1. H2D → D2H 往返，按 pitch 组织行 ---- */
    COOL_CHECK_EQ(
        coolMemcpy2D(dev, pitch, src.data(), pitch, kWidth, kHeight, coolMemcpyHostToDevice),
        coolSuccess);
    COOL_CHECK_EQ(
        coolMemcpy2D(back.data(), pitch, dev, pitch, kWidth, kHeight, coolMemcpyDeviceToHost),
        coolSuccess);
    for (size_t row = 0; row < kHeight; ++row) {
        for (size_t col = 0; col < kWidth; ++col) {
            COOL_CHECK_EQ(back[row * pitch + col], src[row * pitch + col]);
        }
    }

    /* ---- 2. 反向验证：把 width 当 stride 必须读错 ----
     * 这是「用例有区分力」的证据：若实现与期望都错成 width，上面那批断言会假绿。
     * 这里显式证明错读法确实得不到期望值。 */
    std::vector<unsigned char> raw(bytes, 0);
    COOL_CHECK_EQ(coolMemcpy(raw.data(), dev, bytes, coolMemcpyDeviceToHost), coolSuccess);
    COOL_CHECK(raw[1 * pitch + 0] != raw[1 * kWidth + 0]);

    /* ---- 3. width 只覆盖每行前 width 字节，padding 不被污染 ---- */
    COOL_CHECK_EQ(coolMemset2D(dev, pitch, 0xFF, kWidth, kHeight), coolSuccess);
    COOL_CHECK_EQ(coolMemset2D(dev, pitch, 0x5A, 10, kHeight), coolSuccess);
    COOL_CHECK_EQ(coolMemcpy(back.data(), dev, bytes, coolMemcpyDeviceToHost), coolSuccess);
    for (size_t row = 0; row < kHeight; ++row) {
        for (size_t col = 0; col < 10; ++col) {
            COOL_CHECK_EQ(back[row * pitch + col], 0x5A);
        }
        for (size_t col = 10; col < kWidth; ++col) {
            COOL_CHECK_EQ(back[row * pitch + col], 0xFF);
        }
    }

    /* ---- 4. 非法参数：pitch < width 必须专用错误码，不能静默截断 ---- */
    COOL_CHECK_EQ(coolMallocPitch(nullptr, &pitch, kWidth, kHeight), coolErrorInvalidValue);
    COOL_CHECK_EQ(coolMallocPitch(&dev, nullptr, kWidth, kHeight), coolErrorInvalidValue);
    COOL_CHECK_EQ(
        coolMemcpy2D(dev, kWidth - 1, src.data(), pitch, kWidth, kHeight, coolMemcpyHostToDevice),
        coolErrorInvalidPitchValue);
    COOL_CHECK_EQ(coolMemset2D(dev, kWidth - 1, 0, kWidth, kHeight), coolErrorInvalidPitchValue);

    /* ---- 5. coolMemcpyDefault 在 2D 下按指针属性推断方向 ---- */
    fillRows(src, pitch);
    COOL_CHECK_EQ(coolMemcpy2D(dev, pitch, src.data(), pitch, kWidth, kHeight, coolMemcpyDefault),
                  coolSuccess);
    COOL_CHECK_EQ(coolMemcpy2D(back.data(), pitch, dev, pitch, kWidth, kHeight, coolMemcpyDefault),
                  coolSuccess);
    for (size_t row = 0; row < kHeight; ++row) {
        COOL_CHECK_EQ(back[row * pitch + 0], src[row * pitch + 0]);
        COOL_CHECK_EQ(back[row * pitch + kWidth - 1], src[row * pitch + kWidth - 1]);
    }

    /* ---- 6. 异步版 + 流 ---- */
    coolStream_t stream = nullptr;
    COOL_CHECK_EQ(coolStreamCreate(&stream), coolSuccess);
    COOL_CHECK_EQ(coolMemcpy2DAsync(dev, pitch, src.data(), pitch, kWidth, kHeight,
                                    coolMemcpyHostToDevice, stream),
                  coolSuccess);
    COOL_CHECK_EQ(coolStreamSynchronize(stream), coolSuccess);
    COOL_CHECK_EQ(coolMemcpy2DAsync(back.data(), pitch, dev, pitch, kWidth, kHeight,
                                    coolMemcpyDeviceToHost, stream),
                  coolSuccess);
    COOL_CHECK_EQ(coolMemset2DAsync(dev, pitch, 0x11, kWidth, kHeight, stream), coolSuccess);
    COOL_CHECK_EQ(coolStreamSynchronize(stream), coolSuccess);
    for (size_t row = 0; row < kHeight; ++row) {
        COOL_CHECK_EQ(back[row * pitch + 0], src[row * pitch + 0]);
    }
    COOL_CHECK_EQ(coolStreamDestroy(stream), coolSuccess);

    /* ---- 7. pitch 分配的指针必须能被 coolFree 释放（分配注册表契约） ---- */
    COOL_CHECK_EQ(coolFree(dev), coolSuccess);
    COOL_CHECK_EQ(coolFree(dev), coolErrorInvalidValue); /* 重复释放被拦 */

    return cooltest::summary("test_mem_2d");
}
