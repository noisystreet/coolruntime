// SPDX-FileCopyrightText: 2026 COOLRuntime contributors
// SPDX-License-Identifier: MIT

/*
 * 2D / pitch 内存族测试（P6 R3）。
 *
 * **为什么用 width=13、height=7**：故意取非 2 的幂，保证 cuMemAllocPitch 返回的
 * pitch 真的 > width（padding 非零）。否则「按 width 当 stride」与「按 pitch 当
 * stride」结果恰好相同，本文件的断言会集体失去区分力 —— 见 checkStrideReverseProof。
 *
 * **为什么拆成一堆小函数**：每段各自准备数据、互不共享可变状态，`main` 只负责串联
 * （也避免单函数圈复杂度顶到门限）。段间先后顺序有意义，见 main 里的注释。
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

using Bytes = std::vector<unsigned char>;

/* 每行有效区填可辨认值：row*16 + col，行间不雷同，stride 一错就必然对不上。 */
void fillRows(Bytes& buf, size_t pitch) {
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

/* 1. H2D → D2H 往返，按 pitch 组织行。 */
void checkRoundTrip(void* dev, size_t pitch) {
    const size_t bytes = pitch * kHeight;
    Bytes src(bytes, 0);
    Bytes back(bytes, 0);
    fillRows(src, pitch);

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
}

/* 2. 反向验证：把 width 当 stride 必须读错。
 *
 * 这是「用例有区分力」的证据：若实现与期望都错成 width，第 1 段的断言会集体假绿。
 * 依赖调用方已把设备整块填过哨兵（否则读到的 padding 是未初始化内存 → flaky）。 */
void checkStrideReverseProof(void* dev, size_t pitch) {
    const size_t bytes = pitch * kHeight;
    Bytes raw(bytes, 0);
    COOL_CHECK_EQ(coolMemcpy(raw.data(), dev, bytes, coolMemcpyDeviceToHost), coolSuccess);
    COOL_CHECK(raw[1 * pitch + 0] != raw[1 * kWidth + 0]);
}

/* 3. src/dst 行跨度不同（紧凑 → padded）：专治 srcPitch / dstPitch 写反。
 *
 * 两个 pitch 恒等时写反看不出来 —— 已实测：把 srcPitch 赋值改成 dpitch，原用例
 * 229 条断言仍全绿。这一段的源用紧凑跨度（= kWidth），目标用 padded（= pitch）。 */
void checkTightToPadded() {
    void* dev = nullptr;
    size_t pitch = 0;
    COOL_CHECK_EQ(coolMallocPitch(&dev, &pitch, kWidth, kHeight), coolSuccess);
    COOL_CHECK_EQ(coolMemset(dev, 0xEE, pitch * kHeight), coolSuccess); /* padding 定值 */

    Bytes tight(kWidth * kHeight, 0);
    for (size_t row = 0; row < kHeight; ++row) {
        for (size_t col = 0; col < kWidth; ++col) {
            tight[row * kWidth + col] = static_cast<unsigned char>(row * 16 + col);
        }
    }
    COOL_CHECK_EQ(
        coolMemcpy2D(dev, pitch, tight.data(), kWidth, kWidth, kHeight, coolMemcpyHostToDevice),
        coolSuccess);

    Bytes back(pitch * kHeight, 0);
    COOL_CHECK_EQ(
        coolMemcpy2D(back.data(), pitch, dev, pitch, kWidth, kHeight, coolMemcpyDeviceToHost),
        coolSuccess);
    for (size_t row = 0; row < kHeight; ++row) {
        for (size_t col = 0; col < kWidth; ++col) {
            COOL_CHECK_EQ(back[row * pitch + col], tight[row * kWidth + col]);
        }
    }

    /* 拷进 padded 目标后，按 dpitch 索引才对，按 spitch（= kWidth）索引必错。 */
    Bytes probe(pitch * kHeight, 0);
    COOL_CHECK_EQ(coolMemcpy(probe.data(), dev, pitch * kHeight, coolMemcpyDeviceToHost),
                  coolSuccess);
    COOL_CHECK_EQ(probe[1 * pitch + 0], tight[1 * kWidth + 0]);
    COOL_CHECK(probe[1 * kWidth + 0] != tight[1 * kWidth + 0]);

    COOL_CHECK_EQ(coolFree(dev), coolSuccess);
}

/* 4. host → host：驱动无 2D 入口，内部逐行 memcpy。 */
void checkHostToHost(size_t pitch) {
    const size_t bytes = pitch * kHeight;
    Bytes src(bytes, 0);
    Bytes dst(bytes, 0x77);
    fillRows(src, pitch);

    COOL_CHECK_EQ(
        coolMemcpy2D(dst.data(), pitch, src.data(), pitch, kWidth, kHeight, coolMemcpyHostToHost),
        coolSuccess);
    for (size_t row = 0; row < kHeight; ++row) {
        for (size_t col = 0; col < kWidth; ++col) {
            COOL_CHECK_EQ(dst[row * pitch + col], src[row * pitch + col]);
        }
        /* 每行只拷 width 字节：dst 的 padding 必须保持初值。 */
        COOL_CHECK_EQ(dst[row * pitch + kWidth], 0x77);
    }
}

/* 5. width 只覆盖每行前 width 字节，padding 不被污染。 */
void checkMemsetPadding(void* dev, size_t pitch) {
    const size_t bytes = pitch * kHeight;
    Bytes back(bytes, 0);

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
}

/* 6. 非法参数：pitch < width 与非法 kind 各有专码，既不静默截断也不笼统 InvalidValue。 */
void checkInvalidArgs() {
    void* dev = nullptr;
    size_t pitch = 0;
    COOL_CHECK_EQ(coolMallocPitch(&dev, &pitch, kWidth, kHeight), coolSuccess);

    Bytes src(pitch * kHeight, 0x33);
    COOL_CHECK_EQ(coolMallocPitch(nullptr, &pitch, kWidth, kHeight), coolErrorInvalidValue);
    COOL_CHECK_EQ(coolMallocPitch(&dev, nullptr, kWidth, kHeight), coolErrorInvalidValue);
    COOL_CHECK_EQ(
        coolMemcpy2D(dev, kWidth - 1, src.data(), pitch, kWidth, kHeight, coolMemcpyHostToDevice),
        coolErrorInvalidPitchValue);
    COOL_CHECK_EQ(coolMemset2D(dev, kWidth - 1, 0, kWidth, kHeight), coolErrorInvalidPitchValue);
    COOL_CHECK_EQ(coolMemcpy2D(dev, pitch, src.data(), pitch, kWidth, kHeight,
                               static_cast<coolMemcpyKind>(99)),
                  coolErrorInvalidMemcpyDirection);

    COOL_CHECK_EQ(coolFree(dev), coolSuccess);
}

/* 7. coolMemcpyDefault 在 2D 下按指针属性推断方向。 */
void checkDefaultKind(void* dev, size_t pitch) {
    const size_t bytes = pitch * kHeight;
    Bytes src(bytes, 0);
    Bytes back(bytes, 0);
    fillRows(src, pitch);

    COOL_CHECK_EQ(coolMemcpy2D(dev, pitch, src.data(), pitch, kWidth, kHeight, coolMemcpyDefault),
                  coolSuccess);
    COOL_CHECK_EQ(coolMemcpy2D(back.data(), pitch, dev, pitch, kWidth, kHeight, coolMemcpyDefault),
                  coolSuccess);
    for (size_t row = 0; row < kHeight; ++row) {
        COOL_CHECK_EQ(back[row * pitch + 0], src[row * pitch + 0]);
        COOL_CHECK_EQ(back[row * pitch + kWidth - 1], src[row * pitch + kWidth - 1]);
    }
}

/* 8. 异步版 + 流。memset2DAsync 的效果必须单独回读验证，不能只看 memset 之前的拷贝。 */
void checkAsync(void* dev, size_t pitch) {
    const size_t bytes = pitch * kHeight;
    Bytes src(bytes, 0);
    Bytes back(bytes, 0);
    Bytes after(bytes, 0);
    fillRows(src, pitch);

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

    /* back 取的是 memset 之前的内容 */
    for (size_t row = 0; row < kHeight; ++row) {
        COOL_CHECK_EQ(back[row * pitch + 0], src[row * pitch + 0]);
    }
    /* memset2DAsync 是否真的落到设备上 */
    COOL_CHECK_EQ(coolMemcpy(after.data(), dev, bytes, coolMemcpyDeviceToHost), coolSuccess);
    for (size_t row = 0; row < kHeight; ++row) {
        for (size_t col = 0; col < kWidth; ++col) {
            COOL_CHECK_EQ(after[row * pitch + col], 0x11);
        }
    }

    COOL_CHECK_EQ(coolStreamDestroy(stream), coolSuccess);
}

}  // namespace

int main() {
    void* dev = nullptr;
    size_t pitch = 0;
    COOL_CHECK_EQ(coolMallocPitch(&dev, &pitch, kWidth, kHeight), coolSuccess);
    COOL_CHECK(dev != nullptr);
    COOL_CHECK(pitch >= kWidth); /* 契约：pitch 不低于一行字节数 */
    COOL_CHECK(pitch > kWidth);  /* 前提：padding 真实存在，否则本文件测不出东西 */

    /* 整块填哨兵，让 padding 有确定值 —— 否则 checkStrideReverseProof 依赖
     * cuMemAllocPitch 的未初始化内容（可能碰巧相等 → flaky）。 */
    COOL_CHECK_EQ(coolMemset(dev, 0xEE, pitch * kHeight), coolSuccess);

    checkRoundTrip(dev, pitch);
    checkStrideReverseProof(dev, pitch); /* 依赖 checkRoundTrip 写入的数据 */
    checkTightToPadded();
    checkHostToHost(pitch);
    checkMemsetPadding(dev, pitch);
    checkInvalidArgs();
    checkDefaultKind(dev, pitch);
    checkAsync(dev, pitch);

    /* pitch 分配的指针必须能被 coolFree 释放（分配注册表契约）。 */
    COOL_CHECK_EQ(coolFree(dev), coolSuccess);
    COOL_CHECK_EQ(coolFree(dev), coolErrorInvalidValue); /* 重复释放被拦 */

    return cooltest::summary("test_mem_2d");
}
