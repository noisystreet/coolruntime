// SPDX-FileCopyrightText: 2026 COOLRuntime contributors
// SPDX-License-Identifier: MIT

/*
 * coolHostGetDevicePointer（TODO B.4）：页锁定主机内存的设备地址。
 *
 * 这条补的是**悬空语义**：coolHostRegisterMapped 标志一直存在，但没有配套的查询手段，
 * 调用方拿了标志也用不上映射内存。
 *
 * 四条：
 *   1. coolMallocHost 分配的内存能拿到设备指针；
 *   2. 该设备指针与主机缓冲**是同一块内存** —— 主机写入、从设备侧读回必须一致
 *      （只断言「指针非空」是假绿：返回一个不相干地址也能过）；
 *   3. 普通 malloc（未注册）→ InvalidValue，且**不写** *devPtr；
 *   4. coolHostRegister(..., coolHostRegisterMapped) 注册的普通内存同样可得设备指针。
 */
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "cool/cool_runtime_api.h"

#include "support/check.hpp"

int main() {
    /* 1) + 2) 页锁定分配 → 设备指针，且内容真正共享。 */
    void* host = nullptr;
    COOL_CHECK_EQ(coolMallocHost(&host, 256), coolSuccess);
    std::memset(host, 0x5a, 256);

    void* dev = nullptr;
    COOL_CHECK_EQ(coolHostGetDevicePointer(&dev, host, 0), coolSuccess);
    COOL_CHECK(dev != nullptr);

    unsigned char readback[256] = {0};
    COOL_CHECK_EQ(coolMemcpy(readback, dev, 256, coolMemcpyDeviceToHost), coolSuccess);
    for (int i = 0; i < 256; ++i) {
        COOL_CHECK_EQ(readback[i], 0x5a);
    }

    COOL_CHECK_EQ(coolFreeHost(host), coolSuccess);

    /* 3) 普通 malloc 未注册 → InvalidValue；输出参数被置 NULL（本库后端统一约定：
     *    入口先清输出参数，失败路径上调用方不会拿到脏指针）。 */
    void* plain = std::malloc(64);
    COOL_CHECK(plain != nullptr);
    void* sentinel = reinterpret_cast<void*>(std::uintptr_t{0x1});
    COOL_CHECK_EQ(coolHostGetDevicePointer(&sentinel, plain, 0), coolErrorInvalidValue);
    COOL_CHECK(sentinel == nullptr);
    std::free(plain);

    /* 4) Mapped 注册后的普通内存。 */
    void* reg = std::malloc(256);
    COOL_CHECK(reg != nullptr);
    COOL_CHECK_EQ(coolHostRegister(reg, 256, coolHostRegisterMapped), coolSuccess);
    void* regDev = nullptr;
    COOL_CHECK_EQ(coolHostGetDevicePointer(&regDev, reg, 0), coolSuccess);
    COOL_CHECK(regDev != nullptr);
    COOL_CHECK_EQ(coolHostUnregister(reg), coolSuccess);
    std::free(reg);

    /* 空指针参数。 */
    COOL_CHECK_EQ(coolHostGetDevicePointer(nullptr, nullptr, 0), coolErrorInvalidValue);

    return cooltest::summary("test_host_ptr");
}
