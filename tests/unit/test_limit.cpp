// SPDX-FileCopyrightText: 2026 COOLRuntime contributors
// SPDX-License-Identifier: MIT

/*
 * 设备限制测试（P6 R1 附带）：coolDeviceSetLimit / coolDeviceGetLimit。
 *
 * 重点不是「能调通」，而是三条错误语义可区分：
 *   1. 未收录的 limit → UnsupportedLimit，且**不写** *value；
 *   2. *value 为 null → InvalidValue；
 *   3. 合法 limit → 往返一致（限制是 context 级状态，设完立刻能读回）。
 *
 * 本用例改的是**进程内**的上下文限制，进程退出即失效，不影响其他测试。
 * 深递归的实际效果（KI-4 那条「静默保持初值」）在真机 e2e 里验证，
 * 因为只有跑内核才能看出来 —— 单测只能证明 API 语义。
 */
#include <cstddef>

#include "cool/cool_runtime_api.h"

#include "support/check.hpp"

int main() {
    /* 1) 未收录的 limit：两个方向都必须报 UnsupportedLimit，且不得写 *value。 */
    std::size_t value = 12345;
    COOL_CHECK_EQ(coolDeviceGetLimit(&value, static_cast<coolLimit>(9999)),
                  coolErrorUnsupportedLimit);
    COOL_CHECK_EQ(value, std::size_t{12345});
    COOL_CHECK_EQ(coolDeviceSetLimit(static_cast<coolLimit>(9999), 4096),
                  coolErrorUnsupportedLimit);

    /* 2) 参数校验：空指针先于一切（不得因为要查 limit 才报错）。 */
    COOL_CHECK_EQ(coolDeviceGetLimit(nullptr, coolLimitStackSize), coolErrorInvalidValue);

    /* 2b) 栈大小 0 由 R 层拒绝。驱动本身会接受 0（实测 set 后读回 0），但 0 栈意味着
     *     之后任何设备函数调用都必然失败 —— 这类「配置期不拦、运行期才炸」必须拦住。
     *     下面的第 3 步会交叉验证：被拒后栈仍是默认的 1 KiB（> 0）。 */
    COOL_CHECK_EQ(coolDeviceSetLimit(coolLimitStackSize, 0), coolErrorInvalidValue);

    /* 3) 默认栈大小：CUDA 的默认是 1 KiB，真机上不可能为 0。 */
    value = 0;
    COOL_CHECK_EQ(coolDeviceGetLimit(&value, coolLimitStackSize), coolSuccess);
    COOL_CHECK(value > 0);

    /* 4) 往返一致：调大后能原值读回（KI-4 的解药就是这个调用）。 */
    const std::size_t bigStack = 16 * 1024;
    COOL_CHECK_EQ(coolDeviceSetLimit(coolLimitStackSize, bigStack), coolSuccess);
    value = 0;
    COOL_CHECK_EQ(coolDeviceGetLimit(&value, coolLimitStackSize), coolSuccess);
    COOL_CHECK_EQ(value, bigStack);

    /* 5) printf FIFO 也是合法 limit（虽然 printf 本身是 Non-Goal）。
     *    驱动对 FIFO 的超大值会**静默钳制**到上限并返回成功（实测设 2^60、读回 2 GiB），
     *    所以这里只断言「设得进、读得回」，不像栈大小那样要求逐字节相等。
     *    栈大小则相反：原值回读，超上限（实测 1 GiB）直接报 InvalidValue。 */
    const std::size_t fifo = 1024 * 1024;
    COOL_CHECK_EQ(coolDeviceSetLimit(coolLimitPrintfFifoSize, fifo), coolSuccess);
    value = 0;
    COOL_CHECK_EQ(coolDeviceGetLimit(&value, coolLimitPrintfFifoSize), coolSuccess);
    COOL_CHECK(value > 0);

    /* 6) 设回默认量级，避免把进程内状态留给后续代码（本进程只有本用例，属保险）。 */
    COOL_CHECK_EQ(coolDeviceSetLimit(coolLimitStackSize, 1024), coolSuccess);

    return cooltest::summary("test_limit");
}
