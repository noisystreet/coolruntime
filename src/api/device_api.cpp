// SPDX-FileCopyrightText: 2026 COOLRuntime contributors
// SPDX-License-Identifier: MIT

#include "cool/cool_runtime_api.h"

#include "core/error.hpp"
#include "core/lifecycle.hpp"

namespace {
/* 当前设备为线程局部状态，语义与 cudart 一致。 */
thread_local int t_currentDevice = 0;
}  // namespace

extern "C" coolError_t coolGetDeviceCount(int* count) {
    if (count == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(getDeviceCount);
    COOL_API_GUARD(backend->getDeviceCount(count));
    return coolSuccess;
}

extern "C" coolError_t coolSetDevice(int device) {
    if (device < 0) {
        COOL_API_RETURN(coolErrorInvalidDevice);
    }
    COOL_API_ENTER(getDeviceCount);

    int count = 0;
    COOL_API_GUARD(backend->getDeviceCount(&count));
    if (device >= count) {
        COOL_API_RETURN(coolErrorInvalidDevice);
    }

    t_currentDevice = device;
    return coolSuccess;
}

extern "C" coolError_t coolGetDevice(int* device) {
    if (device == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    *device = t_currentDevice;
    return coolSuccess;
}

extern "C" coolError_t coolGetDeviceProperties(coolDeviceProp* prop, int device) {
    if (prop == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(getDeviceProperties);
    COOL_API_GUARD(backend->getDeviceProperties(device, prop));
    return coolSuccess;
}

extern "C" coolError_t coolDeviceSynchronize(void) {
    COOL_API_ENTER(deviceSynchronize);
    COOL_API_GUARD(backend->deviceSynchronize());
    return coolSuccess;
}

extern "C" coolError_t coolDeviceReset(void) {
    COOL_API_ENTER(deviceReset);
    COOL_API_GUARD(backend->deviceReset());
    return coolSuccess;
}

extern "C" coolError_t coolDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    if (leastPriority == nullptr || greatestPriority == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(deviceGetStreamPriorityRange);
    COOL_API_GUARD(backend->deviceGetStreamPriorityRange(leastPriority, greatestPriority));
    return coolSuccess;
}

extern "C" coolError_t coolDeviceGetAttribute(int* value, coolDeviceAttribute attr, int device) {
    if (value == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(deviceGetAttribute);
    COOL_API_GUARD(backend->deviceGetAttribute(value, attr, device));
    return coolSuccess;
}

extern "C" coolError_t coolDeviceSetLimit(coolLimit limit, size_t value) {
    /*
     * 栈大小 0 在驱动层是「合法」的（实测 set 0 后读回 0），但 0 栈意味着之后
     * 任何设备函数调用都必然失败 —— 那属于「配置期不拦、运行期才炸」，与本项目
     * 「宁可报错、不要静默错值」的口径冲突，故在 R 层直接拒绝。
     */
    if (limit == coolLimitStackSize && value == 0) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(deviceSetLimit);
    COOL_API_GUARD(backend->deviceSetLimit(limit, value));
    return coolSuccess;
}

extern "C" coolError_t coolDeviceGetLimit(size_t* value, coolLimit limit) {
    if (value == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(deviceGetLimit);
    COOL_API_GUARD(backend->deviceGetLimit(value, limit));
    return coolSuccess;
}
