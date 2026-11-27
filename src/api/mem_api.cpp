// SPDX-FileCopyrightText: 2026 COOLRuntime contributors
// SPDX-License-Identifier: MIT

#include "cool/cool_runtime_api.h"

#include "core/error.hpp"
#include "core/lifecycle.hpp"

extern "C" coolError_t coolMalloc(void** ptr, size_t size) {
    if (ptr == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(malloc);
    COOL_API_GUARD(backend->malloc(ptr, size));
    return coolSuccess;
}

extern "C" coolError_t coolFree(void* ptr) {
    COOL_API_ENTER(free);
    COOL_API_GUARD(backend->free(ptr));
    return coolSuccess;
}

extern "C" coolError_t coolMemcpy(void* dst, const void* src, size_t count, coolMemcpyKind kind) {
    COOL_API_ENTER(memcpy);
    COOL_API_GUARD(backend->memcpy(dst, src, count, kind));
    return coolSuccess;
}

extern "C" coolError_t coolMemset(void* ptr, int value, size_t count) {
    COOL_API_ENTER(memset);
    COOL_API_GUARD(backend->memset(ptr, value, count));
    return coolSuccess;
}

extern "C" coolError_t coolMemcpyAsync(void* dst, const void* src, size_t count,
                                       coolMemcpyKind kind, coolStream_t stream) {
    if (dst == nullptr || src == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(memcpyAsync);
    COOL_API_GUARD(backend->memcpyAsync(dst, src, count, kind, stream));
    return coolSuccess;
}

extern "C" coolError_t coolMemsetAsync(void* ptr, int value, size_t count, coolStream_t stream) {
    if (ptr == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(memsetAsync);
    COOL_API_GUARD(backend->memsetAsync(ptr, value, count, stream));
    return coolSuccess;
}

extern "C" coolError_t coolMemGetInfo(size_t* freeBytes, size_t* totalBytes) {
    if (freeBytes == nullptr || totalBytes == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(memGetInfo);
    COOL_API_GUARD(backend->memGetInfo(freeBytes, totalBytes));
    return coolSuccess;
}

extern "C" coolError_t coolMallocHost(void** ptr, size_t size) {
    if (ptr == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(mallocHost);
    /* flags 传 0：默认页锁定分配，与 cudart 的 cudaMallocHost 语义一致。 */
    COOL_API_GUARD(backend->mallocHost(ptr, size, 0));
    return coolSuccess;
}

extern "C" coolError_t coolFreeHost(void* ptr) {
    COOL_API_ENTER(freeHost);
    COOL_API_GUARD(backend->freeHost(ptr));
    return coolSuccess;
}

extern "C" coolError_t coolHostGetDevicePointer(void** devPtr, void* hostPtr, unsigned int flags) {
    if (devPtr == nullptr || hostPtr == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(hostGetDevicePointer);
    COOL_API_GUARD(backend->hostGetDevicePointer(devPtr, hostPtr, flags));
    return coolSuccess;
}

extern "C" coolError_t coolHostRegister(void* ptr, size_t size, unsigned int flags) {
    if (ptr == nullptr || size == 0) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(memHostRegister);
    COOL_API_GUARD(backend->memHostRegister(ptr, size, flags));
    return coolSuccess;
}

extern "C" coolError_t coolHostUnregister(void* ptr) {
    if (ptr == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(memHostUnregister);
    COOL_API_GUARD(backend->memHostUnregister(ptr));
    return coolSuccess;
}

extern "C" coolError_t coolMemcpyToSymbol(const void* symbol, const void* src, size_t count,
                                          size_t offset, coolMemcpyKind kind) {
    if (symbol == nullptr || src == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(memcpyToSymbol);
    COOL_API_GUARD(backend->memcpyToSymbol(symbol, src, count, offset, kind));
    return coolSuccess;
}

extern "C" coolError_t coolMemcpyFromSymbol(void* dst, const void* symbol, size_t count,
                                            size_t offset, coolMemcpyKind kind) {
    if (dst == nullptr || symbol == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(memcpyFromSymbol);
    COOL_API_GUARD(backend->memcpyFromSymbol(dst, symbol, count, offset, kind));
    return coolSuccess;
}

extern "C" coolError_t coolGetSymbolAddress(void** devPtr, const void* symbol) {
    if (devPtr == nullptr || symbol == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(getSymbolAddress);
    COOL_API_GUARD(backend->getSymbolAddress(devPtr, symbol));
    return coolSuccess;
}

extern "C" coolError_t coolGetSymbolSize(size_t* size, const void* symbol) {
    if (size == nullptr || symbol == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(getSymbolSize);
    COOL_API_GUARD(backend->getSymbolSize(size, symbol));
    return coolSuccess;
}

/*
 * P6 R3：2D / pitch 内存族。
 *
 * A 层只做「参数形态校验 + 转发」，pitch 语义（字节、>= width）在这里统一把关，
 * 这样后端不必重复校验，且错误码与 cudart 同名（coolErrorInvalidPitchValue）。
 */
extern "C" coolError_t coolMallocPitch(void** devPtr, size_t* pitch, size_t width, size_t height) {
    if (devPtr == nullptr || pitch == nullptr || width == 0 || height == 0) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    COOL_API_ENTER(mallocPitch);
    COOL_API_GUARD(backend->mallocPitch(devPtr, pitch, width, height));
    return coolSuccess;
}

/* width/height/pitch 的非法组合统一在这里判，后端可假定入参已合法。 */
static coolError_t validate2D(size_t dpitch, size_t spitch, size_t width, size_t height) {
    if (width == 0 || height == 0) {
        return coolErrorInvalidValue;
    }
    /* pitch < width 意味着「一行装不下一行」—— cudart 用专门的错误码，不要静默截断。 */
    if (dpitch < width || spitch < width) {
        return coolErrorInvalidPitchValue;
    }
    return coolSuccess;
}

/*
 * kind 必须落在已知取值内。非法值在这里拦下给专码——否则它会一路落到后端，
 * 被当成「两端都是主机」处理，最终只得到一个笼统的 InvalidValue，排查时会误以为是地址问题。
 */
static bool isValidMemcpyKind(coolMemcpyKind kind) {
    switch (kind) {
        case coolMemcpyHostToHost:
        case coolMemcpyHostToDevice:
        case coolMemcpyDeviceToHost:
        case coolMemcpyDeviceToDevice:
        case coolMemcpyDefault:
            return true;
        default:
            return false;
    }
}

extern "C" coolError_t coolMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                    size_t width, size_t height, coolMemcpyKind kind) {
    if (dst == nullptr || src == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    const coolError_t shape = validate2D(dpitch, spitch, width, height);
    if (shape != coolSuccess) {
        COOL_API_RETURN(shape);
    }
    if (!isValidMemcpyKind(kind)) {
        COOL_API_RETURN(coolErrorInvalidMemcpyDirection);
    }
    COOL_API_ENTER(memcpy2D);
    COOL_API_GUARD(backend->memcpy2D(dst, dpitch, src, spitch, width, height, kind));
    return coolSuccess;
}

extern "C" coolError_t coolMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                         size_t width, size_t height, coolMemcpyKind kind,
                                         coolStream_t stream) {
    if (dst == nullptr || src == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    const coolError_t shape = validate2D(dpitch, spitch, width, height);
    if (shape != coolSuccess) {
        COOL_API_RETURN(shape);
    }
    if (!isValidMemcpyKind(kind)) {
        COOL_API_RETURN(coolErrorInvalidMemcpyDirection);
    }
    COOL_API_ENTER(memcpy2DAsync);
    COOL_API_GUARD(backend->memcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream));
    return coolSuccess;
}

extern "C" coolError_t coolMemset2D(void* devPtr, size_t pitch, int value, size_t width,
                                    size_t height) {
    if (devPtr == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    const coolError_t shape = validate2D(pitch, pitch, width, height);
    if (shape != coolSuccess) {
        COOL_API_RETURN(shape);
    }
    COOL_API_ENTER(memset2D);
    COOL_API_GUARD(backend->memset2D(devPtr, pitch, value, width, height));
    return coolSuccess;
}

extern "C" coolError_t coolMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width,
                                         size_t height, coolStream_t stream) {
    if (devPtr == nullptr) {
        COOL_API_RETURN(coolErrorInvalidValue);
    }
    const coolError_t shape = validate2D(pitch, pitch, width, height);
    if (shape != coolSuccess) {
        COOL_API_RETURN(shape);
    }
    COOL_API_ENTER(memset2DAsync);
    COOL_API_GUARD(backend->memset2DAsync(devPtr, pitch, value, width, height, stream));
    return coolSuccess;
}
