// SPDX-FileCopyrightText: 2026 COOLRuntime contributors
// SPDX-License-Identifier: MIT

/*
 * COOLRuntime 设备端内建（device builtins）。
 *
 * 对应 CUDA 的 cuda_runtime.h 中「设备侧」部分：执行/存储限定符宏、内建向量类型、
 * 内建变量（threadIdx 等）与内建函数（__syncthreads 等）。
 *
 * 分工（见 hacc 的 tools/il_spike/cuda-attributes.md §5）：
 *   - 限定符宏（__global__ 等）→ 映射为 __attribute__((cool_*))，由 hacc 前端识别。
 *   - 内建变量/函数 → 由 hacc 设备端（coolicc）按名字映射到 NVVM intrinsic。
 *
 * 本头文件保持 C 兼容：只用 C 类型，禁止 STL / 模板 / 引用。
 *
 * 设备/主机区分：内建变量与内建函数**仅在设备编译时**声明（对标 CUDA 的 __CUDACC__）。
 * hacc 的 coolfe++ 定义 __COOLCC__；主机编译器（g++/clang++）不定义，故主机侧
 * 不会看到 threadIdx 等符号，避免未定义引用。限定符宏则两端都定义（主机侧也需解析
 * 内核声明以生成桩）。
 */
#ifndef COOL_DEVICE_BUILTINS_H
#define COOL_DEVICE_BUILTINS_H

#include "cool_types.h"

/* ------------------------------------------------------------------ */
/* 执行 / 存储限定符宏（两端可见）                                      */
/* ------------------------------------------------------------------ */
/*
 * 映射为 EDG 未知属性（A2 决策 (a)）；名字与语义见 cuda-attributes.md §1/§2。
 * 主机编译器（g++/clang++）不认识 cool_* 属性，会告警——故仅在 __COOLCC__ 下展开为
 * 属性，否则展开为空（主机侧限定符无副作用）。
 */
#ifdef __COOLCC__
#define __global__ __attribute__((cool_global))
#define __device__ __attribute__((cool_device))
#define __host__ __attribute__((cool_host))
#define __shared__ __attribute__((cool_shared))
#define __constant__ __attribute__((cool_constant))
/* __restrict__ 在设备编译时映射为 cool_restrict 属性（S1/M4.2，→ LLVM noalias）。
 * 主机侧不覆盖：__restrict__ 是 GCC/Clang 标准关键字，保持原义。 */
#define __restrict__ __attribute__((cool_restrict))
#else
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__
#endif

/* ------------------------------------------------------------------ */
/* 执行配置提示（两端可见，当前**展开为空**）                            */
/* ------------------------------------------------------------------ */
/*
 * __launch_bounds__(maxThreadsPerBlock[, minBlocksPerMultiprocessor])：
 * CUDA 用它提示每块最大线程数与每 SM 最少驻留块数，影响**寄存器分配与 occupancy**，
 * 不影响正确性。
 *
 * hacc 的处理是「接受但忽略」（见 hacc 的 docs/s2-plan.md T4）：设备端目前 -O0、
 * 不做寄存器压力优化，映射到 PTX `.maxntid` / `.minnctapersm` 无实际收益；反之，
 * 若不给定义，真实工程代码会直接编不过（实测：未定义时 coolfe++ 报
 * `incomplete type "void" is not allowed`）。
 *
 * 因此这里展开为空：能编、能跑，行为与不带该提示时**完全相同**。
 * 将来若做寄存器/占用率优化，再改判成 __attribute__((cool_launch_bounds(...)))
 * 并在 hacc 前端识别。
 */
#define __launch_bounds__(...)

/* ------------------------------------------------------------------ */
/* 内建向量类型（两端可见；与 CUDA 的 make_* 对应）                     */
/* ------------------------------------------------------------------ */

typedef struct uint3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
} uint3;

typedef struct int3 {
    int x;
    int y;
    int z;
} int3;

/* 2 分量向量（对齐 8，与 CUDA 一致）。 */
typedef struct __attribute__((aligned(8))) float2 {
    float x;
    float y;
} float2;

typedef struct __attribute__((aligned(8))) int2 {
    int x;
    int y;
} int2;

typedef struct __attribute__((aligned(8))) uint2 {
    unsigned int x;
    unsigned int y;
} uint2;

typedef struct __attribute__((aligned(16))) double2 {
    double x;
    double y;
} double2;

/* 3 分量向量。注意：与 CUDA 一致，float3 无 padding（sizeof == 12，对齐 4）。 */
typedef struct float3 {
    float x;
    float y;
    float z;
} float3;

/* 4 分量向量（对齐 16，与 CUDA 一致）。 */
typedef struct __attribute__((aligned(16))) float4 {
    float x;
    float y;
    float z;
    float w;
} float4;

typedef struct __attribute__((aligned(16))) int4 {
    int x;
    int y;
    int z;
    int w;
} int4;

typedef struct __attribute__((aligned(16))) uint4 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
    unsigned int w;
} uint4;

typedef struct __attribute__((aligned(16))) double4 {
    double x;
    double y;
    double z;
    double w;
} double4;

/* P6 R5 补全：此前只有 int3/uint3/float2/int2/uint2/double2/float3/float4/int4/uint4/double4。
 * 对齐按 CUDA：2 分量 align 8、4 分量 align 16、3 分量**无 padding**（sizeof == 3*T，align 4）。
 * 这些类型在设备端只是 POD 聚合，hacc 按 struct 映射（3 分量不走 LLVM 向量）。 */
typedef struct __attribute__((aligned(8))) char2 {
    signed char x;
    signed char y;
} char2;

typedef struct __attribute__((aligned(4))) char4 {
    signed char x;
    signed char y;
    signed char z;
    signed char w;
} char4;

typedef struct __attribute__((aligned(4))) uchar4 {
    unsigned char x;
    unsigned char y;
    unsigned char z;
    unsigned char w;
} uchar4;

typedef struct __attribute__((aligned(4))) short2 {
    short x;
    short y;
} short2;

typedef struct __attribute__((aligned(4))) ushort2 {
    unsigned short x;
    unsigned short y;
} ushort2;

typedef struct __attribute__((aligned(16))) longlong2 {
    long long x;
    long long y;
} longlong2;

/* double3 / long3：与 float3 一样**无 padding**（sizeof == 24，align 8）。 */
typedef struct __attribute__((aligned(8))) double3 {
    double x;
    double y;
    double z;
} double3;

typedef struct __attribute__((aligned(8))) long3 {
    long x;
    long y;
    long z;
} long3;

/* ------------------------------------------------------------------ */
/* FP16 标量（P6 R5 延伸）                                             */
/* ------------------------------------------------------------------ */
/*
 * `__half` 在内存上是 16 位 IEEE-754 binary16 位模式，与 cuBLAS/cuDNN 的
 * FP16 数据布局一致，可直接喂给 wmma 的 load 内建。
 *
 * **为什么用 struct 包一个 unsigned short，而不是 `typedef unsigned short __half`**：
 * 直接 typedef 会让 `h1 + h2` **静默变成整数加法** —— 编译不报错、结果全错，
 * 这种坑比「编不过」危险得多。包成 struct 后，任何未显式转换的算术都会编译失败。
 *
 * 转换必须显式走 `__float2half` / `__half2float`（→ PTX `cvt.rn.f16.f32` /
 * `cvt.f32.f16`）。**f16 算术（加乘）与 `__half2` 打包运算尚未提供** ——
 * 需要时先转成 float 计算。
 */
typedef struct __attribute__((aligned(2))) __half {
    unsigned short x; /* binary16 位模式；用 __half2float 读出数值 */
} __half;

/* ------------------------------------------------------------------ */
/* MMA（Tensor Core）wmma fragment（C12；ADR 0008 已批准）              */
/* ------------------------------------------------------------------ */
/*
 * m16n16k16 的 fragment：A/B 各 8 个 `<2 x half>`，C/D 各 8 个 `float`，一律 **32 字节**。
 *
 * 为什么用整型/浮点数组占位，而不是 16 位浮点：
 *   - hacc 的 `map_float_type` 尚未覆盖 16 位浮点 kind（`fk_float16` / `fk_fp16`），
 *     用户可见的 `half` 类型目前编不过；
 *   - MVP 的正确性由**矩阵数据布局**保证（f16 数据由用户自己填进缓冲），
 *     与 fragment 的内部视图无关。
 *
 * 为什么是 `unsigned int` / `float` 而不是 `unsigned short`：
 *   两者都是 32 字节，但 `unsigned short[16]` 的对齐只有 2，而 hacc 生成的
 *   intrinsic 聚合值（`{<2 x half> × 8}` / `{float × 8}`）对齐是 4。hacc 目前不读
 *   类型的 aligned 属性（会丢弃），局部变量的对齐取自字段类型 —— align 2 的槽位
 *   存 align 4 的值属未定义行为。用 u32 / float 占位让两侧对齐一致，不依赖属性传递。
 *
 * 四个**互不相同**的结构体名是刻意的：hacc 在出参 ABI 下不校验 fragment 类型
 * （内部一律按 32 字节处理），把「A/B/C/D 传反」的检查挪回 C 编译器。
 */
typedef struct cool_wmma_frag_a {
    unsigned int m[8];
} cool_wmma_frag_a; /* 32B，对齐 4：A 矩阵（row major） */

typedef struct cool_wmma_frag_b {
    unsigned int m[8];
} cool_wmma_frag_b; /* 32B，对齐 4：B 矩阵（col major） */

typedef struct cool_wmma_frag_c {
    float m[8];
} cool_wmma_frag_c; /* 32B，对齐 4：C 累加器 */

typedef struct cool_wmma_frag_d {
    float m[8];
} cool_wmma_frag_d; /* 32B，对齐 4：D 结果累加器 */

/* ------------------------------------------------------------------ */
/* 设备端内建变量与函数（仅设备编译可见）                               */
/* ------------------------------------------------------------------ */
#ifdef __COOLCC__

/* 内建变量：由 coolicc 按名字映射到 NVVM 特殊寄存器（%tid.x 等）。 */
extern uint3 threadIdx;
extern uint3 blockIdx;
extern uint3 blockDim;
extern uint3 gridDim;
extern unsigned int warpSize;

/* 内建函数：由 coolicc 按名字映射到 NVVM intrinsic（llvm.nvvm.barrier0 等）。 */
void __syncthreads(void);

/* 块级归约栅栏（P6 R7）：__syncthreads() + 对谓词的块内归约，一次完成。
 *
 *   __syncthreads_count(p) → 返回块内 p != 0 的线程数（u32）
 *   __syncthreads_and(p)   → 块内**所有**线程 p != 0 时返回非 0，否则 0
 *   __syncthreads_or(p)    → 块内**任一**线程 p != 0 时返回非 0，否则 0
 *
 * 三个都必须由**块内全部线程**执行（与 __syncthreads 相同的收敛约束），
 * 在条件分支里只让部分线程调用是死锁，不报错。
 *
 * 映射到 PTX `bar.red.{popc,and,or}`。注意 **LLVM 19 没有对应的 NVVM intrinsic**
 * （实测 `llvm.nvvm.bar.red.*` 会被当成普通外部函数、生成未定义 call），
 * 故 hacc 侧用内联汇编发射，形如 `bar.red.popc.u32 $0, %p;`。
 *
 * 返回类型统一 `int`（与 CUDA 一致）；`.and/.or` 的硬件结果是谓词，实现里用
 * `selp.b32` 归一到 0/1 —— 用户只需判断「非 0」，不要依赖具体非零值。 */
int __syncthreads_count(int predicate);
int __syncthreads_and(int predicate);
int __syncthreads_or(int predicate);

/* 内存栅栏（S1/M4.3）：映射到 llvm.nvvm.membar.{gl,cta,sys}。
 * 语义与 CUDA 一致：__threadfence 影响设备全局可见顺序，__threadfence_block
 * 限于线程块内，__threadfence_system 覆盖主机与对等设备。三者均无参。 */
void __threadfence(void);
void __threadfence_block(void);
void __threadfence_system(void);

/* 原子内建（S1/M4.4）：由 coolicc 映射到 LLVM 原生 `atomicrmw` / `cmpxchg`
 * （不用 llvm.nvvm.atomic.* —— 那套只有 cta/sys 作用域，表达不出 CUDA 默认的
 * device scope；实测见 hacc 的 m4-subset-s1-plan.md §3.5）。
 * 签名按 CUDA，返回**运算前的旧值**。
 * 一期覆盖 int / unsigned int / float 的常用运算；unsigned long long 等按需扩展。 */
int atomicAdd(int* address, int val);
unsigned int atomicAdd(unsigned int* address, unsigned int val);
float atomicAdd(float* address, float val);

int atomicSub(int* address, int val);

int atomicExch(int* address, int val);
unsigned int atomicExch(unsigned int* address, unsigned int val);

/* 有符号/无符号的 min/max 语义不同，必须靠重载区分。 */
int atomicMin(int* address, int val);
int atomicMax(int* address, int val);
unsigned int atomicMin(unsigned int* address, unsigned int val);
unsigned int atomicMax(unsigned int* address, unsigned int val);

/* atomicCAS：若 *address == compare 则写入 val，返回**替换前的旧值**。 */
int atomicCAS(int* address, int compare, int val);
unsigned int atomicCAS(unsigned int* address, unsigned int compare, unsigned int val);

/* 位运算原子（P5.1）：映射到 atomicrmw and / or / xor。
 * 位运算不区分有无符号（PTX 均为 .b32），重载只为与 CUDA 签名一致。
 * 返回值同其它原子算子，为**运算前的旧值**。 */
int atomicAnd(int* address, int val);
unsigned int atomicAnd(unsigned int* address, unsigned int val);

int atomicOr(int* address, int val);
unsigned int atomicOr(unsigned int* address, unsigned int val);

int atomicXor(int* address, int val);
unsigned int atomicXor(unsigned int* address, unsigned int val);

/* 环形计数器原子（C16 补遗）：CUDA 语义
 *   atomicInc : *address = (*address >= val) ? 0 : *address + 1
 *   atomicDec : *address = (*address == 0 || *address > val) ? val : *address - 1
 * 与其它原子算子一致，返回**运算前的旧值**；只有 unsigned int 一种重载（同 CUDA）。
 *
 * 实现口径与其它原子算子不同，值得写下来：**不走 atomicrmw**。
 * LLVM 19 确有 `atomicrmw uinc_wrap / udec_wrap`，语义注释与本条一字不差，但 NVPTX
 * 后端没有对应指令选择 —— 实测展开成 `atom.global.cas.b32` 加分支的重试循环；
 * 改走 `llvm.nvvm.atomic.load.{inc,dec}.32` 才落单条 `atom.{global,}.{inc,dec}.u32`。
 * 两种形态数值都对，差别在高竞争下的开销，故 hacc 侧用**产物形态断言**锁住
 * （实测材料 `hacc/build/spike_atomic/`）。 */
unsigned int atomicInc(unsigned int* address, unsigned int val);
unsigned int atomicDec(unsigned int* address, unsigned int val);

/* cp.async（sm_80+）：全局 → shared 的**异步**拷贝，用于 double buffering。
 *
 * 语义与 CUDA 的 <cuda_pipeline.h> 一致：
 *   __pipeline_memcpy_async(dst_shared, src_global, size) —— 发起一次异步拷贝；
 *   __pipeline_commit()                                   —— 把已发起的拷贝归成一「组」；
 *   __pipeline_wait_prior(n)                              —— 等到只剩 n 组未完成。
 *
 * **三条最容易踩的语义**（写在这里，避免按普通 memcpy 理解）：
 *   1. **它是异步的**：`__pipeline_memcpy_async` 返回时数据还没到 shared，
 *      必须 `commit` + `wait_prior(...)` 之后才能读那块 shared；
 *   2. `size` 必须是**编译期常量 4 / 8 / 16**（PTX 的 cp.async 只认这三档）；
 *      hacc 对非常量或其它值**明确报错**，不会静默降级成同步拷贝；
 *   3. `wait_prior` 的实参同样必须是编译期常量（PTX 里是立即数）。
 *
 * 与 CUDA 的差异只有一处：这里 `size` 用 `unsigned int`（CUDA 是 `size_t`），
 * 省掉一个 typedef 依赖；调用方写 16 这类字面量时无感。
 */
void __pipeline_memcpy_async(void* dst_shared, const void* src_global, unsigned int size);
void __pipeline_commit();
void __pipeline_wait_prior(unsigned int n);

/* wmma（MMA / Tensor Core，C12）：由 hacc 映射到 llvm.nvvm.wmma.* intrinsic。
 *
 * ABI 是**出参**（fragment 指针由实现写入/读取），不是值返回：
 *   - 用户代码不需要对 fragment 做元素级运算，值语义没有收益；
 *   - 值返回要求 hacc 生成「多返回值 struct intrinsic 的 SSA 管道」，
 *     与内建映射不支持带参的缺口叠在一起。
 * 将来要支持元素级运算（手工缩放累加器等）时再补值语义通道。
 *
 * **三条红线（hacc 侧全部不设防，只能靠用户遵守）**：
 *   1. warp 级语义：32 个 lane 必须一致执行到调用点。放进 `if (tid < k)` 之类的
 *      分支里**不报错但结果错**（与 KI-1 同类：能编译、看着跑通、数值不对）。
 *   2. load/store 的 `src` / `dst` 必须 **32 字节对齐**（PTX 用 `.aligned` 变体，
 *      hacc 不读对齐属性）。`coolMalloc` 实测 256B 对齐，缓冲直接用即可；
 *      需要偏移时先拷到对齐缓冲，不要把 `ptr + i` 传进来。
 *   3. A/B/C/D 传反**不报错**：hacc 内部一律按 32 字节处理，编译期能抓的只有
 *      C 层的四个不同结构体名。顺序固定为 D = A×B + C。
 */
void cool_wmma_load_a_row(cool_wmma_frag_a* frag, const void* src);
void cool_wmma_load_b_col(cool_wmma_frag_b* frag, const void* src);
void cool_wmma_load_c_row(cool_wmma_frag_c* frag, const void* src);
void cool_wmma_mma(cool_wmma_frag_d* d, const cool_wmma_frag_a* a, const cool_wmma_frag_b* b,
                   const cool_wmma_frag_c* c);
void cool_wmma_store_d_row(void* dst, const cool_wmma_frag_d* d);

/* ------------------------------------------------------------------ */
/* 数学内建（hacc S2 T3）—— 仅 f32，且**精度契约明确**                 */
/* ------------------------------------------------------------------ */
/*
 * 由 coolicc 按名字映射到单条 PTX 指令或 NVVM intrinsic，不是函数调用。
 *
 * 收录原则（三条，刻意保守）：
 *   1. **能落到单条精确指令的**收录：sqrt.rn / abs / min / max / cvt.rmi·rpi·rzi /
 *      fma.rn / rcp.rn / sqrt.rn —— 与 CUDA 同名函数语义一致，可直接用。
 *   2. **名字本身即「近似」语义的**收录：__expf / __logf / __sinf / __cosf / __fdividef
 *      / rsqrtf —— CUDA 里它们的定义就是 `.approx` 指令，用户选这个名字时已接受
 *      「精度换速度」。
 *   3. **需要 libdevice 精确实现的**（sinf / cosf / expf / logf / powf / tanf /
 *      atan2f / fmodf …）**不收录**：调用时 hacc 会明确报错，而不是悄悄返回一个
 *      `.approx` 的近似值。理由：sinf 与 __sinf 在 CUDA 里是两个不同精度档，
 *      把前者降级成后者是「静默降低精度」，比编不过更糟（同 KI 系列的口径）。
 *
 * 因此本头**故意只声明这 19 个**。将来接入 libdevice 再补精确版，届时逐个标注精度。
 *
 * 两处需要单独说明的取整语义（**别混，混了就是静默错值**）：
 *   - `rintf`  → 就近取整、**.5 舍入到偶数**（2.5 → 2），单条 `cvt.rni.f32.f32`；
 *   - `roundf` → 就近取整、**.5 远离零**（2.5 → 3、-0.5 → -1），即 CUDA 语义。
 *     PTX **没有**一条指令能表达 ties-away，LLVM 的 `llvm.round.f32` 会展开成
 *     `copysign(0.5,x) + add.rn + cvt.rzi` 加两个边界 select（约 8 条指令）。
 *     spike 实测：直接拿 `cvt.rni` 当 `roundf` 是**错的**（那是 rintf 的语义）。
 *
 * 另：`fmaf` 与 `__fmaf_rn` 是同一件事（都是 `fma.rn.f32`），保留后者是为了与
 * CUDA 的显式精度命名对齐；两者都收，避免用户写 `fmaf` 却编不过。
 *
 * 注意：这些声明**没有** `__device__` 属性（与 `__syncthreads` 一致）——它们不是
 * 用户可定义的设备函数，而是编译器内建；加属性反而会进入 device 函数表。
 */
float sqrtf(float x);
float fabsf(float x);
float fminf(float x, float y);
float fmaxf(float x, float y);
float floorf(float x);
float ceilf(float x);
float truncf(float x);
float roundf(float x);
float rintf(float x);
float rsqrtf(float x);
float __fmaf_rn(float a, float b, float c);
float fmaf(float a, float b, float c);
float __fsqrt_rn(float x);
float __frcp_rn(float x);
float __fdividef(float x, float y);
float __expf(float x);
float __logf(float x);
float __sinf(float x);
float __cosf(float x);

/* ------------------------------------------------------------------ */
/* 整数单指令内建 + 内核内计时（P6/R5 第一批）                          */
/* ------------------------------------------------------------------ */
/*
 * 与数学内建同一套纪律：**一个名字 → 一条（或明确几步）PTX 指令**，由 coolicc
 * 按名字映射，不是函数调用；声明本身同样不带 `__device__` 属性。
 *
 * 边界值逐条写明 —— 这几条正是「静默错值」的高发区：
 *   - `__popc(x)`  置位数（0..32）                                  → `popc.b32`
 *   - `__clz(x)`   前导零个数（0..32），**`__clz(0) == 32`**         → `clz.b32`
 *   - `__ffs(x)`   最低位 1 的**1-based**位置（0..32），**`__ffs(0) == 0`**
 *                  → `cttz(x) + 1`，且 x==0 时特判为 0（CTZ 对 0 给出 32）
 *   - `__brev(x)`  32 位位序反转                                    → `brev.b32`
 *
 * 计时（核内读数，单位是 SM 时钟周期，可用来算区间耗时）：
 *   - `clock()`   → PTX `%clock`（**32 位**，溢出后回绕）
 *   - `clock64()` → PTX `%clock64`（64 位）
 *   **与 CUDA 的差异**：CUDA 的 `clock()` 返回 `clock_t`（Linux 上是 `long`）；
 *   本仓直接返回 `unsigned int` / `unsigned long long`，不为计时引入平台相关的
 *   `clock_t` 定义。差值语义与 CUDA 一致：同一 SM 内单调递增，跨 SM 不保证。
 *   注意两者**只能做差**，绝对值无跨设备意义。
 *
 * `__clz` / `__ffs` 取 `int`、`__popc` / `__brev` 取 `unsigned int`：与 CUDA 签名
 * 一致。位操作本身不区分符号性，重载只为让签名对齐。
 */
int __popc(unsigned int x);
int __clz(int x);
int __ffs(int x);
unsigned int __brev(unsigned int x);

/* ------------------------------------------------------------------ */
/* 字节选择与漏斗移位（C16 补遗，sm_20 / sm_32 起可用）                 */
/* ------------------------------------------------------------------ */
/*
 * 三条都是「一个名字 → 一条 PTX 指令」，与上面整数内建同一套纪律。
 *
 *   - `__byte_perm(x, y, s)` 把 {y:x} 当 8 个字节，按 s 的 4 个 nibble 各选一个字节，
 *     拼成 32 位结果                                        → PTX `prmt.b32`
 *     nibble 语义（与 PTX 完全一致，hacc 直接映射、不做额外解释）：
 *       0..3  → x 的第 0..3 字节（**小端**：0 是最低字节）
 *       4..7  → y 的第 0..3 字节
 *       8..15 → 取 (nibble & 7) 那个字节，并按它的最高位**符号扩展**成 0x00 / 0xFF
 *     结果字节 i 由 nibble i 决定（s 的 bit[4i+3 : 4i]）。
 *
 *   - `__funnelshift_l(lo, hi, shift)`：把 {hi:lo} 当 64 位值左移 **shift & 31**，
 *     返回**高** 32 位                                     → PTX `shf.l.wrap.b32`
 *   - `__funnelshift_r(lo, hi, shift)`：同上右移，返回**低** 32 位 → `shf.r.wrap.b32`
 *
 * **移位量是 wrap（`& 31`），不是 clamp。** 这是 `__funnelshift_l` 与
 * `__funnelshift_lc` 的唯一区别（后者是 `min(shift, 32)`），依据是本机 CUDA 头
 * `/usr/local/cuda/include/sm_32_intrinsics.h` 的原文注释，不是凭印象：
 *   `_l` → "shifted left by the wrapped value of shift (shift & 31)"
 *   `_lc` → "shifted left by the clamped value of shift (min(shift, 32))"
 * 本仓**只提供非 `c` 的两条**；需要 clamp 语义请自行 `min(shift, 32)` 后再调用。
 * 边界值（shift = 0 / 32 在 wrap 下等价）由 hacc 的 e2e 逐个断言 —— 若实现悄悄
 * 用了 clamp，shift = 32 那一档会立刻变红。
 */
unsigned int __byte_perm(unsigned int x, unsigned int y, unsigned int s);
unsigned int __funnelshift_l(unsigned int lo, unsigned int hi, unsigned int shift);
unsigned int __funnelshift_r(unsigned int lo, unsigned int hi, unsigned int shift);

unsigned int clock(void);
unsigned long long clock64(void);

/* ------------------------------------------------------------------ */
/* 只读数据缓存加载（P6 R5 第二批）                                     */
/* ------------------------------------------------------------------ */
/*
 * `__ldg(p)` 声明「p 指向的数据在 kernel 生命周期内只读」，允许走非相干只读
 * 缓存（PTX `ld.global.nc`），省掉 L1 一致性维护的开销。
 *
 * **这是一条强承诺，不是优化提示**：LLVM 的 `!invariant.load` 等价于「这块内存
 * 在本函数内不会变」。若同一 kernel 内既 `__ldg` 又写同一块内存，编译器可能把
 * 重复读合并成一次 —— 与 CUDA 的 `__ldg` 约束一致（用户承诺只读），
 * hacc 侧**不做任何检查**。
 *
 * **红线：只能传指向全局内存的指针**。传 `__shared__` / local 指针是未定义行为
 * （与 CUDA 一致）：实现会把指针 `cvta.to.global` 后再读，指向的区域根本不对，
 * 且不会报错。
 *
 * 标量 4 个重载 + 向量 3 个（P6 R5 第二批续）。向量的道理与标量完全一样：
 * hacc 侧按**调用表达式的类型**决定 load 宽度，不需要另做重载分派机制 ——
 * `__ldg(&v4[i])` 的类型是 `float4`，于是发 `ld.global.nc.v4.f32` 一条指令。
 */
int __ldg(const int* p);
unsigned int __ldg(const unsigned int* p);
float __ldg(const float* p);
double __ldg(const double* p);
float4 __ldg(const float4* p);
int4 __ldg(const int4* p);
uint4 __ldg(const uint4* p);

/* ------------------------------------------------------------------ */
/* 向量构造（P6 R5）                                                   */
/* ------------------------------------------------------------------ */
/*
 * 这些是**聚合值返回**（`make_float3` 返回 `float3` 结构体），不是 wmma 那种出参 ABI。
 * S3 spike 已确认 EDG IL 原样保留 struct 返回值（routine type 就是 `P2 (float,float)`，
 * 调用节点 type 即 `P2`）—— 所以 hacc 侧只需构造一个聚合值，不需要隐藏参数。
 *
 * 由 coolicc 识别名字后发射 insertvalue 链，**不是函数调用**；故不带 `__device__` 属性。
 * 参数个数与类型必须与声明完全一致，否则 hacc 明确报错（不会静默构造出错误的结构体）。
 */
float2 make_float2(float x, float y);
float3 make_float3(float x, float y, float z);
float4 make_float4(float x, float y, float z, float w);

int2 make_int2(int x, int y);
int3 make_int3(int x, int y, int z);
int4 make_int4(int x, int y, int z, int w);

uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z);
uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w);

/* ------------------------------------------------------------------ */
/* FP16 转换（P6 R5 延伸）                                             */
/* ------------------------------------------------------------------ */
/*
 * `__float2half` → PTX `cvt.rn.f16.f32`；`__half2float` → `cvt.f32.f16`。
 *
 * 实现上 hacc 只发 `fptrunc` / `fpext`（`half` 是 LLVM 的原生 16 位浮点），
 * 不依赖任何 NVVM intrinsic —— 这一点由 spike 实测确认
 * （材料 `hacc/build/spike_half/f16.ll`，llc 直接给出上面两条指令）。
 *
 * 因为 `__half` 是 struct，**没有隐式转换**：`1.0f + h` 这类写法会编译失败，
 * 必须显式 `__half2float(h)`。这是刻意的，见类型定义处的说明。
 */
__half __float2half(float f);
float __half2float(__half h);

/* ------------------------------------------------------------------ */
/* warp 原语（P6 R4）                                         */
/* ------------------------------------------------------------------ */
/*
 * 九条全部落地（P6 R4）。由 coolicc 映射到 LLVM 19 的 NVVM intrinsic
 * （S1 spike 实测，见 hacc TODO）：
 *
 *   __shfl_sync      → llvm.nvvm.shfl.sync.idx.{i32,f32}    → shfl.sync.idx.b32
 *   __shfl_up_sync   → llvm.nvvm.shfl.sync.up.…             → shfl.sync.up.b32
 *   __shfl_down_sync → llvm.nvvm.shfl.sync.down.…           → shfl.sync.down.b32
 *   __shfl_xor_sync  → llvm.nvvm.shfl.sync.bfly.…（bfly!）  → shfl.sync.bfly.b32
 *   __ballot_sync    → llvm.nvvm.vote.ballot.sync           → vote.sync.ballot.b32
 *   __any_sync       → llvm.nvvm.vote.any.sync              → vote.sync.any.pred
 *   __all_sync       → llvm.nvvm.vote.all.sync              → vote.sync.all.pred
 *   __syncwarp       → llvm.nvvm.bar.warp.sync              → bar.warp.sync
 *   __activemask     → llvm.nvvm.activemask                 → activemask.b32
 *
 * 注意 f32 的 shuffle 也走 `b32` 指令（按位搬家），不是 `.f32`。
 *
 * **三条硬约束（hacc 侧不设防，违反不报错但结果错）**：
 *   1. `mask` 必须是**当前参与该 warp 的全部 lane**的位掩码。要全 warp 参与就传
 *      0xffffffff；只让一部分 lane 参与却传全 1，是未定义行为（与 CUDA 一致）。
 *   2. 这类调用必须由 warp 内**一致**执行到：放进 `if (lane < k)` 里只让部分 lane
 *      到达调用点，结果未定义且不报错 —— 与 MMA 的 KI-3 同类。
 *   3. 只有 warp 内的 lane 能互相 shuffle；**跨 warp 不生效**，也不会报错。
 *
 * **width 参数未支持**：CUDA 的 `__shfl_*_sync` 有 `int width = warpSize` 的第 4 个
 * 参数（把 warp 切成若干子段）。本仓声明**只收 3 个参数**，hacc 内部固定「整 warp
 * 一段」。传第 4 个实参会编不过（arity 不符），不会静默忽略。
 *
 * **越界行为**：`__shfl_up_sync` 在 `lane - delta < 段首` 时**返回自身的值**，
 * `__shfl_down_sync` 越界时同样返回自身（都不报错，与 CUDA 一致）。写前缀和 /
 * 归约时要自己判断 lane 边界。
 *
 * **不支持 double / long long**：LLVM 19 没有对应的 shuffle intrinsic（spike 实测：
 * `llvm.nvvm.shfl.sync.down.i64` 会被当成普通外部函数、生成未定义 call），
 * CUDA 的实现是**拆成两个 b32** 分别 shuffle 再拼回。本仓暂不实现，故不声明
 * 这些重载 —— 用了会因「找不到匹配重载」在 C 层就编不过，而不是静默出错。
 *
 * 声明与其它内建一致：**不带 `__device__` 属性**，否则会被当成用户可定义的设备函数。
 */
int __shfl_sync(unsigned int mask, int var, int srcLane);
unsigned int __shfl_sync(unsigned int mask, unsigned int var, int srcLane);
float __shfl_sync(unsigned int mask, float var, int srcLane);

int __shfl_up_sync(unsigned int mask, int var, unsigned int delta);
unsigned int __shfl_up_sync(unsigned int mask, unsigned int var, unsigned int delta);
float __shfl_up_sync(unsigned int mask, float var, unsigned int delta);

int __shfl_down_sync(unsigned int mask, int var, unsigned int delta);
unsigned int __shfl_down_sync(unsigned int mask, unsigned int var, unsigned int delta);
float __shfl_down_sync(unsigned int mask, float var, unsigned int delta);

/* laneMask 是异或用的位掩码（CUDA 签名如此，与 delta 语义不同）。 */
int __shfl_xor_sync(unsigned int mask, int var, int laneMask);
unsigned int __shfl_xor_sync(unsigned int mask, unsigned int var, int laneMask);
float __shfl_xor_sync(unsigned int mask, float var, int laneMask);

/* 返回 32 位掩码：第 i 位为 1 表示 lane i 的 predicate 非 0。 */
unsigned int __ballot_sync(unsigned int mask, int predicate);

/* 返回 int（非 0 表示真）：与 CUDA 一致，不要依赖具体非零值。 */
int __any_sync(unsigned int mask, int predicate);
int __all_sync(unsigned int mask, int predicate);

/* 无 mask 版本按「全 warp 参与」处理（mask = 0xffffffff）。 */
void __syncwarp(void);
void __syncwarp(unsigned int mask);

/* 当前 warp 中活跃 lane 的位掩码。 */
unsigned int __activemask(void);

/* ------------------------------------------------------------------ */
/* 设备端断言（P6 R6 的一半）                                          */
/* ------------------------------------------------------------------ */
/*
 * `cool_assert(expr)`：设备端断言。失败时让内核**以错误终止**，host 侧在
 * coolDeviceSynchronize / coolStreamSynchronize 拿到 coolErrorLaunchFailure（719）。
 *
 * **为什么不提供标准 `assert`**：CUDA 的 assert 落在 `__assertfail` 外部符号上，
 * 而实测（hacc 的 build/spike_printf/）在「纯 Driver API + 直接加载 PTX」这条路径下，
 * `__assertfail` 与 `vprintf` **都是静默空桩** —— 不报错、不输出、返回 0。
 * 所以这里绕开它们，改用 PTX `trap` 指令：拿不到「断言消息文本」，但能保证
 * **失败即报错**，不会静默错值（与项目「宁可编不过、不要静默错值」的口径一致）。
 *
 * **为什么不叫 `assert`**：用户若 `#include <assert.h>`，重定义标准宏会冲突并
 * 产生难查的告警。用独立名字，语义明确。
 *
 * **代价（使用前须知）**：launch failure 在 CUDA 里是 **context 级、粘性**的错误 ——
 * 一次断言失败之后，同一 context 内后续的 kernel 启动与同步都会继续失败，
 * 直到 coolDeviceReset 或新建 context。这与 CUDA 的 assert 行为一致。
 */
void __cool_assert_fail(void);
/* 用 do{}while(0) + if，**不用三目运算符**：hacc 的语言子集不含 `?:`
 * （实测 `((expr) ? (void)0 : f())` 会报「不支持的运算符」）。
 * 这个形式在任何语句位置都安全（含 `if (x) cool_assert(y);` 的悬垂 else 场景）。 */
#define cool_assert(expr)         \
    do {                          \
        if (!(expr)) {            \
            __cool_assert_fail(); \
        }                         \
    } while (0)

#endif /* __COOLCC__ */

#endif /* COOL_DEVICE_BUILTINS_H */
