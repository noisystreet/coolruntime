# TODO

待办与未决项。按主题分组，`[ ]` 未做 / `[x]` 已完成 / `[~]` 进行中。

跨项目（编译器等）的配对项会标注对端仓库，coolrt 侧只负责声明与运行时。

---

## A. 设备端内建（`include/cool/device_builtins.h`）

> 现状（2026-11-14 复核）：`__syncthreads`、`__threadfence{,_block,_system}`、6 种原子、
> 5 条 wmma 内建（出参 ABI）、16 个 f32 数学内建、`__launch_bounds__` 空宏；
> **此后又已落地**：warp 九条（A.3）、`bar.red` 三条（A.3）、`__ldg` 含向量重载、
> `__popc`/`__clz`/`__ffs`/`__brev`、`clock`/`clock64`、`make_*` 与 8 个向量类型、
> `__float2half`/`__half2float`、`cool_assert`、**`__byte_perm` / `__funnelshift_l·r`**、
> **`atomicInc` / `atomicDec`**。
> **仍未提供**：`make_uint2`/`make_double2`/`make_double4`（A.4）、
> 精确档 `sinf`/`cosf`/`expf`/`logf`/`powf`（A.2）。
> 内建声明本身是纯头文件改动（不改行为），但每项都需要对端 `hacc` 的 `coolicc` 同步加映射，
> 因此按「声明先行、映射跟上」推进。
>
> **详细方案与验收口径见 [runtime-api-plan.md](runtime-api-plan.md)**：warp 原语 = R4、
> 位操作 / `__ldg` / 向量补全 = R5、`printf`·`assert` = R6、动态共享内存 = R7。
> 本节只记**状态**，不复制方案（两处写同一件事必然漂移）。

### A.1 原子补完 —— 性价比最高

- [x] `atomicAnd` / `atomicOr` / `atomicXor`（`int*` + `unsigned int*` 重载）—— P5.1 完成。
      hacc 侧已映射到 `atomicrmw and/or/xor` → `atom.global.{and,or,xor}.b32`，真机竞争验证通过。
      **原来的边界已消除**：hacc 的表达式翻译当初不支持 `<<` `>>` `&` `|` `^` `~`，
      只能传字面量或已算好的变量，写不出 `atomicOr(&flag, 1u << tid)`。
      该缺口已在 hacc TODO B9 中补完（183/183 通过），现在这类写法可以正常编译。
      复合赋值（`|=` 等）也已在其 B9-2 中补齐（191/191），故 `atomicOr(&f, 1u << tid)`
      与 `flags |= bit` 都能正常编译。
- [x] `atomicInc` / `atomicDec` —— ✅ **已完成（2026-11-26，跨仓同轮）**：hacc 侧映射到
      `llvm.nvvm.atomic.load.{inc,dec}.32` → 单条 `atom.{global,}.{inc,dec}.u32`。
      **原判断需订正**：LLVM 19 的 `atomicrmw` 其实**有** `uinc_wrap` / `udec_wrap`，
      语义注释与 CUDA 一字不差（原记「无法用 atomicrmw 表达」是错的）；但它**不能用** ——
      NVPTX 后端没有对应指令选择，实测落成 `atom.global.cas.b32` 的重试循环。
      准确说法：**语义能表达，形态不能**。材料见 hacc `build/spike_atomic/`。

### A.2 数学函数 —— 分两档，不能一锅端

**第一批 · 零依赖**（`llvm.*` 标准 intrinsic，NVPTX 直接生成 PTX 指令）—— **已随 hacc S2 T3 落地**

- [x] `sqrtf` / `rsqrtf` / `fabsf` / `fminf` / `fmaxf` / `floorf` / `ceilf` / `truncf`
      —— 声明在本头 `__COOLCC__` 段，由 hacc `try_translate_math_call` 映射到单条 PTX 指令
      （`sqrt.rn` / `rsqrt.approx` / `abs` / `min` / `max` / `cvt.rmi·rpi·rzi`）。
- [x] `fmaf` 的精确档 —— 按 CUDA 命名收录为 **`__fmaf_rn`**（`fma.rn.f32`），
      未提供无 `_rn` 后缀的 `fmaf` 别名。
- [x] `roundf` 与 `fmaf` 别名 —— **已完成，但原判断有误，值得记一笔**。
      原条目写的是「`roundf`（`cvt.rni.f32`）」：**错的**。spike 实测 NVPTX 把
      `llvm.rint` / `llvm.nearbyint` 都降到 `cvt.rni.f32.f32` —— `.rni` 是
      **rint 语义（.5 舍入到偶数）**，而 CUDA `roundf` 是 **.5 远离零**。
      照原判断实现，`roundf(2.5)` 会返回 2 而不是 3，且能编、能跑、自测全绿
      （只有 .5 边界值能发现）。实际映射为 `llvm.round.f32`，展开成
      `copysign(0.5,x)+add.rn+cvt.rzi` 加两个边界 select（约 8 条指令）。
      同时补了 `rintf`（单条 `cvt.rni`），两者在 hacc 的 `round_fma.cu` 里用
      同一组 .5 输入**互相区分**。`make check` 252/252。

**第二批 · 需要决策**（`llvm.sin.f32` 等在 NVPTX **不会**直接落到 PTX，后端会生成对
libdevice `__nv_sinf` 的调用，需链接 `libdevice.10.bc`）

- [ ] `sinf` / `cosf` / `expf` / `logf` / `powf`（**精确档**）—— 仍需决策：接 libdevice
      （精度 IEEE，成本高）或维持现状。现状是 hacc **明确报错**并建议改用近似内建，不静默降级。
- [x] 若走近似：**必须用 CUDA 自己的快速内建命名** —— 已按此原则落地：只提供
      `__expf` / `__logf` / `__sinf` / `__cosf` / `__fdividef` / `rsqrtf`，
      未把 `sinf` 等精确函数悄悄换成 `.approx` 实现。

### A.3 warp 原语

> **块级归约已单独落地**（P6 R7，不在 warp 原语之列）：`__syncthreads_count/_and/_or`
> 已随本轮完成，映射到 PTX `bar.red.{popc,and,or}`。**关键实测**：LLVM 19 没有
> `llvm.nvvm.bar.red.*` intrinsic（会被当成普通外部函数、生成未定义 call），
> 故 hacc 侧用内联汇编发射；`bar.red` 是**三个**操作数 `d, a, c`（中间是参与
> 线程数，`0` = 取块大小），少写一个只在 ptxas 阶段报 `Arguments mismatch`。
> 下面这些 warp 原语**已全部落地（9/9）**，逐条状态见下列条目的 `[x]`
> （原文「仍未做」写于 S1 spike 之前，已作废）。

> **前置已解除**：hacc 的位运算符（`<<` `>>` `&` `|` `^` `~`）已在 hacc TODO B9 补完，
> warp 代码的典型写法（`threadIdx.x & 0x1F`、`srcLane ^ 1`）现在能正常编译。

- [x] **先 spike（S1，2026-11-14 完成）**：结论已回填
      [runtime-api-plan.md](runtime-api-plan.md) §5。要点：真名是
      `llvm.nvvm.shfl.sync.{idx,up,down,bfly}.{i32,f32}`（**bfly 不是 xor**），
      4 参数且 `mask` 为**显式操作数**；`vote.*` / `activemask` 的真名**不带 `.b32`**
      （写错不报错，会静默变成外部函数调用）；**`i64`/`f64` 无 intrinsic**，
      CUDA 对 `long long`/`double` 的 shuffle 是拆两个 b32 实现的。
      另确认 PTX 侧真落 `shfl.sync.<mode>.b32` / `vote.sync.ballot.b32` /
      `vote.sync.{any,all}.pred` / `bar.warp.sync` / `activemask.b32`。
      → **可以按此批量铺**，声明侧按 `i32`/`f32` 两档重载即可（double 需拆）。
- [x] **九条全部落地（9/9）**：`__shfl_{idx,up,down,xor}_sync`（各 3 档重载）+ `__ballot_sync`
      + `__any_sync` / `__all_sync` + `__syncwarp`（0 参 / 1 参两版本）+ `__activemask` ——
      随 hacc **C19** 落地，真机 e2e 验证（`warpShfl OK`）。
      **关键实测（踩了两次）**：PTX `shfl.sync.*.b32` 的第 4 个操作数 `c` 是 **clamp**，
      且方向随模式变：`.down` / `.idx` / `.bfly` 用**段上界 31**，`.up` 用**段下界 0**。
      传错不会报错，只会让每个 lane 拿回自己的值，而 **PTX 形态完全正常**。
      声明侧只收 3 个实参（CUDA 的 `width` 子段参数未支持，传第 4 个会编不过）；
      `double` / `long long` **不声明**（LLVM 19 无 64 位 shfl intrinsic，CUDA 是拆两个 b32）。

### A.4 其他内建

- [x] `__ldg`（只读数据缓存加载）—— P6 R5 第二批，hacc 侧已映射到 `ld.global.nc`。
      标量 4 个重载（`int` / `unsigned int` / `float` / `double`），**向量版待补**。
      两条红线（写在头注释里）：强承诺不是提示、只能传全局内存指针。
- [x] `__ldg` 的向量重载（`float4` / `int4` / `uint4`）—— 已完成。与标量走同一条
      翻译路径（load 宽度由调用表达式类型决定），hacc 侧零改动；golden 断言追加
      `ld.global.nc.v4`，证明是 128 位单次读而不是 4 条标量读。
      **顺带暴露的语言子集缺口已修**：`out4[i].x = ...` 这类**成员左值**当时 hacc 不支持
      （报「不支持的左值表达式」）；hacc C18 已完成（成员访问统一成「成员地址」，
      左值/右值共用一套），该用例现已改为成员左值写法并在 hacc 侧当回归用例。
- [x] 位操作：`__popc` / `__clz` / `__ffs` / `__brev` —— P6 R5 第一批，hacc 侧已映射到
      `popc.b32` / `clz.b32` / `brev.b32`；`__ffs` 走 `cttz + 1` 且**特判 0**（否则 `__ffs(0)`
      静默返回 33）。边界值在 hacc 的 `int_builtins.cu` 里逐个断言。
- [x] `clock()` / `clock64()`（内核内计时）—— 映射到 `%clock` / `%clock64`。返回
      `unsigned int` / `unsigned long long`（**不是** CUDA 的 `clock_t`），两者只能做差。
- [x] `make_float3` 等向量构造函数 —— **已完成**（`d4c41b1` 声明，hacc **C23** 映射）。
      头文件实有 `make_float2/3/4`、`make_int2/3/4`、`make_uint3/4`，真机用例
      `e2e_hacc_make_vectors`。**仍未提供**：`make_uint2` 与 `make_double2` / `make_double4`
      （类型本身已有，缺的只是构造函数；`double` 的设备端算术支持度整体未验证，
      见 [runtime-api-plan.md](runtime-api-plan.md) §8，补之前先核这一点）。
- [x] 向量类型覆盖：`char4` / `uchar4` / `short2` / `ushort2` / `longlong2` —— **已完成**
      （`device_builtins.h` 中均已定义，另有 `double3` / `long3`；3 分量按 CUDA 语义**无 padding**）。

---

## B. 主机端

### B.1 异步拷贝 —— 流才真正有用（✅ 已完成）

> 有流、有事件、有 `coolMallocHost`，此前**所有拷贝都是同步的**，写不出拷贝/计算重叠。

- [x] `coolMemcpyAsync(dst, src, count, kind, stream)`
- [x] `coolMemsetAsync(ptr, value, count, stream)`
- [x] `coolHostRegister` / `coolHostUnregister`（页锁定任意主机内存）

### B.2 查询类与元数据（✅ P5.5 完成）

- [x] `coolStreamGetPriority` / `coolStreamGetFlags` → `cuStreamGetPriority` / `cuStreamGetFlags`
- [x] `coolDeviceGetStreamPriorityRange`（没有它，`coolStreamCreateWithPriority` 的参数靠猜）
      → `cuCtxGetStreamPriorityRange`。**语义易搞反：数值越小优先级越高**，
      `leastPriority` 是数值最大的一端（实测本机 0），`greatestPriority` 是最小的一端（-5）。
- [x] `coolFuncGetAttributes`（对端 hacc 的 S2 需要内核元数据）
      新增公开结构体 `coolFuncAttributes`（5 项），Driver 侧无批量接口，
      由后端循环调用 `cuFuncGetAttribute` 填充。
      与 cudart 的差异：不含 `binaryVersion` / `cacheModeCA` / cluster 字段，字段只增不改。

### B.3 接口补齐规划（P6）—— R1 / R2 / R3 已完成，其余未开工

- [x] **R1 设备属性 + R2 错误码** —— `coolDeviceGetAttribute` + `coolDeviceProp` 追加 10 个字段；
  `coolError_t` 11 → 31 项（`NO_DEVICE` 与内核执行期错误各自有了专码）。
  详见 [runtime-api-plan.md](runtime-api-plan.md) §R1 / §R2 与 CHANGELOG。
  **遗留决策项**：3 处历史数值与 cudart 不同（`InvalidDevice` 10 vs 101、
  `MemoryAllocation` 3 vs `InitializationError`、`HostMemory*` 711/712 vs 712/713），
  本轮刻意未改（改即破坏 ABI），现状由 `cool_types.h` 注释与 `test_error` 锚点锁住。
- [x] **R3 2D / pitch 内存族** —— 新增 `coolMallocPitch` / `coolMemcpy2D` /
  `coolMemcpy2DAsync` / `coolMemset2D` / `coolMemset2DAsync`，公开类型
  `coolExtent` / `coolPos` / `coolPitchedPtr`（`cool_types.h`，C 兼容）。
  后端映射 `cuMemAllocPitch` + `CUDA_MEMCPY2D` + `cuMemsetD2D8`。
  **四个要点**：① pitch 与 width 的单位**都是字节**；② `pitch < width` 返回
  `coolErrorInvalidPitchValue`，不静默截断；③ `coolMemcpyDefault` 在 2D 下按
  `cuPointerGetAttribute(MEMORY_TYPE)` 逐个推断方向（`cuMemcpy2D` 要显式 memory type，
  没有一维那样的自动推断）；④ `coolMallocPitch` 的指针**必须登记进分配注册表**，
  否则 `coolFree` 会以「未知指针」拒绝（`cudaFree` 只认注册过的地址）。
  用例 `test_mem_2d`（width=13 / height=7，非 2 的幂，保证 padding 真非零）。
  **反向验证**：把 `dstPitch` 换成 `width` → 96/229 断言变红，报错点正是按 pitch
  索引的数值行。**未做**：`coolMemcpy3D` 与 `coolPitchedPtr` 形式的 2D 接口（可选）。
- [x] **R6 设备端 assert —— 已落地（打印通道否决）**：`cool_assert(expr)`（`cool_assert` 宏 +
  `__cool_assert_fail`）失败即 PTX `trap; exit;`，host 侧 sync 拿到 `coolErrorLaunchFailure`(719)。
  **拿不到断言消息文本**，但保证「失败即报错、不静默错值」。
  **`printf` 则明确否决**：实测 `vprintf` 在纯 Driver API 加载 PTX 的路径下是**静默空桩**
  （`cuModuleLoadData` 成功、kernel 确实执行、sync 无错，但返回 0 且 stdout 无输出；
  先 `cuCtxSetLimit(PRINTF_FIFO_SIZE, 1MB)` 再调用仍无输出）—— CUDA 的 printf 依赖
  device runtime，驱动 JIT 只给符号占位。要做得自研输出通道，建议永久 Non-Goal。
  详见 hacc `docs/TODO.md` C22 与 `build/spike_printf/`。
- [ ] 其余子项（R4–R9）按 **[runtime-api-plan.md](runtime-api-plan.md)** 分档推进。
      优先级：纯主机侧（设备属性 / 错误码 → 2D·pitch 内存族 → JIT 选项）先做，
      设备侧（warp 原语 / 位操作 / printf·assert / 动态共享内存）一律带 spike 前置、跨仓成对推进。
      **三个开工前置 spike**：warp intrinsic 形态、`extern __shared__` 的 IL 形态、可变参调用与聚合返回值。
- [x] **`coolDeviceSetLimit` / `coolDeviceGetLimit`** —— ✅ **已完成**（2026-11-14，纯主机侧，无 spike）：
      新增 `coolLimit` 枚举（`coolLimitStackSize` / `coolLimitPrintfFifoSize`，数值按 cudart 的
      `cudaLimit`）+ 两个公开函数，后端映射 `cuCtxSetLimit` / `cuCtxGetLimit`（**context 级**，
      故适配层先 `ensureContext`）。未收录的 limit 返回 `coolErrorUnsupportedLimit`（215）且不写
      `*value`；驱动的 `CUDA_ERROR_UNSUPPORTED_LIMIT` 也补进了 `result_map`，不再压成 Unknown。
      **两条实测口径**（探针 `build/probe_limit.cpp`）：① `coolLimitStackSize` 传 0 被驱动接受，
      但 0 栈等于之后任何设备函数调用都失败 → 已在 R 层拒绝（`InvalidValue`）；栈超上限
      （实测 1 GiB）由驱动报 `InvalidValue`。② `coolLimitPrintfFifoSize` 超大值被驱动**静默钳制**
      （设 2^60、读回 2 GiB）且返回成功 —— **回读值才是真值**。
      **单测 `test_limit`** 覆盖：未收录 limit（两个方向）、空指针、默认值 > 0、16 KiB 往返一致、
      printf FIFO 设得进读得回（`make check` **16 → 17**）。
      **真机验收**（hacc 侧 `tests/golden/e2e/recursion.cu`）：调 64 KiB 后 n=50 由失败转通过，
      即 hacc `docs/known-issues.md` **KI-4** 的正面解法。**KI-4 的返回码也随之实测为
      `700`（IllegalAddress）而非早先记的 999**——R2 补全错误码后的正确归因。
      反向验证：把 64 KiB 改回 1 KiB → `recursion FAILED[stack-64K]: n=50 sync_er=700`。

### B.4 主机 API 缺口（2026-11-14 盘点，按需推进）

> 盘点方式：把 `include/cool/cool_runtime_api.h` 的 60 个公开函数与 cudart 的常用面对照，
> 逐项在头文件里 grep 确认。**不是「没写文档」，是这些符号真的不存在。**
> 明确判 Non-Goal 的不要再提（graph / texture / Managed / 多 GPU / printf，见 §D 与
> [runtime-api-plan.md](runtime-api-plan.md) §4）。

| 缺口 | 对应 cudart | 现状与影响 |
| --- | --- | --- |
| `coolMemcpy3D` 族（含 `coolMalloc3D`） | `cudaMemcpy3D` / `cudaMalloc3D` | 2D / pitch 族已有（R3），3D 未做；体数据、多层图像拷贝写不出。R3 里记的「`coolMemcpy3D` 可选未做」就是这条 |
| ~~**`coolHostGetDevicePointer`**~~ | `cudaHostGetDevicePointer` | ✅ **已完成（2026-11-27）**：消除 `coolHostRegisterMapped` 的悬空语义。只对 `coolMallocHost` 分配或 `Mapped` 注册的内存有效，以**驱动**为准判定（不在主机侧猜「注册过没有」），普通 `malloc` 指针返回 `InvalidValue` 且 `*devPtr` 置 NULL。单测 `test_host_ptr`：同块内存的主机写入 → 设备指针读回一致、未注册返回 InvalidValue、`Mapped` 注册后可用 |
| `coolPointerGetAttributes` | `cudaPointerGetAttributes` | 后端内部有 `isDeviceMemory`，但未公开 → 用户无法判断某指针是设备内存 / 页锁定主机内存 / 普通主机内存 |
| `coolStreamAddCallback`、`coolStreamWaitValue32` / `coolStreamWriteValue32` | 同名 cudart | R8：host 回调与设备侧轮询同步（底层 `cuStreamWaitValue32`）。驱动不支持时要返回 `coolErrorNotSupported`，这点必须写进头注释 |
| ~~`coolModuleLoadDataEx`~~ | `cudaModuleLoadDataEx` | ✅ **已完成（2026-11-27）**：新增 `coolJitOption`（数值沿用 `CUjit_option`）+ 五参数接口，能在**载入期**指定 arch / optLevel / lineinfo。`options` 与 `optionValues` 必须成对，否则 `InvalidValue`；选项**直接透传**给驱动，不做白名单（集合随 CUDA 版本增长，硬编码会挡住新选项）。单测 `test_module_ex` 用「**非法选项必须被驱动拒绝**」证明选项真的转发下去了 —— 这条专抓「收了参数不生效」 |
| `coolFuncSetCacheConfig` / `coolDeviceSetCacheConfig` | 同名 | 未见需求，优先级最低：先记着，不排期 |
| `make_uint2` / `make_double2`·`4`；64 位 `__shfl_*`；`__shfl_*` 的 `width` 子段实参 | — | 设备内建**声明侧**缺口，见 A.3 / A.4 |
| f16 算术与 `__half2`、精确档 `sinf`/`cosf`/…、`__cvta_generic_to_shared` | — | 设备内建缺口，见 A.2 / A.4 与 [runtime-api-plan.md](runtime-api-plan.md) §R5–R7。~~`atomicInc`/`atomicDec`~~ 已于 2026-11-26 落地；~~`__byte_perm` / `__funnelshift_l·r`~~ 于 2026-11-14；~~`cp.async`（`__pipeline_memcpy_async` / `__pipeline_commit` / `__pipeline_wait_prior`）~~ 于 2026-11-27 落地（`__COOLCC__` 段，hacc 侧 `cp.async.ca.shared.global.{4,8,16}` + 内联汇编 commit/wait）。`__cvta_generic_to_shared` **仍缺，但 cp.async 目前用不到它**（dst 直接吃 shared 指针） |

**排序建议**（2026-11-27 更新）：**已完成** —— `coolModuleLoadDataEx`（调试收益、无依赖）与
`coolHostGetDevicePointer`（消除悬空语义）。**剩余按序**：`coolMemcpy3D` 族（体数据 / 多层
图像写不出）> `coolPointerGetAttributes`（指针种类无法判断，排障靠猜）> R8 流补遗
（`coolStreamAddCallback` / `WaitValue32` / `WriteValue32`）> cache config（无需求，不排期）。

**纪律**：本表只收「头文件里确实没有」的项；加新行前先 grep，别照抄 cudart 全表 ——
大部分项（Managed / graph / texture / 多 GPU / peer / printf）是**明确 Non-Goal**，
重复登记只会稀释清单。

---

## C. 文档与一致性

- [x] 默认流语义定稿 → [ADR 0005](adr/0005-default-stream-semantics.md)
      （`NULL` = legacy 默认流，不引入 `COOL_STRICT_DEFAULT_STREAM`）
- [x] `README` 「已实现」表补 symbol 四件套
- [ ] 一致性对照测试框架形态（独立 target / 编译期双实现）—— ARCHITECTURE 的 Open Decision，Due P4

---

## D. 明确不做（Non-Goals）

沿用 `docs/ARCHITECTURE.md` §Non-Goals 与实施方案 P5+ 的判断：

- 分离编译 / 跨 TU 设备链接、动态并行
- 统一内存（`__managed__`）、高级统一寻址
- 多 GPU / peer / Graph / texture
- per-thread 默认流（见 [ADR 0005](adr/0005-default-stream-semantics.md)）
- 设备端 C++ 异常 / RTTI / 协程 / 虚函数 / 函数指针
