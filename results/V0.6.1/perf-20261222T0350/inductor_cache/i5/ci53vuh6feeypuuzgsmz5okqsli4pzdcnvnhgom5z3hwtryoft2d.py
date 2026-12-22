# AOT ID: ['22_backward']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._C._dynamo.guards import copy_misaligned
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cpu_pinned = torch._C._dynamo.guards._empty_strided_cpu_pinned
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
empty_strided_mtia = torch._C._dynamo.guards._empty_strided_mtia
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/l3/cl3gguqb25lhisny3jm3sdoyk7e3ntdzmf32dsfy7s7mfjfhnkps.py
# Topologically Sorted Source Nodes: [view_262, clamp_min_29, angle_19, small_19, square_97, truediv_247, sub_149, truediv_248, add_227, mul_336, sin_39, truediv_249, square_99, mul_337, second_19, mul_400, matmul_78, mul_401, sum_61, skew_49, sin_38, truediv_246, mul_403, sum_62, full_default_21, where_50, where_51, mul_404, pow_141, mul_405, mul_406, div_251, neg_70, mul_407, div_252, cos, mul_408, mul_409, add_353, div_253, pow_142, mul_410, mul_411, neg_71, div_254, add_354, where_52, where_53, div_256, neg_72, mul_412, div_257, add_355, cos_1, mul_413, add_356, div_258, mul_415, add_357, neg_73, div_259, add_358, mul_416, div_260, ge, where_54, add_359], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.scalar_tensor, aten.neg, aten.cos, aten.ge]
# Source node to ATen node mapping:
#   add_227 => add_347
#   add_353 => add_353
#   add_354 => add_354
#   add_355 => add_355
#   add_356 => add_356
#   add_357 => add_357
#   add_358 => add_358
#   add_359 => add_359
#   angle_19 => sqrt_29
#   clamp_min_29 => clamp_min_29
#   cos => cos
#   cos_1 => cos_1
#   div_251 => div_251
#   div_252 => div_252
#   div_253 => div_253
#   div_254 => div_254
#   div_256 => div_256
#   div_257 => div_257
#   div_258 => div_258
#   div_259 => div_259
#   div_260 => div_260
#   full_default_21 => full_default_21
#   ge => ge
#   matmul_78 => view_256
#   mul_336 => mul_396
#   mul_337 => mul_397
#   mul_400 => mul_400
#   mul_401 => mul_401
#   mul_403 => mul_403
#   mul_404 => mul_404
#   mul_405 => mul_405
#   mul_406 => mul_406
#   mul_407 => mul_407
#   mul_408 => mul_408
#   mul_409 => mul_409
#   mul_410 => mul_410
#   mul_411 => mul_411
#   mul_412 => mul_412
#   mul_413 => mul_413
#   mul_415 => mul_415
#   mul_416 => mul_416
#   neg_70 => neg_70
#   neg_71 => neg_71
#   neg_72 => neg_72
#   neg_73 => neg_73
#   pow_141 => pow_141
#   pow_142 => pow_142
#   second_19 => where_49
#   sin_38 => sin_38
#   sin_39 => sin_39
#   skew_49 => view_253
#   small_19 => lt_29
#   square_97 => pow_138
#   square_99 => pow_140
#   sub_149 => sub_179
#   sum_61 => sum_61
#   sum_62 => sum_62
#   truediv_246 => div_246
#   truediv_247 => div_247
#   truediv_248 => div_248
#   truediv_249 => div_249
#   view_262 => view_262
#   where_50 => where_50
#   where_51 => where_51
#   where_52 => where_52
#   where_53 => where_53
#   where_54 => where_54
# Graph fragment:
#   %bmm_71 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_71]
#   %bmm_68 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_68]
#   %cat_107 : Tensor "f32[1, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_107]
#   %unsqueeze_338 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=unsqueeze_338]
#   %sum_61 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=sum_61]
#   %sum_62 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=sum_62]
#   %add_355 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=add_355]
#   %view_262 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_71, [1, 14, 3, 3]), kwargs = {})
#   %clamp_min_29 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_338, 1e-06), kwargs = {})
#   %sqrt_29 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_29,), kwargs = {})
#   %lt_29 : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_338, 1e-06), kwargs = {})
#   %pow_138 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_338, 2), kwargs = {})
#   %div_247 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_338, 24), kwargs = {})
#   %sub_179 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.5, %div_247), kwargs = {})
#   %div_248 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_138, 720), kwargs = {})
#   %add_347 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_179, %div_248), kwargs = {})
#   %mul_396 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt_29, 0.5), kwargs = {})
#   %sin_39 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_396,), kwargs = {})
#   %div_249 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_39, %sqrt_29), kwargs = {})
#   %pow_140 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_249, 2), kwargs = {})
#   %mul_397 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_140, 2), kwargs = {})
#   %where_49 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_29, %add_347, %mul_397), kwargs = {})
#   %mul_400 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_262, %where_49), kwargs = {})
#   %view_256 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_68, [1, 14, 3, 3]), kwargs = {})
#   %mul_401 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_262, %view_256), kwargs = {})
#   %sum_61 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_401, [2, 3], True), kwargs = {})
#   %view_253 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_107, [1, 14, 3, 3]), kwargs = {})
#   %sin_38 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt_29,), kwargs = {})
#   %div_246 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_38, %sqrt_29), kwargs = {})
#   %mul_403 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_262, %view_253), kwargs = {})
#   %sum_62 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_403, [2, 3], True), kwargs = {})
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_50 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_29, %full_default_21, %sum_61), kwargs = {})
#   %where_51 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_29, %sum_61, %full_default_21), kwargs = {})
#   %mul_404 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_50, 2), kwargs = {})
#   %pow_141 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_249, 1.0), kwargs = {})
#   %mul_405 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_141, 2.0), kwargs = {})
#   %mul_406 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_404, %mul_405), kwargs = {})
#   %div_251 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_249, %sqrt_29), kwargs = {})
#   %neg_70 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_406,), kwargs = {})
#   %mul_407 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_70, %div_251), kwargs = {})
#   %div_252 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_406, %sqrt_29), kwargs = {})
#   %cos : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%mul_396,), kwargs = {})
#   %mul_408 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_252, %cos), kwargs = {})
#   %mul_409 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_408, 0.5), kwargs = {})
#   %add_353 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_407, %mul_409), kwargs = {})
#   %div_253 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_51, 720), kwargs = {})
#   %pow_142 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_338, 1.0), kwargs = {})
#   %mul_410 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_142, 2.0), kwargs = {})
#   %mul_411 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_253, %mul_410), kwargs = {})
#   %neg_71 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_51,), kwargs = {})
#   %div_254 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_71, 24), kwargs = {})
#   %add_354 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_411, %div_254), kwargs = {})
#   %where_52 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_29, %full_default_21, %sum_62), kwargs = {})
#   %where_53 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_29, %sum_62, %full_default_21), kwargs = {})
#   %div_256 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_246, %sqrt_29), kwargs = {})
#   %neg_72 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_52,), kwargs = {})
#   %mul_412 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_72, %div_256), kwargs = {})
#   %div_257 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_52, %sqrt_29), kwargs = {})
#   %add_355 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_353, %mul_412), kwargs = {})
#   %cos_1 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%sqrt_29,), kwargs = {})
#   %mul_413 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_257, %cos_1), kwargs = {})
#   %add_356 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_355, %mul_413), kwargs = {})
#   %div_258 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_53, 120), kwargs = {})
#   %mul_415 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_258, %mul_410), kwargs = {})
#   %add_357 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_354, %mul_415), kwargs = {})
#   %neg_73 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_53,), kwargs = {})
#   %div_259 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_73, 6), kwargs = {})
#   %add_358 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_357, %div_259), kwargs = {})
#   %mul_416 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%sqrt_29, 2), kwargs = {})
#   %div_260 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_356, %mul_416), kwargs = {})
#   %ge : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%unsqueeze_338, 1e-06), kwargs = {})
#   %where_54 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ge, %div_260, %full_default_21), kwargs = {})
#   %add_359 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_358, %where_54), kwargs = {})
#   return %sum_61,%sum_62,%mul_400,%add_355,%add_359
triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_0 = async_compile.triton('triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 2, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 168, 'r0_': 2520}}
)
@triton.jit
def triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 14
    r0_numel = 9
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp7 = tl.load(in_ptr2 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp13 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp0 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp14 = tl.full([1, 1], 1e-06, tl.float32)
    tmp15 = tmp13 < tmp14
    tmp16 = tl.full([1, 1], 0.041666666666666664, tl.float32)
    tmp17 = tmp13 * tmp16
    tmp18 = tl.full([1, 1], 0.5, tl.float32)
    tmp19 = tmp18 - tmp17
    tmp20 = tmp13 * tmp13
    tmp21 = tl.full([1, 1], 0.001388888888888889, tl.float32)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp19 + tmp22
    tmp24 = triton_helpers.maximum(tmp13, tmp14)
    tmp25 = tl.sqrt_rn(tmp24)
    tmp26 = tmp25 * tmp18
    tmp27 = tl_math.sin(tmp26)
    tmp28 = (tmp27 / tmp25)
    tmp29 = tmp28 * tmp28
    tmp30 = tl.full([1, 1], 2.0, tl.float32)
    tmp31 = tmp29 * tmp30
    tmp32 = tl.where(tmp15, tmp23, tmp31)
    tmp33 = tmp0 * tmp32
    tmp34 = tl.full([1, 1], 0.0, tl.float32)
    tmp35 = tl.where(tmp15, tmp34, tmp6)
    tmp36 = tmp35 * tmp30
    tmp37 = tmp28 * tmp30
    tmp38 = tmp36 * tmp37
    tmp39 = -tmp38
    tmp40 = (tmp28 / tmp25)
    tmp41 = tmp39 * tmp40
    tmp42 = (tmp38 / tmp25)
    tmp43 = tl_math.cos(tmp26)
    tmp44 = tmp42 * tmp43
    tmp45 = tmp44 * tmp18
    tmp46 = tmp41 + tmp45
    tmp47 = tl.where(tmp15, tmp34, tmp12)
    tmp48 = -tmp47
    tmp49 = tl_math.sin(tmp25)
    tmp50 = (tmp49 / tmp25)
    tmp51 = (tmp50 / tmp25)
    tmp52 = tmp48 * tmp51
    tmp53 = tmp46 + tmp52
    tmp54 = tl.where(tmp15, tmp6, tmp34)
    tmp55 = tmp54 * tmp21
    tmp56 = tmp13 * tmp30
    tmp57 = tmp55 * tmp56
    tmp58 = -tmp54
    tmp59 = tmp58 * tmp16
    tmp60 = tmp57 + tmp59
    tmp61 = tl.where(tmp15, tmp12, tmp34)
    tmp62 = tl.full([1, 1], 0.008333333333333333, tl.float32)
    tmp63 = tmp61 * tmp62
    tmp64 = tmp63 * tmp56
    tmp65 = tmp60 + tmp64
    tmp66 = -tmp61
    tmp67 = tl.full([1, 1], 0.16666666666666666, tl.float32)
    tmp68 = tmp66 * tmp67
    tmp69 = tmp65 + tmp68
    tmp70 = tmp13 >= tmp14
    tmp71 = (tmp47 / tmp25)
    tmp72 = tl_math.cos(tmp25)
    tmp73 = tmp71 * tmp72
    tmp74 = tmp53 + tmp73
    tmp75 = tmp25 * tmp30
    tmp76 = (tmp74 / tmp75)
    tmp77 = tl.where(tmp70, tmp76, tmp34)
    tmp78 = tmp69 + tmp77
    tl.store(out_ptr1 + (r0_1 + 9*x0), tmp33, r0_mask & xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp78, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ud/cudj2pyyml43pboqi7zo2s6o56c44nr6begocay46mdkfkkdzmyu.py
# Topologically Sorted Source Nodes: [view_262, clamp_min_29, angle_19, small_19, square_97, view_264, view_265, add_351, truediv_244, sub_148, truediv_245, add_226, sin_38, truediv_246, first_19, mul_402, add_352, view_266, select_71, select_72, select_73, select_75, select_76, select_77, neg_74, add_360, neg_75, add_361, neg_76, add_362, unsqueeze_341, unsqueeze_342, unsqueeze_343, cat_110], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   add_226 => add_346
#   add_351 => add_351
#   add_352 => add_352
#   add_360 => add_360
#   add_361 => add_361
#   add_362 => add_362
#   angle_19 => sqrt_29
#   cat_110 => cat_110
#   clamp_min_29 => clamp_min_29
#   first_19 => where_48
#   mul_402 => mul_402
#   neg_74 => neg_74
#   neg_75 => neg_75
#   neg_76 => neg_76
#   select_71 => select_71
#   select_72 => select_72
#   select_73 => select_73
#   select_75 => select_75
#   select_76 => select_76
#   select_77 => select_77
#   sin_38 => sin_38
#   small_19 => lt_29
#   square_97 => pow_138
#   sub_148 => sub_178
#   truediv_244 => div_244
#   truediv_245 => div_245
#   truediv_246 => div_246
#   unsqueeze_341 => unsqueeze_341
#   unsqueeze_342 => unsqueeze_342
#   unsqueeze_343 => unsqueeze_343
#   view_262 => view_262
#   view_264 => view_264
#   view_265 => view_265
#   view_266 => view_266
# Graph fragment:
#   %bmm_72 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_72]
#   %bmm_73 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_73]
#   %bmm_71 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_71]
#   %unsqueeze_338 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=unsqueeze_338]
#   %view_262 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_71, [1, 14, 3, 3]), kwargs = {})
#   %clamp_min_29 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_338, 1e-06), kwargs = {})
#   %sqrt_29 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_29,), kwargs = {})
#   %lt_29 : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_338, 1e-06), kwargs = {})
#   %pow_138 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_338, 2), kwargs = {})
#   %view_264 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_72, [1, 14, 3, 3]), kwargs = {})
#   %view_265 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_73, [1, 14, 3, 3]), kwargs = {})
#   %add_351 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_264, %view_265), kwargs = {})
#   %div_244 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_338, 6), kwargs = {})
#   %sub_178 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_244), kwargs = {})
#   %div_245 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_138, 120), kwargs = {})
#   %add_346 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_178, %div_245), kwargs = {})
#   %sin_38 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt_29,), kwargs = {})
#   %div_246 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_38, %sqrt_29), kwargs = {})
#   %where_48 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_29, %add_346, %div_246), kwargs = {})
#   %mul_402 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_262, %where_48), kwargs = {})
#   %add_352 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_351, %mul_402), kwargs = {})
#   %view_266 : Tensor "f32[1, 14, 9][126, 9, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.reshape.default](args = (%add_352, [1, 14, 9]), kwargs = {})
#   %select_71 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_266, -1, 1), kwargs = {})
#   %select_72 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_266, -1, 2), kwargs = {})
#   %select_73 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_266, -1, 3), kwargs = {})
#   %select_75 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_266, -1, 5), kwargs = {})
#   %select_76 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_266, -1, 6), kwargs = {})
#   %select_77 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_266, -1, 7), kwargs = {})
#   %neg_74 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_76,), kwargs = {})
#   %add_360 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_72, %neg_74), kwargs = {})
#   %neg_75 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_75,), kwargs = {})
#   %add_361 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_77, %neg_75), kwargs = {})
#   %neg_76 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_71,), kwargs = {})
#   %add_362 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_73, %neg_76), kwargs = {})
#   %unsqueeze_341 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_361, 2), kwargs = {})
#   %unsqueeze_342 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_360, 2), kwargs = {})
#   %unsqueeze_343 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_362, 2), kwargs = {})
#   %cat_110 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_341, %unsqueeze_342, %unsqueeze_343], -1), kwargs = {})
#   return %cat_110
triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_1 = async_compile.triton('triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 336}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr1 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tmp5 + tmp6
    tmp8 = tl.load(in_ptr2 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr3 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.full([1], 1e-06, tl.float32)
    tmp11 = tmp9 < tmp10
    tmp12 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp13 = tmp9 * tmp12
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp14 - tmp13
    tmp16 = tmp9 * tmp9
    tmp17 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp15 + tmp18
    tmp20 = triton_helpers.maximum(tmp9, tmp10)
    tmp21 = tl.sqrt_rn(tmp20)
    tmp22 = tl_math.sin(tmp21)
    tmp23 = (tmp22 / tmp21)
    tmp24 = tl.where(tmp11, tmp19, tmp23)
    tmp25 = tmp8 * tmp24
    tmp26 = tmp7 + tmp25
    tmp27 = tl.load(in_ptr0 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.load(in_ptr1 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp27 + tmp28
    tmp30 = tl.load(in_ptr2 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tmp33 = -tmp32
    tmp34 = tmp26 + tmp33
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp4, tmp34, tmp35)
    tmp37 = tmp0 >= tmp3
    tmp38 = tl.full([1], 2, tl.int64)
    tmp39 = tmp0 < tmp38
    tmp40 = tmp37 & tmp39
    tmp41 = tl.load(in_ptr0 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.load(in_ptr1 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tmp41 + tmp42
    tmp44 = tl.load(in_ptr2 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr3 + (x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.full([1], 1e-06, tl.float32)
    tmp47 = tmp45 < tmp46
    tmp48 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp49 = tmp45 * tmp48
    tmp50 = tl.full([1], 1.0, tl.float32)
    tmp51 = tmp50 - tmp49
    tmp52 = tmp45 * tmp45
    tmp53 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp54 = tmp52 * tmp53
    tmp55 = tmp51 + tmp54
    tmp56 = triton_helpers.maximum(tmp45, tmp46)
    tmp57 = tl.sqrt_rn(tmp56)
    tmp58 = tl_math.sin(tmp57)
    tmp59 = (tmp58 / tmp57)
    tmp60 = tl.where(tmp47, tmp55, tmp59)
    tmp61 = tmp44 * tmp60
    tmp62 = tmp43 + tmp61
    tmp63 = tl.load(in_ptr0 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp64 = tl.load(in_ptr1 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp65 = tmp63 + tmp64
    tmp66 = tl.load(in_ptr2 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp67 = tmp66 * tmp60
    tmp68 = tmp65 + tmp67
    tmp69 = -tmp68
    tmp70 = tmp62 + tmp69
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp40, tmp70, tmp71)
    tmp73 = tmp0 >= tmp38
    tmp74 = tl.full([1], 3, tl.int64)
    tmp75 = tmp0 < tmp74
    tmp76 = tl.load(in_ptr0 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp77 = tl.load(in_ptr1 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp78 = tmp76 + tmp77
    tmp79 = tl.load(in_ptr2 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp80 = tl.load(in_ptr3 + (x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp81 = tl.full([1], 1e-06, tl.float32)
    tmp82 = tmp80 < tmp81
    tmp83 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp84 = tmp80 * tmp83
    tmp85 = tl.full([1], 1.0, tl.float32)
    tmp86 = tmp85 - tmp84
    tmp87 = tmp80 * tmp80
    tmp88 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp89 = tmp87 * tmp88
    tmp90 = tmp86 + tmp89
    tmp91 = triton_helpers.maximum(tmp80, tmp81)
    tmp92 = tl.sqrt_rn(tmp91)
    tmp93 = tl_math.sin(tmp92)
    tmp94 = (tmp93 / tmp92)
    tmp95 = tl.where(tmp82, tmp90, tmp94)
    tmp96 = tmp79 * tmp95
    tmp97 = tmp78 + tmp96
    tmp98 = tl.load(in_ptr0 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp99 = tl.load(in_ptr1 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp100 = tmp98 + tmp99
    tmp101 = tl.load(in_ptr2 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp102 = tmp101 * tmp95
    tmp103 = tmp100 + tmp102
    tmp104 = -tmp103
    tmp105 = tmp97 + tmp104
    tmp106 = tl.full(tmp105.shape, 0.0, tmp105.dtype)
    tmp107 = tl.where(tmp73, tmp105, tmp106)
    tmp108 = tl.where(tmp40, tmp72, tmp107)
    tmp109 = tl.where(tmp4, tmp36, tmp108)
    tl.store(out_ptr0 + (x2), tmp109, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/y3/cy34lsmzyx2fl4y3aq2mk7ijrfwt564o4tlrzqgwz7kvqpypeq2a.py
# Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, lengths_9], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
# Source node to ATen node mapping:
#   edges_9 => sub_166
#   getitem_327 => slice_235
#   getitem_328 => slice_236
#   lengths_9 => pow_131, pow_132, sum_56
# Graph fragment:
#   %cat_102 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_102]
#   %slice_235 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_236 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 0, -1), kwargs = {})
#   %sub_166 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_235, %slice_236), kwargs = {})
#   %pow_131 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_166, 2), kwargs = {})
#   %sum_56 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_131, [-1], True), kwargs = {})
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_56, 0.5), kwargs = {})
#   return %pow_132
triton_poi_fused_linalg_vector_norm_slice_sub_2 = async_compile.triton('triton_poi_fused_linalg_vector_norm_slice_sub_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_linalg_vector_norm_slice_sub_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 120}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_linalg_vector_norm_slice_sub_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp3 = tmp2 * tmp2
    tmp6 = tmp4 - tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tmp3 + tmp7
    tmp11 = tmp9 - tmp10
    tmp12 = tmp11 * tmp11
    tmp13 = tmp8 + tmp12
    tmp14 = tl.sqrt_rn(tmp13)
    tl.store(out_ptr0 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/3t/c3t2rf2syyqkk6gs2gnool4a4e5gnv3aqeztjvswl7haxhl47hms.py
# Topologically Sorted Source Nodes: [slice_254, full_default_21, squeeze_20, squeeze_21, unsqueeze_340, expand_190, pow_144, mul_417, mul_418, add_363, mul_419, full_default_26, add_364, mul_420, full_default_27, add_365, slice_256, slice_258, mul_421, mul_422, stretch_9, ge_1, eq_20, logical_and, log, mul_423, where_55, mul_424, mul_428, mul_429, div_262, neg_88, constant_pad_nd_64, constant_pad_nd_65, add_415, div_284], Original ATen: [aten.slice, aten.scalar_tensor, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice_backward, aten.div, aten.ge, aten.eq, aten.logical_and, aten.log, aten.where, aten.neg, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   add_363 => add_363
#   add_364 => add_364
#   add_365 => add_365
#   add_415 => add_415
#   constant_pad_nd_64 => constant_pad_nd_64
#   constant_pad_nd_65 => constant_pad_nd_65
#   div_262 => div_262
#   div_284 => div_284
#   eq_20 => eq_20
#   expand_190 => expand_190
#   full_default_21 => full_default_21
#   full_default_26 => full_default_26
#   full_default_27 => full_default_27
#   ge_1 => ge_1
#   log => log
#   logical_and => logical_and
#   mul_417 => mul_417
#   mul_418 => mul_418
#   mul_419 => mul_419
#   mul_420 => mul_420
#   mul_421 => mul_421
#   mul_422 => mul_422
#   mul_423 => mul_423
#   mul_424 => mul_424
#   mul_428 => mul_428
#   mul_429 => mul_429
#   neg_88 => neg_88
#   pow_144 => pow_144
#   slice_254 => slice_254
#   slice_256 => slice_256
#   slice_258 => slice_258
#   squeeze_20 => squeeze_20
#   squeeze_21 => squeeze_21
#   stretch_9 => div_231
#   unsqueeze_340 => unsqueeze_340
#   where_55 => where_55
# Graph fragment:
#   %tangents_4 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=tangents_4]
#   %add_359 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_359]
#   %mul_395 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_395]
#   %cat_110 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_110]
#   %pow_136 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_136]
#   %add_344 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_344]
#   %primals_19 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_19]
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %tangents_3 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=tangents_3]
#   %tangents_1 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_16 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %add_415 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_415]
#   %slice_254 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tangents_1, 1, 1, 16), kwargs = {})
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %squeeze_20 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_359, 3), kwargs = {})
#   %squeeze_21 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_20, 2), kwargs = {})
#   %unsqueeze_340 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_21, -1), kwargs = {})
#   %expand_190 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_340, [1, 14, 3]), kwargs = {})
#   %pow_144 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_395, 1.0), kwargs = {})
#   %mul_417 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_144, 2.0), kwargs = {})
#   %mul_418 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_190, %mul_417), kwargs = {})
#   %add_363 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_418, %cat_110), kwargs = {})
#   %mul_419 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_363, -4e-05), kwargs = {})
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default_1 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_419, 1, 1, 9223372036854775807), kwargs = {})
#   %add_364 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_4, %slice_scatter_default_1), kwargs = {})
#   %mul_420 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_254, 4e-05), kwargs = {})
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default_2 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_420, 1, 1, 9223372036854775807), kwargs = {})
#   %add_365 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_3, %slice_scatter_default_2), kwargs = {})
#   %slice_256 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_364, 1, 1, 15), kwargs = {})
#   %slice_scatter_default_4 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_256, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_258 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_365, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_5 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_258, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_421 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_4, %add_344), kwargs = {})
#   %mul_422 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_4, %pow_136), kwargs = {})
#   %div_231 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %ge_1 : Tensor "b8[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%div_231, 0), kwargs = {})
#   %eq_20 : Tensor "b8[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_19, 0), kwargs = {})
#   %logical_and : Tensor "b8[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_and.default](args = (%eq_20, %ge_1), kwargs = {})
#   %log : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.log.default](args = (%primals_19,), kwargs = {})
#   %mul_423 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_136, %log), kwargs = {})
#   %where_55 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_and, %full_default_21, %mul_423), kwargs = {})
#   %mul_424 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_421, %where_55), kwargs = {})
#   %mul_428 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_5, %primals_18), kwargs = {})
#   %mul_429 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_428, 8e-05), kwargs = {})
#   %div_262 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_429, %primals_16), kwargs = {})
#   %neg_88 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_262,), kwargs = {})
#   %constant_pad_nd_64 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_88, [0, 0, -1, 0]), kwargs = {})
#   %constant_pad_nd_65 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_262, [0, 0, 0, -1]), kwargs = {})
#   %add_415 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_64, %constant_pad_nd_65), kwargs = {})
#   %div_284 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_415, %div_231), kwargs = {})
#   return %mul_422,%mul_424,%add_415,%div_284
triton_poi_fused_add_constant_pad_nd_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_3 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 4, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3048}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp26 = tl.load(in_ptr4 + (x2), xmask)
    tmp28 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp30 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr1 + ((-1) + x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr2 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp10 = tl.full([1], 2.0, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp8 * tmp11
    tmp13 = tl.load(in_ptr3 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], -4e-05, tl.float32)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp7, tmp16, tmp17)
    tmp19 = tl.full([1], 0.0, tl.float32)
    tmp20 = tl.where(tmp6, tmp18, tmp19)
    tmp21 = tmp3 + tmp20
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp2, tmp21, tmp22)
    tmp24 = tl.full([1], 0.0, tl.float32)
    tmp25 = tl.where(tmp2, tmp23, tmp24)
    tmp27 = tmp25 * tmp26
    tmp29 = tmp25 * tmp28
    tmp31 = tmp30 == tmp24
    tmp33 = tl.full([1], 50.76142131979695, tl.float32)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 >= tmp24
    tmp36 = tmp31 & tmp35
    tmp37 = tl_math.log(tmp30)
    tmp38 = tmp26 * tmp37
    tmp39 = tl.where(tmp36, tmp24, tmp38)
    tmp40 = tmp29 * tmp39
    tmp41 = 1 + x1
    tmp42 = tl.full([1], 0, tl.int64)
    tmp43 = tmp41 >= tmp42
    tmp44 = 1 + x1
    tmp45 = tl.full([1], 1, tl.int64)
    tmp46 = tmp44 >= tmp45
    tmp47 = tmp46 & tmp43
    tmp48 = tl.load(in_ptr7 + (3 + x2), tmp47 & xmask, other=0.0)
    tmp49 = 1 + x1
    tmp50 = tl.full([1], 1, tl.int64)
    tmp51 = tmp49 >= tmp50
    tmp52 = tmp51 & tmp47
    tmp53 = tl.load(in_ptr8 + (3 + x2), tmp52 & xmask, other=0.0)
    tmp54 = tl.full([1], 4e-05, tl.float32)
    tmp55 = tmp53 * tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.full([1], 0.0, tl.float32)
    tmp59 = tl.where(tmp51, tmp57, tmp58)
    tmp60 = tmp48 + tmp59
    tmp61 = tl.full(tmp60.shape, 0.0, tmp60.dtype)
    tmp62 = tl.where(tmp47, tmp60, tmp61)
    tmp63 = tl.full([1], 0.0, tl.float32)
    tmp64 = tl.where(tmp46, tmp62, tmp63)
    tmp65 = tl.load(in_ptr9 + (0))
    tmp66 = tl.broadcast_to(tmp65, [XBLOCK])
    tmp67 = tl.where(tmp43, tmp66, 0.0)
    tmp68 = tmp64 * tmp67
    tmp69 = tl.full([1], 8e-05, tl.float32)
    tmp70 = tmp68 * tmp69
    tmp71 = tl.load(in_ptr10 + (1 + x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp72 = (tmp70 / tmp71)
    tmp73 = -tmp72
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp43, tmp73, tmp74)
    tmp76 = tl.full([1], 16, tl.int64)
    tmp77 = tmp0 < tmp76
    tmp78 = x1
    tmp79 = tl.full([1], 1, tl.int64)
    tmp80 = tmp78 >= tmp79
    tmp81 = tmp80 & tmp77
    tmp82 = tl.load(in_ptr7 + (x2), tmp81 & xmask, other=0.0)
    tmp83 = x1
    tmp84 = tl.full([1], 1, tl.int64)
    tmp85 = tmp83 >= tmp84
    tmp86 = tmp85 & tmp81
    tmp87 = tl.load(in_ptr8 + (x2), tmp86 & xmask, other=0.0)
    tmp88 = tl.full([1], 4e-05, tl.float32)
    tmp89 = tmp87 * tmp88
    tmp90 = tl.full(tmp89.shape, 0.0, tmp89.dtype)
    tmp91 = tl.where(tmp86, tmp89, tmp90)
    tmp92 = tl.full([1], 0.0, tl.float32)
    tmp93 = tl.where(tmp85, tmp91, tmp92)
    tmp94 = tmp82 + tmp93
    tmp95 = tl.full(tmp94.shape, 0.0, tmp94.dtype)
    tmp96 = tl.where(tmp81, tmp94, tmp95)
    tmp97 = tl.full([1], 0.0, tl.float32)
    tmp98 = tl.where(tmp80, tmp96, tmp97)
    tmp99 = tl.load(in_ptr9 + (0))
    tmp100 = tl.broadcast_to(tmp99, [XBLOCK])
    tmp101 = tl.where(tmp77, tmp100, 0.0)
    tmp102 = tmp98 * tmp101
    tmp103 = tl.full([1], 8e-05, tl.float32)
    tmp104 = tmp102 * tmp103
    tmp105 = tl.load(in_ptr10 + (x1), tmp77 & xmask, eviction_policy='evict_last', other=0.0)
    tmp106 = (tmp104 / tmp105)
    tmp107 = tl.full(tmp106.shape, 0.0, tmp106.dtype)
    tmp108 = tl.where(tmp77, tmp106, tmp107)
    tmp109 = tmp75 + tmp108
    tmp110 = (tmp109 / tmp34)
    tl.store(out_ptr0 + (x2), tmp27, xmask)
    tl.store(in_out_ptr0 + (x2), tmp40, xmask)
    tl.store(out_ptr1 + (x2), tmp109, xmask)
    tl.store(out_ptr2 + (x2), tmp110, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/7p/c7pw7s5ekuzifnwdilggel6djpumhz7p6uvvy3lzmgzdsqnojwbq.py
# Topologically Sorted Source Nodes: [stretch_9, div_261, mul_426, mul_427, div_265, mul_432, cross, index_120, mul_433, index_122, mul_434, sub_180, mul_435, mul_436, sub_181, add_376, add_377, div_271, mul_442, add_381, mul_443, index_128, mul_444, index_130, mul_445, sub_182, mul_446, mul_447, sub_183, view_271, squeeze_22, add_417, mul_477, mul_478, add_420], Original ATen: [aten.div, aten.mul, aten.linalg_cross, aten.add, aten.view, aten.squeeze]
# Source node to ATen node mapping:
#   add_376 => add_376
#   add_377 => add_377
#   add_381 => add_381
#   add_417 => add_417
#   add_420 => add_420
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   div_261 => div_261
#   div_265 => div_265
#   div_271 => div_271
#   index_120 => index_120
#   index_122 => index_122
#   index_128 => index_128
#   index_130 => index_130
#   mul_426 => mul_426
#   mul_427 => mul_427
#   mul_432 => mul_432
#   mul_433 => mul_433
#   mul_434 => mul_434
#   mul_435 => mul_435
#   mul_436 => mul_436
#   mul_442 => mul_442
#   mul_443 => mul_443
#   mul_444 => mul_444
#   mul_445 => mul_445
#   mul_446 => mul_446
#   mul_447 => mul_447
#   mul_477 => mul_477
#   mul_478 => mul_478
#   squeeze_22 => squeeze_22
#   stretch_9 => div_231
#   sub_180 => sub_180
#   sub_181 => sub_181
#   sub_182 => sub_182
#   sub_183 => sub_183
#   view_271 => view_271
# Graph fragment:
#   %mul_422 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_422]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %div_240 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_240]
#   %index_119 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_119]
#   %index_117 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_117]
#   %index_118 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_118]
#   %index_116 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_116]
#   %add_376 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_376]
#   %index_114 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_114]
#   %index_112 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_112]
#   %bmm_76 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_76]
#   %index_115 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_115]
#   %index_113 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_113]
#   %add_417 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_417]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %div_231 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %div_261 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_422, %primals_15), kwargs = {})
#   %mul_426 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_261, %div_231), kwargs = {})
#   %mul_427 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_426, 8e-05), kwargs = {})
#   %div_265 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_427, %div_231), kwargs = {})
#   %mul_432 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_265, %div_240), kwargs = {})
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %index_120 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_427, [None, None, %remainder]), kwargs = {})
#   %mul_433 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_120, %index_118), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %index_122 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_427, [None, None, %remainder_1]), kwargs = {})
#   %mul_434 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_122, %index_116), kwargs = {})
#   %sub_180 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_433, %mul_434), kwargs = {})
#   %mul_435 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_119, %index_122), kwargs = {})
#   %mul_436 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_117, %index_120), kwargs = {})
#   %sub_181 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_435, %mul_436), kwargs = {})
#   %add_376 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_432, %sub_181), kwargs = {})
#   %add_377 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_422, %sub_180), kwargs = {})
#   %div_271 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_376, %div_231), kwargs = {})
#   %mul_442 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_271, %primals_15), kwargs = {})
#   %add_381 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_377, %mul_442), kwargs = {})
#   %mul_443 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_427, 0.019700000000000002), kwargs = {})
#   %index_128 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_443, [None, None, %remainder]), kwargs = {})
#   %mul_444 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_128, %index_114), kwargs = {})
#   %index_130 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_443, [None, None, %remainder_1]), kwargs = {})
#   %mul_445 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_130, %index_112), kwargs = {})
#   %sub_182 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_444, %mul_445), kwargs = {})
#   %mul_446 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_115, %index_130), kwargs = {})
#   %mul_447 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_113, %index_128), kwargs = {})
#   %sub_183 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_446, %mul_447), kwargs = {})
#   %view_271 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_76, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_22 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_271, -1), kwargs = {})
#   %add_417 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_182, %squeeze_22), kwargs = {})
#   %mul_477 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_417, %primals_13), kwargs = {})
#   %mul_478 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_477, %div_231), kwargs = {})
#   %add_420 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_183, %mul_478), kwargs = {})
#   return %add_376,%add_381,%add_417,%add_420
triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4 = async_compile.triton('triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_out_ptr3': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 4, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3264}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 3)
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp13 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (((2 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr4 + (x2), xmask)
    tmp20 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp21 = tl.load(in_ptr1 + (((1 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp30 = tl.load(in_ptr5 + (x2), xmask)
    tmp39 = tl.load(in_out_ptr2 + (x2), xmask)
    tmp42 = tl.load(in_ptr6 + (x2), xmask)
    tmp45 = tl.load(in_ptr7 + (x2), xmask)
    tmp47 = tl.load(in_out_ptr3 + (x2), xmask)
    tmp49 = tl.load(in_ptr8 + (x2), xmask)
    tmp52 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = (tmp0 / tmp1)
    tmp4 = tl.full([1], 50.76142131979695, tl.float32)
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 * tmp5
    tmp7 = tl.full([1], 8e-05, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = (tmp8 / tmp5)
    tmp11 = tmp9 * tmp10
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp15 * tmp5
    tmp17 = tmp16 * tmp7
    tmp18 = tmp12 * tmp17
    tmp22 = (tmp20 / tmp21)
    tmp23 = tmp22 * tmp5
    tmp24 = tmp23 * tmp7
    tmp25 = tmp19 * tmp24
    tmp26 = tmp18 - tmp25
    tmp27 = tmp11 + tmp26
    tmp29 = tmp24 * tmp28
    tmp31 = tmp17 * tmp30
    tmp32 = tmp29 - tmp31
    tmp33 = tmp0 + tmp32
    tmp34 = (tmp27 / tmp5)
    tmp35 = tmp34 * tmp1
    tmp36 = tmp33 + tmp35
    tmp37 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp38 = tmp24 * tmp37
    tmp40 = tmp38 * tmp39
    tmp41 = tmp17 * tmp37
    tmp43 = tmp41 * tmp42
    tmp44 = tmp40 - tmp43
    tmp46 = tmp44 + tmp45
    tmp48 = tmp47 * tmp41
    tmp50 = tmp49 * tmp38
    tmp51 = tmp48 - tmp50
    tmp53 = tmp46 * tmp52
    tmp54 = tmp53 * tmp5
    tmp55 = tmp51 + tmp54
    tl.store(in_out_ptr0 + (x2), tmp27, xmask)
    tl.store(in_out_ptr1 + (x2), tmp36, xmask)
    tl.store(in_out_ptr2 + (x2), tmp46, xmask)
    tl.store(in_out_ptr3 + (x2), tmp55, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/x2/cx2uckp7nom6exfa7gmpkfumcrygdwuqunteymwhi4utkyreyhnu.py
# Topologically Sorted Source Nodes: [stretch_9, div_261, mul_426, mul_427, constant_pad_nd_60, constant_pad_nd_61, add_390, mul_448], Original ATen: [aten.div, aten.mul, aten.constant_pad_nd, aten.add]
# Source node to ATen node mapping:
#   add_390 => add_390
#   constant_pad_nd_60 => constant_pad_nd_60
#   constant_pad_nd_61 => constant_pad_nd_61
#   div_261 => div_261
#   mul_426 => mul_426
#   mul_427 => mul_427
#   mul_448 => mul_448
#   stretch_9 => div_231
# Graph fragment:
#   %mul_422 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_422]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %div_231 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %div_261 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_422, %primals_15), kwargs = {})
#   %mul_426 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_261, %div_231), kwargs = {})
#   %mul_427 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_426, 8e-05), kwargs = {})
#   %constant_pad_nd_60 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_427, [0, 0, 0, -1]), kwargs = {})
#   %constant_pad_nd_61 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_427, [0, 0, -1, 0]), kwargs = {})
#   %add_390 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_60, %constant_pad_nd_61), kwargs = {})
#   %mul_448 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_390, 0.009850000000000001), kwargs = {})
#   return %mul_448
triton_poi_fused_add_constant_pad_nd_div_mul_5 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 684}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_5(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp0 = x1
    tmp1 = tl.full([1], 15, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.load(in_ptr1 + (x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.load(in_ptr2 + (x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.full([1], 50.76142131979695, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp5 * tmp8
    tmp10 = tl.full([1], 8e-05, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp2, tmp11, tmp12)
    tmp14 = 1 + x1
    tmp15 = tl.full([1], 0, tl.int64)
    tmp16 = tmp14 >= tmp15
    tmp17 = tl.load(in_ptr0 + (3 + x2), tmp16 & xmask, other=0.0)
    tmp18 = tl.load(in_ptr1 + (x0), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = (tmp17 / tmp18)
    tmp20 = tl.load(in_ptr2 + (1 + x1), tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = tl.full([1], 50.76142131979695, tl.float32)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp19 * tmp22
    tmp24 = tl.full([1], 8e-05, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp16, tmp25, tmp26)
    tmp28 = tmp13 + tmp27
    tmp29 = tl.full([1], 0.009850000000000001, tl.float32)
    tmp30 = tmp28 * tmp29
    tl.store(out_ptr0 + (x2), tmp30, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/4m/c4menc52fa2zdyv6xgnwqulxkgc2xh6hju5ryappnqefleucpigz.py
# Topologically Sorted Source Nodes: [stretch_9, div_261, mul_426, mul_427, neg_77, cross, constant_pad_nd_60, constant_pad_nd_62, add_391, index_136, mul_449, index_138, mul_450, sub_184, mul_451, mul_452, sub_185, add_400, getitem_334, getitem_335, add_216, joint_stretch_9, pow_19, div_274, mul_456, add_401, div_275, neg_84, square_94, squared_28, clamp_min_28, sine_9, lt_28, gt_9, and__9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, atan2_9, truediv_236, factor_9, mul_459], Original ATen: [aten.div, aten.mul, aten.neg, aten.linalg_cross, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
# Source node to ATen node mapping:
#   add_214 => add_322
#   add_215 => add_323
#   add_216 => add_324
#   add_391 => add_391
#   add_400 => add_400
#   add_401 => add_401
#   and__9 => bitwise_and_9
#   atan2_9 => atan2_9
#   clamp_min_28 => clamp_min_28
#   constant_pad_nd_60 => constant_pad_nd_60
#   constant_pad_nd_62 => constant_pad_nd_62
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   div_261 => div_261
#   div_274 => div_274
#   div_275 => div_275
#   factor_9 => where_47
#   getitem_334 => slice_239
#   getitem_335 => slice_240
#   gt_9 => gt_9
#   index_136 => index_136
#   index_138 => index_138
#   joint_stretch_9 => mul_375
#   lt_28 => lt_28
#   mul_319 => mul_373
#   mul_426 => mul_426
#   mul_427 => mul_427
#   mul_449 => mul_449
#   mul_450 => mul_450
#   mul_451 => mul_451
#   mul_452 => mul_452
#   mul_456 => mul_456
#   mul_459 => mul_459
#   neg_77 => neg_77
#   neg_84 => neg_84
#   pow_19 => pow_135
#   sine_9 => sqrt_28
#   square_94 => pow_133
#   square_95 => pow_134
#   squared_28 => sum_58
#   stretch_9 => div_231
#   sub_184 => sub_184
#   sub_185 => sub_185
#   truediv_234 => div_234
#   truediv_235 => div_235
#   truediv_236 => div_236
# Graph fragment:
#   %mul_422 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_422]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %mul_448 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_448]
#   %index_110 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_110]
#   %index_108 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_108]
#   %index_111 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_111]
#   %index_109 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_109]
#   %add_400 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=add_400]
#   %primals_14 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %div_275 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_275]
#   %cat_104 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_104]
#   %mul_372 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0" = PlaceHolder[target=mul_372]
#   %div_231 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %div_261 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_422, %primals_15), kwargs = {})
#   %mul_426 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_261, %div_231), kwargs = {})
#   %mul_427 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_426, 8e-05), kwargs = {})
#   %neg_77 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%mul_427,), kwargs = {})
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %constant_pad_nd_60 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_427, [0, 0, 0, -1]), kwargs = {})
#   %constant_pad_nd_62 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_77, [0, 0, -1, 0]), kwargs = {})
#   %add_391 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_62, %constant_pad_nd_60), kwargs = {})
#   %index_136 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_448, [None, None, %remainder]), kwargs = {})
#   %mul_449 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_136, %index_110), kwargs = {})
#   %index_138 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_448, [None, None, %remainder_1]), kwargs = {})
#   %mul_450 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_138, %index_108), kwargs = {})
#   %sub_184 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_449, %mul_450), kwargs = {})
#   %mul_451 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_111, %index_138), kwargs = {})
#   %mul_452 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_109, %index_136), kwargs = {})
#   %sub_185 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_451, %mul_452), kwargs = {})
#   %add_400 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_391, %sub_184), kwargs = {})
#   %slice_239 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_231, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_240 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_231, 1, 0, -1), kwargs = {})
#   %add_324 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_239, %slice_240), kwargs = {})
#   %mul_375 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_324, 0.5), kwargs = {})
#   %pow_135 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_375, 3), kwargs = {})
#   %div_274 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_400, %pow_135), kwargs = {})
#   %mul_456 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_274, %primals_14), kwargs = {})
#   %add_401 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_185, %mul_456), kwargs = {})
#   %div_275 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_401, 0.019700000000000002), kwargs = {})
#   %neg_84 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%div_275,), kwargs = {})
#   %pow_133 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_104, 2), kwargs = {})
#   %sum_58 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_133, [-1], True), kwargs = {})
#   %clamp_min_28 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_58, 1.1754943508222875e-38), kwargs = {})
#   %sqrt_28 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_28,), kwargs = {})
#   %lt_28 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%sum_58, 1e-06), kwargs = {})
#   %gt_9 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%mul_372, 0), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt_28, %gt_9), kwargs = {})
#   %div_234 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_58, 6), kwargs = {})
#   %add_322 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_234, 1), kwargs = {})
#   %pow_134 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_58, 2), kwargs = {})
#   %mul_373 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_134, 3), kwargs = {})
#   %div_235 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_373, 40), kwargs = {})
#   %add_323 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_322, %div_235), kwargs = {})
#   %atan2_9 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_28, %mul_372), kwargs = {})
#   %div_236 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2_9, %sqrt_28), kwargs = {})
#   %where_47 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_9, %add_323, %div_236), kwargs = {})
#   %mul_459 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_84, %where_47), kwargs = {})
#   return %add_400,%div_275,%mul_459
triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6 = async_compile.triton('triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 19, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2196}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp30 = tl.load(in_ptr3 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp31 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp33 = tl.load(in_ptr3 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr4 + (x2), xmask)
    tmp38 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp40 = tl.load(in_ptr5 + (x2), xmask)
    tmp43 = tl.load(in_ptr2 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr6 + (x2), xmask)
    tmp59 = tl.load(in_ptr7 + (3*x1), xmask, eviction_policy='evict_last')
    tmp61 = tl.load(in_ptr7 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp64 = tl.load(in_ptr7 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp69 = tl.load(in_ptr8 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (3 + x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.load(in_ptr1 + (x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.load(in_ptr2 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.full([1], 50.76142131979695, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp5 * tmp8
    tmp10 = tl.full([1], 8e-05, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = -tmp11
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp2, tmp12, tmp13)
    tmp15 = x1
    tmp16 = tl.full([1], 15, tl.int64)
    tmp17 = tmp15 < tmp16
    tmp18 = tl.load(in_ptr0 + (x2), tmp17 & xmask, other=0.0)
    tmp19 = tl.load(in_ptr1 + (x0), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp20 = (tmp18 / tmp19)
    tmp21 = tl.load(in_ptr2 + (x1), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.full([1], 50.76142131979695, tl.float32)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 * tmp23
    tmp25 = tl.full([1], 8e-05, tl.float32)
    tmp26 = tmp24 * tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp17, tmp26, tmp27)
    tmp29 = tmp14 + tmp28
    tmp32 = tmp30 * tmp31
    tmp35 = tmp33 * tmp34
    tmp36 = tmp32 - tmp35
    tmp37 = tmp29 + tmp36
    tmp39 = tmp38 * tmp33
    tmp41 = tmp40 * tmp30
    tmp42 = tmp39 - tmp41
    tmp44 = tl.full([1], 50.76142131979695, tl.float32)
    tmp45 = tmp43 * tmp44
    tmp47 = tmp46 * tmp44
    tmp48 = tmp45 + tmp47
    tmp49 = tl.full([1], 0.5, tl.float32)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp50 * tmp50
    tmp52 = tmp51 * tmp50
    tmp53 = (tmp37 / tmp52)
    tmp55 = tmp53 * tmp54
    tmp56 = tmp42 + tmp55
    tmp57 = tmp56 * tmp44
    tmp58 = -tmp57
    tmp60 = tmp59 * tmp59
    tmp62 = tmp61 * tmp61
    tmp63 = tmp60 + tmp62
    tmp65 = tmp64 * tmp64
    tmp66 = tmp63 + tmp65
    tmp67 = tl.full([1], 1e-06, tl.float32)
    tmp68 = tmp66 < tmp67
    tmp70 = tl.full([1], 0.0, tl.float32)
    tmp71 = tmp69 > tmp70
    tmp72 = tmp68 & tmp71
    tmp73 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp74 = tmp66 * tmp73
    tmp75 = tl.full([1], 1.0, tl.float32)
    tmp76 = tmp74 + tmp75
    tmp77 = tmp66 * tmp66
    tmp78 = tl.full([1], 3.0, tl.float32)
    tmp79 = tmp77 * tmp78
    tmp80 = tl.full([1], 0.025, tl.float32)
    tmp81 = tmp79 * tmp80
    tmp82 = tmp76 + tmp81
    tmp83 = tl.full([1], 1.1754943508222875e-38, tl.float32)
    tmp84 = triton_helpers.maximum(tmp66, tmp83)
    tmp85 = tl.sqrt_rn(tmp84)
    tmp86 = libdevice.atan2(tmp85, tmp69)
    tmp87 = (tmp86 / tmp85)
    tmp88 = tl.where(tmp72, tmp82, tmp87)
    tmp89 = tmp58 * tmp88
    tl.store(in_out_ptr0 + (x2), tmp37, xmask)
    tl.store(in_out_ptr1 + (x2), tmp57, xmask)
    tl.store(out_ptr0 + (x2), tmp89, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/b2/cb2ycvujtbvmwjdujwc5pcb4ohhvcn4ft3svjkm7np4bmjtmvj54.py
# Topologically Sorted Source Nodes: [stretch_9, getitem_334, getitem_335, add_216, joint_stretch_9, pow_19, div_273, neg_82, mul_453, sum_68, pow_145, mul_454, mul_455, mul_457], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
# Source node to ATen node mapping:
#   add_216 => add_324
#   div_273 => div_273
#   getitem_334 => slice_239
#   getitem_335 => slice_240
#   joint_stretch_9 => mul_375
#   mul_453 => mul_453
#   mul_454 => mul_454
#   mul_455 => mul_455
#   mul_457 => mul_457
#   neg_82 => neg_82
#   pow_145 => pow_145
#   pow_19 => pow_135
#   stretch_9 => div_231
#   sum_68 => sum_68
# Graph fragment:
#   %add_400 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=add_400]
#   %div_238 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_238]
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %div_231 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %slice_239 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_231, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_240 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_231, 1, 0, -1), kwargs = {})
#   %add_324 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_239, %slice_240), kwargs = {})
#   %mul_375 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_324, 0.5), kwargs = {})
#   %pow_135 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_375, 3), kwargs = {})
#   %div_273 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_238, %pow_135), kwargs = {})
#   %neg_82 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_400,), kwargs = {})
#   %mul_453 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_82, %div_273), kwargs = {})
#   %sum_68 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_453, [2], True), kwargs = {})
#   %pow_145 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_375, 2.0), kwargs = {})
#   %mul_454 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_145, 3.0), kwargs = {})
#   %mul_455 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sum_68, %mul_454), kwargs = {})
#   %mul_457 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_455, 0.5), kwargs = {})
#   return %mul_457
triton_poi_fused_add_div_mul_neg_pow_slice_sum_7 = async_compile.triton('triton_poi_fused_add_div_mul_neg_pow_slice_sum_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_pow_slice_sum_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 224}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_pow_slice_sum_7(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (1 + x0), xmask)
    tmp6 = tl.load(in_ptr2 + (x0), xmask)
    tmp15 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp1 = -tmp0
    tmp4 = tl.full([1], 50.76142131979695, tl.float32)
    tmp5 = tmp3 * tmp4
    tmp7 = tmp6 * tmp4
    tmp8 = tmp5 + tmp7
    tmp9 = tl.full([1], 0.5, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tmp11 * tmp10
    tmp13 = (tmp2 / tmp12)
    tmp14 = tmp1 * tmp13
    tmp16 = -tmp15
    tmp18 = (tmp17 / tmp12)
    tmp19 = tmp16 * tmp18
    tmp20 = tmp14 + tmp19
    tmp22 = -tmp21
    tmp24 = (tmp23 / tmp12)
    tmp25 = tmp22 * tmp24
    tmp26 = tmp20 + tmp25
    tmp27 = tl.full([1], 3.0, tl.float32)
    tmp28 = tmp11 * tmp27
    tmp29 = tmp26 * tmp28
    tmp30 = tmp29 * tmp9
    tl.store(out_ptr0 + (x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/dc/cdcrjdvceh6oszrmyllnfsmdboipoaghgbitr7k2hukezwbrip2e.py
# Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, stretch_9, sum_63, div_261, mul_425, mul_426, sum_64, add_366, mul_427, neg_77, mul_430, div_265, sum_65, add_367, mul_431, sum_66, div_267, neg_78, mul_437, mul_438, div_270, neg_80, mul_441, sum_67, add_380, full_default_34, add_402, add_403, div_283, neg_89, mul_475, sum_70, add_416, mul_477, matmul_75, tangent_9, mul_479, sum_71, add_419, truediv_232, view_274, squeeze_23, div_286, neg_91, mul_481, sum_72, add_423, div_288, add_424], Original ATen: [aten.slice, aten.sub, aten.div, aten.sum, aten.mul, aten.add, aten.neg, aten.slice_backward, aten.view, aten.squeeze]
# Source node to ATen node mapping:
#   add_366 => add_366
#   add_367 => add_367
#   add_380 => add_380
#   add_402 => add_402
#   add_403 => add_403
#   add_416 => add_416
#   add_419 => add_419
#   add_423 => add_423
#   add_424 => add_424
#   div_261 => div_261
#   div_265 => div_265
#   div_267 => div_267
#   div_270 => div_270
#   div_283 => div_283
#   div_286 => div_286
#   div_288 => div_288
#   edges_9 => sub_166
#   full_default_34 => full_default_34
#   getitem_327 => slice_235
#   getitem_328 => slice_236
#   matmul_75 => view_246
#   mul_425 => mul_425
#   mul_426 => mul_426
#   mul_427 => mul_427
#   mul_430 => mul_430
#   mul_431 => mul_431
#   mul_437 => mul_437
#   mul_438 => mul_438
#   mul_441 => mul_441
#   mul_475 => mul_475
#   mul_477 => mul_477
#   mul_479 => mul_479
#   mul_481 => mul_481
#   neg_77 => neg_77
#   neg_78 => neg_78
#   neg_80 => neg_80
#   neg_89 => neg_89
#   neg_91 => neg_91
#   squeeze_23 => squeeze_23
#   stretch_9 => div_231
#   sum_63 => sum_63
#   sum_64 => sum_64
#   sum_65 => sum_65
#   sum_66 => sum_66
#   sum_67 => sum_67
#   sum_70 => sum_70
#   sum_71 => sum_71
#   sum_72 => sum_72
#   tangent_9 => squeeze_18
#   truediv_232 => div_232
#   view_274 => view_274
# Graph fragment:
#   %mul_422 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_422]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %mul_391 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_391]
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %div_264 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_264]
#   %div_239 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_239]
#   %mul_424 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_424]
#   %sum_64 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_64]
#   %sum_65 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_65]
#   %add_376 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_376]
#   %add_380 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_380]
#   %mul_457 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=mul_457]
#   %add_415 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_415]
#   %div_233 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_233]
#   %add_417 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_417]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %bmm_65 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_65]
#   %bmm_77 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_77]
#   %cat_102 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_102]
#   %sum_66 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_66]
#   %div_240 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_240]
#   %mul_385 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_385]
#   %sum_72 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_72]
#   %add_416 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_416]
#   %sum_71 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_71]
#   %slice_235 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_236 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 0, -1), kwargs = {})
#   %sub_166 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_235, %slice_236), kwargs = {})
#   %div_231 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %sum_63 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_424, [2], True), kwargs = {})
#   %div_261 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_422, %primals_15), kwargs = {})
#   %mul_425 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_261, %mul_391), kwargs = {})
#   %mul_426 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_261, %div_231), kwargs = {})
#   %sum_64 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_425, [2], True), kwargs = {})
#   %add_366 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_63, %sum_64), kwargs = {})
#   %mul_427 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_426, 8e-05), kwargs = {})
#   %neg_77 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%mul_427,), kwargs = {})
#   %mul_430 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_77, %div_264), kwargs = {})
#   %div_265 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_427, %div_231), kwargs = {})
#   %sum_65 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_430, [2], True), kwargs = {})
#   %add_367 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_366, %sum_65), kwargs = {})
#   %mul_431 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_265, %div_239), kwargs = {})
#   %sum_66 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_431, [2], True), kwargs = {})
#   %div_267 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_240, %mul_385), kwargs = {})
#   %neg_78 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_66,), kwargs = {})
#   %mul_437 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_78, %div_267), kwargs = {})
#   %mul_438 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_437, 0.019700000000000002), kwargs = {})
#   %div_270 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_239, %div_231), kwargs = {})
#   %neg_80 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_376,), kwargs = {})
#   %mul_441 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_80, %div_270), kwargs = {})
#   %sum_67 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_441, [2], True), kwargs = {})
#   %add_380 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_367, %sum_67), kwargs = {})
#   %full_default_34 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 1], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default_8 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_34, %mul_457, 1, 0, -1), kwargs = {})
#   %add_402 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_380, %slice_scatter_default_8), kwargs = {})
#   %slice_scatter_default_9 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_34, %mul_457, 1, 1, 9223372036854775807), kwargs = {})
#   %add_403 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_402, %slice_scatter_default_9), kwargs = {})
#   %div_283 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_233, %div_231), kwargs = {})
#   %neg_89 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_415,), kwargs = {})
#   %mul_475 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_89, %div_283), kwargs = {})
#   %sum_70 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_475, [2], True), kwargs = {})
#   %add_416 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_403, %sum_70), kwargs = {})
#   %mul_477 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_417, %primals_13), kwargs = {})
#   %view_246 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_65, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_18 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_246, -1), kwargs = {})
#   %mul_479 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_477, %squeeze_18), kwargs = {})
#   %sum_71 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_479, [2], True), kwargs = {})
#   %add_419 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_416, %sum_71), kwargs = {})
#   %div_232 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_166, %pow_132), kwargs = {})
#   %view_274 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_77, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_23 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_274, -1), kwargs = {})
#   %div_286 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_232, %pow_132), kwargs = {})
#   %neg_91 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%squeeze_23,), kwargs = {})
#   %mul_481 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_91, %div_286), kwargs = {})
#   %sum_72 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_481, [2], True), kwargs = {})
#   %add_423 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_438, %sum_72), kwargs = {})
#   %div_288 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_419, 0.019700000000000002), kwargs = {})
#   %add_424 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_423, %div_288), kwargs = {})
#   return %sum_64,%sum_65,%sum_66,%add_380,%add_416,%sum_71,%sum_72,%add_424
triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8 = async_compile.triton('triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'in_ptr15': '*fp32', 'in_ptr16': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8', 'mutated_arg_names': ['in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 50, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 532}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8(in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp10 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (2))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp17 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (x0), xmask)
    tmp27 = tl.load(in_ptr4 + (3*x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr5 + (3*x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr5 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr5 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr6 + (3*x0), xmask, eviction_policy='evict_last')
    tmp53 = tl.load(in_ptr6 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr6 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp59 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp63 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp86 = tl.load(in_ptr9 + (3*x0), xmask, eviction_policy='evict_last')
    tmp88 = tl.load(in_ptr10 + (3*x0), xmask, eviction_policy='evict_last')
    tmp91 = tl.load(in_ptr9 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp93 = tl.load(in_ptr10 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp97 = tl.load(in_ptr9 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr10 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp104 = tl.load(in_ptr11 + (3*x0), xmask, eviction_policy='evict_last')
    tmp105 = tl.load(in_ptr12 + (0))
    tmp106 = tl.broadcast_to(tmp105, [XBLOCK])
    tmp108 = tl.load(in_ptr13 + (3*x0), xmask, eviction_policy='evict_last')
    tmp110 = tl.load(in_ptr11 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp111 = tl.load(in_ptr12 + (1))
    tmp112 = tl.broadcast_to(tmp111, [XBLOCK])
    tmp114 = tl.load(in_ptr13 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp117 = tl.load(in_ptr11 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp118 = tl.load(in_ptr12 + (2))
    tmp119 = tl.broadcast_to(tmp118, [XBLOCK])
    tmp121 = tl.load(in_ptr13 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp124 = tl.load(in_ptr14 + (3*x0), xmask, eviction_policy='evict_last')
    tmp126 = tl.load(in_ptr15 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp127 = tl.load(in_ptr15 + (3*x0), xmask, eviction_policy='evict_last')
    tmp132 = tl.load(in_ptr14 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp134 = tl.load(in_ptr15 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp135 = tl.load(in_ptr15 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp141 = tl.load(in_ptr14 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp143 = tl.load(in_ptr15 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp144 = tl.load(in_ptr15 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp151 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp152 = tl.load(in_ptr16 + (x0), xmask)
    tmp3 = (tmp0 / tmp2)
    tmp5 = tmp3 * tmp4
    tmp9 = (tmp6 / tmp8)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp5 + tmp11
    tmp16 = (tmp13 / tmp15)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp12 + tmp18
    tmp21 = tl.full([1], 50.76142131979695, tl.float32)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp3 * tmp22
    tmp24 = tl.full([1], 8e-05, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = -tmp25
    tmp28 = tmp26 * tmp27
    tmp29 = tmp9 * tmp22
    tmp30 = tmp29 * tmp24
    tmp31 = -tmp30
    tmp33 = tmp31 * tmp32
    tmp34 = tmp28 + tmp33
    tmp35 = tmp16 * tmp22
    tmp36 = tmp35 * tmp24
    tmp37 = -tmp36
    tmp39 = tmp37 * tmp38
    tmp40 = tmp34 + tmp39
    tmp41 = (tmp25 / tmp22)
    tmp43 = tmp41 * tmp42
    tmp44 = (tmp30 / tmp22)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp43 + tmp46
    tmp48 = (tmp36 / tmp22)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp47 + tmp50
    tmp54 = tmp52 + tmp53
    tmp56 = tmp54 + tmp55
    tmp57 = tmp56 + tmp19
    tmp58 = tmp57 + tmp40
    tmp60 = -tmp59
    tmp61 = (tmp42 / tmp22)
    tmp62 = tmp60 * tmp61
    tmp64 = -tmp63
    tmp65 = (tmp45 / tmp22)
    tmp66 = tmp64 * tmp65
    tmp67 = tmp62 + tmp66
    tmp69 = -tmp68
    tmp70 = (tmp49 / tmp22)
    tmp71 = tmp69 * tmp70
    tmp72 = tmp67 + tmp71
    tmp73 = tmp58 + tmp72
    tmp74 = x0
    tmp75 = tl.full([1], 14, tl.int64)
    tmp76 = tmp74 < tmp75
    tmp77 = tl.load(in_ptr8 + (x0), tmp76 & xmask, other=0.0)
    tmp78 = tl.full([1], 0.0, tl.float32)
    tmp79 = tl.where(tmp76, tmp77, tmp78)
    tmp80 = tmp73 + tmp79
    tmp81 = tl.full([1], 1, tl.int64)
    tmp82 = tmp74 >= tmp81
    tmp83 = tl.load(in_ptr8 + ((-1) + x0), tmp82 & xmask, other=0.0)
    tmp84 = tl.where(tmp82, tmp83, tmp78)
    tmp85 = tmp80 + tmp84
    tmp87 = -tmp86
    tmp89 = (tmp88 / tmp22)
    tmp90 = tmp87 * tmp89
    tmp92 = -tmp91
    tmp94 = (tmp93 / tmp22)
    tmp95 = tmp92 * tmp94
    tmp96 = tmp90 + tmp95
    tmp98 = -tmp97
    tmp100 = (tmp99 / tmp22)
    tmp101 = tmp98 * tmp100
    tmp102 = tmp96 + tmp101
    tmp103 = tmp85 + tmp102
    tmp107 = tmp104 * tmp106
    tmp109 = tmp107 * tmp108
    tmp113 = tmp110 * tmp112
    tmp115 = tmp113 * tmp114
    tmp116 = tmp109 + tmp115
    tmp120 = tmp117 * tmp119
    tmp122 = tmp120 * tmp121
    tmp123 = tmp116 + tmp122
    tmp125 = -tmp124
    tmp128 = tmp126 - tmp127
    tmp129 = (tmp128 / tmp20)
    tmp130 = (tmp129 / tmp20)
    tmp131 = tmp125 * tmp130
    tmp133 = -tmp132
    tmp136 = tmp134 - tmp135
    tmp137 = (tmp136 / tmp20)
    tmp138 = (tmp137 / tmp20)
    tmp139 = tmp133 * tmp138
    tmp140 = tmp131 + tmp139
    tmp142 = -tmp141
    tmp145 = tmp143 - tmp144
    tmp146 = (tmp145 / tmp20)
    tmp147 = (tmp146 / tmp20)
    tmp148 = tmp142 * tmp147
    tmp149 = tmp140 + tmp148
    tmp150 = -tmp51
    tmp153 = (tmp151 / tmp152)
    tmp154 = tmp150 * tmp153
    tmp155 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp156 = tmp154 * tmp155
    tmp157 = tmp156 + tmp149
    tmp158 = tmp103 + tmp123
    tmp159 = tmp158 * tmp21
    tmp160 = tmp157 + tmp159
    tl.store(out_ptr1 + (x0), tmp51, xmask)
    tl.store(in_out_ptr1 + (x0), tmp160, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/x7/cx7bugnagmx46kxsdyo43qagopwdr4rl4fxwjctiktealqsqwpwk.py
# Topologically Sorted Source Nodes: [full_default_21, full_default_26, getitem_327, getitem_328, edges_9, stretch_9, div_267, neg_78, mul_437, div_268, mul_438, expand_191, mul_440, getitem_334, getitem_335, add_216, joint_stretch_9, pow_19, div_274, mul_456, neg_83, full_default_41, add_419, truediv_232, view_274, squeeze_23, div_287, add_422, add_423, div_288, add_424, eq_22, where_60, mul_482, add_425, slice_263, mul_504, add_443], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.slice, aten.sub, aten.div, aten.neg, aten.mul, aten.expand, aten.add, aten.pow, aten.select_backward, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
# Source node to ATen node mapping:
#   add_216 => add_324
#   add_419 => add_419
#   add_422 => add_422
#   add_423 => add_423
#   add_424 => add_424
#   add_425 => add_425
#   add_443 => add_443
#   div_267 => div_267
#   div_268 => div_268
#   div_274 => div_274
#   div_287 => div_287
#   div_288 => div_288
#   edges_9 => sub_166
#   eq_22 => eq_22
#   expand_191 => expand_191
#   full_default_21 => full_default_21
#   full_default_26 => full_default_26
#   full_default_41 => full_default_41
#   getitem_327 => slice_235
#   getitem_328 => slice_236
#   getitem_334 => slice_239
#   getitem_335 => slice_240
#   joint_stretch_9 => mul_375
#   mul_437 => mul_437
#   mul_438 => mul_438
#   mul_440 => mul_440
#   mul_456 => mul_456
#   mul_482 => mul_482
#   mul_504 => mul_504
#   neg_78 => neg_78
#   neg_83 => neg_83
#   pow_19 => pow_135
#   slice_263 => slice_263
#   squeeze_23 => squeeze_23
#   stretch_9 => div_231
#   truediv_232 => div_232
#   view_274 => view_274
#   where_60 => where_60
# Graph fragment:
#   %sum_66 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_66]
#   %mul_385 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_385]
#   %sub_176 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_176]
#   %bmm_77 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_77]
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %add_424 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_424]
#   %cat_102 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_102]
#   %add_400 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=add_400]
#   %primals_14 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_235 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_236 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 0, -1), kwargs = {})
#   %sub_166 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_235, %slice_236), kwargs = {})
#   %div_231 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %div_267 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_240, %mul_385), kwargs = {})
#   %neg_78 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_66,), kwargs = {})
#   %mul_437 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_78, %div_267), kwargs = {})
#   %div_268 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_66, %mul_385), kwargs = {})
#   %mul_438 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_437, 0.019700000000000002), kwargs = {})
#   %expand_191 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_268, [1, 15, 3]), kwargs = {})
#   %mul_440 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_191, %sub_176), kwargs = {})
#   %slice_239 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_231, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_240 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_231, 1, 0, -1), kwargs = {})
#   %add_324 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_239, %slice_240), kwargs = {})
#   %mul_375 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_324, 0.5), kwargs = {})
#   %pow_135 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_375, 3), kwargs = {})
#   %div_274 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_400, %pow_135), kwargs = {})
#   %mul_456 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_274, %primals_14), kwargs = {})
#   %neg_83 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_456,), kwargs = {})
#   %full_default_41 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=37] = call_function[target=torch.ops.aten.full.default](args = ([1, 14, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %add_419 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_416, %sum_71), kwargs = {})
#   %div_232 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_166, %pow_132), kwargs = {})
#   %view_274 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_77, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_23 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_274, -1), kwargs = {})
#   %div_287 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_23, %pow_132), kwargs = {})
#   %add_422 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_440, %div_287), kwargs = {})
#   %add_423 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_438, %sum_72), kwargs = {})
#   %div_288 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_419, 0.019700000000000002), kwargs = {})
#   %add_424 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_423, %div_288), kwargs = {})
#   %eq_22 : Tensor "b8[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%pow_132, 0), kwargs = {})
#   %where_60 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_22, %full_default_21, %div_232), kwargs = {})
#   %mul_482 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_424, %where_60), kwargs = {})
#   %add_425 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_422, %mul_482), kwargs = {})
#   %slice_263 : Tensor "f32[1, 14, 2][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%neg_83, 2, 0, 2), kwargs = {})
#   %mul_504 : Tensor "f32[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_263, 0.5), kwargs = {})
#   %slice_scatter_default_18 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_41, %mul_504, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_19 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_18, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_20 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_18, 1, 0, -1), kwargs = {})
#   %add_443 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_19, %slice_scatter_default_20), kwargs = {})
#   return %add_425,%add_443
triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_9 = async_compile.triton('triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2112}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp6 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (3 + x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp7 = (tmp5 / tmp6)
    tmp8 = tmp4 + tmp7
    tmp10 = tl.full([1], 0.0, tl.float32)
    tmp11 = tmp6 == tmp10
    tmp14 = tmp12 - tmp13
    tmp15 = (tmp14 / tmp6)
    tmp16 = tl.where(tmp11, tmp10, tmp15)
    tmp17 = tmp9 * tmp16
    tmp18 = tmp8 + tmp17
    tmp19 = x1
    tmp20 = tl.full([1], 1, tl.int64)
    tmp21 = tmp19 >= tmp20
    tmp22 = x0
    tmp23 = tl.full([1], 1, tl.int64)
    tmp24 = tmp22 >= tmp23
    tmp25 = tmp24 & tmp21
    tmp26 = tl.load(in_ptr6 + ((-4) + x2), tmp25 & xmask, other=0.0)
    tmp27 = tl.load(in_ptr3 + (x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.full([1], 50.76142131979695, tl.float32)
    tmp29 = tmp27 * tmp28
    tmp30 = tl.load(in_ptr3 + ((-1) + x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp30 * tmp28
    tmp32 = tmp29 + tmp31
    tmp33 = tl.full([1], 0.5, tl.float32)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 * tmp34
    tmp36 = tmp35 * tmp34
    tmp37 = (tmp26 / tmp36)
    tmp38 = tl.load(in_ptr7 + ((-4) + x2), tmp25 & xmask, other=0.0)
    tmp39 = tmp37 * tmp38
    tmp40 = -tmp39
    tmp41 = tmp40 * tmp33
    tmp42 = tl.full(tmp41.shape, 0.0, tmp41.dtype)
    tmp43 = tl.where(tmp25, tmp41, tmp42)
    tmp44 = tl.full([1], 0.0, tl.float32)
    tmp45 = tl.where(tmp24, tmp43, tmp44)
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp21, tmp45, tmp46)
    tmp48 = tl.where(tmp21, tmp47, tmp10)
    tmp49 = tl.full([1], 14, tl.int64)
    tmp50 = tmp19 < tmp49
    tmp51 = x0
    tmp52 = tl.full([1], 1, tl.int64)
    tmp53 = tmp51 >= tmp52
    tmp54 = tmp53 & tmp50
    tmp55 = tl.load(in_ptr6 + ((-1) + x2), tmp54 & xmask, other=0.0)
    tmp56 = tl.load(in_ptr3 + (1 + x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp57 = tl.full([1], 50.76142131979695, tl.float32)
    tmp58 = tmp56 * tmp57
    tmp59 = tl.load(in_ptr3 + (x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp60 = tmp59 * tmp57
    tmp61 = tmp58 + tmp60
    tmp62 = tl.full([1], 0.5, tl.float32)
    tmp63 = tmp61 * tmp62
    tmp64 = tmp63 * tmp63
    tmp65 = tmp64 * tmp63
    tmp66 = (tmp55 / tmp65)
    tmp67 = tl.load(in_ptr7 + ((-1) + x2), tmp54 & xmask, other=0.0)
    tmp68 = tmp66 * tmp67
    tmp69 = -tmp68
    tmp70 = tmp69 * tmp62
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp54, tmp70, tmp71)
    tmp73 = tl.full([1], 0.0, tl.float32)
    tmp74 = tl.where(tmp53, tmp72, tmp73)
    tmp75 = tl.full(tmp74.shape, 0.0, tmp74.dtype)
    tmp76 = tl.where(tmp50, tmp74, tmp75)
    tmp77 = tl.where(tmp50, tmp76, tmp10)
    tmp78 = tmp48 + tmp77
    tl.store(in_out_ptr0 + (x2), tmp18, xmask)
    tl.store(out_ptr0 + (x2), tmp78, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/uu/cuufsfphbttkspkupjyhav6b3pjz6ctpdjfullmd5joyziv5j7jo.py
# Topologically Sorted Source Nodes: [slice_254, mul_420, full_default_27, add_365, slice_258, getitem_327, getitem_328, edges_9, mul_428, div_268, expand_191, mul_439, neg_79, add_378, add_379, neg_92, add_426, add_427, slice_262, mul_503, add_442, slice_268, mul_527, add_461, slice_272], Original ATen: [aten.slice, aten.mul, aten.slice_backward, aten.add, aten.sub, aten.div, aten.expand, aten.neg]
# Source node to ATen node mapping:
#   add_365 => add_365
#   add_378 => add_378
#   add_379 => add_379
#   add_426 => add_426
#   add_427 => add_427
#   add_442 => add_442
#   add_461 => add_461
#   div_268 => div_268
#   edges_9 => sub_166
#   expand_191 => expand_191
#   full_default_27 => full_default_27
#   getitem_327 => slice_235
#   getitem_328 => slice_236
#   mul_420 => mul_420
#   mul_428 => mul_428
#   mul_439 => mul_439
#   mul_503 => mul_503
#   mul_527 => mul_527
#   neg_79 => neg_79
#   neg_92 => neg_92
#   slice_254 => slice_254
#   slice_258 => slice_258
#   slice_262 => slice_262
#   slice_268 => slice_268
#   slice_272 => slice_272
# Graph fragment:
#   %tangents_3 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=tangents_3]
#   %tangents_1 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %sum_66 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_66]
#   %mul_385 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_385]
#   %cat_102 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_102]
#   %add_379 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_379]
#   %add_425 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_425]
#   %slice_254 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tangents_1, 1, 1, 16), kwargs = {})
#   %mul_420 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_254, 4e-05), kwargs = {})
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default_2 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_420, 1, 1, 9223372036854775807), kwargs = {})
#   %add_365 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_3, %slice_scatter_default_2), kwargs = {})
#   %slice_scatter_default_3 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_254, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_258 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_365, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_5 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_258, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_235 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_236 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 0, -1), kwargs = {})
#   %sub_166 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_235, %slice_236), kwargs = {})
#   %mul_428 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_5, %primals_18), kwargs = {})
#   %div_268 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_66, %mul_385), kwargs = {})
#   %expand_191 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_268, [1, 15, 3]), kwargs = {})
#   %mul_439 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_191, %sub_166), kwargs = {})
#   %neg_79 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_439,), kwargs = {})
#   %slice_scatter_default_6 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_79, 1, 0, -1), kwargs = {})
#   %add_378 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_428, %slice_scatter_default_6), kwargs = {})
#   %slice_scatter_default_7 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_439, 1, 1, 9223372036854775807), kwargs = {})
#   %add_379 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_378, %slice_scatter_default_7), kwargs = {})
#   %neg_92 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_425,), kwargs = {})
#   %slice_scatter_default_12 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_92, 1, 0, -1), kwargs = {})
#   %add_426 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_3, %slice_scatter_default_12), kwargs = {})
#   %slice_scatter_default_13 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_425, 1, 1, 9223372036854775807), kwargs = {})
#   %add_427 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_426, %slice_scatter_default_13), kwargs = {})
#   %slice_262 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_427, 1, 1, 16), kwargs = {})
#   %mul_503 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_262, 4e-05), kwargs = {})
#   %slice_scatter_default_16 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_503, 1, 1, 9223372036854775807), kwargs = {})
#   %add_442 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_379, %slice_scatter_default_16), kwargs = {})
#   %slice_scatter_default_17 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_262, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_268 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_17, 1, 1, 16), kwargs = {})
#   %mul_527 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_268, 4e-05), kwargs = {})
#   %slice_scatter_default_23 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_527, 1, 1, 9223372036854775807), kwargs = {})
#   %add_461 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_442, %slice_scatter_default_23), kwargs = {})
#   %slice_272 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_461, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_26 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_272, 1, 1, 9223372036854775807), kwargs = {})
#   return %add_379,%slice_scatter_default_26
triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_10 = async_compile.triton('triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1704}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp20 = tl.load(in_ptr2 + (0))
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK])
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr1 + (x2), tmp7 & xmask, other=0.0)
    tmp9 = tl.full([1], 4e-05, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp7, tmp10, tmp11)
    tmp13 = tl.full([1], 0.0, tl.float32)
    tmp14 = tl.where(tmp6, tmp12, tmp13)
    tmp15 = tmp3 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp2, tmp15, tmp16)
    tmp18 = tl.full([1], 0.0, tl.float32)
    tmp19 = tl.where(tmp2, tmp17, tmp18)
    tmp22 = tmp19 * tmp21
    tmp23 = tl.full([1], 15, tl.int64)
    tmp24 = tmp0 < tmp23
    tmp25 = tl.load(in_ptr3 + (x1), tmp24 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tl.load(in_ptr4 + (x1), tmp24 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = (tmp25 / tmp26)
    tmp28 = tl.load(in_ptr5 + (3 + x2), tmp24 & xmask, other=0.0)
    tmp29 = tl.load(in_ptr5 + (x2), tmp24 & xmask, other=0.0)
    tmp30 = tmp28 - tmp29
    tmp31 = tmp27 * tmp30
    tmp32 = -tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp24, tmp32, tmp33)
    tmp35 = tl.where(tmp24, tmp34, tmp18)
    tmp36 = tmp22 + tmp35
    tmp37 = tl.load(in_ptr3 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = tl.load(in_ptr4 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = (tmp37 / tmp38)
    tmp40 = tl.load(in_ptr5 + (x2), tmp2 & xmask, other=0.0)
    tmp41 = tl.load(in_ptr5 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp42 = tmp40 - tmp41
    tmp43 = tmp39 * tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp2, tmp43, tmp44)
    tmp46 = tl.where(tmp2, tmp45, tmp18)
    tmp47 = tmp36 + tmp46
    tmp48 = x1
    tmp49 = tl.full([1], 1, tl.int64)
    tmp50 = tmp48 >= tmp49
    tmp51 = tmp50 & tmp7
    tmp52 = tl.load(in_ptr1 + (x2), tmp51 & xmask, other=0.0)
    tmp53 = tl.full([1], 0.0, tl.float32)
    tmp54 = tl.where(tmp50, tmp52, tmp53)
    tmp55 = tl.full([1], 15, tl.int64)
    tmp56 = tmp48 < tmp55
    tmp57 = tmp56 & tmp7
    tmp58 = tl.load(in_ptr6 + (x2), tmp57 & xmask, other=0.0)
    tmp59 = -tmp58
    tmp60 = tl.full(tmp59.shape, 0.0, tmp59.dtype)
    tmp61 = tl.where(tmp57, tmp59, tmp60)
    tmp62 = tl.where(tmp56, tmp61, tmp53)
    tmp63 = tmp54 + tmp62
    tmp64 = tl.load(in_ptr6 + ((-3) + x2), tmp51 & xmask, other=0.0)
    tmp65 = tl.where(tmp50, tmp64, tmp53)
    tmp66 = tmp63 + tmp65
    tmp67 = tmp66 * tmp9
    tmp68 = tl.full(tmp67.shape, 0.0, tmp67.dtype)
    tmp69 = tl.where(tmp7, tmp67, tmp68)
    tmp70 = tl.where(tmp6, tmp69, tmp13)
    tmp71 = tmp47 + tmp70
    tmp72 = x1
    tmp73 = tl.full([1], 1, tl.int64)
    tmp74 = tmp72 >= tmp73
    tmp75 = tmp74 & tmp51
    tmp76 = tl.load(in_ptr1 + (x2), tmp75 & xmask, other=0.0)
    tmp77 = tl.full([1], 0.0, tl.float32)
    tmp78 = tl.where(tmp74, tmp76, tmp77)
    tmp79 = tl.full([1], 15, tl.int64)
    tmp80 = tmp72 < tmp79
    tmp81 = tmp80 & tmp51
    tmp82 = tl.load(in_ptr6 + (x2), tmp81 & xmask, other=0.0)
    tmp83 = -tmp82
    tmp84 = tl.full(tmp83.shape, 0.0, tmp83.dtype)
    tmp85 = tl.where(tmp81, tmp83, tmp84)
    tmp86 = tl.where(tmp80, tmp85, tmp77)
    tmp87 = tmp78 + tmp86
    tmp88 = tl.load(in_ptr6 + ((-3) + x2), tmp75 & xmask, other=0.0)
    tmp89 = tl.where(tmp74, tmp88, tmp77)
    tmp90 = tmp87 + tmp89
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp51, tmp90, tmp91)
    tmp93 = tl.where(tmp50, tmp92, tmp53)
    tmp94 = tmp93 * tmp9
    tmp95 = tl.full(tmp94.shape, 0.0, tmp94.dtype)
    tmp96 = tl.where(tmp7, tmp94, tmp95)
    tmp97 = tl.where(tmp6, tmp96, tmp13)
    tmp98 = tmp71 + tmp97
    tmp99 = tl.full(tmp98.shape, 0.0, tmp98.dtype)
    tmp100 = tl.where(tmp2, tmp98, tmp99)
    tmp101 = tl.where(tmp2, tmp100, tmp18)
    tl.store(in_out_ptr0 + (x2), tmp101, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/uq/cuqrkq5ydtj4j3ahbwkka5kdl3b6fpnrpnqprdqifyepqrhfrqca.py
# Topologically Sorted Source Nodes: [full_default_21, neg_84, mul_458, square_94, squared_28, clamp_min_28, sine_9, lt_28, gt_9, and__9, atan2_9, truediv_236, sum_69, where_56, where_57, div_277, neg_85, mul_460, div_278, mul_461, mul_462, add_404, reciprocal, eq_21, where_58, mul_463, mul_464, neg_86, mul_465, mul_466, add_405, div_279, mul_467, pow_146, mul_468, mul_469, div_280, add_406, mul_470, div_281, ge_2, where_59, add_407, mul_473], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
# Source node to ATen node mapping:
#   add_404 => add_404
#   add_405 => add_405
#   add_406 => add_406
#   add_407 => add_407
#   and__9 => bitwise_and_9
#   atan2_9 => atan2_9
#   clamp_min_28 => clamp_min_28
#   div_277 => div_277
#   div_278 => div_278
#   div_279 => div_279
#   div_280 => div_280
#   div_281 => div_281
#   eq_21 => eq_21
#   full_default_21 => full_default_21
#   ge_2 => ge_2
#   gt_9 => gt_9
#   lt_28 => lt_28
#   mul_458 => mul_458
#   mul_460 => mul_460
#   mul_461 => mul_461
#   mul_462 => mul_462
#   mul_463 => mul_463
#   mul_464 => mul_464
#   mul_465 => mul_465
#   mul_466 => mul_466
#   mul_467 => mul_467
#   mul_468 => mul_468
#   mul_469 => mul_469
#   mul_470 => mul_470
#   mul_473 => mul_473
#   neg_84 => neg_84
#   neg_85 => neg_85
#   neg_86 => neg_86
#   pow_146 => pow_146
#   reciprocal => reciprocal
#   sine_9 => sqrt_28
#   square_94 => pow_133
#   squared_28 => sum_58
#   sum_69 => sum_69
#   truediv_236 => div_236
#   where_56 => where_56
#   where_57 => where_57
#   where_58 => where_58
#   where_59 => where_59
# Graph fragment:
#   %div_275 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_275]
#   %cat_104 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_104]
#   %mul_372 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0" = PlaceHolder[target=mul_372]
#   %sum_69 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=sum_69]
#   %where_56 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=where_56]
#   %where_57 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=where_57]
#   %div_281 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=div_281]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg_84 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%div_275,), kwargs = {})
#   %mul_458 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_84, %cat_104), kwargs = {})
#   %pow_133 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_104, 2), kwargs = {})
#   %sum_58 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_133, [-1], True), kwargs = {})
#   %clamp_min_28 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_58, 1.1754943508222875e-38), kwargs = {})
#   %sqrt_28 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_28,), kwargs = {})
#   %lt_28 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%sum_58, 1e-06), kwargs = {})
#   %gt_9 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%mul_372, 0), kwargs = {})
#   %bitwise_and_9 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt_28, %gt_9), kwargs = {})
#   %atan2_9 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_28, %mul_372), kwargs = {})
#   %div_236 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2_9, %sqrt_28), kwargs = {})
#   %sum_69 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_458, [2], True), kwargs = {})
#   %where_56 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_9, %full_default_21, %sum_69), kwargs = {})
#   %where_57 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_9, %sum_69, %full_default_21), kwargs = {})
#   %div_277 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_236, %sqrt_28), kwargs = {})
#   %neg_85 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_56,), kwargs = {})
#   %mul_460 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_85, %div_277), kwargs = {})
#   %div_278 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_56, %sqrt_28), kwargs = {})
#   %mul_461 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_372, %mul_372), kwargs = {})
#   %mul_462 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt_28, %sqrt_28), kwargs = {})
#   %add_404 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_462, %mul_461), kwargs = {})
#   %reciprocal : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%add_404,), kwargs = {})
#   %eq_21 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%add_404, 0), kwargs = {})
#   %where_58 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%eq_21, %full_default_21, %reciprocal), kwargs = {})
#   %mul_463 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_278, %mul_372), kwargs = {})
#   %mul_464 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_463, %where_58), kwargs = {})
#   %neg_86 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sqrt_28,), kwargs = {})
#   %mul_465 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_278, %neg_86), kwargs = {})
#   %mul_466 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_465, %where_58), kwargs = {})
#   %add_405 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_460, %mul_464), kwargs = {})
#   %div_279 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_57, 40), kwargs = {})
#   %mul_467 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_279, 3), kwargs = {})
#   %pow_146 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_58, 1.0), kwargs = {})
#   %mul_468 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_146, 2.0), kwargs = {})
#   %mul_469 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_467, %mul_468), kwargs = {})
#   %div_280 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_57, 6), kwargs = {})
#   %add_406 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_469, %div_280), kwargs = {})
#   %mul_470 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%sqrt_28, 2), kwargs = {})
#   %div_281 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_405, %mul_470), kwargs = {})
#   %ge_2 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_58, 1.1754943508222875e-38), kwargs = {})
#   %where_59 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ge_2, %div_281, %full_default_21), kwargs = {})
#   %add_407 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_406, %where_59), kwargs = {})
#   %mul_473 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_466, 0.5), kwargs = {})
#   return %sum_69,%where_56,%where_57,%div_281,%mul_473,%add_407
triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11 = async_compile.triton('triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 280}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr2 + (x0), xmask)
    tmp1 = -tmp0
    tmp3 = tmp1 * tmp2
    tmp5 = -tmp4
    tmp7 = tmp5 * tmp6
    tmp8 = tmp3 + tmp7
    tmp10 = -tmp9
    tmp12 = tmp10 * tmp11
    tmp13 = tmp8 + tmp12
    tmp14 = tmp2 * tmp2
    tmp15 = tmp6 * tmp6
    tmp16 = tmp14 + tmp15
    tmp17 = tmp11 * tmp11
    tmp18 = tmp16 + tmp17
    tmp19 = tl.full([1], 1e-06, tl.float32)
    tmp20 = tmp18 < tmp19
    tmp22 = tl.full([1], 0.0, tl.float32)
    tmp23 = tmp21 > tmp22
    tmp24 = tmp20 & tmp23
    tmp25 = tl.where(tmp24, tmp22, tmp13)
    tmp26 = tl.where(tmp24, tmp13, tmp22)
    tmp27 = -tmp25
    tmp28 = tl.full([1], 1.1754943508222875e-38, tl.float32)
    tmp29 = triton_helpers.maximum(tmp18, tmp28)
    tmp30 = tl.sqrt_rn(tmp29)
    tmp31 = libdevice.atan2(tmp30, tmp21)
    tmp32 = (tmp31 / tmp30)
    tmp33 = (tmp32 / tmp30)
    tmp34 = tmp27 * tmp33
    tmp35 = (tmp25 / tmp30)
    tmp36 = tmp35 * tmp21
    tmp37 = tmp30 * tmp30
    tmp38 = tmp21 * tmp21
    tmp39 = tmp37 + tmp38
    tmp40 = tmp39 == tmp22
    tmp41 = tl.full([1], 1.0, tl.float32)
    tmp42 = (tmp41 / tmp39)
    tmp43 = tl.where(tmp40, tmp22, tmp42)
    tmp44 = tmp36 * tmp43
    tmp45 = tmp34 + tmp44
    tmp46 = tl.full([1], 2.0, tl.float32)
    tmp47 = tmp30 * tmp46
    tmp48 = (tmp45 / tmp47)
    tmp49 = -tmp30
    tmp50 = tmp35 * tmp49
    tmp51 = tmp50 * tmp43
    tmp52 = tl.full([1], 0.5, tl.float32)
    tmp53 = tmp51 * tmp52
    tmp54 = tl.full([1], 0.025, tl.float32)
    tmp55 = tmp26 * tmp54
    tmp56 = tl.full([1], 3.0, tl.float32)
    tmp57 = tmp55 * tmp56
    tmp58 = tmp18 * tmp46
    tmp59 = tmp57 * tmp58
    tmp60 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp61 = tmp26 * tmp60
    tmp62 = tmp59 + tmp61
    tmp63 = tmp18 >= tmp28
    tmp64 = tl.where(tmp63, tmp48, tmp22)
    tmp65 = tmp62 + tmp64
    tl.store(out_ptr3 + (x0), tmp53, xmask)
    tl.store(in_out_ptr0 + (x0), tmp65, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/yk/cykj5rfmn6adlclgpvegwtccov64bkh2kszg62ktg7akgf4ud3pi.py
# Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
# Source node to ATen node mapping:
#   full_default_40 => full_default_40
# Graph fragment:
#   %full_default_40 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=36] = call_function[target=torch.ops.aten.full.default](args = ([1, 14, 3, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %clone : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone](args = (%full_default_40,), kwargs = {})
#   return %clone
triton_poi_fused_diagonal_backward_12 = async_compile.triton('triton_poi_fused_diagonal_backward_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_diagonal_backward_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_diagonal_backward_12(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 126
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float32)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/v5/cv5i4b7n3olirhq52tyh2m6fftkam3bcv4iwrw43thmjg5tn5b4p.py
# Topologically Sorted Source Nodes: [full_default_21, square_94, squared_28, clamp_min_28, sine_9, div_278, mul_461, mul_462, add_404, reciprocal, eq_21, where_58, neg_86, mul_465, mul_466, mul_473, expand_193, full_default_40], Original ATen: [aten.scalar_tensor, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand, aten.diagonal_backward]
# Source node to ATen node mapping:
#   add_404 => add_404
#   clamp_min_28 => clamp_min_28
#   div_278 => div_278
#   eq_21 => eq_21
#   expand_193 => expand_193
#   full_default_21 => full_default_21
#   full_default_40 => full_default_40
#   mul_461 => mul_461
#   mul_462 => mul_462
#   mul_465 => mul_465
#   mul_466 => mul_466
#   mul_473 => mul_473
#   neg_86 => neg_86
#   reciprocal => reciprocal
#   sine_9 => sqrt_28
#   square_94 => pow_133
#   squared_28 => sum_58
#   where_58 => where_58
# Graph fragment:
#   %mul_473 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=mul_473]
#   %clone : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0" = PlaceHolder[target=clone]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_133 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_104, 2), kwargs = {})
#   %sum_58 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_133, [-1], True), kwargs = {})
#   %clamp_min_28 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_58, 1.1754943508222875e-38), kwargs = {})
#   %sqrt_28 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_28,), kwargs = {})
#   %div_278 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_56, %sqrt_28), kwargs = {})
#   %mul_461 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_372, %mul_372), kwargs = {})
#   %mul_462 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt_28, %sqrt_28), kwargs = {})
#   %add_404 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_462, %mul_461), kwargs = {})
#   %reciprocal : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reciprocal.default](args = (%add_404,), kwargs = {})
#   %eq_21 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%add_404, 0), kwargs = {})
#   %where_58 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%eq_21, %full_default_21, %reciprocal), kwargs = {})
#   %neg_86 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sqrt_28,), kwargs = {})
#   %mul_465 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_278, %neg_86), kwargs = {})
#   %mul_466 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_465, %where_58), kwargs = {})
#   %mul_473 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_466, 0.5), kwargs = {})
#   %expand_193 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%mul_473, [1, 14, 3]), kwargs = {})
#   %full_default_40 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=36] = call_function[target=torch.ops.aten.full.default](args = ([1, 14, 3, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %clone : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone](args = (%full_default_40,), kwargs = {})
#   %diagonal_default : Tensor "f32[1, 14, 3][126, 9, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.diagonal.default](args = (%clone, 0, -2, -1), kwargs = {})
#   %copy__default : Tensor "f32[1, 14, 3][126, 9, 4]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%diagonal_default, %expand_193), kwargs = {})
#   return %buf32
triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13 = async_compile.triton('triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13', 'mutated_arg_names': ['out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 56, 'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14
    xnumel = 3
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = yindex
    x1 = xindex
    tmp0 = tl.load(in_ptr0 + (y0), ymask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (4*x1 + 9*y0), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/m6/cm6lc4qhzggyrwzrgypi5zkihhphq7bpcfg6deumrcrc6btfsj4k.py
# Topologically Sorted Source Nodes: [full_default_21, square_94, squared_28, div_279, mul_467, pow_146, mul_468, mul_469, div_280, add_406, ge_2, where_59, add_407, expand_192, pow_147, mul_471, mul_472, add_408, full_default_40, select_79, select_80, select_81, full_default_41, add_409, add_410], Original ATen: [aten.scalar_tensor, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.diagonal_backward, aten.select, aten.select_backward]
# Source node to ATen node mapping:
#   add_406 => add_406
#   add_407 => add_407
#   add_408 => add_408
#   add_409 => add_409
#   add_410 => add_410
#   div_279 => div_279
#   div_280 => div_280
#   expand_192 => expand_192
#   full_default_21 => full_default_21
#   full_default_40 => full_default_40
#   full_default_41 => full_default_41
#   ge_2 => ge_2
#   mul_467 => mul_467
#   mul_468 => mul_468
#   mul_469 => mul_469
#   mul_471 => mul_471
#   mul_472 => mul_472
#   pow_146 => pow_146
#   pow_147 => pow_147
#   select_79 => select_79
#   select_80 => select_80
#   select_81 => select_81
#   square_94 => pow_133
#   squared_28 => sum_58
#   where_59 => where_59
# Graph fragment:
#   %mul_459 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_459]
#   %add_407 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=add_407]
#   %cat_104 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_104]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_133 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_104, 2), kwargs = {})
#   %sum_58 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_133, [-1], True), kwargs = {})
#   %div_279 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_57, 40), kwargs = {})
#   %mul_467 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_279, 3), kwargs = {})
#   %pow_146 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_58, 1.0), kwargs = {})
#   %mul_468 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_146, 2.0), kwargs = {})
#   %mul_469 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_467, %mul_468), kwargs = {})
#   %div_280 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_57, 6), kwargs = {})
#   %add_406 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_469, %div_280), kwargs = {})
#   %ge_2 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_58, 1.1754943508222875e-38), kwargs = {})
#   %where_59 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ge_2, %div_281, %full_default_21), kwargs = {})
#   %add_407 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_406, %where_59), kwargs = {})
#   %expand_192 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%add_407, [1, 14, 3]), kwargs = {})
#   %pow_147 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_104, 1.0), kwargs = {})
#   %mul_471 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_147, 2.0), kwargs = {})
#   %mul_472 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_192, %mul_471), kwargs = {})
#   %add_408 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_459, %mul_472), kwargs = {})
#   %full_default_40 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=36] = call_function[target=torch.ops.aten.full.default](args = ([1, 14, 3, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_79 : Tensor "f32[1, 14][42, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_408, -1, 0), kwargs = {})
#   %select_80 : Tensor "f32[1, 14][42, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_408, -1, 1), kwargs = {})
#   %select_81 : Tensor "f32[1, 14][42, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%add_408, -1, 2), kwargs = {})
#   %full_default_41 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=37] = call_function[target=torch.ops.aten.full.default](args = ([1, 14, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %select_scatter_default : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_41, %select_81, 2, 0), kwargs = {})
#   %select_scatter_default_1 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_40, %select_scatter_default, 2, 1), kwargs = {})
#   %select_scatter_default_2 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_41, %select_80, 2, 2), kwargs = {})
#   %select_scatter_default_3 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_40, %select_scatter_default_2, 2, 0), kwargs = {})
#   %add_409 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_scatter_default_1, %select_scatter_default_3), kwargs = {})
#   %select_scatter_default_4 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_41, %select_79, 2, 1), kwargs = {})
#   %select_scatter_default_5 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_40, %select_scatter_default_4, 2, 2), kwargs = {})
#   %add_410 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_409, %select_scatter_default_5), kwargs = {})
#   return %add_410
triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14 = async_compile.triton('triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 56, 'x': 1008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 3
    x1 = (xindex % 3)
    y0 = yindex
    x3 = xindex
    tmp6 = tl.load(in_ptr0 + (2 + 3*y0), ymask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (2 + 3*y0), ymask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr0 + (1 + 3*y0), ymask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr2 + (1 + 3*y0), ymask, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr0 + (3*y0), ymask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr2 + (3*y0), ymask, eviction_policy='evict_last')
    tmp0 = x2
    tmp1 = tl.full([1, 1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp3 = x1
    tmp4 = tl.full([1, 1], 0, tl.int32)
    tmp5 = tmp3 == tmp4
    tmp9 = tl.full([1, 1], 2.0, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp7 * tmp10
    tmp12 = tmp6 + tmp11
    tmp13 = tl.full([1, 1], 0.0, tl.float32)
    tmp14 = tl.where(tmp5, tmp12, tmp13)
    tmp15 = tl.where(tmp2, tmp14, tmp13)
    tmp16 = tmp0 == tmp4
    tmp17 = tl.full([1, 1], 2, tl.int32)
    tmp18 = tmp3 == tmp17
    tmp21 = tmp20 * tmp9
    tmp22 = tmp7 * tmp21
    tmp23 = tmp19 + tmp22
    tmp24 = tl.where(tmp18, tmp23, tmp13)
    tmp25 = tl.where(tmp16, tmp24, tmp13)
    tmp26 = tmp15 + tmp25
    tmp27 = tmp0 == tmp17
    tmp28 = tmp3 == tmp1
    tmp31 = tmp30 * tmp9
    tmp32 = tmp7 * tmp31
    tmp33 = tmp29 + tmp32
    tmp34 = tl.where(tmp28, tmp33, tmp13)
    tmp35 = tl.where(tmp27, tmp34, tmp13)
    tmp36 = tmp26 + tmp35
    tl.store(out_ptr0 + (x3 + 9*y0), tmp36, xmask & ymask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/lk/clksssjuoejwrooempy2zmrtidtl6a4hlejkv5rlm3kgkergtnqa.py
# Topologically Sorted Source Nodes: [mul_474, neg_87, add_411, permute_44, add_412], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
# Source node to ATen node mapping:
#   add_411 => add_411
#   add_412 => add_412
#   mul_474 => mul_474
#   neg_87 => neg_87
#   permute_44 => permute_44
# Graph fragment:
#   %buf32 : Tensor "f32[1, 14, 3][126, 9, 3, 1]cuda:0" = PlaceHolder[target=buf32]
#   %add_410 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0" = PlaceHolder[target=add_410]
#   %mul_474 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_410, 0.5), kwargs = {})
#   %neg_87 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_474,), kwargs = {})
#   %add_411 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clone, %mul_474), kwargs = {})
#   %permute_44 : Tensor "f32[1, 14, 3, 3][126, 9, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%neg_87, [0, 1, 3, 2]), kwargs = {})
#   %add_412 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_411, %permute_44), kwargs = {})
#   return %add_412
triton_poi_fused_add_mul_neg_transpose_15 = async_compile.triton('triton_poi_fused_add_mul_neg_transpose_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_transpose_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1512}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_transpose_15(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 126
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 3)
    x1 = ((xindex // 3) % 3)
    x2 = xindex // 9
    tmp0 = tl.load(in_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr1 + (x3), xmask)
    tmp5 = tl.load(in_ptr1 + (x1 + 3*x0 + 9*x2), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], 0.5, tl.float32)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp0 + tmp3
    tmp6 = tmp5 * tmp2
    tmp7 = -tmp6
    tmp8 = tmp4 + tmp7
    tl.store(out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/v6/cv6jzzewru5rl2dkjubx3m7iftvwf3bt6l6xptt7qqqmch5inn4h.py
# Topologically Sorted Source Nodes: [view_261, full_default_20, getitem_327, getitem_328, edges_9, stretch_9, view_268, view_269, permute_47, add_413, add_414, div_284, unsqueeze_344, view_270, permute_49, mul_476, view_272, permute_50, add_418, unsqueeze_345, view_273, truediv_232, unsqueeze_18, matmul_75, permute_52, mul_480, view_275, add_421], Original ATen: [aten.view, aten.slice_backward, aten.slice, aten.sub, aten.div, aten.transpose, aten.add, aten.unsqueeze, aten.bmm]
# Source node to ATen node mapping:
#   add_413 => add_413
#   add_414 => add_414
#   add_418 => add_418
#   add_421 => add_421
#   div_284 => div_284
#   edges_9 => sub_166
#   full_default_20 => full_default_20
#   getitem_327 => slice_235
#   getitem_328 => slice_236
#   matmul_75 => view_245
#   mul_476 => mul_476
#   mul_480 => mul_480
#   permute_47 => permute_47
#   permute_49 => permute_49
#   permute_50 => permute_50
#   permute_52 => permute_52
#   stretch_9 => div_231
#   truediv_232 => div_232
#   unsqueeze_18 => unsqueeze_323
#   unsqueeze_344 => unsqueeze_344
#   unsqueeze_345 => unsqueeze_345
#   view_261 => view_261
#   view_268 => view_268
#   view_269 => view_269
#   view_270 => view_270
#   view_272 => view_272
#   view_273 => view_273
#   view_275 => view_275
# Graph fragment:
#   %bmm_70 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_70]
#   %bmm_74 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_74]
#   %bmm_75 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_75]
#   %div_284 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_284]
#   %view_248 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=view_248]
#   %add_420 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_420]
#   %cat_102 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_102]
#   %pow_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %view_261 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_70, [1, 14, 3, 3]), kwargs = {})
#   %full_default_20 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=36] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_20, %view_261, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_235 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_236 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 0, -1), kwargs = {})
#   %sub_166 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_235, %slice_236), kwargs = {})
#   %div_231 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %view_268 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_74, [1, 14, 3, 3]), kwargs = {})
#   %view_269 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_75, [1, 14, 3, 3]), kwargs = {})
#   %permute_47 : Tensor "f32[1, 14, 3, 3][126, 9, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_268, [0, 1, 3, 2]), kwargs = {})
#   %slice_scatter_default_10 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_20, %permute_47, 1, 0, -1), kwargs = {})
#   %add_413 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default, %slice_scatter_default_10), kwargs = {})
#   %slice_scatter_default_11 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_20, %view_269, 1, 1, 9223372036854775807), kwargs = {})
#   %add_414 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_413, %slice_scatter_default_11), kwargs = {})
#   %div_284 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_415, %div_231), kwargs = {})
#   %unsqueeze_344 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_284, 3), kwargs = {})
#   %view_270 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_344, [15, 3, 1]), kwargs = {})
#   %permute_49 : Tensor "f32[15, 1, 3][3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_248, [0, 2, 1]), kwargs = {})
#   %mul_476 : Tensor "f32[15, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_270, %permute_49), kwargs = {})
#   %view_272 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_476, [1, 15, 3, 3]), kwargs = {})
#   %permute_50 : Tensor "f32[1, 15, 3, 3][135, 9, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_272, [0, 1, 3, 2]), kwargs = {})
#   %add_418 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_414, %permute_50), kwargs = {})
#   %unsqueeze_345 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_420, 3), kwargs = {})
#   %view_273 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_345, [15, 3, 1]), kwargs = {})
#   %div_232 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_166, %pow_132), kwargs = {})
#   %unsqueeze_323 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%div_232, -1), kwargs = {})
#   %view_245 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%expand_179, [15, 3, 1]), kwargs = {})
#   %permute_52 : Tensor "f32[15, 1, 3][3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_245, [0, 2, 1]), kwargs = {})
#   %mul_480 : Tensor "f32[15, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_273, %permute_52), kwargs = {})
#   %view_275 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_480, [1, 15, 3, 3]), kwargs = {})
#   %add_421 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_418, %view_275), kwargs = {})
#   return %add_421
triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16 = async_compile.triton('triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2628}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 135
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 9
    x3 = xindex
    x0 = (xindex % 3)
    x1 = ((xindex // 3) % 3)
    x4 = xindex // 3
    tmp14 = tl.load(in_ptr3 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr4 + (x4), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr5 + (x4), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr6 + (3 + x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr6 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr7 + (x2), xmask, eviction_policy='evict_last')
    tmp0 = x2
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + ((-9) + x3), tmp2 & xmask, other=0.0)
    tmp4 = tl.full([1], 0.0, tl.float32)
    tmp5 = tl.where(tmp2, tmp3, tmp4)
    tmp6 = tl.full([1], 14, tl.int64)
    tmp7 = tmp0 < tmp6
    tmp8 = tl.load(in_ptr1 + (x1 + 3*x0 + 9*x2), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.where(tmp7, tmp8, tmp4)
    tmp10 = tmp5 + tmp9
    tmp11 = tl.load(in_ptr2 + ((-9) + x3), tmp2 & xmask, other=0.0)
    tmp12 = tl.where(tmp2, tmp11, tmp4)
    tmp13 = tmp10 + tmp12
    tmp16 = tmp14 * tmp15
    tmp17 = tmp13 + tmp16
    tmp21 = tmp19 - tmp20
    tmp23 = (tmp21 / tmp22)
    tmp24 = tmp18 * tmp23
    tmp25 = tmp17 + tmp24
    tl.store(out_ptr0 + (x3), tmp25, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/7a/c7afezpt66kcqgxgo66yzk6oulabllg5gshd6hy5ic2sli3g2p3h.py
# Topologically Sorted Source Nodes: [full_default_20, view_277], Original ATen: [aten.slice_backward, aten.view]
# Source node to ATen node mapping:
#   full_default_20 => full_default_20
#   view_277 => view_277
# Graph fragment:
#   %bmm_78 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_78]
#   %full_default_20 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=36] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %view_277 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_78, [1, 14, 3, 3]), kwargs = {})
#   %slice_scatter_default_14 : Tensor "f32[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_20, %view_277, 1, 1, 9223372036854775807), kwargs = {})
#   return %slice_scatter_default_14
triton_poi_fused_slice_backward_view_17 = async_compile.triton('triton_poi_fused_slice_backward_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_slice_backward_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1584}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_slice_backward_view_17(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 135
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 9
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + ((-9) + x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.full([1], 0.0, tl.float32)
    tmp5 = tl.where(tmp2, tmp3, tmp4)
    tl.store(out_ptr0 + (x2), tmp5, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/g2/cg2rp45twmdgynjakforzggwkphxaw4emdzitnuknok6q3tsavks.py
# Topologically Sorted Source Nodes: [full_default_21, view_278, clamp_min_26, angle_17, small_17, square_87, truediv_222, sub_134, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17, mul_483, matmul_70, mul_484, sum_73, skew_44, sin_34, truediv_221, mul_486, sum_74, where_61, where_62, mul_487, pow_148, mul_488, mul_489, div_291, neg_93, mul_490, div_292, cos_2, mul_491, mul_492, add_430, div_293, pow_149, mul_493, mul_494, neg_94, div_294, add_431, where_63, where_64, div_296, neg_95, mul_495, div_297, add_432, cos_3, mul_496, add_433, div_298, mul_498, add_434, neg_96, div_299, add_435, mul_499, div_300, ge_3, where_65, add_436, view_288, mul_507, mul_508, sum_76, mul_510, sum_77, where_66, where_67, mul_511, mul_513, neg_101, mul_514, div_303, mul_515, mul_516, add_449, div_304, mul_518, neg_102, div_305, add_450, where_68, where_69, neg_103, mul_519, div_308, add_451, mul_520, add_452, div_309, mul_522, add_453, neg_104, div_310, add_454, div_311, where_70, add_455], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
# Source node to ATen node mapping:
#   add_204 => add_312
#   add_430 => add_430
#   add_431 => add_431
#   add_432 => add_432
#   add_433 => add_433
#   add_434 => add_434
#   add_435 => add_435
#   add_436 => add_436
#   add_449 => add_449
#   add_450 => add_450
#   add_451 => add_451
#   add_452 => add_452
#   add_453 => add_453
#   add_454 => add_454
#   add_455 => add_455
#   angle_17 => sqrt_26
#   clamp_min_26 => clamp_min_26
#   cos_2 => cos_2
#   cos_3 => cos_3
#   div_291 => div_291
#   div_292 => div_292
#   div_293 => div_293
#   div_294 => div_294
#   div_296 => div_296
#   div_297 => div_297
#   div_298 => div_298
#   div_299 => div_299
#   div_300 => div_300
#   div_303 => div_303
#   div_304 => div_304
#   div_305 => div_305
#   div_308 => div_308
#   div_309 => div_309
#   div_310 => div_310
#   div_311 => div_311
#   full_default_21 => full_default_21
#   ge_3 => ge_3
#   matmul_70 => view_230
#   mul_302 => mul_356
#   mul_303 => mul_357
#   mul_483 => mul_483
#   mul_484 => mul_484
#   mul_486 => mul_486
#   mul_487 => mul_487
#   mul_488 => mul_488
#   mul_489 => mul_489
#   mul_490 => mul_490
#   mul_491 => mul_491
#   mul_492 => mul_492
#   mul_493 => mul_493
#   mul_494 => mul_494
#   mul_495 => mul_495
#   mul_496 => mul_496
#   mul_498 => mul_498
#   mul_499 => mul_499
#   mul_507 => mul_507
#   mul_508 => mul_508
#   mul_510 => mul_510
#   mul_511 => mul_511
#   mul_513 => mul_513
#   mul_514 => mul_514
#   mul_515 => mul_515
#   mul_516 => mul_516
#   mul_518 => mul_518
#   mul_519 => mul_519
#   mul_520 => mul_520
#   mul_522 => mul_522
#   neg_101 => neg_101
#   neg_102 => neg_102
#   neg_103 => neg_103
#   neg_104 => neg_104
#   neg_93 => neg_93
#   neg_94 => neg_94
#   neg_95 => neg_95
#   neg_96 => neg_96
#   pow_148 => pow_148
#   pow_149 => pow_149
#   second_17 => where_44
#   sin_34 => sin_34
#   sin_35 => sin_35
#   skew_44 => view_227
#   small_17 => lt_26
#   square_87 => pow_124
#   square_89 => pow_126
#   sub_134 => sub_161
#   sum_73 => sum_73
#   sum_74 => sum_74
#   sum_76 => sum_76
#   sum_77 => sum_77
#   truediv_221 => div_221
#   truediv_222 => div_222
#   truediv_223 => div_223
#   truediv_224 => div_224
#   view_278 => view_278
#   view_288 => view_288
#   where_61 => where_61
#   where_62 => where_62
#   where_63 => where_63
#   where_64 => where_64
#   where_65 => where_65
#   where_66 => where_66
#   where_67 => where_67
#   where_68 => where_68
#   where_69 => where_69
#   where_70 => where_70
# Graph fragment:
#   %bmm_79 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_79]
#   %bmm_61 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_61]
#   %cat_96 : Tensor "f32[1, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_96]
#   %bmm_83 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_83]
#   %unsqueeze_304 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=unsqueeze_304]
#   %sum_73 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=sum_73]
#   %sum_74 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=sum_74]
#   %add_432 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=add_432]
#   %sum_76 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=sum_76]
#   %sum_77 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=sum_77]
#   %add_451 : Tensor "f32[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=add_451]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %view_278 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_79, [1, 14, 3, 3]), kwargs = {})
#   %clamp_min_26 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_304, 1e-06), kwargs = {})
#   %sqrt_26 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_26,), kwargs = {})
#   %lt_26 : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_304, 1e-06), kwargs = {})
#   %pow_124 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_304, 2), kwargs = {})
#   %div_222 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_304, 24), kwargs = {})
#   %sub_161 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.5, %div_222), kwargs = {})
#   %div_223 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_124, 720), kwargs = {})
#   %add_312 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_161, %div_223), kwargs = {})
#   %mul_356 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt_26, 0.5), kwargs = {})
#   %sin_35 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_356,), kwargs = {})
#   %div_224 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_35, %sqrt_26), kwargs = {})
#   %pow_126 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_224, 2), kwargs = {})
#   %mul_357 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_126, 2), kwargs = {})
#   %where_44 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %add_312, %mul_357), kwargs = {})
#   %mul_483 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_278, %where_44), kwargs = {})
#   %view_230 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_61, [1, 14, 3, 3]), kwargs = {})
#   %mul_484 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_278, %view_230), kwargs = {})
#   %sum_73 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_484, [2, 3], True), kwargs = {})
#   %view_227 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_96, [1, 14, 3, 3]), kwargs = {})
#   %sin_34 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt_26,), kwargs = {})
#   %div_221 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_34, %sqrt_26), kwargs = {})
#   %mul_486 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_278, %view_227), kwargs = {})
#   %sum_74 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_486, [2, 3], True), kwargs = {})
#   %where_61 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %full_default_21, %sum_73), kwargs = {})
#   %where_62 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %sum_73, %full_default_21), kwargs = {})
#   %mul_487 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_61, 2), kwargs = {})
#   %pow_148 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_224, 1.0), kwargs = {})
#   %mul_488 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_148, 2.0), kwargs = {})
#   %mul_489 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_487, %mul_488), kwargs = {})
#   %div_291 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_224, %sqrt_26), kwargs = {})
#   %neg_93 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_489,), kwargs = {})
#   %mul_490 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_93, %div_291), kwargs = {})
#   %div_292 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_489, %sqrt_26), kwargs = {})
#   %cos_2 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%mul_356,), kwargs = {})
#   %mul_491 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_292, %cos_2), kwargs = {})
#   %mul_492 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_491, 0.5), kwargs = {})
#   %add_430 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_490, %mul_492), kwargs = {})
#   %div_293 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_62, 720), kwargs = {})
#   %pow_149 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_304, 1.0), kwargs = {})
#   %mul_493 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_149, 2.0), kwargs = {})
#   %mul_494 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_293, %mul_493), kwargs = {})
#   %neg_94 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_62,), kwargs = {})
#   %div_294 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_94, 24), kwargs = {})
#   %add_431 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_494, %div_294), kwargs = {})
#   %where_63 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %full_default_21, %sum_74), kwargs = {})
#   %where_64 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %sum_74, %full_default_21), kwargs = {})
#   %div_296 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_221, %sqrt_26), kwargs = {})
#   %neg_95 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_63,), kwargs = {})
#   %mul_495 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_95, %div_296), kwargs = {})
#   %div_297 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_63, %sqrt_26), kwargs = {})
#   %add_432 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_430, %mul_495), kwargs = {})
#   %cos_3 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cos.default](args = (%sqrt_26,), kwargs = {})
#   %mul_496 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_297, %cos_3), kwargs = {})
#   %add_433 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_432, %mul_496), kwargs = {})
#   %div_298 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_64, 120), kwargs = {})
#   %mul_498 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_298, %mul_493), kwargs = {})
#   %add_434 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_431, %mul_498), kwargs = {})
#   %neg_96 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_64,), kwargs = {})
#   %div_299 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_96, 6), kwargs = {})
#   %add_435 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_434, %div_299), kwargs = {})
#   %mul_499 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Scalar](args = (%sqrt_26, 2), kwargs = {})
#   %div_300 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_433, %mul_499), kwargs = {})
#   %ge_3 : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.ge.Scalar](args = (%unsqueeze_304, 1e-06), kwargs = {})
#   %where_65 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ge_3, %div_300, %full_default_21), kwargs = {})
#   %add_436 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_435, %where_65), kwargs = {})
#   %view_288 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_83, [1, 14, 3, 3]), kwargs = {})
#   %mul_507 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_288, %where_44), kwargs = {})
#   %mul_508 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_288, %view_230), kwargs = {})
#   %sum_76 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_508, [2, 3], True), kwargs = {})
#   %mul_510 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_288, %view_227), kwargs = {})
#   %sum_77 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_510, [2, 3], True), kwargs = {})
#   %where_66 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %full_default_21, %sum_76), kwargs = {})
#   %where_67 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %sum_76, %full_default_21), kwargs = {})
#   %mul_511 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_66, 2), kwargs = {})
#   %mul_513 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_511, %mul_488), kwargs = {})
#   %neg_101 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_513,), kwargs = {})
#   %mul_514 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_101, %div_291), kwargs = {})
#   %div_303 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_513, %sqrt_26), kwargs = {})
#   %mul_515 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_303, %cos_2), kwargs = {})
#   %mul_516 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_515, 0.5), kwargs = {})
#   %add_449 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_514, %mul_516), kwargs = {})
#   %div_304 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_67, 720), kwargs = {})
#   %mul_518 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_304, %mul_493), kwargs = {})
#   %neg_102 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_67,), kwargs = {})
#   %div_305 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_102, 24), kwargs = {})
#   %add_450 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_518, %div_305), kwargs = {})
#   %where_68 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %full_default_21, %sum_77), kwargs = {})
#   %where_69 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %sum_77, %full_default_21), kwargs = {})
#   %neg_103 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_68,), kwargs = {})
#   %mul_519 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_103, %div_296), kwargs = {})
#   %div_308 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_68, %sqrt_26), kwargs = {})
#   %add_451 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_449, %mul_519), kwargs = {})
#   %mul_520 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_308, %cos_3), kwargs = {})
#   %add_452 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_451, %mul_520), kwargs = {})
#   %div_309 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%where_69, 120), kwargs = {})
#   %mul_522 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_309, %mul_493), kwargs = {})
#   %add_453 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_450, %mul_522), kwargs = {})
#   %neg_104 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%where_69,), kwargs = {})
#   %div_310 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_104, 6), kwargs = {})
#   %add_454 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_453, %div_310), kwargs = {})
#   %div_311 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_452, %mul_499), kwargs = {})
#   %where_70 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ge_3, %div_311, %full_default_21), kwargs = {})
#   %add_455 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_454, %where_70), kwargs = {})
#   return %sum_73,%sum_74,%sum_76,%sum_77,%mul_483,%mul_507,%add_432,%add_436,%add_451,%add_455
triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18 = async_compile.triton('triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 4, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 280, 'r0_': 4032}}
)
@triton.jit
def triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 14
    r0_numel = 9
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp7 = tl.load(in_ptr2 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp13 = tl.load(in_ptr3 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp24 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp0 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp14 = tmp13 * tmp1
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(r0_mask & xmask, tmp15, 0)
    tmp18 = tl.sum(tmp17, 1)[:, None].to(tl.float32)
    tmp19 = tmp13 * tmp7
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 < tmp25
    tmp27 = tl.full([1, 1], 0.041666666666666664, tl.float32)
    tmp28 = tmp24 * tmp27
    tmp29 = tl.full([1, 1], 0.5, tl.float32)
    tmp30 = tmp29 - tmp28
    tmp31 = tmp24 * tmp24
    tmp32 = tl.full([1, 1], 0.001388888888888889, tl.float32)
    tmp33 = tmp31 * tmp32
    tmp34 = tmp30 + tmp33
    tmp35 = triton_helpers.maximum(tmp24, tmp25)
    tmp36 = tl.sqrt_rn(tmp35)
    tmp37 = tmp36 * tmp29
    tmp38 = tl_math.sin(tmp37)
    tmp39 = (tmp38 / tmp36)
    tmp40 = tmp39 * tmp39
    tmp41 = tl.full([1, 1], 2.0, tl.float32)
    tmp42 = tmp40 * tmp41
    tmp43 = tl.where(tmp26, tmp34, tmp42)
    tmp44 = tmp0 * tmp43
    tmp45 = tmp13 * tmp43
    tmp46 = tl.full([1, 1], 0.0, tl.float32)
    tmp47 = tl.where(tmp26, tmp46, tmp6)
    tmp48 = tmp47 * tmp41
    tmp49 = tmp39 * tmp41
    tmp50 = tmp48 * tmp49
    tmp51 = -tmp50
    tmp52 = (tmp39 / tmp36)
    tmp53 = tmp51 * tmp52
    tmp54 = (tmp50 / tmp36)
    tmp55 = tl_math.cos(tmp37)
    tmp56 = tmp54 * tmp55
    tmp57 = tmp56 * tmp29
    tmp58 = tmp53 + tmp57
    tmp59 = tl.where(tmp26, tmp46, tmp12)
    tmp60 = -tmp59
    tmp61 = tl_math.sin(tmp36)
    tmp62 = (tmp61 / tmp36)
    tmp63 = (tmp62 / tmp36)
    tmp64 = tmp60 * tmp63
    tmp65 = tmp58 + tmp64
    tmp66 = tl.where(tmp26, tmp6, tmp46)
    tmp67 = tmp66 * tmp32
    tmp68 = tmp24 * tmp41
    tmp69 = tmp67 * tmp68
    tmp70 = -tmp66
    tmp71 = tmp70 * tmp27
    tmp72 = tmp69 + tmp71
    tmp73 = tl.where(tmp26, tmp12, tmp46)
    tmp74 = tl.full([1, 1], 0.008333333333333333, tl.float32)
    tmp75 = tmp73 * tmp74
    tmp76 = tmp75 * tmp68
    tmp77 = tmp72 + tmp76
    tmp78 = -tmp73
    tmp79 = tl.full([1, 1], 0.16666666666666666, tl.float32)
    tmp80 = tmp78 * tmp79
    tmp81 = tmp77 + tmp80
    tmp82 = tmp24 >= tmp25
    tmp83 = (tmp59 / tmp36)
    tmp84 = tl_math.cos(tmp36)
    tmp85 = tmp83 * tmp84
    tmp86 = tmp65 + tmp85
    tmp87 = tmp36 * tmp41
    tmp88 = (tmp86 / tmp87)
    tmp89 = tl.where(tmp82, tmp88, tmp46)
    tmp90 = tmp81 + tmp89
    tmp91 = tl.where(tmp26, tmp46, tmp18)
    tmp92 = tmp91 * tmp41
    tmp93 = tmp92 * tmp49
    tmp94 = -tmp93
    tmp95 = tmp94 * tmp52
    tmp96 = (tmp93 / tmp36)
    tmp97 = tmp96 * tmp55
    tmp98 = tmp97 * tmp29
    tmp99 = tmp95 + tmp98
    tmp100 = tl.where(tmp26, tmp46, tmp23)
    tmp101 = -tmp100
    tmp102 = tmp101 * tmp63
    tmp103 = tmp99 + tmp102
    tmp104 = tl.where(tmp26, tmp18, tmp46)
    tmp105 = tmp104 * tmp32
    tmp106 = tmp105 * tmp68
    tmp107 = -tmp104
    tmp108 = tmp107 * tmp27
    tmp109 = tmp106 + tmp108
    tmp110 = tl.where(tmp26, tmp23, tmp46)
    tmp111 = tmp110 * tmp74
    tmp112 = tmp111 * tmp68
    tmp113 = tmp109 + tmp112
    tmp114 = -tmp110
    tmp115 = tmp114 * tmp79
    tmp116 = tmp113 + tmp115
    tmp117 = (tmp100 / tmp36)
    tmp118 = tmp117 * tmp84
    tmp119 = tmp103 + tmp118
    tmp120 = (tmp119 / tmp87)
    tmp121 = tl.where(tmp82, tmp120, tmp46)
    tmp122 = tmp116 + tmp121
    tl.store(out_ptr2 + (r0_1 + 9*x0), tmp44, r0_mask & xmask)
    tl.store(out_ptr3 + (r0_1 + 9*x0), tmp45, r0_mask & xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp90, xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr1 + (x0), tmp122, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/xo/cxoxxxve5ha4mj4gtttz2bo4whjzaxshv4hghprff4nsg5oj6l3f.py
# Topologically Sorted Source Nodes: [view_278, clamp_min_26, angle_17, small_17, square_87, view_280, view_281, add_428, truediv_219, sub_133, truediv_220, add_203, sin_34, truediv_221, first_17, mul_485, add_429, view_282, select_83, select_84, select_85, select_87, select_88, select_89, neg_97, add_437, neg_98, add_438, neg_99, add_439, unsqueeze_347, unsqueeze_348, unsqueeze_349, cat_111, view_288, view_290, view_291, add_447, mul_509, add_448, view_292, select_95, select_96, select_97, select_99, select_100, select_101, neg_105, add_456, neg_106, add_457, neg_107, add_458, unsqueeze_351, unsqueeze_352, unsqueeze_353, cat_112], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   add_203 => add_311
#   add_428 => add_428
#   add_429 => add_429
#   add_437 => add_437
#   add_438 => add_438
#   add_439 => add_439
#   add_447 => add_447
#   add_448 => add_448
#   add_456 => add_456
#   add_457 => add_457
#   add_458 => add_458
#   angle_17 => sqrt_26
#   cat_111 => cat_111
#   cat_112 => cat_112
#   clamp_min_26 => clamp_min_26
#   first_17 => where_43
#   mul_485 => mul_485
#   mul_509 => mul_509
#   neg_105 => neg_105
#   neg_106 => neg_106
#   neg_107 => neg_107
#   neg_97 => neg_97
#   neg_98 => neg_98
#   neg_99 => neg_99
#   select_100 => select_100
#   select_101 => select_101
#   select_83 => select_83
#   select_84 => select_84
#   select_85 => select_85
#   select_87 => select_87
#   select_88 => select_88
#   select_89 => select_89
#   select_95 => select_95
#   select_96 => select_96
#   select_97 => select_97
#   select_99 => select_99
#   sin_34 => sin_34
#   small_17 => lt_26
#   square_87 => pow_124
#   sub_133 => sub_160
#   truediv_219 => div_219
#   truediv_220 => div_220
#   truediv_221 => div_221
#   unsqueeze_347 => unsqueeze_347
#   unsqueeze_348 => unsqueeze_348
#   unsqueeze_349 => unsqueeze_349
#   unsqueeze_351 => unsqueeze_351
#   unsqueeze_352 => unsqueeze_352
#   unsqueeze_353 => unsqueeze_353
#   view_278 => view_278
#   view_280 => view_280
#   view_281 => view_281
#   view_282 => view_282
#   view_288 => view_288
#   view_290 => view_290
#   view_291 => view_291
#   view_292 => view_292
# Graph fragment:
#   %bmm_80 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_80]
#   %bmm_81 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_81]
#   %bmm_79 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_79]
#   %unsqueeze_304 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=unsqueeze_304]
#   %bmm_84 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_84]
#   %bmm_85 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_85]
#   %bmm_83 : Tensor "f32[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_83]
#   %view_278 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_79, [1, 14, 3, 3]), kwargs = {})
#   %clamp_min_26 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_304, 1e-06), kwargs = {})
#   %sqrt_26 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=12] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_26,), kwargs = {})
#   %lt_26 : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_304, 1e-06), kwargs = {})
#   %pow_124 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_304, 2), kwargs = {})
#   %view_280 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_80, [1, 14, 3, 3]), kwargs = {})
#   %view_281 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_81, [1, 14, 3, 3]), kwargs = {})
#   %add_428 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_280, %view_281), kwargs = {})
#   %div_219 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_304, 6), kwargs = {})
#   %sub_160 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_219), kwargs = {})
#   %div_220 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_124, 120), kwargs = {})
#   %add_311 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_160, %div_220), kwargs = {})
#   %sin_34 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt_26,), kwargs = {})
#   %div_221 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_34, %sqrt_26), kwargs = {})
#   %where_43 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%lt_26, %add_311, %div_221), kwargs = {})
#   %mul_485 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_278, %where_43), kwargs = {})
#   %add_429 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_428, %mul_485), kwargs = {})
#   %view_282 : Tensor "f32[1, 14, 9][126, 9, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.reshape.default](args = (%add_429, [1, 14, 9]), kwargs = {})
#   %select_83 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_282, -1, 1), kwargs = {})
#   %select_84 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_282, -1, 2), kwargs = {})
#   %select_85 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_282, -1, 3), kwargs = {})
#   %select_87 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_282, -1, 5), kwargs = {})
#   %select_88 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_282, -1, 6), kwargs = {})
#   %select_89 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_282, -1, 7), kwargs = {})
#   %neg_97 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_88,), kwargs = {})
#   %add_437 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_84, %neg_97), kwargs = {})
#   %neg_98 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_87,), kwargs = {})
#   %add_438 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_89, %neg_98), kwargs = {})
#   %neg_99 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_83,), kwargs = {})
#   %add_439 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_85, %neg_99), kwargs = {})
#   %unsqueeze_347 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_438, 2), kwargs = {})
#   %unsqueeze_348 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_437, 2), kwargs = {})
#   %unsqueeze_349 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_439, 2), kwargs = {})
#   %cat_111 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_347, %unsqueeze_348, %unsqueeze_349], -1), kwargs = {})
#   %view_288 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_83, [1, 14, 3, 3]), kwargs = {})
#   %view_290 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_84, [1, 14, 3, 3]), kwargs = {})
#   %view_291 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_85, [1, 14, 3, 3]), kwargs = {})
#   %add_447 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_290, %view_291), kwargs = {})
#   %mul_509 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_288, %where_43), kwargs = {})
#   %add_448 : Tensor "f32[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_447, %mul_509), kwargs = {})
#   %view_292 : Tensor "f32[1, 14, 9][126, 9, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.reshape.default](args = (%add_448, [1, 14, 9]), kwargs = {})
#   %select_95 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_292, -1, 1), kwargs = {})
#   %select_96 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_292, -1, 2), kwargs = {})
#   %select_97 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_292, -1, 3), kwargs = {})
#   %select_99 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_292, -1, 5), kwargs = {})
#   %select_100 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_292, -1, 6), kwargs = {})
#   %select_101 : Tensor "f32[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_292, -1, 7), kwargs = {})
#   %neg_105 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_100,), kwargs = {})
#   %add_456 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_96, %neg_105), kwargs = {})
#   %neg_106 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_99,), kwargs = {})
#   %add_457 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_101, %neg_106), kwargs = {})
#   %neg_107 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%select_95,), kwargs = {})
#   %add_458 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%select_97, %neg_107), kwargs = {})
#   %unsqueeze_351 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_457, 2), kwargs = {})
#   %unsqueeze_352 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_456, 2), kwargs = {})
#   %unsqueeze_353 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_458, 2), kwargs = {})
#   %cat_112 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_351, %unsqueeze_352, %unsqueeze_353], -1), kwargs = {})
#   return %cat_111,%cat_112
triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19 = async_compile.triton('triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 39, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr1 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tmp5 + tmp6
    tmp8 = tl.load(in_ptr2 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr3 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.full([1], 1e-06, tl.float32)
    tmp11 = tmp9 < tmp10
    tmp12 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp13 = tmp9 * tmp12
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp14 - tmp13
    tmp16 = tmp9 * tmp9
    tmp17 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp15 + tmp18
    tmp20 = triton_helpers.maximum(tmp9, tmp10)
    tmp21 = tl.sqrt_rn(tmp20)
    tmp22 = tl_math.sin(tmp21)
    tmp23 = (tmp22 / tmp21)
    tmp24 = tl.where(tmp11, tmp19, tmp23)
    tmp25 = tmp8 * tmp24
    tmp26 = tmp7 + tmp25
    tmp27 = tl.load(in_ptr0 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.load(in_ptr1 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp27 + tmp28
    tmp30 = tl.load(in_ptr2 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tmp33 = -tmp32
    tmp34 = tmp26 + tmp33
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp4, tmp34, tmp35)
    tmp37 = tmp0 >= tmp3
    tmp38 = tl.full([1], 2, tl.int64)
    tmp39 = tmp0 < tmp38
    tmp40 = tmp37 & tmp39
    tmp41 = tl.load(in_ptr0 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.load(in_ptr1 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tmp41 + tmp42
    tmp44 = tl.load(in_ptr2 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr3 + (x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.full([1], 1e-06, tl.float32)
    tmp47 = tmp45 < tmp46
    tmp48 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp49 = tmp45 * tmp48
    tmp50 = tl.full([1], 1.0, tl.float32)
    tmp51 = tmp50 - tmp49
    tmp52 = tmp45 * tmp45
    tmp53 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp54 = tmp52 * tmp53
    tmp55 = tmp51 + tmp54
    tmp56 = triton_helpers.maximum(tmp45, tmp46)
    tmp57 = tl.sqrt_rn(tmp56)
    tmp58 = tl_math.sin(tmp57)
    tmp59 = (tmp58 / tmp57)
    tmp60 = tl.where(tmp47, tmp55, tmp59)
    tmp61 = tmp44 * tmp60
    tmp62 = tmp43 + tmp61
    tmp63 = tl.load(in_ptr0 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp64 = tl.load(in_ptr1 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp65 = tmp63 + tmp64
    tmp66 = tl.load(in_ptr2 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp67 = tmp66 * tmp60
    tmp68 = tmp65 + tmp67
    tmp69 = -tmp68
    tmp70 = tmp62 + tmp69
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp40, tmp70, tmp71)
    tmp73 = tmp0 >= tmp38
    tmp74 = tl.full([1], 3, tl.int64)
    tmp75 = tmp0 < tmp74
    tmp76 = tl.load(in_ptr0 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp77 = tl.load(in_ptr1 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp78 = tmp76 + tmp77
    tmp79 = tl.load(in_ptr2 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp80 = tl.load(in_ptr3 + (x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp81 = tl.full([1], 1e-06, tl.float32)
    tmp82 = tmp80 < tmp81
    tmp83 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp84 = tmp80 * tmp83
    tmp85 = tl.full([1], 1.0, tl.float32)
    tmp86 = tmp85 - tmp84
    tmp87 = tmp80 * tmp80
    tmp88 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp89 = tmp87 * tmp88
    tmp90 = tmp86 + tmp89
    tmp91 = triton_helpers.maximum(tmp80, tmp81)
    tmp92 = tl.sqrt_rn(tmp91)
    tmp93 = tl_math.sin(tmp92)
    tmp94 = (tmp93 / tmp92)
    tmp95 = tl.where(tmp82, tmp90, tmp94)
    tmp96 = tmp79 * tmp95
    tmp97 = tmp78 + tmp96
    tmp98 = tl.load(in_ptr0 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp99 = tl.load(in_ptr1 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp100 = tmp98 + tmp99
    tmp101 = tl.load(in_ptr2 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp102 = tmp101 * tmp95
    tmp103 = tmp100 + tmp102
    tmp104 = -tmp103
    tmp105 = tmp97 + tmp104
    tmp106 = tl.full(tmp105.shape, 0.0, tmp105.dtype)
    tmp107 = tl.where(tmp73, tmp105, tmp106)
    tmp108 = tl.where(tmp40, tmp72, tmp107)
    tmp109 = tl.where(tmp4, tmp36, tmp108)
    tmp110 = tl.load(in_ptr4 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp111 = tl.load(in_ptr5 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp112 = tmp110 + tmp111
    tmp113 = tl.load(in_ptr6 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp114 = tmp113 * tmp24
    tmp115 = tmp112 + tmp114
    tmp116 = tl.load(in_ptr4 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp117 = tl.load(in_ptr5 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp118 = tmp116 + tmp117
    tmp119 = tl.load(in_ptr6 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp120 = tmp119 * tmp24
    tmp121 = tmp118 + tmp120
    tmp122 = -tmp121
    tmp123 = tmp115 + tmp122
    tmp124 = tl.full(tmp123.shape, 0.0, tmp123.dtype)
    tmp125 = tl.where(tmp4, tmp123, tmp124)
    tmp126 = tl.load(in_ptr4 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp127 = tl.load(in_ptr5 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp128 = tmp126 + tmp127
    tmp129 = tl.load(in_ptr6 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp130 = tmp129 * tmp60
    tmp131 = tmp128 + tmp130
    tmp132 = tl.load(in_ptr4 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp133 = tl.load(in_ptr5 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp134 = tmp132 + tmp133
    tmp135 = tl.load(in_ptr6 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp136 = tmp135 * tmp60
    tmp137 = tmp134 + tmp136
    tmp138 = -tmp137
    tmp139 = tmp131 + tmp138
    tmp140 = tl.full(tmp139.shape, 0.0, tmp139.dtype)
    tmp141 = tl.where(tmp40, tmp139, tmp140)
    tmp142 = tl.load(in_ptr4 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp143 = tl.load(in_ptr5 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp144 = tmp142 + tmp143
    tmp145 = tl.load(in_ptr6 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp146 = tmp145 * tmp95
    tmp147 = tmp144 + tmp146
    tmp148 = tl.load(in_ptr4 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp149 = tl.load(in_ptr5 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp150 = tmp148 + tmp149
    tmp151 = tl.load(in_ptr6 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp152 = tmp151 * tmp95
    tmp153 = tmp150 + tmp152
    tmp154 = -tmp153
    tmp155 = tmp147 + tmp154
    tmp156 = tl.full(tmp155.shape, 0.0, tmp155.dtype)
    tmp157 = tl.where(tmp73, tmp155, tmp156)
    tmp158 = tl.where(tmp40, tmp141, tmp157)
    tmp159 = tl.where(tmp4, tmp125, tmp158)
    tl.store(out_ptr0 + (x2), tmp109, xmask)
    tl.store(out_ptr1 + (x2), tmp159, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/p6/cp6cgifwbuaupi5themdyicupnbb7xfj73yuvs3putwsqoqmprxy.py
# Topologically Sorted Source Nodes: [full_default_26, mul_477, neg_90, select_93, add_444, view_283, sum_75], Original ATen: [aten.slice_backward, aten.mul, aten.neg, aten.select, aten.add, aten.view, aten.sum]
# Source node to ATen node mapping:
#   add_444 => add_444
#   full_default_26 => full_default_26
#   mul_477 => mul_477
#   neg_90 => neg_90
#   select_93 => select_93
#   sum_75 => sum_75
#   view_283 => view_283
# Graph fragment:
#   %add_443 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_443]
#   %add_417 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_417]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_477 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_417, %primals_13), kwargs = {})
#   %neg_90 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_477,), kwargs = {})
#   %select_93 : Tensor "f32[1, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%neg_90, -1, 2), kwargs = {})
#   %select_scatter_default_6 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_26, %select_93, 2, 0), kwargs = {})
#   %add_444 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_443, %select_scatter_default_6), kwargs = {})
#   %view_283 : Tensor "f32[1, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_444, [1, 3, 5, 3]), kwargs = {})
#   %sum_75 : Tensor "f32[1, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_283, [2], True), kwargs = {})
#   return %sum_75
triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20 = async_compile.triton('triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 252}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 15*x1), xmask)
    tmp4 = tl.load(in_ptr1 + (2 + 15*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (2))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp12 = tl.load(in_ptr0 + (3 + x0 + 15*x1), xmask)
    tmp13 = tl.load(in_ptr1 + (5 + 15*x1), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr0 + (6 + x0 + 15*x1), xmask)
    tmp20 = tl.load(in_ptr1 + (8 + 15*x1), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr0 + (9 + x0 + 15*x1), xmask)
    tmp27 = tl.load(in_ptr1 + (11 + 15*x1), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr0 + (12 + x0 + 15*x1), xmask)
    tmp34 = tl.load(in_ptr1 + (14 + 15*x1), xmask, eviction_policy='evict_last')
    tmp1 = x0
    tmp2 = tl.full([1], 0, tl.int32)
    tmp3 = tmp1 == tmp2
    tmp7 = tmp4 * tmp6
    tmp8 = -tmp7
    tmp9 = tl.full([1], 0.0, tl.float32)
    tmp10 = tl.where(tmp3, tmp8, tmp9)
    tmp11 = tmp0 + tmp10
    tmp14 = tmp13 * tmp6
    tmp15 = -tmp14
    tmp16 = tl.where(tmp3, tmp15, tmp9)
    tmp17 = tmp12 + tmp16
    tmp18 = tmp11 + tmp17
    tmp21 = tmp20 * tmp6
    tmp22 = -tmp21
    tmp23 = tl.where(tmp3, tmp22, tmp9)
    tmp24 = tmp19 + tmp23
    tmp25 = tmp18 + tmp24
    tmp28 = tmp27 * tmp6
    tmp29 = -tmp28
    tmp30 = tl.where(tmp3, tmp29, tmp9)
    tmp31 = tmp26 + tmp30
    tmp32 = tmp25 + tmp31
    tmp35 = tmp34 * tmp6
    tmp36 = -tmp35
    tmp37 = tl.where(tmp3, tmp36, tmp9)
    tmp38 = tmp33 + tmp37
    tmp39 = tmp32 + tmp38
    tl.store(out_ptr0 + (x2), tmp39, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ma/cmaqaargmicf43472nlcs5jy4pzcecpdkcijkuo5fpcjpl62uz5j.py
# Topologically Sorted Source Nodes: [full_default_26, squeeze_24, squeeze_25, unsqueeze_346, expand_194, pow_151, mul_500, mul_501, add_440, mul_502, add_441, squeeze_27, squeeze_28, unsqueeze_350, expand_195, mul_525, add_459, mul_526, add_460, slice_270], Original ATen: [aten.slice_backward, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice]
# Source node to ATen node mapping:
#   add_440 => add_440
#   add_441 => add_441
#   add_459 => add_459
#   add_460 => add_460
#   expand_194 => expand_194
#   expand_195 => expand_195
#   full_default_26 => full_default_26
#   mul_500 => mul_500
#   mul_501 => mul_501
#   mul_502 => mul_502
#   mul_525 => mul_525
#   mul_526 => mul_526
#   pow_151 => pow_151
#   slice_270 => slice_270
#   squeeze_24 => squeeze_24
#   squeeze_25 => squeeze_25
#   squeeze_27 => squeeze_27
#   squeeze_28 => squeeze_28
#   unsqueeze_346 => unsqueeze_346
#   unsqueeze_350 => unsqueeze_350
# Graph fragment:
#   %add_381 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_381]
#   %add_436 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_436]
#   %mul_355 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_355]
#   %cat_111 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_111]
#   %add_455 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_455]
#   %cat_112 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_112]
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %squeeze_24 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_436, 3), kwargs = {})
#   %squeeze_25 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_24, 2), kwargs = {})
#   %unsqueeze_346 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_25, -1), kwargs = {})
#   %expand_194 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_346, [1, 14, 3]), kwargs = {})
#   %pow_151 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_355, 1.0), kwargs = {})
#   %mul_500 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_151, 2.0), kwargs = {})
#   %mul_501 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_194, %mul_500), kwargs = {})
#   %add_440 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_501, %cat_111), kwargs = {})
#   %mul_502 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_440, -4e-05), kwargs = {})
#   %slice_scatter_default_15 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_502, 1, 1, 9223372036854775807), kwargs = {})
#   %add_441 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_381, %slice_scatter_default_15), kwargs = {})
#   %squeeze_27 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_455, 3), kwargs = {})
#   %squeeze_28 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_27, 2), kwargs = {})
#   %unsqueeze_350 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_28, -1), kwargs = {})
#   %expand_195 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_350, [1, 14, 3]), kwargs = {})
#   %mul_525 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_195, %mul_500), kwargs = {})
#   %add_459 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_525, %cat_112), kwargs = {})
#   %mul_526 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_459, -4e-05), kwargs = {})
#   %slice_scatter_default_22 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_526, 1, 1, 9223372036854775807), kwargs = {})
#   %add_460 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_441, %slice_scatter_default_22), kwargs = {})
#   %slice_270 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_460, 1, 1, 15), kwargs = {})
#   %slice_scatter_default_25 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_270, 1, 1, 9223372036854775807), kwargs = {})
#   return %slice_scatter_default_25
triton_poi_fused_add_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_21 = async_compile.triton('triton_poi_fused_add_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1044}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_out_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr0 + ((-1) + x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr1 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp10 = tl.full([1], 2.0, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp8 * tmp11
    tmp13 = tl.load(in_ptr2 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], -4e-05, tl.float32)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp7, tmp16, tmp17)
    tmp19 = tl.full([1], 0.0, tl.float32)
    tmp20 = tl.where(tmp6, tmp18, tmp19)
    tmp21 = tmp3 + tmp20
    tmp22 = tl.load(in_ptr3 + ((-1) + x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tmp22 * tmp11
    tmp24 = tl.load(in_ptr4 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp25 = tmp23 + tmp24
    tmp26 = tmp25 * tmp15
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp7, tmp26, tmp27)
    tmp29 = tl.where(tmp6, tmp28, tmp19)
    tmp30 = tmp21 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp2, tmp30, tmp31)
    tmp33 = tl.full([1], 0.0, tl.float32)
    tmp34 = tl.where(tmp2, tmp32, tmp33)
    tl.store(in_out_ptr0 + (x2), tmp34, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/tx/ctxlb2lrrwotsqoz6bngmkz6nr532brqxrhob7f3ljymzl4pe7dz.py
# Topologically Sorted Source Nodes: [stretch_8, mul_535, mul_536, div_313, neg_119, constant_pad_nd_70, constant_pad_nd_71, add_511, div_335], Original ATen: [aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add]
# Source node to ATen node mapping:
#   add_511 => add_511
#   constant_pad_nd_70 => constant_pad_nd_70
#   constant_pad_nd_71 => constant_pad_nd_71
#   div_313 => div_313
#   div_335 => div_335
#   mul_535 => mul_535
#   mul_536 => mul_536
#   neg_119 => neg_119
#   stretch_8 => div_206
# Graph fragment:
#   %slice_scatter_default_26 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_26]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_16 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %add_511 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_511]
#   %pow_118 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_118]
#   %div_206 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_118, 0.019700000000000002), kwargs = {})
#   %mul_535 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_26, %primals_18), kwargs = {})
#   %mul_536 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_535, 8e-05), kwargs = {})
#   %div_313 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_536, %primals_16), kwargs = {})
#   %neg_119 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_313,), kwargs = {})
#   %constant_pad_nd_70 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_119, [0, 0, -1, 0]), kwargs = {})
#   %constant_pad_nd_71 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_313, [0, 0, 0, -1]), kwargs = {})
#   %add_511 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_70, %constant_pad_nd_71), kwargs = {})
#   %div_335 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_511, %div_206), kwargs = {})
#   return %add_511,%div_335
triton_poi_fused_add_constant_pad_nd_div_mul_neg_22 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_neg_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1080}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_22(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp30 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (3 + x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.load(in_ptr1 + (0))
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK])
    tmp6 = tl.where(tmp2, tmp5, 0.0)
    tmp7 = tmp3 * tmp6
    tmp8 = tl.full([1], 8e-05, tl.float32)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.load(in_ptr2 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = (tmp9 / tmp10)
    tmp12 = -tmp11
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp2, tmp12, tmp13)
    tmp15 = x1
    tmp16 = tl.full([1], 16, tl.int64)
    tmp17 = tmp15 < tmp16
    tmp18 = tl.load(in_ptr0 + (x2), tmp17 & xmask, other=0.0)
    tmp19 = tl.load(in_ptr1 + (0))
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK])
    tmp21 = tl.where(tmp17, tmp20, 0.0)
    tmp22 = tmp18 * tmp21
    tmp23 = tl.full([1], 8e-05, tl.float32)
    tmp24 = tmp22 * tmp23
    tmp25 = tl.load(in_ptr2 + (x1), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = (tmp24 / tmp25)
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp17, tmp26, tmp27)
    tmp29 = tmp14 + tmp28
    tmp31 = tl.full([1], 50.76142131979695, tl.float32)
    tmp32 = tmp30 * tmp31
    tmp33 = (tmp29 / tmp32)
    tl.store(out_ptr0 + (x2), tmp29, xmask)
    tl.store(out_ptr1 + (x2), tmp33, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/oc/cocezc6mcgmqpyztbhs35tiq5mfnouuo2ix44llmuwhcqnbm3lxk.py
# Topologically Sorted Source Nodes: [cross, mul_529, stretch_8, div_312, mul_533, mul_534, index_144, mul_540, index_146, mul_541, sub_186, mul_542, mul_543, sub_187, mul_550, index_152, mul_551, index_154, mul_552, sub_188, mul_553, mul_554, sub_189, view_297, squeeze_29, add_513, mul_584, mul_585, add_516], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.view, aten.squeeze, aten.add]
# Source node to ATen node mapping:
#   add_513 => add_513
#   add_516 => add_516
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   div_312 => div_312
#   index_144 => index_144
#   index_146 => index_146
#   index_152 => index_152
#   index_154 => index_154
#   mul_529 => mul_529
#   mul_533 => mul_533
#   mul_534 => mul_534
#   mul_540 => mul_540
#   mul_541 => mul_541
#   mul_542 => mul_542
#   mul_543 => mul_543
#   mul_550 => mul_550
#   mul_551 => mul_551
#   mul_552 => mul_552
#   mul_553 => mul_553
#   mul_554 => mul_554
#   mul_584 => mul_584
#   mul_585 => mul_585
#   squeeze_29 => squeeze_29
#   stretch_8 => div_206
#   sub_186 => sub_186
#   sub_187 => sub_187
#   sub_188 => sub_188
#   sub_189 => sub_189
#   view_297 => view_297
# Graph fragment:
#   %slice_scatter_default_25 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_25]
#   %pow_122 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_122]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %pow_118 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_118]
#   %index_106 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_106]
#   %index_104 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_104]
#   %index_107 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_107]
#   %index_105 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_105]
#   %index_102 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_102]
#   %index_100 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_100]
#   %index_103 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_103]
#   %index_101 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_101]
#   %sub_189 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_189]
#   %sub_188 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_188]
#   %bmm_88 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_88]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %mul_529 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_25, %pow_122), kwargs = {})
#   %div_206 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_118, 0.019700000000000002), kwargs = {})
#   %div_312 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_529, %primals_15), kwargs = {})
#   %mul_533 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_312, %div_206), kwargs = {})
#   %mul_534 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_533, 8e-05), kwargs = {})
#   %index_144 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_534, [None, None, %remainder]), kwargs = {})
#   %mul_540 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_144, %index_106), kwargs = {})
#   %index_146 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_534, [None, None, %remainder_1]), kwargs = {})
#   %mul_541 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_146, %index_104), kwargs = {})
#   %sub_186 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_540, %mul_541), kwargs = {})
#   %mul_542 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_107, %index_146), kwargs = {})
#   %mul_543 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_105, %index_144), kwargs = {})
#   %sub_187 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_542, %mul_543), kwargs = {})
#   %mul_550 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_534, 0.019700000000000002), kwargs = {})
#   %index_152 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_550, [None, None, %remainder]), kwargs = {})
#   %mul_551 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_152, %index_102), kwargs = {})
#   %index_154 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_550, [None, None, %remainder_1]), kwargs = {})
#   %mul_552 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_154, %index_100), kwargs = {})
#   %sub_188 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_551, %mul_552), kwargs = {})
#   %mul_553 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_103, %index_154), kwargs = {})
#   %mul_554 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_101, %index_152), kwargs = {})
#   %sub_189 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_553, %mul_554), kwargs = {})
#   %view_297 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_88, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_29 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_297, -1), kwargs = {})
#   %add_513 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_188, %squeeze_29), kwargs = {})
#   %mul_584 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_513, %primals_13), kwargs = {})
#   %mul_585 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_584, %div_206), kwargs = {})
#   %add_516 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_189, %mul_585), kwargs = {})
#   return %sub_186,%sub_187,%sub_188,%sub_189,%add_516
triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_23 = async_compile.triton('triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_out_ptr3': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_23', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 4, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3072}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_23(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp1 = tl.load(in_ptr1 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp3 = tl.load(in_ptr2 + (((1 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp13 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr2 + (((2 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr4 + (x2), xmask)
    tmp23 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp25 = tl.load(in_ptr5 + (x2), xmask)
    tmp30 = tl.load(in_out_ptr2 + (x2), xmask)
    tmp33 = tl.load(in_ptr6 + (x2), xmask)
    tmp36 = tl.load(in_out_ptr3 + (x2), xmask)
    tmp38 = tl.load(in_ptr7 + (x2), xmask)
    tmp41 = tl.load(in_ptr8 + (x2), xmask)
    tmp43 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp4 = (tmp2 / tmp3)
    tmp6 = tl.full([1], 50.76142131979695, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp4 * tmp7
    tmp9 = tl.full([1], 8e-05, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 * tmp11
    tmp15 = tmp13 * tmp14
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp17 * tmp7
    tmp19 = tmp18 * tmp9
    tmp21 = tmp19 * tmp20
    tmp22 = tmp12 - tmp21
    tmp24 = tmp23 * tmp19
    tmp26 = tmp25 * tmp10
    tmp27 = tmp24 - tmp26
    tmp28 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp29 = tmp10 * tmp28
    tmp31 = tmp29 * tmp30
    tmp32 = tmp19 * tmp28
    tmp34 = tmp32 * tmp33
    tmp35 = tmp31 - tmp34
    tmp37 = tmp36 * tmp32
    tmp39 = tmp38 * tmp29
    tmp40 = tmp37 - tmp39
    tmp42 = tmp35 + tmp41
    tmp44 = tmp42 * tmp43
    tmp45 = tmp44 * tmp7
    tmp46 = tmp40 + tmp45
    tl.store(in_out_ptr0 + (x2), tmp22, xmask)
    tl.store(in_out_ptr1 + (x2), tmp27, xmask)
    tl.store(in_out_ptr2 + (x2), tmp35, xmask)
    tl.store(in_out_ptr3 + (x2), tmp46, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/za/czaowapu7xsaoruuo7sb2jfvcbafddypgm4kjznfcss4yaestdpv.py
# Topologically Sorted Source Nodes: [mul_529, stretch_8, div_312, mul_533, mul_534, constant_pad_nd_66, constant_pad_nd_67, add_486, mul_555], Original ATen: [aten.mul, aten.div, aten.constant_pad_nd, aten.add]
# Source node to ATen node mapping:
#   add_486 => add_486
#   constant_pad_nd_66 => constant_pad_nd_66
#   constant_pad_nd_67 => constant_pad_nd_67
#   div_312 => div_312
#   mul_529 => mul_529
#   mul_533 => mul_533
#   mul_534 => mul_534
#   mul_555 => mul_555
#   stretch_8 => div_206
# Graph fragment:
#   %slice_scatter_default_25 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_25]
#   %pow_122 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_122]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %pow_118 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_118]
#   %mul_529 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_25, %pow_122), kwargs = {})
#   %div_206 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_118, 0.019700000000000002), kwargs = {})
#   %div_312 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_529, %primals_15), kwargs = {})
#   %mul_533 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_312, %div_206), kwargs = {})
#   %mul_534 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_533, 8e-05), kwargs = {})
#   %constant_pad_nd_66 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_534, [0, 0, 0, -1]), kwargs = {})
#   %constant_pad_nd_67 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_534, [0, 0, -1, 0]), kwargs = {})
#   %add_486 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_66, %constant_pad_nd_67), kwargs = {})
#   %mul_555 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_486, 0.009850000000000001), kwargs = {})
#   return %mul_555
triton_poi_fused_add_constant_pad_nd_div_mul_24 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1020}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_24(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp0 = x1
    tmp1 = tl.full([1], 15, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.load(in_ptr1 + (x2), tmp2 & xmask, other=0.0)
    tmp5 = tmp3 * tmp4
    tmp6 = tl.load(in_ptr2 + (x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tl.load(in_ptr3 + (x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.full([1], 50.76142131979695, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp7 * tmp10
    tmp12 = tl.full([1], 8e-05, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp2, tmp13, tmp14)
    tmp16 = 1 + x1
    tmp17 = tl.full([1], 0, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = tl.load(in_ptr0 + (3 + x2), tmp18 & xmask, other=0.0)
    tmp20 = tl.load(in_ptr1 + (3 + x2), tmp18 & xmask, other=0.0)
    tmp21 = tmp19 * tmp20
    tmp22 = tl.load(in_ptr2 + (x0), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = (tmp21 / tmp22)
    tmp24 = tl.load(in_ptr3 + (1 + x1), tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.full([1], 50.76142131979695, tl.float32)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 * tmp26
    tmp28 = tl.full([1], 8e-05, tl.float32)
    tmp29 = tmp27 * tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp18, tmp29, tmp30)
    tmp32 = tmp15 + tmp31
    tmp33 = tl.full([1], 0.009850000000000001, tl.float32)
    tmp34 = tmp32 * tmp33
    tl.store(out_ptr0 + (x2), tmp34, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/kp/ckpfcrz52o4lcnprqlacqfl5krioomunwta5couoekydo2w2ohn3.py
# Topologically Sorted Source Nodes: [cross, mul_529, stretch_8, div_312, mul_533, mul_534, neg_108, constant_pad_nd_66, constant_pad_nd_68, add_487, index_160, mul_556, index_162, mul_557, sub_190, mul_558, mul_559, sub_191, add_496, getitem_299, getitem_300, add_193, joint_stretch_8, pow_17, div_325, mul_563, add_497, div_326, neg_115, square_84, squared_25, clamp_min_25, sine_8, lt_25, gt_8, and__8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, atan2_8, truediv_211, factor_8, mul_566], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
# Source node to ATen node mapping:
#   add_191 => add_287
#   add_192 => add_288
#   add_193 => add_289
#   add_487 => add_487
#   add_496 => add_496
#   add_497 => add_497
#   and__8 => bitwise_and_8
#   atan2_8 => atan2_8
#   clamp_min_25 => clamp_min_25
#   constant_pad_nd_66 => constant_pad_nd_66
#   constant_pad_nd_68 => constant_pad_nd_68
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   div_312 => div_312
#   div_325 => div_325
#   div_326 => div_326
#   factor_8 => where_42
#   getitem_299 => slice_214
#   getitem_300 => slice_215
#   gt_8 => gt_8
#   index_160 => index_160
#   index_162 => index_162
#   joint_stretch_8 => mul_335
#   lt_25 => lt_25
#   mul_285 => mul_333
#   mul_529 => mul_529
#   mul_533 => mul_533
#   mul_534 => mul_534
#   mul_556 => mul_556
#   mul_557 => mul_557
#   mul_558 => mul_558
#   mul_559 => mul_559
#   mul_563 => mul_563
#   mul_566 => mul_566
#   neg_108 => neg_108
#   neg_115 => neg_115
#   pow_17 => pow_121
#   sine_8 => sqrt_25
#   square_84 => pow_119
#   square_85 => pow_120
#   squared_25 => sum_52
#   stretch_8 => div_206
#   sub_190 => sub_190
#   sub_191 => sub_191
#   truediv_209 => div_209
#   truediv_210 => div_210
#   truediv_211 => div_211
# Graph fragment:
#   %slice_scatter_default_25 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_25]
#   %pow_122 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_122]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %pow_118 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_118]
#   %mul_555 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_555]
#   %index_98 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_98]
#   %index_96 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_96]
#   %index_99 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_99]
#   %index_97 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_97]
#   %add_496 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=add_496]
#   %primals_14 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %div_326 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_326]
#   %cat_93 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_93]
#   %mul_332 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0" = PlaceHolder[target=mul_332]
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %mul_529 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_25, %pow_122), kwargs = {})
#   %div_206 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_118, 0.019700000000000002), kwargs = {})
#   %div_312 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_529, %primals_15), kwargs = {})
#   %mul_533 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_312, %div_206), kwargs = {})
#   %mul_534 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_533, 8e-05), kwargs = {})
#   %neg_108 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%mul_534,), kwargs = {})
#   %constant_pad_nd_66 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_534, [0, 0, 0, -1]), kwargs = {})
#   %constant_pad_nd_68 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_108, [0, 0, -1, 0]), kwargs = {})
#   %add_487 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_68, %constant_pad_nd_66), kwargs = {})
#   %index_160 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_555, [None, None, %remainder]), kwargs = {})
#   %mul_556 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_160, %index_98), kwargs = {})
#   %index_162 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_555, [None, None, %remainder_1]), kwargs = {})
#   %mul_557 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_162, %index_96), kwargs = {})
#   %sub_190 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_556, %mul_557), kwargs = {})
#   %mul_558 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_99, %index_162), kwargs = {})
#   %mul_559 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_97, %index_160), kwargs = {})
#   %sub_191 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_558, %mul_559), kwargs = {})
#   %add_496 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_487, %sub_190), kwargs = {})
#   %slice_214 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_206, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_215 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_206, 1, 0, -1), kwargs = {})
#   %add_289 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_214, %slice_215), kwargs = {})
#   %mul_335 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_289, 0.5), kwargs = {})
#   %pow_121 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_335, 3), kwargs = {})
#   %div_325 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_496, %pow_121), kwargs = {})
#   %mul_563 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_325, %primals_14), kwargs = {})
#   %add_497 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_191, %mul_563), kwargs = {})
#   %div_326 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_497, 0.019700000000000002), kwargs = {})
#   %neg_115 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%div_326,), kwargs = {})
#   %pow_119 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_93, 2), kwargs = {})
#   %sum_52 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_119, [-1], True), kwargs = {})
#   %clamp_min_25 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_52, 1.1754943508222875e-38), kwargs = {})
#   %sqrt_25 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_25,), kwargs = {})
#   %lt_25 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%sum_52, 1e-06), kwargs = {})
#   %gt_8 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%mul_332, 0), kwargs = {})
#   %bitwise_and_8 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt_25, %gt_8), kwargs = {})
#   %div_209 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_52, 6), kwargs = {})
#   %add_287 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_209, 1), kwargs = {})
#   %pow_120 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_52, 2), kwargs = {})
#   %mul_333 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_120, 3), kwargs = {})
#   %div_210 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_333, 40), kwargs = {})
#   %add_288 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_287, %div_210), kwargs = {})
#   %atan2_8 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_25, %mul_332), kwargs = {})
#   %div_211 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2_8, %sqrt_25), kwargs = {})
#   %where_42 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_8, %add_288, %div_211), kwargs = {})
#   %mul_566 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_115, %where_42), kwargs = {})
#   return %add_496,%div_326,%mul_566
triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_25 = async_compile.triton('triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_25', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2532}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_25(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp34 = tl.load(in_ptr4 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp35 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp37 = tl.load(in_ptr4 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr5 + (x2), xmask)
    tmp42 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp44 = tl.load(in_ptr6 + (x2), xmask)
    tmp47 = tl.load(in_ptr3 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr7 + (x2), xmask)
    tmp63 = tl.load(in_ptr8 + (3*x1), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr8 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr8 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp73 = tl.load(in_ptr9 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (3 + x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.load(in_ptr1 + (3 + x2), tmp2 & xmask, other=0.0)
    tmp5 = tmp3 * tmp4
    tmp6 = tl.load(in_ptr2 + (x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tl.load(in_ptr3 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.full([1], 50.76142131979695, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp7 * tmp10
    tmp12 = tl.full([1], 8e-05, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = -tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp2, tmp14, tmp15)
    tmp17 = x1
    tmp18 = tl.full([1], 15, tl.int64)
    tmp19 = tmp17 < tmp18
    tmp20 = tl.load(in_ptr0 + (x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr1 + (x2), tmp19 & xmask, other=0.0)
    tmp22 = tmp20 * tmp21
    tmp23 = tl.load(in_ptr2 + (x0), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = (tmp22 / tmp23)
    tmp25 = tl.load(in_ptr3 + (x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tl.full([1], 50.76142131979695, tl.float32)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 * tmp27
    tmp29 = tl.full([1], 8e-05, tl.float32)
    tmp30 = tmp28 * tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp19, tmp30, tmp31)
    tmp33 = tmp16 + tmp32
    tmp36 = tmp34 * tmp35
    tmp39 = tmp37 * tmp38
    tmp40 = tmp36 - tmp39
    tmp41 = tmp33 + tmp40
    tmp43 = tmp42 * tmp37
    tmp45 = tmp44 * tmp34
    tmp46 = tmp43 - tmp45
    tmp48 = tl.full([1], 50.76142131979695, tl.float32)
    tmp49 = tmp47 * tmp48
    tmp51 = tmp50 * tmp48
    tmp52 = tmp49 + tmp51
    tmp53 = tl.full([1], 0.5, tl.float32)
    tmp54 = tmp52 * tmp53
    tmp55 = tmp54 * tmp54
    tmp56 = tmp55 * tmp54
    tmp57 = (tmp41 / tmp56)
    tmp59 = tmp57 * tmp58
    tmp60 = tmp46 + tmp59
    tmp61 = tmp60 * tmp48
    tmp62 = -tmp61
    tmp64 = tmp63 * tmp63
    tmp66 = tmp65 * tmp65
    tmp67 = tmp64 + tmp66
    tmp69 = tmp68 * tmp68
    tmp70 = tmp67 + tmp69
    tmp71 = tl.full([1], 1e-06, tl.float32)
    tmp72 = tmp70 < tmp71
    tmp74 = tl.full([1], 0.0, tl.float32)
    tmp75 = tmp73 > tmp74
    tmp76 = tmp72 & tmp75
    tmp77 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp78 = tmp70 * tmp77
    tmp79 = tl.full([1], 1.0, tl.float32)
    tmp80 = tmp78 + tmp79
    tmp81 = tmp70 * tmp70
    tmp82 = tl.full([1], 3.0, tl.float32)
    tmp83 = tmp81 * tmp82
    tmp84 = tl.full([1], 0.025, tl.float32)
    tmp85 = tmp83 * tmp84
    tmp86 = tmp80 + tmp85
    tmp87 = tl.full([1], 1.1754943508222875e-38, tl.float32)
    tmp88 = triton_helpers.maximum(tmp70, tmp87)
    tmp89 = tl.sqrt_rn(tmp88)
    tmp90 = libdevice.atan2(tmp89, tmp73)
    tmp91 = (tmp90 / tmp89)
    tmp92 = tl.where(tmp76, tmp86, tmp91)
    tmp93 = tmp62 * tmp92
    tl.store(in_out_ptr0 + (x2), tmp41, xmask)
    tl.store(in_out_ptr1 + (x2), tmp61, xmask)
    tl.store(out_ptr0 + (x2), tmp93, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/rh/crhpujflrlycumoineyjhssbnm6o72qiotosyw22odicvlsdgrhi.py
# Topologically Sorted Source Nodes: [full_default_21, full_default_26, eq_20, log, full_default_41, mul_529, stretch_8, div_312, mul_533, mul_534, div_316, mul_539, add_472, add_473, div_322, mul_549, add_477, getitem_299, getitem_300, add_193, joint_stretch_8, pow_17, div_325, mul_563, neg_114, squeeze_31, squeeze_32, unsqueeze_356, expand_199, pow_162, mul_607, mul_608, add_536, mul_609, add_537, slice_277, mul_611, add_539, squeeze_34, squeeze_35, unsqueeze_360, expand_200, mul_632, add_556, mul_633, add_557, slice_284, mul_635, mul_636, stretch_7, ge_9, logical_and_2, mul_637, where_87, mul_638], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.eq, aten.log, aten.select_backward, aten.mul, aten.div, aten.add, aten.slice, aten.pow, aten.neg, aten.squeeze, aten.unsqueeze, aten.expand, aten.ge, aten.logical_and, aten.where]
# Source node to ATen node mapping:
#   add_193 => add_289
#   add_472 => add_472
#   add_473 => add_473
#   add_477 => add_477
#   add_536 => add_536
#   add_537 => add_537
#   add_539 => add_539
#   add_556 => add_556
#   add_557 => add_557
#   div_312 => div_312
#   div_316 => div_316
#   div_322 => div_322
#   div_325 => div_325
#   eq_20 => eq_20
#   expand_199 => expand_199
#   expand_200 => expand_200
#   full_default_21 => full_default_21
#   full_default_26 => full_default_26
#   full_default_41 => full_default_41
#   ge_9 => ge_9
#   getitem_299 => slice_214
#   getitem_300 => slice_215
#   joint_stretch_8 => mul_335
#   log => log
#   logical_and_2 => logical_and_2
#   mul_529 => mul_529
#   mul_533 => mul_533
#   mul_534 => mul_534
#   mul_539 => mul_539
#   mul_549 => mul_549
#   mul_563 => mul_563
#   mul_607 => mul_607
#   mul_608 => mul_608
#   mul_609 => mul_609
#   mul_611 => mul_611
#   mul_632 => mul_632
#   mul_633 => mul_633
#   mul_635 => mul_635
#   mul_636 => mul_636
#   mul_637 => mul_637
#   mul_638 => mul_638
#   neg_114 => neg_114
#   pow_162 => pow_162
#   pow_17 => pow_121
#   slice_277 => slice_277
#   slice_284 => slice_284
#   squeeze_31 => squeeze_31
#   squeeze_32 => squeeze_32
#   squeeze_34 => squeeze_34
#   squeeze_35 => squeeze_35
#   stretch_7 => div_181
#   stretch_8 => div_206
#   unsqueeze_356 => unsqueeze_356
#   unsqueeze_360 => unsqueeze_360
#   where_87 => where_87
# Graph fragment:
#   %slice_scatter_default_25 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_25]
#   %pow_122 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_122]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %pow_118 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_118]
#   %div_215 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_215]
#   %sub_187 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_187]
#   %sub_186 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_186]
#   %add_472 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_472]
#   %add_532 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_532]
#   %mul_315 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_315]
#   %cat_113 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_113]
#   %add_537 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_537]
#   %add_552 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_552]
#   %cat_114 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_114]
#   %pow_108 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_108]
#   %add_274 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_274]
#   %primals_19 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_19]
#   %pow_104 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_104]
#   %add_496 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=add_496]
#   %primals_14 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_20 : Tensor "b8[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_19, 0), kwargs = {})
#   %log : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.log.default](args = (%primals_19,), kwargs = {})
#   %full_default_41 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=37] = call_function[target=torch.ops.aten.full.default](args = ([1, 14, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_529 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_25, %pow_122), kwargs = {})
#   %div_206 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_118, 0.019700000000000002), kwargs = {})
#   %div_312 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_529, %primals_15), kwargs = {})
#   %mul_533 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_312, %div_206), kwargs = {})
#   %mul_534 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_533, 8e-05), kwargs = {})
#   %div_316 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_534, %div_206), kwargs = {})
#   %mul_539 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_316, %div_215), kwargs = {})
#   %add_472 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_539, %sub_187), kwargs = {})
#   %add_473 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_529, %sub_186), kwargs = {})
#   %div_322 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_472, %div_206), kwargs = {})
#   %mul_549 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_322, %primals_15), kwargs = {})
#   %add_477 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_473, %mul_549), kwargs = {})
#   %slice_214 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_206, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_215 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_206, 1, 0, -1), kwargs = {})
#   %add_289 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_214, %slice_215), kwargs = {})
#   %mul_335 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_289, 0.5), kwargs = {})
#   %pow_121 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_335, 3), kwargs = {})
#   %div_325 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_496, %pow_121), kwargs = {})
#   %mul_563 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_325, %primals_14), kwargs = {})
#   %neg_114 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_563,), kwargs = {})
#   %squeeze_31 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_532, 3), kwargs = {})
#   %squeeze_32 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_31, 2), kwargs = {})
#   %unsqueeze_356 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_32, -1), kwargs = {})
#   %expand_199 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_356, [1, 14, 3]), kwargs = {})
#   %pow_162 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_315, 1.0), kwargs = {})
#   %mul_607 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_162, 2.0), kwargs = {})
#   %mul_608 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_199, %mul_607), kwargs = {})
#   %add_536 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_608, %cat_113), kwargs = {})
#   %mul_609 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_536, -4e-05), kwargs = {})
#   %slice_scatter_default_36 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_609, 1, 1, 9223372036854775807), kwargs = {})
#   %add_537 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_477, %slice_scatter_default_36), kwargs = {})
#   %slice_277 : Tensor "f32[1, 14, 2][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%neg_114, 2, 0, 2), kwargs = {})
#   %mul_611 : Tensor "f32[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_277, 0.5), kwargs = {})
#   %slice_scatter_default_39 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_41, %mul_611, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_40 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_39, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_41 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_39, 1, 0, -1), kwargs = {})
#   %add_539 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_40, %slice_scatter_default_41), kwargs = {})
#   %squeeze_34 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_552, 3), kwargs = {})
#   %squeeze_35 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_34, 2), kwargs = {})
#   %unsqueeze_360 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_35, -1), kwargs = {})
#   %expand_200 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_360, [1, 14, 3]), kwargs = {})
#   %mul_632 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_200, %mul_607), kwargs = {})
#   %add_556 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_632, %cat_114), kwargs = {})
#   %mul_633 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_556, -4e-05), kwargs = {})
#   %slice_scatter_default_43 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_633, 1, 1, 9223372036854775807), kwargs = {})
#   %add_557 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_537, %slice_scatter_default_43), kwargs = {})
#   %slice_284 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_557, 1, 1, 15), kwargs = {})
#   %slice_scatter_default_46 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_284, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_635 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_46, %add_274), kwargs = {})
#   %mul_636 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_46, %pow_108), kwargs = {})
#   %div_181 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_104, 0.019700000000000002), kwargs = {})
#   %ge_9 : Tensor "b8[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%div_181, 0), kwargs = {})
#   %logical_and_2 : Tensor "b8[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_and.default](args = (%eq_20, %ge_9), kwargs = {})
#   %mul_637 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_108, %log), kwargs = {})
#   %where_87 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_and_2, %full_default_21, %mul_637), kwargs = {})
#   %mul_638 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_635, %where_87), kwargs = {})
#   return %add_472,%add_537,%mul_636,%mul_638,%add_539
triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_unsqueeze_where_26 = async_compile.triton('triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_unsqueeze_where_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_unsqueeze_where_26', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 25, 'num_store': 4, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3720}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_unsqueeze_where_26(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 3)
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp16 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp59 = tl.load(in_ptr10 + (x2), xmask)
    tmp61 = tl.load(in_out_ptr2 + (x2), xmask)
    tmp63 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr12 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp4 = (tmp2 / tmp3)
    tmp6 = tl.full([1], 50.76142131979695, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp4 * tmp7
    tmp9 = tl.full([1], 8e-05, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = (tmp10 / tmp7)
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tmp17 = tmp2 + tmp16
    tmp18 = (tmp15 / tmp7)
    tmp19 = tmp18 * tmp3
    tmp20 = tmp17 + tmp19
    tmp21 = x1
    tmp22 = tl.full([1], 1, tl.int64)
    tmp23 = tmp21 >= tmp22
    tmp24 = tl.load(in_ptr5 + ((-1) + x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr6 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp26 = tl.full([1], 2.0, tl.float32)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 * tmp27
    tmp29 = tl.load(in_ptr7 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp30 = tmp28 + tmp29
    tmp31 = tl.full([1], -4e-05, tl.float32)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp23, tmp32, tmp33)
    tmp35 = tl.full([1], 0.0, tl.float32)
    tmp36 = tl.where(tmp23, tmp34, tmp35)
    tmp37 = tmp20 + tmp36
    tmp38 = x1
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 >= tmp39
    tmp41 = tmp40 & tmp23
    tmp42 = tl.load(in_ptr8 + ((-1) + x1), tmp41 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tl.load(in_ptr6 + ((-3) + x2), tmp41 & xmask, other=0.0)
    tmp44 = tl.full([1], 2.0, tl.float32)
    tmp45 = tmp43 * tmp44
    tmp46 = tmp42 * tmp45
    tmp47 = tl.load(in_ptr9 + ((-3) + x2), tmp41 & xmask, other=0.0)
    tmp48 = tmp46 + tmp47
    tmp49 = tl.full([1], -4e-05, tl.float32)
    tmp50 = tmp48 * tmp49
    tmp51 = tl.full(tmp50.shape, 0.0, tmp50.dtype)
    tmp52 = tl.where(tmp41, tmp50, tmp51)
    tmp53 = tl.full([1], 0.0, tl.float32)
    tmp54 = tl.where(tmp40, tmp52, tmp53)
    tmp55 = tmp37 + tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp23, tmp55, tmp56)
    tmp58 = tl.where(tmp23, tmp57, tmp35)
    tmp60 = tmp58 * tmp59
    tmp62 = tmp58 * tmp61
    tmp64 = tmp63 == tmp35
    tmp66 = tmp65 * tmp6
    tmp67 = tmp66 >= tmp35
    tmp68 = tmp64 & tmp67
    tmp69 = tl_math.log(tmp63)
    tmp70 = tmp59 * tmp69
    tmp71 = tl.where(tmp68, tmp35, tmp70)
    tmp72 = tmp62 * tmp71
    tmp73 = x0
    tmp74 = tmp73 >= tmp39
    tmp75 = tmp74 & tmp23
    tmp76 = tl.load(in_ptr13 + ((-4) + x2), tmp75 & xmask, other=0.0)
    tmp77 = tl.load(in_ptr3 + (x1), tmp75 & xmask, eviction_policy='evict_last', other=0.0)
    tmp78 = tl.full([1], 50.76142131979695, tl.float32)
    tmp79 = tmp77 * tmp78
    tmp80 = tl.load(in_ptr3 + ((-1) + x1), tmp75 & xmask, eviction_policy='evict_last', other=0.0)
    tmp81 = tmp80 * tmp78
    tmp82 = tmp79 + tmp81
    tmp83 = tl.full([1], 0.5, tl.float32)
    tmp84 = tmp82 * tmp83
    tmp85 = tmp84 * tmp84
    tmp86 = tmp85 * tmp84
    tmp87 = (tmp76 / tmp86)
    tmp88 = tl.load(in_ptr14 + ((-4) + x2), tmp75 & xmask, other=0.0)
    tmp89 = tmp87 * tmp88
    tmp90 = -tmp89
    tmp91 = tmp90 * tmp83
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp75, tmp91, tmp92)
    tmp94 = tl.where(tmp74, tmp93, tmp53)
    tmp95 = tl.full(tmp94.shape, 0.0, tmp94.dtype)
    tmp96 = tl.where(tmp23, tmp94, tmp95)
    tmp97 = tl.where(tmp23, tmp96, tmp35)
    tmp98 = tl.full([1], 14, tl.int64)
    tmp99 = tmp21 < tmp98
    tmp100 = x0
    tmp101 = tl.full([1], 1, tl.int64)
    tmp102 = tmp100 >= tmp101
    tmp103 = tmp102 & tmp99
    tmp104 = tl.load(in_ptr13 + ((-1) + x2), tmp103 & xmask, other=0.0)
    tmp105 = tl.load(in_ptr3 + (1 + x1), tmp103 & xmask, eviction_policy='evict_last', other=0.0)
    tmp106 = tl.full([1], 50.76142131979695, tl.float32)
    tmp107 = tmp105 * tmp106
    tmp108 = tl.load(in_ptr3 + (x1), tmp103 & xmask, eviction_policy='evict_last', other=0.0)
    tmp109 = tmp108 * tmp106
    tmp110 = tmp107 + tmp109
    tmp111 = tl.full([1], 0.5, tl.float32)
    tmp112 = tmp110 * tmp111
    tmp113 = tmp112 * tmp112
    tmp114 = tmp113 * tmp112
    tmp115 = (tmp104 / tmp114)
    tmp116 = tl.load(in_ptr14 + ((-1) + x2), tmp103 & xmask, other=0.0)
    tmp117 = tmp115 * tmp116
    tmp118 = -tmp117
    tmp119 = tmp118 * tmp111
    tmp120 = tl.full(tmp119.shape, 0.0, tmp119.dtype)
    tmp121 = tl.where(tmp103, tmp119, tmp120)
    tmp122 = tl.full([1], 0.0, tl.float32)
    tmp123 = tl.where(tmp102, tmp121, tmp122)
    tmp124 = tl.full(tmp123.shape, 0.0, tmp123.dtype)
    tmp125 = tl.where(tmp99, tmp123, tmp124)
    tmp126 = tl.where(tmp99, tmp125, tmp35)
    tmp127 = tmp97 + tmp126
    tl.store(in_out_ptr0 + (x2), tmp15, xmask)
    tl.store(out_ptr0 + (x2), tmp60, xmask)
    tl.store(in_out_ptr2 + (x2), tmp72, xmask)
    tl.store(out_ptr1 + (x2), tmp127, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/5s/c5sbsd23rbxovm2utetb5cvi7bse7mzszxtnlt35rzuw546pczkm.py
# Topologically Sorted Source Nodes: [full_default_21, eq_20, log, full_default_34, mul_528, mul_529, getitem_292, getitem_293, edges_8, stretch_8, ge_5, logical_and_1, mul_530, where_71, mul_531, sum_78, div_312, mul_532, mul_533, sum_79, add_462, mul_534, neg_108, mul_537, div_316, sum_80, add_463, mul_538, sum_81, div_318, neg_109, mul_544, mul_545, div_321, neg_111, mul_548, sum_82, add_476, add_498, add_499, div_334, neg_120, mul_582, sum_85, add_512, view_297, squeeze_29, add_513, mul_584, matmul_67, tangent_8, mul_586, sum_86, add_515, truediv_207, view_300, squeeze_30, div_337, neg_122, mul_588, sum_87, add_519, div_339, add_520], Original ATen: [aten.scalar_tensor, aten.eq, aten.log, aten.slice_backward, aten.mul, aten.slice, aten.sub, aten.div, aten.ge, aten.logical_and, aten.where, aten.sum, aten.add, aten.neg, aten.view, aten.squeeze]
# Source node to ATen node mapping:
#   add_462 => add_462
#   add_463 => add_463
#   add_476 => add_476
#   add_498 => add_498
#   add_499 => add_499
#   add_512 => add_512
#   add_513 => add_513
#   add_515 => add_515
#   add_519 => add_519
#   add_520 => add_520
#   div_312 => div_312
#   div_316 => div_316
#   div_318 => div_318
#   div_321 => div_321
#   div_334 => div_334
#   div_337 => div_337
#   div_339 => div_339
#   edges_8 => sub_148
#   eq_20 => eq_20
#   full_default_21 => full_default_21
#   full_default_34 => full_default_34
#   ge_5 => ge_5
#   getitem_292 => slice_210
#   getitem_293 => slice_211
#   log => log
#   logical_and_1 => logical_and_1
#   matmul_67 => view_220
#   mul_528 => mul_528
#   mul_529 => mul_529
#   mul_530 => mul_530
#   mul_531 => mul_531
#   mul_532 => mul_532
#   mul_533 => mul_533
#   mul_534 => mul_534
#   mul_537 => mul_537
#   mul_538 => mul_538
#   mul_544 => mul_544
#   mul_545 => mul_545
#   mul_548 => mul_548
#   mul_582 => mul_582
#   mul_584 => mul_584
#   mul_586 => mul_586
#   mul_588 => mul_588
#   neg_108 => neg_108
#   neg_109 => neg_109
#   neg_111 => neg_111
#   neg_120 => neg_120
#   neg_122 => neg_122
#   squeeze_29 => squeeze_29
#   squeeze_30 => squeeze_30
#   stretch_8 => div_206
#   sum_78 => sum_78
#   sum_79 => sum_79
#   sum_80 => sum_80
#   sum_81 => sum_81
#   sum_82 => sum_82
#   sum_85 => sum_85
#   sum_86 => sum_86
#   sum_87 => sum_87
#   tangent_8 => squeeze_16
#   truediv_207 => div_207
#   view_297 => view_297
#   view_300 => view_300
#   where_71 => where_71
# Graph fragment:
#   %slice_scatter_default_25 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_25]
#   %pow_122 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_122]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %mul_351 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_351]
#   %add_309 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_309]
#   %primals_19 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_19]
#   %pow_118 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_118]
#   %div_315 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_315]
#   %div_214 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_214]
#   %sum_78 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_78]
#   %sum_79 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_79]
#   %sum_80 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_80]
#   %add_472 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_472]
#   %add_476 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_476]
#   %mul_564 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=mul_564]
#   %add_511 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_511]
#   %div_208 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_208]
#   %sub_188 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_188]
#   %bmm_88 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_88]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %bmm_58 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_58]
#   %bmm_89 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_89]
#   %cat_91 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_91]
#   %sum_81 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_81]
#   %div_215 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_215]
#   %mul_345 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_345]
#   %sum_87 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_87]
#   %add_512 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_512]
#   %sum_86 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_86]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_20 : Tensor "b8[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_19, 0), kwargs = {})
#   %log : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.log.default](args = (%primals_19,), kwargs = {})
#   %full_default_34 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 1], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_528 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_25, %add_309), kwargs = {})
#   %mul_529 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_25, %pow_122), kwargs = {})
#   %slice_210 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_91, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_211 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_91, 1, 0, -1), kwargs = {})
#   %sub_148 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_210, %slice_211), kwargs = {})
#   %div_206 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_118, 0.019700000000000002), kwargs = {})
#   %ge_5 : Tensor "b8[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%div_206, 0), kwargs = {})
#   %logical_and_1 : Tensor "b8[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_and.default](args = (%eq_20, %ge_5), kwargs = {})
#   %mul_530 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_122, %log), kwargs = {})
#   %where_71 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_and_1, %full_default_21, %mul_530), kwargs = {})
#   %mul_531 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_528, %where_71), kwargs = {})
#   %sum_78 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_531, [2], True), kwargs = {})
#   %div_312 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_529, %primals_15), kwargs = {})
#   %mul_532 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_312, %mul_351), kwargs = {})
#   %mul_533 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_312, %div_206), kwargs = {})
#   %sum_79 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_532, [2], True), kwargs = {})
#   %add_462 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_78, %sum_79), kwargs = {})
#   %mul_534 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_533, 8e-05), kwargs = {})
#   %neg_108 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%mul_534,), kwargs = {})
#   %mul_537 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_108, %div_315), kwargs = {})
#   %div_316 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_534, %div_206), kwargs = {})
#   %sum_80 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_537, [2], True), kwargs = {})
#   %add_463 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_462, %sum_80), kwargs = {})
#   %mul_538 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_316, %div_214), kwargs = {})
#   %sum_81 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_538, [2], True), kwargs = {})
#   %div_318 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_215, %mul_345), kwargs = {})
#   %neg_109 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_81,), kwargs = {})
#   %mul_544 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_109, %div_318), kwargs = {})
#   %mul_545 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_544, 0.019700000000000002), kwargs = {})
#   %div_321 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_214, %div_206), kwargs = {})
#   %neg_111 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_472,), kwargs = {})
#   %mul_548 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_111, %div_321), kwargs = {})
#   %sum_82 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_548, [2], True), kwargs = {})
#   %add_476 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_463, %sum_82), kwargs = {})
#   %slice_scatter_default_29 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_34, %mul_564, 1, 0, -1), kwargs = {})
#   %add_498 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_476, %slice_scatter_default_29), kwargs = {})
#   %slice_scatter_default_30 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_34, %mul_564, 1, 1, 9223372036854775807), kwargs = {})
#   %add_499 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_498, %slice_scatter_default_30), kwargs = {})
#   %div_334 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_208, %div_206), kwargs = {})
#   %neg_120 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_511,), kwargs = {})
#   %mul_582 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_120, %div_334), kwargs = {})
#   %sum_85 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_582, [2], True), kwargs = {})
#   %add_512 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_499, %sum_85), kwargs = {})
#   %view_297 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_88, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_29 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_297, -1), kwargs = {})
#   %add_513 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_188, %squeeze_29), kwargs = {})
#   %mul_584 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_513, %primals_13), kwargs = {})
#   %view_220 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_58, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_16 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_220, -1), kwargs = {})
#   %mul_586 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_584, %squeeze_16), kwargs = {})
#   %sum_86 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_586, [2], True), kwargs = {})
#   %add_515 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_512, %sum_86), kwargs = {})
#   %div_207 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_148, %pow_118), kwargs = {})
#   %view_300 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_89, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_30 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_300, -1), kwargs = {})
#   %div_337 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_207, %pow_118), kwargs = {})
#   %neg_122 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%squeeze_30,), kwargs = {})
#   %mul_588 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_122, %div_337), kwargs = {})
#   %sum_87 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_588, [2], True), kwargs = {})
#   %add_519 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_545, %sum_87), kwargs = {})
#   %div_339 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_515, 0.019700000000000002), kwargs = {})
#   %add_520 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_519, %div_339), kwargs = {})
#   return %sum_79,%sum_78,%sum_80,%sum_81,%add_476,%add_512,%sum_86,%sum_87,%add_520
triton_poi_fused_add_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_27 = async_compile.triton('triton_poi_fused_add_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'in_ptr15': '*fp32', 'in_ptr16': '*fp32', 'in_ptr17': '*fp32', 'in_ptr18': '*fp32', 'in_ptr19': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_27', 'mutated_arg_names': ['in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 59, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 532}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_27(in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (0))
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
    tmp6 = tl.load(in_ptr3 + (3*x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr2 + (1))
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK])
    tmp14 = tl.load(in_ptr3 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr2 + (2))
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK])
    tmp23 = tl.load(in_ptr3 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr4 + (3*x0), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr5 + (0))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp32 = tl.load(in_ptr6 + (x0), xmask)
    tmp41 = tl.load(in_ptr4 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (1))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp52 = tl.load(in_ptr4 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr5 + (2))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp67 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp72 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp78 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr8 + (3*x0), xmask, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr8 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp89 = tl.load(in_ptr8 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp94 = tl.load(in_ptr9 + (3*x0), xmask, eviction_policy='evict_last')
    tmp98 = tl.load(in_ptr9 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp103 = tl.load(in_ptr9 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp120 = tl.load(in_ptr11 + (3*x0), xmask, eviction_policy='evict_last')
    tmp122 = tl.load(in_ptr12 + (3*x0), xmask, eviction_policy='evict_last')
    tmp125 = tl.load(in_ptr11 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp127 = tl.load(in_ptr12 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp131 = tl.load(in_ptr11 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp133 = tl.load(in_ptr12 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp138 = tl.load(in_ptr13 + (3*x0), xmask, eviction_policy='evict_last')
    tmp139 = tl.load(in_ptr14 + (3*x0), xmask, eviction_policy='evict_last')
    tmp141 = tl.load(in_ptr15 + (0))
    tmp142 = tl.broadcast_to(tmp141, [XBLOCK])
    tmp144 = tl.load(in_ptr16 + (3*x0), xmask, eviction_policy='evict_last')
    tmp146 = tl.load(in_ptr13 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp147 = tl.load(in_ptr14 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp149 = tl.load(in_ptr15 + (1))
    tmp150 = tl.broadcast_to(tmp149, [XBLOCK])
    tmp152 = tl.load(in_ptr16 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp155 = tl.load(in_ptr13 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp156 = tl.load(in_ptr14 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp158 = tl.load(in_ptr15 + (2))
    tmp159 = tl.broadcast_to(tmp158, [XBLOCK])
    tmp161 = tl.load(in_ptr16 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp164 = tl.load(in_ptr17 + (3*x0), xmask, eviction_policy='evict_last')
    tmp166 = tl.load(in_ptr18 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp167 = tl.load(in_ptr18 + (3*x0), xmask, eviction_policy='evict_last')
    tmp172 = tl.load(in_ptr17 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp174 = tl.load(in_ptr18 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp175 = tl.load(in_ptr18 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp181 = tl.load(in_ptr17 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp183 = tl.load(in_ptr18 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp184 = tl.load(in_ptr18 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp191 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp192 = tl.load(in_ptr19 + (x0), xmask)
    tmp2 = tmp0 * tmp1
    tmp5 = (tmp2 / tmp4)
    tmp7 = tmp5 * tmp6
    tmp10 = tmp8 * tmp9
    tmp13 = (tmp10 / tmp12)
    tmp15 = tmp13 * tmp14
    tmp16 = tmp7 + tmp15
    tmp19 = tmp17 * tmp18
    tmp22 = (tmp19 / tmp21)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp16 + tmp24
    tmp27 = tmp0 * tmp26
    tmp30 = tl.full([1], 0.0, tl.float32)
    tmp31 = tmp29 == tmp30
    tmp33 = tl.full([1], 50.76142131979695, tl.float32)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 >= tmp30
    tmp36 = tmp31 & tmp35
    tmp37 = tl_math.log(tmp29)
    tmp38 = tmp1 * tmp37
    tmp39 = tl.where(tmp36, tmp30, tmp38)
    tmp40 = tmp27 * tmp39
    tmp42 = tmp8 * tmp41
    tmp45 = tmp44 == tmp30
    tmp46 = tmp45 & tmp35
    tmp47 = tl_math.log(tmp44)
    tmp48 = tmp9 * tmp47
    tmp49 = tl.where(tmp46, tmp30, tmp48)
    tmp50 = tmp42 * tmp49
    tmp51 = tmp40 + tmp50
    tmp53 = tmp17 * tmp52
    tmp56 = tmp55 == tmp30
    tmp57 = tmp56 & tmp35
    tmp58 = tl_math.log(tmp55)
    tmp59 = tmp18 * tmp58
    tmp60 = tl.where(tmp57, tmp30, tmp59)
    tmp61 = tmp53 * tmp60
    tmp62 = tmp51 + tmp61
    tmp63 = tmp5 * tmp34
    tmp64 = tl.full([1], 8e-05, tl.float32)
    tmp65 = tmp63 * tmp64
    tmp66 = -tmp65
    tmp68 = tmp66 * tmp67
    tmp69 = tmp13 * tmp34
    tmp70 = tmp69 * tmp64
    tmp71 = -tmp70
    tmp73 = tmp71 * tmp72
    tmp74 = tmp68 + tmp73
    tmp75 = tmp22 * tmp34
    tmp76 = tmp75 * tmp64
    tmp77 = -tmp76
    tmp79 = tmp77 * tmp78
    tmp80 = tmp74 + tmp79
    tmp81 = (tmp65 / tmp34)
    tmp83 = tmp81 * tmp82
    tmp84 = (tmp70 / tmp34)
    tmp86 = tmp84 * tmp85
    tmp87 = tmp83 + tmp86
    tmp88 = (tmp76 / tmp34)
    tmp90 = tmp88 * tmp89
    tmp91 = tmp87 + tmp90
    tmp92 = tmp62 + tmp25
    tmp93 = tmp92 + tmp80
    tmp95 = -tmp94
    tmp96 = (tmp82 / tmp34)
    tmp97 = tmp95 * tmp96
    tmp99 = -tmp98
    tmp100 = (tmp85 / tmp34)
    tmp101 = tmp99 * tmp100
    tmp102 = tmp97 + tmp101
    tmp104 = -tmp103
    tmp105 = (tmp89 / tmp34)
    tmp106 = tmp104 * tmp105
    tmp107 = tmp102 + tmp106
    tmp108 = tmp93 + tmp107
    tmp109 = x0
    tmp110 = tl.full([1], 14, tl.int64)
    tmp111 = tmp109 < tmp110
    tmp112 = tl.load(in_ptr10 + (x0), tmp111 & xmask, other=0.0)
    tmp113 = tl.where(tmp111, tmp112, tmp30)
    tmp114 = tmp108 + tmp113
    tmp115 = tl.full([1], 1, tl.int64)
    tmp116 = tmp109 >= tmp115
    tmp117 = tl.load(in_ptr10 + ((-1) + x0), tmp116 & xmask, other=0.0)
    tmp118 = tl.where(tmp116, tmp117, tmp30)
    tmp119 = tmp114 + tmp118
    tmp121 = -tmp120
    tmp123 = (tmp122 / tmp34)
    tmp124 = tmp121 * tmp123
    tmp126 = -tmp125
    tmp128 = (tmp127 / tmp34)
    tmp129 = tmp126 * tmp128
    tmp130 = tmp124 + tmp129
    tmp132 = -tmp131
    tmp134 = (tmp133 / tmp34)
    tmp135 = tmp132 * tmp134
    tmp136 = tmp130 + tmp135
    tmp137 = tmp119 + tmp136
    tmp140 = tmp138 + tmp139
    tmp143 = tmp140 * tmp142
    tmp145 = tmp143 * tmp144
    tmp148 = tmp146 + tmp147
    tmp151 = tmp148 * tmp150
    tmp153 = tmp151 * tmp152
    tmp154 = tmp145 + tmp153
    tmp157 = tmp155 + tmp156
    tmp160 = tmp157 * tmp159
    tmp162 = tmp160 * tmp161
    tmp163 = tmp154 + tmp162
    tmp165 = -tmp164
    tmp168 = tmp166 - tmp167
    tmp169 = (tmp168 / tmp32)
    tmp170 = (tmp169 / tmp32)
    tmp171 = tmp165 * tmp170
    tmp173 = -tmp172
    tmp176 = tmp174 - tmp175
    tmp177 = (tmp176 / tmp32)
    tmp178 = (tmp177 / tmp32)
    tmp179 = tmp173 * tmp178
    tmp180 = tmp171 + tmp179
    tmp182 = -tmp181
    tmp185 = tmp183 - tmp184
    tmp186 = (tmp185 / tmp32)
    tmp187 = (tmp186 / tmp32)
    tmp188 = tmp182 * tmp187
    tmp189 = tmp180 + tmp188
    tmp190 = -tmp91
    tmp193 = (tmp191 / tmp192)
    tmp194 = tmp190 * tmp193
    tmp195 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp196 = tmp194 * tmp195
    tmp197 = tmp196 + tmp189
    tmp198 = tmp137 + tmp163
    tmp199 = tmp198 * tmp33
    tmp200 = tmp197 + tmp199
    tl.store(out_ptr2 + (x0), tmp91, xmask)
    tl.store(in_out_ptr1 + (x0), tmp200, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/nd/cndbxelpyb2kxyz7tluhuehinnafj7rwh2r3vfbpiqvcgnfoss2m.py
# Topologically Sorted Source Nodes: [full_default_27, getitem_292, getitem_293, edges_8, mul_535, div_319, expand_196, mul_546, neg_110, add_474, add_475], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.mul, aten.div, aten.expand, aten.neg, aten.add]
# Source node to ATen node mapping:
#   add_474 => add_474
#   add_475 => add_475
#   div_319 => div_319
#   edges_8 => sub_148
#   expand_196 => expand_196
#   full_default_27 => full_default_27
#   getitem_292 => slice_210
#   getitem_293 => slice_211
#   mul_535 => mul_535
#   mul_546 => mul_546
#   neg_110 => neg_110
# Graph fragment:
#   %slice_scatter_default_26 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_26]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %sum_81 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_81]
#   %mul_345 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_345]
#   %cat_91 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_91]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_210 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_91, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_211 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_91, 1, 0, -1), kwargs = {})
#   %sub_148 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_210, %slice_211), kwargs = {})
#   %mul_535 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_26, %primals_18), kwargs = {})
#   %div_319 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_81, %mul_345), kwargs = {})
#   %expand_196 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_319, [1, 15, 3]), kwargs = {})
#   %mul_546 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_196, %sub_148), kwargs = {})
#   %neg_110 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_546,), kwargs = {})
#   %slice_scatter_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_110, 1, 0, -1), kwargs = {})
#   %add_474 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_535, %slice_scatter_default_27), kwargs = {})
#   %slice_scatter_default_28 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_546, 1, 1, 9223372036854775807), kwargs = {})
#   %add_475 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_474, %slice_scatter_default_28), kwargs = {})
#   return %add_475
triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_28 = async_compile.triton('triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_28', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_28(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp3 = tmp0 * tmp2
    tmp4 = x1
    tmp5 = tl.full([1], 15, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr1 + (x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr2 + (x1), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tl.load(in_ptr3 + (3 + x2), tmp6 & xmask, other=0.0)
    tmp11 = tl.load(in_ptr3 + (x2), tmp6 & xmask, other=0.0)
    tmp12 = tmp10 - tmp11
    tmp13 = tmp9 * tmp12
    tmp14 = -tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp6, tmp14, tmp15)
    tmp17 = tl.full([1], 0.0, tl.float32)
    tmp18 = tl.where(tmp6, tmp16, tmp17)
    tmp19 = tmp3 + tmp18
    tmp20 = tl.full([1], 1, tl.int64)
    tmp21 = tmp4 >= tmp20
    tmp22 = tl.load(in_ptr1 + ((-1) + x1), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tl.load(in_ptr2 + ((-1) + x1), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = (tmp22 / tmp23)
    tmp25 = tl.load(in_ptr3 + (x2), tmp21 & xmask, other=0.0)
    tmp26 = tl.load(in_ptr3 + ((-3) + x2), tmp21 & xmask, other=0.0)
    tmp27 = tmp25 - tmp26
    tmp28 = tmp24 * tmp27
    tmp29 = tl.full(tmp28.shape, 0.0, tmp28.dtype)
    tmp30 = tl.where(tmp21, tmp28, tmp29)
    tmp31 = tl.where(tmp21, tmp30, tmp17)
    tmp32 = tmp19 + tmp31
    tl.store(in_out_ptr0 + (x2), tmp32, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/uc/cucojqyw6fjsod5hank7riszx6jpw55bgshqkpqgngpth2cxz5p5.py
# Topologically Sorted Source Nodes: [full_default_21, getitem_292, getitem_293, edges_8, div_318, neg_109, mul_544, div_319, mul_545, expand_196, mul_547, add_515, truediv_207, view_300, squeeze_30, div_338, add_518, add_519, div_339, add_520, eq_25, where_76, mul_589, add_521], Original ATen: [aten.scalar_tensor, aten.slice, aten.sub, aten.div, aten.neg, aten.mul, aten.expand, aten.add, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
# Source node to ATen node mapping:
#   add_515 => add_515
#   add_518 => add_518
#   add_519 => add_519
#   add_520 => add_520
#   add_521 => add_521
#   div_318 => div_318
#   div_319 => div_319
#   div_338 => div_338
#   div_339 => div_339
#   edges_8 => sub_148
#   eq_25 => eq_25
#   expand_196 => expand_196
#   full_default_21 => full_default_21
#   getitem_292 => slice_210
#   getitem_293 => slice_211
#   mul_544 => mul_544
#   mul_545 => mul_545
#   mul_547 => mul_547
#   mul_589 => mul_589
#   neg_109 => neg_109
#   squeeze_30 => squeeze_30
#   truediv_207 => div_207
#   view_300 => view_300
#   where_76 => where_76
# Graph fragment:
#   %sum_81 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_81]
#   %mul_345 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_345]
#   %sub_158 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_158]
#   %bmm_89 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_89]
#   %pow_118 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_118]
#   %add_520 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_520]
#   %cat_91 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_91]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_210 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_91, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_211 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_91, 1, 0, -1), kwargs = {})
#   %sub_148 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_210, %slice_211), kwargs = {})
#   %div_318 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_215, %mul_345), kwargs = {})
#   %neg_109 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_81,), kwargs = {})
#   %mul_544 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_109, %div_318), kwargs = {})
#   %div_319 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_81, %mul_345), kwargs = {})
#   %mul_545 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_544, 0.019700000000000002), kwargs = {})
#   %expand_196 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_319, [1, 15, 3]), kwargs = {})
#   %mul_547 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_196, %sub_158), kwargs = {})
#   %add_515 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_512, %sum_86), kwargs = {})
#   %div_207 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_148, %pow_118), kwargs = {})
#   %view_300 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_89, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_30 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_300, -1), kwargs = {})
#   %div_338 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_30, %pow_118), kwargs = {})
#   %add_518 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_547, %div_338), kwargs = {})
#   %add_519 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_545, %sum_87), kwargs = {})
#   %div_339 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_515, 0.019700000000000002), kwargs = {})
#   %add_520 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_519, %div_339), kwargs = {})
#   %eq_25 : Tensor "b8[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%pow_118, 0), kwargs = {})
#   %where_76 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_25, %full_default_21, %div_207), kwargs = {})
#   %mul_589 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_520, %where_76), kwargs = {})
#   %add_521 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_518, %mul_589), kwargs = {})
#   return %add_521
triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_squeeze_sub_view_29 = async_compile.triton('triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_squeeze_sub_view_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_squeeze_sub_view_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1080}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_squeeze_sub_view_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp6 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (3 + x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp7 = (tmp5 / tmp6)
    tmp8 = tmp4 + tmp7
    tmp10 = tl.full([1], 0.0, tl.float32)
    tmp11 = tmp6 == tmp10
    tmp14 = tmp12 - tmp13
    tmp15 = (tmp14 / tmp6)
    tmp16 = tl.where(tmp11, tmp10, tmp15)
    tmp17 = tmp9 * tmp16
    tmp18 = tmp8 + tmp17
    tl.store(in_out_ptr0 + (x2), tmp18, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/hj/chjpfyivurnjsob4levnbgjkxdtbawyyutk6vw3ccvultmprxwj6.py
# Topologically Sorted Source Nodes: [slice_254, full_default_27, neg_92, add_426, add_427, slice_262, slice_268, neg_123, add_522, add_523], Original ATen: [aten.slice, aten.slice_backward, aten.neg, aten.add]
# Source node to ATen node mapping:
#   add_426 => add_426
#   add_427 => add_427
#   add_522 => add_522
#   add_523 => add_523
#   full_default_27 => full_default_27
#   neg_123 => neg_123
#   neg_92 => neg_92
#   slice_254 => slice_254
#   slice_262 => slice_262
#   slice_268 => slice_268
# Graph fragment:
#   %tangents_1 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=tangents_1]
#   %add_425 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_425]
#   %add_521 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_521]
#   %slice_254 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%tangents_1, 1, 1, 16), kwargs = {})
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_scatter_default_3 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_254, 1, 1, 9223372036854775807), kwargs = {})
#   %neg_92 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_425,), kwargs = {})
#   %slice_scatter_default_12 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_92, 1, 0, -1), kwargs = {})
#   %add_426 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_3, %slice_scatter_default_12), kwargs = {})
#   %slice_scatter_default_13 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_425, 1, 1, 9223372036854775807), kwargs = {})
#   %add_427 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_426, %slice_scatter_default_13), kwargs = {})
#   %slice_262 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_427, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_17 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_262, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_268 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_17, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_24 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_268, 1, 1, 9223372036854775807), kwargs = {})
#   %neg_123 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_521,), kwargs = {})
#   %slice_scatter_default_33 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_123, 1, 0, -1), kwargs = {})
#   %add_522 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_24, %slice_scatter_default_33), kwargs = {})
#   %slice_scatter_default_34 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_521, 1, 1, 9223372036854775807), kwargs = {})
#   %add_523 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_522, %slice_scatter_default_34), kwargs = {})
#   return %add_523
triton_poi_fused_add_neg_slice_slice_backward_30 = async_compile.triton('triton_poi_fused_add_neg_slice_slice_backward_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_neg_slice_slice_backward_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1296}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_neg_slice_slice_backward_30(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = x1
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp9 & tmp6
    tmp11 = tl.load(in_ptr0 + (x2), tmp10 & xmask, other=0.0)
    tmp12 = tl.full([1], 0.0, tl.float32)
    tmp13 = tl.where(tmp9, tmp11, tmp12)
    tmp14 = tl.full([1], 15, tl.int64)
    tmp15 = tmp7 < tmp14
    tmp16 = tmp15 & tmp6
    tmp17 = tl.load(in_ptr1 + (x2), tmp16 & xmask, other=0.0)
    tmp18 = -tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp16, tmp18, tmp19)
    tmp21 = tl.where(tmp15, tmp20, tmp12)
    tmp22 = tmp13 + tmp21
    tmp23 = tl.load(in_ptr1 + ((-3) + x2), tmp10 & xmask, other=0.0)
    tmp24 = tl.where(tmp9, tmp23, tmp12)
    tmp25 = tmp22 + tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp6, tmp25, tmp26)
    tmp28 = tl.full([1], 0.0, tl.float32)
    tmp29 = tl.where(tmp5, tmp27, tmp28)
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp2, tmp29, tmp30)
    tmp32 = tl.full([1], 0.0, tl.float32)
    tmp33 = tl.where(tmp2, tmp31, tmp32)
    tmp34 = tl.full([1], 15, tl.int64)
    tmp35 = tmp0 < tmp34
    tmp36 = tl.load(in_ptr2 + (x2), tmp35 & xmask, other=0.0)
    tmp37 = -tmp36
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp35, tmp37, tmp38)
    tmp40 = tl.where(tmp35, tmp39, tmp32)
    tmp41 = tmp33 + tmp40
    tmp42 = tl.load(in_ptr2 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp43 = tl.where(tmp2, tmp42, tmp32)
    tmp44 = tmp41 + tmp43
    tl.store(out_ptr0 + (x2), tmp44, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/4m/c4m24ayus2ro6rjqulnbj3d3ngmqhte5o6zbdhancwogsqk4wia7.py
# Topologically Sorted Source Nodes: [full_default_26, view_297, squeeze_29, add_513, mul_584, neg_121, select_117, add_540, view_309, sum_90], Original ATen: [aten.slice_backward, aten.view, aten.squeeze, aten.add, aten.mul, aten.neg, aten.select, aten.sum]
# Source node to ATen node mapping:
#   add_513 => add_513
#   add_540 => add_540
#   full_default_26 => full_default_26
#   mul_584 => mul_584
#   neg_121 => neg_121
#   select_117 => select_117
#   squeeze_29 => squeeze_29
#   sum_90 => sum_90
#   view_297 => view_297
#   view_309 => view_309
# Graph fragment:
#   %add_539 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_539]
#   %sub_188 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_188]
#   %bmm_88 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_88]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %view_297 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_88, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_29 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_297, -1), kwargs = {})
#   %add_513 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_188, %squeeze_29), kwargs = {})
#   %mul_584 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_513, %primals_13), kwargs = {})
#   %neg_121 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_584,), kwargs = {})
#   %select_117 : Tensor "f32[1, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%neg_121, -1, 2), kwargs = {})
#   %select_scatter_default_13 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_26, %select_117, 2, 0), kwargs = {})
#   %add_540 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_539, %select_scatter_default_13), kwargs = {})
#   %view_309 : Tensor "f32[1, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_540, [1, 3, 5, 3]), kwargs = {})
#   %sum_90 : Tensor "f32[1, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_309, [2], True), kwargs = {})
#   return %sum_90
triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_31 = async_compile.triton('triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 252}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_31(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 15*x1), xmask)
    tmp4 = tl.load(in_ptr1 + (2 + 15*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (2 + 15*x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (2))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp14 = tl.load(in_ptr0 + (3 + x0 + 15*x1), xmask)
    tmp15 = tl.load(in_ptr1 + (5 + 15*x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr2 + (5 + 15*x1), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr0 + (6 + x0 + 15*x1), xmask)
    tmp24 = tl.load(in_ptr1 + (8 + 15*x1), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr2 + (8 + 15*x1), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr0 + (9 + x0 + 15*x1), xmask)
    tmp33 = tl.load(in_ptr1 + (11 + 15*x1), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr2 + (11 + 15*x1), xmask, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr0 + (12 + x0 + 15*x1), xmask)
    tmp42 = tl.load(in_ptr1 + (14 + 15*x1), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr2 + (14 + 15*x1), xmask, eviction_policy='evict_last')
    tmp1 = x0
    tmp2 = tl.full([1], 0, tl.int32)
    tmp3 = tmp1 == tmp2
    tmp6 = tmp4 + tmp5
    tmp9 = tmp6 * tmp8
    tmp10 = -tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.where(tmp3, tmp10, tmp11)
    tmp13 = tmp0 + tmp12
    tmp17 = tmp15 + tmp16
    tmp18 = tmp17 * tmp8
    tmp19 = -tmp18
    tmp20 = tl.where(tmp3, tmp19, tmp11)
    tmp21 = tmp14 + tmp20
    tmp22 = tmp13 + tmp21
    tmp26 = tmp24 + tmp25
    tmp27 = tmp26 * tmp8
    tmp28 = -tmp27
    tmp29 = tl.where(tmp3, tmp28, tmp11)
    tmp30 = tmp23 + tmp29
    tmp31 = tmp22 + tmp30
    tmp35 = tmp33 + tmp34
    tmp36 = tmp35 * tmp8
    tmp37 = -tmp36
    tmp38 = tl.where(tmp3, tmp37, tmp11)
    tmp39 = tmp32 + tmp38
    tmp40 = tmp31 + tmp39
    tmp44 = tmp42 + tmp43
    tmp45 = tmp44 * tmp8
    tmp46 = -tmp45
    tmp47 = tl.where(tmp3, tmp46, tmp11)
    tmp48 = tmp41 + tmp47
    tmp49 = tmp40 + tmp48
    tl.store(out_ptr0 + (x2), tmp49, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/62/c62hbmhmekaace73vx66mr5tnqwu5yy54p7w7ftopl2jvmumt3qa.py
# Topologically Sorted Source Nodes: [full_default_27, slice_276, mul_610, add_538, slice_282, mul_634, add_558, slice_286, stretch_7, mul_642, mul_643, div_364, neg_150, constant_pad_nd_76, constant_pad_nd_77, add_608, div_386], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.div, aten.neg, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   add_538 => add_538
#   add_558 => add_558
#   add_608 => add_608
#   constant_pad_nd_76 => constant_pad_nd_76
#   constant_pad_nd_77 => constant_pad_nd_77
#   div_364 => div_364
#   div_386 => div_386
#   full_default_27 => full_default_27
#   mul_610 => mul_610
#   mul_634 => mul_634
#   mul_642 => mul_642
#   mul_643 => mul_643
#   neg_150 => neg_150
#   slice_276 => slice_276
#   slice_282 => slice_282
#   slice_286 => slice_286
#   stretch_7 => div_181
# Graph fragment:
#   %add_475 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_475]
#   %add_523 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_523]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_16 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %add_608 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_608]
#   %pow_104 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_104]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_276 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_523, 1, 1, 16), kwargs = {})
#   %mul_610 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_276, 4e-05), kwargs = {})
#   %slice_scatter_default_37 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_610, 1, 1, 9223372036854775807), kwargs = {})
#   %add_538 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_475, %slice_scatter_default_37), kwargs = {})
#   %slice_scatter_default_38 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_276, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_282 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_38, 1, 1, 16), kwargs = {})
#   %mul_634 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_282, 4e-05), kwargs = {})
#   %slice_scatter_default_44 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_634, 1, 1, 9223372036854775807), kwargs = {})
#   %add_558 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_538, %slice_scatter_default_44), kwargs = {})
#   %slice_286 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_558, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_47 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_286, 1, 1, 9223372036854775807), kwargs = {})
#   %div_181 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_104, 0.019700000000000002), kwargs = {})
#   %mul_642 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_47, %primals_18), kwargs = {})
#   %mul_643 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_642, 8e-05), kwargs = {})
#   %div_364 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_643, %primals_16), kwargs = {})
#   %neg_150 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_364,), kwargs = {})
#   %constant_pad_nd_76 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_150, [0, 0, -1, 0]), kwargs = {})
#   %constant_pad_nd_77 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_364, [0, 0, 0, -1]), kwargs = {})
#   %add_608 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_76, %constant_pad_nd_77), kwargs = {})
#   %div_386 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_608, %div_181), kwargs = {})
#   return %add_608,%div_386
triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_32 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_32(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp94 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = 1 + x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (3 + x2), tmp6 & xmask, other=0.0)
    tmp8 = 1 + x1
    tmp9 = tl.full([1], 1, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = tmp10 & tmp6
    tmp12 = tl.load(in_ptr1 + (3 + x2), tmp11 & xmask, other=0.0)
    tmp13 = tl.full([1], 4e-05, tl.float32)
    tmp14 = tmp12 * tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp11, tmp14, tmp15)
    tmp17 = tl.full([1], 0.0, tl.float32)
    tmp18 = tl.where(tmp10, tmp16, tmp17)
    tmp19 = tmp7 + tmp18
    tmp20 = 1 + x1
    tmp21 = tl.full([1], 1, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tmp22 & tmp11
    tmp24 = tl.load(in_ptr1 + (3 + x2), tmp23 & xmask, other=0.0)
    tmp25 = tl.full([1], 0.0, tl.float32)
    tmp26 = tl.where(tmp22, tmp24, tmp25)
    tmp27 = tmp26 * tmp13
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp11, tmp27, tmp28)
    tmp30 = tl.where(tmp10, tmp29, tmp17)
    tmp31 = tmp19 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tl.full([1], 0.0, tl.float32)
    tmp35 = tl.where(tmp5, tmp33, tmp34)
    tmp36 = tl.load(in_ptr2 + (0))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp38 = tl.where(tmp2, tmp37, 0.0)
    tmp39 = tmp35 * tmp38
    tmp40 = tl.full([1], 8e-05, tl.float32)
    tmp41 = tmp39 * tmp40
    tmp42 = tl.load(in_ptr3 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = (tmp41 / tmp42)
    tmp44 = -tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp2, tmp44, tmp45)
    tmp47 = x1
    tmp48 = tl.full([1], 16, tl.int64)
    tmp49 = tmp47 < tmp48
    tmp50 = x1
    tmp51 = tl.full([1], 1, tl.int64)
    tmp52 = tmp50 >= tmp51
    tmp53 = tmp52 & tmp49
    tmp54 = tl.load(in_ptr0 + (x2), tmp53 & xmask, other=0.0)
    tmp55 = x1
    tmp56 = tl.full([1], 1, tl.int64)
    tmp57 = tmp55 >= tmp56
    tmp58 = tmp57 & tmp53
    tmp59 = tl.load(in_ptr1 + (x2), tmp58 & xmask, other=0.0)
    tmp60 = tl.full([1], 4e-05, tl.float32)
    tmp61 = tmp59 * tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp58, tmp61, tmp62)
    tmp64 = tl.full([1], 0.0, tl.float32)
    tmp65 = tl.where(tmp57, tmp63, tmp64)
    tmp66 = tmp54 + tmp65
    tmp67 = x1
    tmp68 = tl.full([1], 1, tl.int64)
    tmp69 = tmp67 >= tmp68
    tmp70 = tmp69 & tmp58
    tmp71 = tl.load(in_ptr1 + (x2), tmp70 & xmask, other=0.0)
    tmp72 = tl.full([1], 0.0, tl.float32)
    tmp73 = tl.where(tmp69, tmp71, tmp72)
    tmp74 = tmp73 * tmp60
    tmp75 = tl.full(tmp74.shape, 0.0, tmp74.dtype)
    tmp76 = tl.where(tmp58, tmp74, tmp75)
    tmp77 = tl.where(tmp57, tmp76, tmp64)
    tmp78 = tmp66 + tmp77
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp53, tmp78, tmp79)
    tmp81 = tl.full([1], 0.0, tl.float32)
    tmp82 = tl.where(tmp52, tmp80, tmp81)
    tmp83 = tl.load(in_ptr2 + (0))
    tmp84 = tl.broadcast_to(tmp83, [XBLOCK])
    tmp85 = tl.where(tmp49, tmp84, 0.0)
    tmp86 = tmp82 * tmp85
    tmp87 = tl.full([1], 8e-05, tl.float32)
    tmp88 = tmp86 * tmp87
    tmp89 = tl.load(in_ptr3 + (x1), tmp49 & xmask, eviction_policy='evict_last', other=0.0)
    tmp90 = (tmp88 / tmp89)
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp49, tmp90, tmp91)
    tmp93 = tmp46 + tmp92
    tmp95 = tl.full([1], 50.76142131979695, tl.float32)
    tmp96 = tmp94 * tmp95
    tmp97 = (tmp93 / tmp96)
    tl.store(out_ptr0 + (x2), tmp93, xmask)
    tl.store(out_ptr1 + (x2), tmp97, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/yt/cytytugtx7xfiofio7yu7pqamb2xpytmi2nljgzbvhtfko2owlsz.py
# Topologically Sorted Source Nodes: [full_default_27, slice_276, mul_610, add_538, slice_282, mul_634, add_558, slice_286, getitem_257, getitem_258, edges_7, mul_642, div_370, expand_201, mul_653, neg_141, add_571, add_572, neg_154, add_619, add_620, slice_290, mul_717, add_635, slice_296, mul_741, add_655, slice_300, mul_749], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.sub, aten.div, aten.expand, aten.neg]
# Source node to ATen node mapping:
#   add_538 => add_538
#   add_558 => add_558
#   add_571 => add_571
#   add_572 => add_572
#   add_619 => add_619
#   add_620 => add_620
#   add_635 => add_635
#   add_655 => add_655
#   div_370 => div_370
#   edges_7 => sub_130
#   expand_201 => expand_201
#   full_default_27 => full_default_27
#   getitem_257 => slice_185
#   getitem_258 => slice_186
#   mul_610 => mul_610
#   mul_634 => mul_634
#   mul_642 => mul_642
#   mul_653 => mul_653
#   mul_717 => mul_717
#   mul_741 => mul_741
#   mul_749 => mul_749
#   neg_141 => neg_141
#   neg_154 => neg_154
#   slice_276 => slice_276
#   slice_282 => slice_282
#   slice_286 => slice_286
#   slice_290 => slice_290
#   slice_296 => slice_296
#   slice_300 => slice_300
# Graph fragment:
#   %add_475 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_475]
#   %add_523 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_523]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %sum_96 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_96]
#   %mul_305 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_305]
#   %cat_80 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_80]
#   %add_571 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_571]
#   %add_618 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_618]
#   %add_635 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_635]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_276 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_523, 1, 1, 16), kwargs = {})
#   %mul_610 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_276, 4e-05), kwargs = {})
#   %slice_scatter_default_37 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_610, 1, 1, 9223372036854775807), kwargs = {})
#   %add_538 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_475, %slice_scatter_default_37), kwargs = {})
#   %slice_scatter_default_38 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_276, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_282 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_38, 1, 1, 16), kwargs = {})
#   %mul_634 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_282, 4e-05), kwargs = {})
#   %slice_scatter_default_44 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_634, 1, 1, 9223372036854775807), kwargs = {})
#   %add_558 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_538, %slice_scatter_default_44), kwargs = {})
#   %slice_scatter_default_45 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_282, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_286 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_558, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_47 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_286, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_185 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_80, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_186 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_80, 1, 0, -1), kwargs = {})
#   %sub_130 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_185, %slice_186), kwargs = {})
#   %mul_642 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_47, %primals_18), kwargs = {})
#   %div_370 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_96, %mul_305), kwargs = {})
#   %expand_201 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_370, [1, 15, 3]), kwargs = {})
#   %mul_653 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_201, %sub_130), kwargs = {})
#   %neg_141 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_653,), kwargs = {})
#   %slice_scatter_default_48 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_141, 1, 0, -1), kwargs = {})
#   %add_571 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_642, %slice_scatter_default_48), kwargs = {})
#   %slice_scatter_default_49 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_653, 1, 1, 9223372036854775807), kwargs = {})
#   %add_572 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_571, %slice_scatter_default_49), kwargs = {})
#   %neg_154 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_618,), kwargs = {})
#   %slice_scatter_default_54 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_154, 1, 0, -1), kwargs = {})
#   %add_619 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_45, %slice_scatter_default_54), kwargs = {})
#   %slice_scatter_default_55 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_618, 1, 1, 9223372036854775807), kwargs = {})
#   %add_620 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_619, %slice_scatter_default_55), kwargs = {})
#   %slice_290 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_620, 1, 1, 16), kwargs = {})
#   %mul_717 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_290, 4e-05), kwargs = {})
#   %slice_scatter_default_58 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_717, 1, 1, 9223372036854775807), kwargs = {})
#   %add_635 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_572, %slice_scatter_default_58), kwargs = {})
#   %slice_scatter_default_59 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_290, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_296 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_59, 1, 1, 16), kwargs = {})
#   %mul_741 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_296, 4e-05), kwargs = {})
#   %slice_scatter_default_65 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_741, 1, 1, 9223372036854775807), kwargs = {})
#   %add_655 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_635, %slice_scatter_default_65), kwargs = {})
#   %slice_300 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_655, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_68 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_300, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_749 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_68, %primals_18), kwargs = {})
#   return %add_571,%add_635,%mul_749
triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_33 = async_compile.triton('triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_33', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1704}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_33(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp32 = tl.load(in_ptr1 + (0))
    tmp33 = tl.broadcast_to(tmp32, [XBLOCK])
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_out_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr0 + (x2), tmp7 & xmask, other=0.0)
    tmp9 = tl.full([1], 4e-05, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp7, tmp10, tmp11)
    tmp13 = tl.full([1], 0.0, tl.float32)
    tmp14 = tl.where(tmp6, tmp12, tmp13)
    tmp15 = tmp3 + tmp14
    tmp16 = x1
    tmp17 = tl.full([1], 1, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = tmp18 & tmp7
    tmp20 = tl.load(in_ptr0 + (x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.full([1], 0.0, tl.float32)
    tmp22 = tl.where(tmp18, tmp20, tmp21)
    tmp23 = tmp22 * tmp9
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp7, tmp23, tmp24)
    tmp26 = tl.where(tmp6, tmp25, tmp13)
    tmp27 = tmp15 + tmp26
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp2, tmp27, tmp28)
    tmp30 = tl.full([1], 0.0, tl.float32)
    tmp31 = tl.where(tmp2, tmp29, tmp30)
    tmp34 = tmp31 * tmp33
    tmp35 = tl.full([1], 15, tl.int64)
    tmp36 = tmp0 < tmp35
    tmp37 = tl.load(in_ptr2 + (x1), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = tl.load(in_ptr3 + (x1), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = (tmp37 / tmp38)
    tmp40 = tl.load(in_ptr4 + (3 + x2), tmp36 & xmask, other=0.0)
    tmp41 = tl.load(in_ptr4 + (x2), tmp36 & xmask, other=0.0)
    tmp42 = tmp40 - tmp41
    tmp43 = tmp39 * tmp42
    tmp44 = -tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp36, tmp44, tmp45)
    tmp47 = tl.where(tmp36, tmp46, tmp30)
    tmp48 = tmp34 + tmp47
    tmp49 = tl.load(in_ptr2 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp50 = tl.load(in_ptr3 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp51 = (tmp49 / tmp50)
    tmp52 = tl.load(in_ptr4 + (x2), tmp2 & xmask, other=0.0)
    tmp53 = tl.load(in_ptr4 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp54 = tmp52 - tmp53
    tmp55 = tmp51 * tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp2, tmp55, tmp56)
    tmp58 = tl.where(tmp2, tmp57, tmp30)
    tmp59 = tmp48 + tmp58
    tmp60 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp61 = tl.where(tmp7, tmp22, tmp60)
    tmp62 = tl.where(tmp6, tmp61, tmp13)
    tmp63 = tl.full([1], 15, tl.int64)
    tmp64 = tmp4 < tmp63
    tmp65 = tmp64 & tmp2
    tmp66 = tl.load(in_ptr5 + (x2), tmp65 & xmask, other=0.0)
    tmp67 = -tmp66
    tmp68 = tl.full(tmp67.shape, 0.0, tmp67.dtype)
    tmp69 = tl.where(tmp65, tmp67, tmp68)
    tmp70 = tl.where(tmp64, tmp69, tmp13)
    tmp71 = tmp62 + tmp70
    tmp72 = tl.load(in_ptr5 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp73 = tl.where(tmp6, tmp72, tmp13)
    tmp74 = tmp71 + tmp73
    tmp75 = tl.full([1], 4e-05, tl.float32)
    tmp76 = tmp74 * tmp75
    tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
    tmp78 = tl.where(tmp2, tmp76, tmp77)
    tmp79 = tl.where(tmp2, tmp78, tmp30)
    tmp80 = tmp59 + tmp79
    tmp81 = x1
    tmp82 = tl.full([1], 1, tl.int64)
    tmp83 = tmp81 >= tmp82
    tmp84 = tmp83 & tmp19
    tmp85 = x1
    tmp86 = tl.full([1], 1, tl.int64)
    tmp87 = tmp85 >= tmp86
    tmp88 = tmp87 & tmp84
    tmp89 = tl.load(in_ptr0 + (x2), tmp88 & xmask, other=0.0)
    tmp90 = tl.full([1], 0.0, tl.float32)
    tmp91 = tl.where(tmp87, tmp89, tmp90)
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp84, tmp91, tmp92)
    tmp94 = tl.full([1], 0.0, tl.float32)
    tmp95 = tl.where(tmp83, tmp93, tmp94)
    tmp96 = tl.full([1], 15, tl.int64)
    tmp97 = tmp81 < tmp96
    tmp98 = tmp97 & tmp19
    tmp99 = tl.load(in_ptr5 + (x2), tmp98 & xmask, other=0.0)
    tmp100 = -tmp99
    tmp101 = tl.full(tmp100.shape, 0.0, tmp100.dtype)
    tmp102 = tl.where(tmp98, tmp100, tmp101)
    tmp103 = tl.where(tmp97, tmp102, tmp94)
    tmp104 = tmp95 + tmp103
    tmp105 = tl.load(in_ptr5 + ((-3) + x2), tmp84 & xmask, other=0.0)
    tmp106 = tl.where(tmp83, tmp105, tmp94)
    tmp107 = tmp104 + tmp106
    tmp108 = tl.full(tmp107.shape, 0.0, tmp107.dtype)
    tmp109 = tl.where(tmp19, tmp107, tmp108)
    tmp110 = tl.where(tmp18, tmp109, tmp21)
    tmp111 = tmp110 * tmp9
    tmp112 = tl.full(tmp111.shape, 0.0, tmp111.dtype)
    tmp113 = tl.where(tmp7, tmp111, tmp112)
    tmp114 = tl.where(tmp6, tmp113, tmp13)
    tmp115 = tmp80 + tmp114
    tmp116 = tl.full(tmp115.shape, 0.0, tmp115.dtype)
    tmp117 = tl.where(tmp2, tmp115, tmp116)
    tmp118 = tl.where(tmp2, tmp117, tmp30)
    tmp119 = tmp118 * tmp33
    tl.store(in_out_ptr0 + (x2), tmp119, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/hr/chrcm5k75bavlgooymtms5shhphqxyvwrthfuxuyevftm22czkpp.py
# Topologically Sorted Source Nodes: [stretch_6, mul_750, div_415, neg_181, constant_pad_nd_82, constant_pad_nd_83, add_705, div_437], Original ATen: [aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add]
# Source node to ATen node mapping:
#   add_705 => add_705
#   constant_pad_nd_82 => constant_pad_nd_82
#   constant_pad_nd_83 => constant_pad_nd_83
#   div_415 => div_415
#   div_437 => div_437
#   mul_750 => mul_750
#   neg_181 => neg_181
#   stretch_6 => div_156
# Graph fragment:
#   %mul_749 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=mul_749]
#   %primals_16 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %pow_90 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_90]
#   %div_156 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_90, 0.019700000000000002), kwargs = {})
#   %mul_750 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_749, 8e-05), kwargs = {})
#   %div_415 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_750, %primals_16), kwargs = {})
#   %neg_181 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_415,), kwargs = {})
#   %constant_pad_nd_82 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_181, [0, 0, -1, 0]), kwargs = {})
#   %constant_pad_nd_83 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_415, [0, 0, 0, -1]), kwargs = {})
#   %add_705 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_82, %constant_pad_nd_83), kwargs = {})
#   %div_437 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_705, %div_156), kwargs = {})
#   return %div_437
triton_poi_fused_add_constant_pad_nd_div_mul_neg_34 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_neg_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 720}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_34(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp22 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (3 + x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.full([1], 8e-05, tl.float32)
    tmp5 = tmp3 * tmp4
    tmp6 = tl.load(in_ptr1 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = (tmp5 / tmp6)
    tmp8 = -tmp7
    tmp9 = tl.full(tmp8.shape, 0.0, tmp8.dtype)
    tmp10 = tl.where(tmp2, tmp8, tmp9)
    tmp11 = x1
    tmp12 = tl.full([1], 16, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tl.load(in_ptr0 + (x2), tmp13 & xmask, other=0.0)
    tmp15 = tl.full([1], 8e-05, tl.float32)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.load(in_ptr1 + (x1), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = (tmp16 / tmp17)
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp13, tmp18, tmp19)
    tmp21 = tmp10 + tmp20
    tmp23 = tl.full([1], 50.76142131979695, tl.float32)
    tmp24 = tmp22 * tmp23
    tmp25 = (tmp21 / tmp24)
    tl.store(out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/x4/cx47mhvwdovzc2ol3q7olsors5ihwa54bjutfunri3f274ujos3r.py
# Topologically Sorted Source Nodes: [full_default_21, full_default_26, eq_20, log, mul_743, stretch_6, div_414, mul_747, mul_748, div_418, mul_753, add_666, add_667, div_424, mul_763, add_671, squeeze_45, squeeze_46, unsqueeze_376, expand_209, pow_184, mul_821, mul_822, add_730, mul_823, add_731, squeeze_48, squeeze_49, unsqueeze_380, expand_210, mul_846, add_750, mul_847, add_751, slice_312, mul_849, mul_850, stretch_5, ge_17, logical_and_4, mul_851, where_119, mul_852], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.eq, aten.log, aten.mul, aten.div, aten.add, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.slice, aten.ge, aten.logical_and, aten.where]
# Source node to ATen node mapping:
#   add_666 => add_666
#   add_667 => add_667
#   add_671 => add_671
#   add_730 => add_730
#   add_731 => add_731
#   add_750 => add_750
#   add_751 => add_751
#   div_414 => div_414
#   div_418 => div_418
#   div_424 => div_424
#   eq_20 => eq_20
#   expand_209 => expand_209
#   expand_210 => expand_210
#   full_default_21 => full_default_21
#   full_default_26 => full_default_26
#   ge_17 => ge_17
#   log => log
#   logical_and_4 => logical_and_4
#   mul_743 => mul_743
#   mul_747 => mul_747
#   mul_748 => mul_748
#   mul_753 => mul_753
#   mul_763 => mul_763
#   mul_821 => mul_821
#   mul_822 => mul_822
#   mul_823 => mul_823
#   mul_846 => mul_846
#   mul_847 => mul_847
#   mul_849 => mul_849
#   mul_850 => mul_850
#   mul_851 => mul_851
#   mul_852 => mul_852
#   pow_184 => pow_184
#   slice_312 => slice_312
#   squeeze_45 => squeeze_45
#   squeeze_46 => squeeze_46
#   squeeze_48 => squeeze_48
#   squeeze_49 => squeeze_49
#   stretch_5 => div_131
#   stretch_6 => div_156
#   unsqueeze_376 => unsqueeze_376
#   unsqueeze_380 => unsqueeze_380
#   where_119 => where_119
# Graph fragment:
#   %slice_scatter_default_67 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_67]
#   %pow_94 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_94]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %pow_90 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_90]
#   %div_165 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_165]
#   %sub_199 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_199]
#   %sub_198 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_198]
#   %add_666 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_666]
#   %add_726 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_726]
#   %mul_235 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_235]
#   %cat_117 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_117]
#   %add_731 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_731]
#   %add_746 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_746]
#   %cat_118 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_118]
#   %pow_80 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_80]
#   %add_204 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_204]
#   %primals_19 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_19]
#   %pow_76 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_76]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_20 : Tensor "b8[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_19, 0), kwargs = {})
#   %log : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.log.default](args = (%primals_19,), kwargs = {})
#   %mul_743 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_67, %pow_94), kwargs = {})
#   %div_156 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_90, 0.019700000000000002), kwargs = {})
#   %div_414 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_743, %primals_15), kwargs = {})
#   %mul_747 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_414, %div_156), kwargs = {})
#   %mul_748 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_747, 8e-05), kwargs = {})
#   %div_418 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_748, %div_156), kwargs = {})
#   %mul_753 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_418, %div_165), kwargs = {})
#   %add_666 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_753, %sub_199), kwargs = {})
#   %add_667 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_743, %sub_198), kwargs = {})
#   %div_424 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_666, %div_156), kwargs = {})
#   %mul_763 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_424, %primals_15), kwargs = {})
#   %add_671 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_667, %mul_763), kwargs = {})
#   %squeeze_45 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_726, 3), kwargs = {})
#   %squeeze_46 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_45, 2), kwargs = {})
#   %unsqueeze_376 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_46, -1), kwargs = {})
#   %expand_209 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_376, [1, 14, 3]), kwargs = {})
#   %pow_184 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_235, 1.0), kwargs = {})
#   %mul_821 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_184, 2.0), kwargs = {})
#   %mul_822 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_209, %mul_821), kwargs = {})
#   %add_730 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_822, %cat_117), kwargs = {})
#   %mul_823 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_730, -4e-05), kwargs = {})
#   %slice_scatter_default_78 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_823, 1, 1, 9223372036854775807), kwargs = {})
#   %add_731 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_671, %slice_scatter_default_78), kwargs = {})
#   %squeeze_48 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_746, 3), kwargs = {})
#   %squeeze_49 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_48, 2), kwargs = {})
#   %unsqueeze_380 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_49, -1), kwargs = {})
#   %expand_210 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_380, [1, 14, 3]), kwargs = {})
#   %mul_846 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_210, %mul_821), kwargs = {})
#   %add_750 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_846, %cat_118), kwargs = {})
#   %mul_847 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_750, -4e-05), kwargs = {})
#   %slice_scatter_default_85 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_847, 1, 1, 9223372036854775807), kwargs = {})
#   %add_751 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_731, %slice_scatter_default_85), kwargs = {})
#   %slice_312 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_751, 1, 1, 15), kwargs = {})
#   %slice_scatter_default_88 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_312, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_849 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_88, %add_204), kwargs = {})
#   %mul_850 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_88, %pow_80), kwargs = {})
#   %div_131 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_76, 0.019700000000000002), kwargs = {})
#   %ge_17 : Tensor "b8[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%div_131, 0), kwargs = {})
#   %logical_and_4 : Tensor "b8[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_and.default](args = (%eq_20, %ge_17), kwargs = {})
#   %mul_851 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_80, %log), kwargs = {})
#   %where_119 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_and_4, %full_default_21, %mul_851), kwargs = {})
#   %mul_852 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_849, %where_119), kwargs = {})
#   return %add_666,%add_731,%mul_850,%mul_852
triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_35 = async_compile.triton('triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_35', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2688}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_35(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 3)
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp16 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp59 = tl.load(in_ptr10 + (x2), xmask)
    tmp61 = tl.load(in_out_ptr2 + (x2), xmask)
    tmp63 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr12 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp4 = (tmp2 / tmp3)
    tmp6 = tl.full([1], 50.76142131979695, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp4 * tmp7
    tmp9 = tl.full([1], 8e-05, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = (tmp10 / tmp7)
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tmp17 = tmp2 + tmp16
    tmp18 = (tmp15 / tmp7)
    tmp19 = tmp18 * tmp3
    tmp20 = tmp17 + tmp19
    tmp21 = x1
    tmp22 = tl.full([1], 1, tl.int64)
    tmp23 = tmp21 >= tmp22
    tmp24 = tl.load(in_ptr5 + ((-1) + x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr6 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp26 = tl.full([1], 2.0, tl.float32)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 * tmp27
    tmp29 = tl.load(in_ptr7 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp30 = tmp28 + tmp29
    tmp31 = tl.full([1], -4e-05, tl.float32)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp23, tmp32, tmp33)
    tmp35 = tl.full([1], 0.0, tl.float32)
    tmp36 = tl.where(tmp23, tmp34, tmp35)
    tmp37 = tmp20 + tmp36
    tmp38 = x1
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 >= tmp39
    tmp41 = tmp40 & tmp23
    tmp42 = tl.load(in_ptr8 + ((-1) + x1), tmp41 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tl.load(in_ptr6 + ((-3) + x2), tmp41 & xmask, other=0.0)
    tmp44 = tl.full([1], 2.0, tl.float32)
    tmp45 = tmp43 * tmp44
    tmp46 = tmp42 * tmp45
    tmp47 = tl.load(in_ptr9 + ((-3) + x2), tmp41 & xmask, other=0.0)
    tmp48 = tmp46 + tmp47
    tmp49 = tl.full([1], -4e-05, tl.float32)
    tmp50 = tmp48 * tmp49
    tmp51 = tl.full(tmp50.shape, 0.0, tmp50.dtype)
    tmp52 = tl.where(tmp41, tmp50, tmp51)
    tmp53 = tl.full([1], 0.0, tl.float32)
    tmp54 = tl.where(tmp40, tmp52, tmp53)
    tmp55 = tmp37 + tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp23, tmp55, tmp56)
    tmp58 = tl.where(tmp23, tmp57, tmp35)
    tmp60 = tmp58 * tmp59
    tmp62 = tmp58 * tmp61
    tmp64 = tmp63 == tmp35
    tmp66 = tmp65 * tmp6
    tmp67 = tmp66 >= tmp35
    tmp68 = tmp64 & tmp67
    tmp69 = tl_math.log(tmp63)
    tmp70 = tmp59 * tmp69
    tmp71 = tl.where(tmp68, tmp35, tmp70)
    tmp72 = tmp62 * tmp71
    tl.store(in_out_ptr0 + (x2), tmp15, xmask)
    tl.store(out_ptr0 + (x2), tmp60, xmask)
    tl.store(in_out_ptr2 + (x2), tmp72, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/co/cco3g7fci4i4asdjmakz5efskmruabafc2ibwhkfiunleypur3xu.py
# Topologically Sorted Source Nodes: [stretch_5, div_465, mul_853, mul_854, sum_124, mul_855, neg_201, mul_858, div_469, sum_125, mul_859, sum_126], Original ATen: [aten.div, aten.mul, aten.sum, aten.neg]
# Source node to ATen node mapping:
#   div_465 => div_465
#   div_469 => div_469
#   mul_853 => mul_853
#   mul_854 => mul_854
#   mul_855 => mul_855
#   mul_858 => mul_858
#   mul_859 => mul_859
#   neg_201 => neg_201
#   stretch_5 => div_131
#   sum_124 => sum_124
#   sum_125 => sum_125
#   sum_126 => sum_126
# Graph fragment:
#   %mul_850 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_850]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %mul_231 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_231]
#   %pow_76 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_76]
#   %div_468 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_468]
#   %div_139 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_139]
#   %div_131 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_76, 0.019700000000000002), kwargs = {})
#   %div_465 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_850, %primals_15), kwargs = {})
#   %mul_853 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_465, %mul_231), kwargs = {})
#   %mul_854 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_465, %div_131), kwargs = {})
#   %sum_124 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_853, [2], True), kwargs = {})
#   %mul_855 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_854, 8e-05), kwargs = {})
#   %neg_201 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%mul_855,), kwargs = {})
#   %mul_858 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_201, %div_468), kwargs = {})
#   %div_469 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_855, %div_131), kwargs = {})
#   %sum_125 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_858, [2], True), kwargs = {})
#   %mul_859 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_469, %div_139), kwargs = {})
#   %sum_126 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_859, [2], True), kwargs = {})
#   return %sum_124,%sum_125,%sum_126
triton_poi_fused_div_mul_neg_sum_36 = async_compile.triton('triton_poi_fused_div_mul_neg_sum_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_mul_neg_sum_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 420}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_mul_neg_sum_36(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp10 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (2))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp17 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (x0), xmask)
    tmp27 = tl.load(in_ptr4 + (3*x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr5 + (3*x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr5 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr5 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp3 = (tmp0 / tmp2)
    tmp5 = tmp3 * tmp4
    tmp9 = (tmp6 / tmp8)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp5 + tmp11
    tmp16 = (tmp13 / tmp15)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp12 + tmp18
    tmp21 = tl.full([1], 50.76142131979695, tl.float32)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp3 * tmp22
    tmp24 = tl.full([1], 8e-05, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = -tmp25
    tmp28 = tmp26 * tmp27
    tmp29 = tmp9 * tmp22
    tmp30 = tmp29 * tmp24
    tmp31 = -tmp30
    tmp33 = tmp31 * tmp32
    tmp34 = tmp28 + tmp33
    tmp35 = tmp16 * tmp22
    tmp36 = tmp35 * tmp24
    tmp37 = -tmp36
    tmp39 = tmp37 * tmp38
    tmp40 = tmp34 + tmp39
    tmp41 = (tmp25 / tmp22)
    tmp43 = tmp41 * tmp42
    tmp44 = (tmp30 / tmp22)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp43 + tmp46
    tmp48 = (tmp36 / tmp22)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp47 + tmp50
    tl.store(out_ptr0 + (x0), tmp19, xmask)
    tl.store(out_ptr1 + (x0), tmp40, xmask)
    tl.store(out_ptr2 + (x0), tmp51, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/lm/clmmthjca7udxqh3hg7yiqn2uswpe7vye4whywujbxsb5rop6rsd.py
# Topologically Sorted Source Nodes: [full_default_21, eq_20, log, full_default_34, mul_742, mul_743, getitem_222, getitem_223, edges_6, stretch_6, ge_13, logical_and_3, mul_744, where_103, mul_745, sum_108, div_414, mul_746, mul_747, sum_109, add_656, mul_748, mul_750, div_415, neg_170, mul_751, div_418, sum_110, add_657, mul_752, sum_111, div_420, neg_171, mul_758, mul_759, div_423, neg_173, mul_762, sum_112, add_670, add_692, add_693, neg_181, constant_pad_nd_82, constant_pad_nd_83, add_705, div_436, neg_182, mul_796, sum_115, add_706, view_349, squeeze_43, add_707, mul_798, matmul_51, tangent_6, mul_800, sum_116, add_709, truediv_157, view_352, squeeze_44, div_439, neg_184, mul_802, sum_117, add_713, div_441, add_714], Original ATen: [aten.scalar_tensor, aten.eq, aten.log, aten.slice_backward, aten.mul, aten.slice, aten.sub, aten.div, aten.ge, aten.logical_and, aten.where, aten.sum, aten.add, aten.neg, aten.constant_pad_nd, aten.view, aten.squeeze]
# Source node to ATen node mapping:
#   add_656 => add_656
#   add_657 => add_657
#   add_670 => add_670
#   add_692 => add_692
#   add_693 => add_693
#   add_705 => add_705
#   add_706 => add_706
#   add_707 => add_707
#   add_709 => add_709
#   add_713 => add_713
#   add_714 => add_714
#   constant_pad_nd_82 => constant_pad_nd_82
#   constant_pad_nd_83 => constant_pad_nd_83
#   div_414 => div_414
#   div_415 => div_415
#   div_418 => div_418
#   div_420 => div_420
#   div_423 => div_423
#   div_436 => div_436
#   div_439 => div_439
#   div_441 => div_441
#   edges_6 => sub_112
#   eq_20 => eq_20
#   full_default_21 => full_default_21
#   full_default_34 => full_default_34
#   ge_13 => ge_13
#   getitem_222 => slice_160
#   getitem_223 => slice_161
#   log => log
#   logical_and_3 => logical_and_3
#   matmul_51 => view_168
#   mul_742 => mul_742
#   mul_743 => mul_743
#   mul_744 => mul_744
#   mul_745 => mul_745
#   mul_746 => mul_746
#   mul_747 => mul_747
#   mul_748 => mul_748
#   mul_750 => mul_750
#   mul_751 => mul_751
#   mul_752 => mul_752
#   mul_758 => mul_758
#   mul_759 => mul_759
#   mul_762 => mul_762
#   mul_796 => mul_796
#   mul_798 => mul_798
#   mul_800 => mul_800
#   mul_802 => mul_802
#   neg_170 => neg_170
#   neg_171 => neg_171
#   neg_173 => neg_173
#   neg_181 => neg_181
#   neg_182 => neg_182
#   neg_184 => neg_184
#   squeeze_43 => squeeze_43
#   squeeze_44 => squeeze_44
#   stretch_6 => div_156
#   sum_108 => sum_108
#   sum_109 => sum_109
#   sum_110 => sum_110
#   sum_111 => sum_111
#   sum_112 => sum_112
#   sum_115 => sum_115
#   sum_116 => sum_116
#   sum_117 => sum_117
#   tangent_6 => squeeze_12
#   truediv_157 => div_157
#   view_349 => view_349
#   view_352 => view_352
#   where_103 => where_103
# Graph fragment:
#   %slice_scatter_default_67 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_67]
#   %pow_94 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_94]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %mul_271 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_271]
#   %add_239 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_239]
#   %primals_19 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_19]
#   %pow_90 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_90]
#   %div_417 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_417]
#   %div_164 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_164]
#   %sum_108 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_108]
#   %sum_109 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_109]
#   %sum_110 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_110]
#   %add_666 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_666]
#   %mul_749 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=mul_749]
#   %primals_16 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %div_158 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_158]
#   %sub_200 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_200]
#   %bmm_112 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_112]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %bmm_44 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_44]
#   %bmm_113 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_113]
#   %cat_69 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_69]
#   %sum_111 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_111]
#   %div_165 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_165]
#   %mul_265 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_265]
#   %sum_117 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_117]
#   %add_670 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_670]
#   %mul_778 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=mul_778]
#   %sum_115 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_115]
#   %sum_116 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_116]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_20 : Tensor "b8[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.eq.Scalar](args = (%primals_19, 0), kwargs = {})
#   %log : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.log.default](args = (%primals_19,), kwargs = {})
#   %full_default_34 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 1], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_742 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_67, %add_239), kwargs = {})
#   %mul_743 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_67, %pow_94), kwargs = {})
#   %slice_160 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_69, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_161 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_69, 1, 0, -1), kwargs = {})
#   %sub_112 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_160, %slice_161), kwargs = {})
#   %div_156 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_90, 0.019700000000000002), kwargs = {})
#   %ge_13 : Tensor "b8[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%div_156, 0), kwargs = {})
#   %logical_and_3 : Tensor "b8[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_and.default](args = (%eq_20, %ge_13), kwargs = {})
#   %mul_744 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_94, %log), kwargs = {})
#   %where_103 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_and_3, %full_default_21, %mul_744), kwargs = {})
#   %mul_745 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_742, %where_103), kwargs = {})
#   %sum_108 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_745, [2], True), kwargs = {})
#   %div_414 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_743, %primals_15), kwargs = {})
#   %mul_746 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_414, %mul_271), kwargs = {})
#   %mul_747 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_414, %div_156), kwargs = {})
#   %sum_109 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_746, [2], True), kwargs = {})
#   %add_656 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_108, %sum_109), kwargs = {})
#   %mul_748 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_747, 8e-05), kwargs = {})
#   %mul_750 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_749, 8e-05), kwargs = {})
#   %div_415 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_750, %primals_16), kwargs = {})
#   %neg_170 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.neg.default](args = (%mul_748,), kwargs = {})
#   %mul_751 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_170, %div_417), kwargs = {})
#   %div_418 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_748, %div_156), kwargs = {})
#   %sum_110 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_751, [2], True), kwargs = {})
#   %add_657 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_656, %sum_110), kwargs = {})
#   %mul_752 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_418, %div_164), kwargs = {})
#   %sum_111 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_752, [2], True), kwargs = {})
#   %div_420 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_165, %mul_265), kwargs = {})
#   %neg_171 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_111,), kwargs = {})
#   %mul_758 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_171, %div_420), kwargs = {})
#   %mul_759 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_758, 0.019700000000000002), kwargs = {})
#   %div_423 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_164, %div_156), kwargs = {})
#   %neg_173 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_666,), kwargs = {})
#   %mul_762 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_173, %div_423), kwargs = {})
#   %sum_112 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_762, [2], True), kwargs = {})
#   %add_670 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_657, %sum_112), kwargs = {})
#   %slice_scatter_default_71 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_34, %mul_778, 1, 0, -1), kwargs = {})
#   %add_692 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_670, %slice_scatter_default_71), kwargs = {})
#   %slice_scatter_default_72 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_34, %mul_778, 1, 1, 9223372036854775807), kwargs = {})
#   %add_693 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_692, %slice_scatter_default_72), kwargs = {})
#   %neg_181 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_415,), kwargs = {})
#   %constant_pad_nd_82 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_181, [0, 0, -1, 0]), kwargs = {})
#   %constant_pad_nd_83 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_415, [0, 0, 0, -1]), kwargs = {})
#   %add_705 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_82, %constant_pad_nd_83), kwargs = {})
#   %div_436 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_158, %div_156), kwargs = {})
#   %neg_182 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_705,), kwargs = {})
#   %mul_796 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_182, %div_436), kwargs = {})
#   %sum_115 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_796, [2], True), kwargs = {})
#   %add_706 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_693, %sum_115), kwargs = {})
#   %view_349 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_112, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_43 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_349, -1), kwargs = {})
#   %add_707 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_200, %squeeze_43), kwargs = {})
#   %mul_798 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_707, %primals_13), kwargs = {})
#   %view_168 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_44, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_12 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_168, -1), kwargs = {})
#   %mul_800 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_798, %squeeze_12), kwargs = {})
#   %sum_116 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_800, [2], True), kwargs = {})
#   %add_709 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_706, %sum_116), kwargs = {})
#   %div_157 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_112, %pow_90), kwargs = {})
#   %view_352 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_113, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_44 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_352, -1), kwargs = {})
#   %div_439 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_157, %pow_90), kwargs = {})
#   %neg_184 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%squeeze_44,), kwargs = {})
#   %mul_802 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_184, %div_439), kwargs = {})
#   %sum_117 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_802, [2], True), kwargs = {})
#   %add_713 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_759, %sum_117), kwargs = {})
#   %div_441 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_709, 0.019700000000000002), kwargs = {})
#   %add_714 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_713, %div_441), kwargs = {})
#   return %sum_109,%sum_108,%sum_110,%sum_111,%add_670,%sum_115,%sum_116,%sum_117,%add_714
triton_poi_fused_add_constant_pad_nd_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_37 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'in_ptr15': '*fp32', 'in_ptr16': '*fp32', 'in_ptr17': '*fp32', 'in_ptr18': '*fp32', 'in_ptr19': '*fp32', 'in_ptr20': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_37', 'mutated_arg_names': ['in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 64, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 652}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_37(in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (0))
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
    tmp6 = tl.load(in_ptr3 + (3*x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr2 + (1))
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK])
    tmp14 = tl.load(in_ptr3 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr2 + (2))
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK])
    tmp23 = tl.load(in_ptr3 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr4 + (3*x0), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr5 + (0))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp32 = tl.load(in_ptr6 + (x0), xmask)
    tmp41 = tl.load(in_ptr4 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (1))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp52 = tl.load(in_ptr4 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr5 + (2))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp67 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp72 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp78 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr8 + (3*x0), xmask, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr8 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp89 = tl.load(in_ptr8 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp94 = tl.load(in_ptr9 + (3*x0), xmask, eviction_policy='evict_last')
    tmp98 = tl.load(in_ptr9 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp103 = tl.load(in_ptr9 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp132 = tl.load(in_ptr12 + (3*x0), xmask, eviction_policy='evict_last')
    tmp148 = tl.load(in_ptr12 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp165 = tl.load(in_ptr12 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp169 = tl.load(in_ptr13 + (3*x0), xmask, eviction_policy='evict_last')
    tmp170 = tl.load(in_ptr14 + (3*x0), xmask, eviction_policy='evict_last')
    tmp172 = tl.load(in_ptr15 + (0))
    tmp173 = tl.broadcast_to(tmp172, [XBLOCK])
    tmp175 = tl.load(in_ptr16 + (3*x0), xmask, eviction_policy='evict_last')
    tmp177 = tl.load(in_ptr13 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp178 = tl.load(in_ptr14 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp180 = tl.load(in_ptr15 + (1))
    tmp181 = tl.broadcast_to(tmp180, [XBLOCK])
    tmp183 = tl.load(in_ptr16 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp186 = tl.load(in_ptr13 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp187 = tl.load(in_ptr14 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp189 = tl.load(in_ptr15 + (2))
    tmp190 = tl.broadcast_to(tmp189, [XBLOCK])
    tmp192 = tl.load(in_ptr16 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp195 = tl.load(in_ptr17 + (3*x0), xmask, eviction_policy='evict_last')
    tmp197 = tl.load(in_ptr18 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp198 = tl.load(in_ptr18 + (3*x0), xmask, eviction_policy='evict_last')
    tmp203 = tl.load(in_ptr17 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp205 = tl.load(in_ptr18 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp206 = tl.load(in_ptr18 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp212 = tl.load(in_ptr17 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp214 = tl.load(in_ptr18 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp215 = tl.load(in_ptr18 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp222 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp223 = tl.load(in_ptr19 + (x0), xmask)
    tmp2 = tmp0 * tmp1
    tmp5 = (tmp2 / tmp4)
    tmp7 = tmp5 * tmp6
    tmp10 = tmp8 * tmp9
    tmp13 = (tmp10 / tmp12)
    tmp15 = tmp13 * tmp14
    tmp16 = tmp7 + tmp15
    tmp19 = tmp17 * tmp18
    tmp22 = (tmp19 / tmp21)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp16 + tmp24
    tmp27 = tmp0 * tmp26
    tmp30 = tl.full([1], 0.0, tl.float32)
    tmp31 = tmp29 == tmp30
    tmp33 = tl.full([1], 50.76142131979695, tl.float32)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 >= tmp30
    tmp36 = tmp31 & tmp35
    tmp37 = tl_math.log(tmp29)
    tmp38 = tmp1 * tmp37
    tmp39 = tl.where(tmp36, tmp30, tmp38)
    tmp40 = tmp27 * tmp39
    tmp42 = tmp8 * tmp41
    tmp45 = tmp44 == tmp30
    tmp46 = tmp45 & tmp35
    tmp47 = tl_math.log(tmp44)
    tmp48 = tmp9 * tmp47
    tmp49 = tl.where(tmp46, tmp30, tmp48)
    tmp50 = tmp42 * tmp49
    tmp51 = tmp40 + tmp50
    tmp53 = tmp17 * tmp52
    tmp56 = tmp55 == tmp30
    tmp57 = tmp56 & tmp35
    tmp58 = tl_math.log(tmp55)
    tmp59 = tmp18 * tmp58
    tmp60 = tl.where(tmp57, tmp30, tmp59)
    tmp61 = tmp53 * tmp60
    tmp62 = tmp51 + tmp61
    tmp63 = tmp5 * tmp34
    tmp64 = tl.full([1], 8e-05, tl.float32)
    tmp65 = tmp63 * tmp64
    tmp66 = -tmp65
    tmp68 = tmp66 * tmp67
    tmp69 = tmp13 * tmp34
    tmp70 = tmp69 * tmp64
    tmp71 = -tmp70
    tmp73 = tmp71 * tmp72
    tmp74 = tmp68 + tmp73
    tmp75 = tmp22 * tmp34
    tmp76 = tmp75 * tmp64
    tmp77 = -tmp76
    tmp79 = tmp77 * tmp78
    tmp80 = tmp74 + tmp79
    tmp81 = (tmp65 / tmp34)
    tmp83 = tmp81 * tmp82
    tmp84 = (tmp70 / tmp34)
    tmp86 = tmp84 * tmp85
    tmp87 = tmp83 + tmp86
    tmp88 = (tmp76 / tmp34)
    tmp90 = tmp88 * tmp89
    tmp91 = tmp87 + tmp90
    tmp92 = tmp62 + tmp25
    tmp93 = tmp92 + tmp80
    tmp95 = -tmp94
    tmp96 = (tmp82 / tmp34)
    tmp97 = tmp95 * tmp96
    tmp99 = -tmp98
    tmp100 = (tmp85 / tmp34)
    tmp101 = tmp99 * tmp100
    tmp102 = tmp97 + tmp101
    tmp104 = -tmp103
    tmp105 = (tmp89 / tmp34)
    tmp106 = tmp104 * tmp105
    tmp107 = tmp102 + tmp106
    tmp108 = tmp93 + tmp107
    tmp109 = 1 + x0
    tmp110 = tl.full([1], 0, tl.int64)
    tmp111 = tmp109 >= tmp110
    tmp112 = tl.load(in_ptr10 + (3 + 3*x0), tmp111 & xmask, eviction_policy='evict_last', other=0.0)
    tmp113 = tl.full([1], 8e-05, tl.float32)
    tmp114 = tmp112 * tmp113
    tmp115 = tl.load(in_ptr11 + (1 + x0), tmp111 & xmask, other=0.0)
    tmp116 = (tmp114 / tmp115)
    tmp117 = -tmp116
    tmp118 = tl.full(tmp117.shape, 0.0, tmp117.dtype)
    tmp119 = tl.where(tmp111, tmp117, tmp118)
    tmp120 = x0
    tmp121 = tl.full([1], 16, tl.int64)
    tmp122 = tmp120 < tmp121
    tmp123 = tl.load(in_ptr10 + (3*x0), tmp122 & xmask, eviction_policy='evict_last', other=0.0)
    tmp124 = tl.full([1], 8e-05, tl.float32)
    tmp125 = tmp123 * tmp124
    tmp126 = tl.load(in_ptr11 + (x0), tmp122 & xmask, other=0.0)
    tmp127 = (tmp125 / tmp126)
    tmp128 = tl.full(tmp127.shape, 0.0, tmp127.dtype)
    tmp129 = tl.where(tmp122, tmp127, tmp128)
    tmp130 = tmp119 + tmp129
    tmp131 = -tmp130
    tmp133 = (tmp132 / tmp34)
    tmp134 = tmp131 * tmp133
    tmp135 = tl.load(in_ptr10 + (4 + 3*x0), tmp111 & xmask, eviction_policy='evict_last', other=0.0)
    tmp136 = tmp135 * tmp113
    tmp137 = (tmp136 / tmp115)
    tmp138 = -tmp137
    tmp139 = tl.full(tmp138.shape, 0.0, tmp138.dtype)
    tmp140 = tl.where(tmp111, tmp138, tmp139)
    tmp141 = tl.load(in_ptr10 + (1 + 3*x0), tmp122 & xmask, eviction_policy='evict_last', other=0.0)
    tmp142 = tmp141 * tmp124
    tmp143 = (tmp142 / tmp126)
    tmp144 = tl.full(tmp143.shape, 0.0, tmp143.dtype)
    tmp145 = tl.where(tmp122, tmp143, tmp144)
    tmp146 = tmp140 + tmp145
    tmp147 = -tmp146
    tmp149 = (tmp148 / tmp34)
    tmp150 = tmp147 * tmp149
    tmp151 = tmp134 + tmp150
    tmp152 = tl.load(in_ptr10 + (5 + 3*x0), tmp111 & xmask, eviction_policy='evict_last', other=0.0)
    tmp153 = tmp152 * tmp113
    tmp154 = (tmp153 / tmp115)
    tmp155 = -tmp154
    tmp156 = tl.full(tmp155.shape, 0.0, tmp155.dtype)
    tmp157 = tl.where(tmp111, tmp155, tmp156)
    tmp158 = tl.load(in_ptr10 + (2 + 3*x0), tmp122 & xmask, eviction_policy='evict_last', other=0.0)
    tmp159 = tmp158 * tmp124
    tmp160 = (tmp159 / tmp126)
    tmp161 = tl.full(tmp160.shape, 0.0, tmp160.dtype)
    tmp162 = tl.where(tmp122, tmp160, tmp161)
    tmp163 = tmp157 + tmp162
    tmp164 = -tmp163
    tmp166 = (tmp165 / tmp34)
    tmp167 = tmp164 * tmp166
    tmp168 = tmp151 + tmp167
    tmp171 = tmp169 + tmp170
    tmp174 = tmp171 * tmp173
    tmp176 = tmp174 * tmp175
    tmp179 = tmp177 + tmp178
    tmp182 = tmp179 * tmp181
    tmp184 = tmp182 * tmp183
    tmp185 = tmp176 + tmp184
    tmp188 = tmp186 + tmp187
    tmp191 = tmp188 * tmp190
    tmp193 = tmp191 * tmp192
    tmp194 = tmp185 + tmp193
    tmp196 = -tmp195
    tmp199 = tmp197 - tmp198
    tmp200 = (tmp199 / tmp32)
    tmp201 = (tmp200 / tmp32)
    tmp202 = tmp196 * tmp201
    tmp204 = -tmp203
    tmp207 = tmp205 - tmp206
    tmp208 = (tmp207 / tmp32)
    tmp209 = (tmp208 / tmp32)
    tmp210 = tmp204 * tmp209
    tmp211 = tmp202 + tmp210
    tmp213 = -tmp212
    tmp216 = tmp214 - tmp215
    tmp217 = (tmp216 / tmp32)
    tmp218 = (tmp217 / tmp32)
    tmp219 = tmp213 * tmp218
    tmp220 = tmp211 + tmp219
    tmp221 = -tmp91
    tmp224 = (tmp222 / tmp223)
    tmp225 = tmp221 * tmp224
    tmp226 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp227 = tmp225 * tmp226
    tmp228 = tmp227 + tmp220
    tmp229 = tl.full([1], 14, tl.int64)
    tmp230 = tmp120 < tmp229
    tmp231 = tl.load(in_ptr20 + (x0), tmp230 & xmask, other=0.0)
    tmp232 = tl.where(tmp230, tmp231, tmp30)
    tmp233 = tmp108 + tmp232
    tmp234 = tl.full([1], 1, tl.int64)
    tmp235 = tmp120 >= tmp234
    tmp236 = tl.load(in_ptr20 + ((-1) + x0), tmp235 & xmask, other=0.0)
    tmp237 = tl.where(tmp235, tmp236, tmp30)
    tmp238 = tmp233 + tmp237
    tmp239 = tmp238 + tmp168
    tmp240 = tmp239 + tmp194
    tmp241 = tmp240 * tmp33
    tmp242 = tmp228 + tmp241
    tl.store(out_ptr2 + (x0), tmp91, xmask)
    tl.store(in_out_ptr1 + (x0), tmp242, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/yv/cyvqv3gm3p44vh3tssykb7p5sjegftmj4rntwan2acbpap4mbyzq.py
# Topologically Sorted Source Nodes: [full_default_27, slice_276, slice_282, neg_154, add_619, add_620, slice_290, slice_296, getitem_222, getitem_223, edges_6, div_421, expand_206, mul_760, neg_172, add_668, add_669, neg_185, add_716, add_717, slice_304, mul_824, add_732, slice_310, mul_848, add_752, slice_314, getitem_187, getitem_188, edges_5, mul_856, div_472, expand_211, mul_867, neg_203, add_765, add_766], Original ATen: [aten.slice_backward, aten.slice, aten.neg, aten.add, aten.sub, aten.div, aten.expand, aten.mul]
# Source node to ATen node mapping:
#   add_619 => add_619
#   add_620 => add_620
#   add_668 => add_668
#   add_669 => add_669
#   add_716 => add_716
#   add_717 => add_717
#   add_732 => add_732
#   add_752 => add_752
#   add_765 => add_765
#   add_766 => add_766
#   div_421 => div_421
#   div_472 => div_472
#   edges_5 => sub_94
#   edges_6 => sub_112
#   expand_206 => expand_206
#   expand_211 => expand_211
#   full_default_27 => full_default_27
#   getitem_187 => slice_135
#   getitem_188 => slice_136
#   getitem_222 => slice_160
#   getitem_223 => slice_161
#   mul_760 => mul_760
#   mul_824 => mul_824
#   mul_848 => mul_848
#   mul_856 => mul_856
#   mul_867 => mul_867
#   neg_154 => neg_154
#   neg_172 => neg_172
#   neg_185 => neg_185
#   neg_203 => neg_203
#   slice_276 => slice_276
#   slice_282 => slice_282
#   slice_290 => slice_290
#   slice_296 => slice_296
#   slice_304 => slice_304
#   slice_310 => slice_310
#   slice_314 => slice_314
# Graph fragment:
#   %add_523 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_523]
#   %add_618 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_618]
#   %add_715 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_715]
#   %mul_749 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=mul_749]
#   %sum_111 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_111]
#   %mul_265 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_265]
#   %cat_69 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_69]
#   %add_717 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_717]
#   %add_732 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_732]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %sum_126 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_126]
#   %mul_225 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_225]
#   %cat_58 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_58]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_276 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_523, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_38 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_276, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_282 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_38, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_45 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_282, 1, 1, 9223372036854775807), kwargs = {})
#   %neg_154 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_618,), kwargs = {})
#   %slice_scatter_default_54 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_154, 1, 0, -1), kwargs = {})
#   %add_619 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_45, %slice_scatter_default_54), kwargs = {})
#   %slice_scatter_default_55 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_618, 1, 1, 9223372036854775807), kwargs = {})
#   %add_620 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_619, %slice_scatter_default_55), kwargs = {})
#   %slice_290 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_620, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_59 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_290, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_296 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_59, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_66 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_296, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_160 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_69, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_161 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_69, 1, 0, -1), kwargs = {})
#   %sub_112 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_160, %slice_161), kwargs = {})
#   %div_421 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_111, %mul_265), kwargs = {})
#   %expand_206 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_421, [1, 15, 3]), kwargs = {})
#   %mul_760 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_206, %sub_112), kwargs = {})
#   %neg_172 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_760,), kwargs = {})
#   %slice_scatter_default_69 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_172, 1, 0, -1), kwargs = {})
#   %add_668 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_749, %slice_scatter_default_69), kwargs = {})
#   %slice_scatter_default_70 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_760, 1, 1, 9223372036854775807), kwargs = {})
#   %add_669 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_668, %slice_scatter_default_70), kwargs = {})
#   %neg_185 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_715,), kwargs = {})
#   %slice_scatter_default_75 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_185, 1, 0, -1), kwargs = {})
#   %add_716 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_66, %slice_scatter_default_75), kwargs = {})
#   %slice_scatter_default_76 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_715, 1, 1, 9223372036854775807), kwargs = {})
#   %add_717 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_716, %slice_scatter_default_76), kwargs = {})
#   %slice_304 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_717, 1, 1, 16), kwargs = {})
#   %mul_824 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_304, 4e-05), kwargs = {})
#   %slice_scatter_default_79 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_824, 1, 1, 9223372036854775807), kwargs = {})
#   %add_732 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_669, %slice_scatter_default_79), kwargs = {})
#   %slice_scatter_default_80 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_304, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_310 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_80, 1, 1, 16), kwargs = {})
#   %mul_848 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_310, 4e-05), kwargs = {})
#   %slice_scatter_default_86 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_848, 1, 1, 9223372036854775807), kwargs = {})
#   %add_752 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_732, %slice_scatter_default_86), kwargs = {})
#   %slice_314 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_752, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_89 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_314, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_135 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_58, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_136 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_58, 1, 0, -1), kwargs = {})
#   %sub_94 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_135, %slice_136), kwargs = {})
#   %mul_856 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_89, %primals_18), kwargs = {})
#   %div_472 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_126, %mul_225), kwargs = {})
#   %expand_211 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_472, [1, 15, 3]), kwargs = {})
#   %mul_867 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_211, %sub_94), kwargs = {})
#   %neg_203 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_867,), kwargs = {})
#   %slice_scatter_default_90 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_203, 1, 0, -1), kwargs = {})
#   %add_765 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_856, %slice_scatter_default_90), kwargs = {})
#   %slice_scatter_default_91 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_867, 1, 1, 9223372036854775807), kwargs = {})
#   %add_766 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_765, %slice_scatter_default_91), kwargs = {})
#   return %add_717,%add_732,%add_766
triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_38 = async_compile.triton('triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_38', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 23, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3408}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_38(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp53 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp93 = tl.load(in_ptr5 + (0))
    tmp94 = tl.broadcast_to(tmp93, [XBLOCK])
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = x1
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp9 & tmp6
    tmp11 = x1
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 >= tmp12
    tmp14 = tmp13 & tmp10
    tmp15 = tl.load(in_out_ptr0 + (x2), tmp14 & xmask, other=0.0)
    tmp16 = tl.full([1], 0.0, tl.float32)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp10, tmp17, tmp18)
    tmp20 = tl.full([1], 0.0, tl.float32)
    tmp21 = tl.where(tmp9, tmp19, tmp20)
    tmp22 = tl.full([1], 15, tl.int64)
    tmp23 = tmp7 < tmp22
    tmp24 = tmp23 & tmp6
    tmp25 = tl.load(in_ptr0 + (x2), tmp24 & xmask, other=0.0)
    tmp26 = -tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp24, tmp26, tmp27)
    tmp29 = tl.where(tmp23, tmp28, tmp20)
    tmp30 = tmp21 + tmp29
    tmp31 = tl.load(in_ptr0 + ((-3) + x2), tmp10 & xmask, other=0.0)
    tmp32 = tl.where(tmp9, tmp31, tmp20)
    tmp33 = tmp30 + tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp6, tmp33, tmp34)
    tmp36 = tl.full([1], 0.0, tl.float32)
    tmp37 = tl.where(tmp5, tmp35, tmp36)
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp2, tmp37, tmp38)
    tmp40 = tl.full([1], 0.0, tl.float32)
    tmp41 = tl.where(tmp2, tmp39, tmp40)
    tmp42 = tl.full([1], 15, tl.int64)
    tmp43 = tmp0 < tmp42
    tmp44 = tl.load(in_ptr1 + (x2), tmp43 & xmask, other=0.0)
    tmp45 = -tmp44
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp43, tmp45, tmp46)
    tmp48 = tl.where(tmp43, tmp47, tmp40)
    tmp49 = tmp41 + tmp48
    tmp50 = tl.load(in_ptr1 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp51 = tl.where(tmp2, tmp50, tmp40)
    tmp52 = tmp49 + tmp51
    tmp54 = tl.load(in_ptr2 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp55 = tl.load(in_ptr3 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp56 = (tmp54 / tmp55)
    tmp57 = tl.load(in_ptr4 + (3 + x2), tmp43 & xmask, other=0.0)
    tmp58 = tl.load(in_ptr4 + (x2), tmp43 & xmask, other=0.0)
    tmp59 = tmp57 - tmp58
    tmp60 = tmp56 * tmp59
    tmp61 = -tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp43, tmp61, tmp62)
    tmp64 = tl.where(tmp43, tmp63, tmp40)
    tmp65 = tmp53 + tmp64
    tmp66 = tl.load(in_ptr2 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp67 = tl.load(in_ptr3 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp68 = (tmp66 / tmp67)
    tmp69 = tl.load(in_ptr4 + (x2), tmp2 & xmask, other=0.0)
    tmp70 = tl.load(in_ptr4 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp71 = tmp69 - tmp70
    tmp72 = tmp68 * tmp71
    tmp73 = tl.full(tmp72.shape, 0.0, tmp72.dtype)
    tmp74 = tl.where(tmp2, tmp72, tmp73)
    tmp75 = tl.where(tmp2, tmp74, tmp40)
    tmp76 = tmp65 + tmp75
    tmp77 = tl.full([1], 4e-05, tl.float32)
    tmp78 = tmp52 * tmp77
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp2, tmp78, tmp79)
    tmp81 = tl.where(tmp2, tmp80, tmp40)
    tmp82 = tmp76 + tmp81
    tmp83 = tl.where(tmp9, tmp52, tmp20)
    tmp84 = tl.full([1], 4e-05, tl.float32)
    tmp85 = tmp83 * tmp84
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp6, tmp85, tmp86)
    tmp88 = tl.where(tmp5, tmp87, tmp36)
    tmp89 = tmp82 + tmp88
    tmp90 = tl.full(tmp89.shape, 0.0, tmp89.dtype)
    tmp91 = tl.where(tmp2, tmp89, tmp90)
    tmp92 = tl.where(tmp2, tmp91, tmp40)
    tmp95 = tmp92 * tmp94
    tmp96 = tl.load(in_ptr6 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp97 = tl.load(in_ptr7 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp98 = (tmp96 / tmp97)
    tmp99 = tl.load(in_ptr8 + (3 + x2), tmp43 & xmask, other=0.0)
    tmp100 = tl.load(in_ptr8 + (x2), tmp43 & xmask, other=0.0)
    tmp101 = tmp99 - tmp100
    tmp102 = tmp98 * tmp101
    tmp103 = -tmp102
    tmp104 = tl.full(tmp103.shape, 0.0, tmp103.dtype)
    tmp105 = tl.where(tmp43, tmp103, tmp104)
    tmp106 = tl.where(tmp43, tmp105, tmp40)
    tmp107 = tmp95 + tmp106
    tmp108 = tl.load(in_ptr6 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp109 = tl.load(in_ptr7 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp110 = (tmp108 / tmp109)
    tmp111 = tl.load(in_ptr8 + (x2), tmp2 & xmask, other=0.0)
    tmp112 = tl.load(in_ptr8 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp113 = tmp111 - tmp112
    tmp114 = tmp110 * tmp113
    tmp115 = tl.full(tmp114.shape, 0.0, tmp114.dtype)
    tmp116 = tl.where(tmp2, tmp114, tmp115)
    tmp117 = tl.where(tmp2, tmp116, tmp40)
    tmp118 = tmp107 + tmp117
    tl.store(in_out_ptr0 + (x2), tmp52, xmask)
    tl.store(in_out_ptr1 + (x2), tmp82, xmask)
    tl.store(out_ptr0 + (x2), tmp118, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/qj/cqjodrfwdu3tpo3246m3eslrmtd2hpjuc6o7m2seuc237rplfw7o.py
# Topologically Sorted Source Nodes: [full_default_27, slice_304, slice_310, mul_848, add_752, slice_314, stretch_5, mul_856, mul_857, div_466, neg_212, constant_pad_nd_88, constant_pad_nd_89, add_802, div_488], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.div, aten.neg, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   add_752 => add_752
#   add_802 => add_802
#   constant_pad_nd_88 => constant_pad_nd_88
#   constant_pad_nd_89 => constant_pad_nd_89
#   div_466 => div_466
#   div_488 => div_488
#   full_default_27 => full_default_27
#   mul_848 => mul_848
#   mul_856 => mul_856
#   mul_857 => mul_857
#   neg_212 => neg_212
#   slice_304 => slice_304
#   slice_310 => slice_310
#   slice_314 => slice_314
#   stretch_5 => div_131
# Graph fragment:
#   %add_732 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_732]
#   %add_717 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_717]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_16 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %add_802 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_802]
#   %pow_76 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_76]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_304 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_717, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_80 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_304, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_310 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_80, 1, 1, 16), kwargs = {})
#   %mul_848 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_310, 4e-05), kwargs = {})
#   %slice_scatter_default_86 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_848, 1, 1, 9223372036854775807), kwargs = {})
#   %add_752 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_732, %slice_scatter_default_86), kwargs = {})
#   %slice_314 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_752, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_89 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_314, 1, 1, 9223372036854775807), kwargs = {})
#   %div_131 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_76, 0.019700000000000002), kwargs = {})
#   %mul_856 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_89, %primals_18), kwargs = {})
#   %mul_857 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_856, 8e-05), kwargs = {})
#   %div_466 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_857, %primals_16), kwargs = {})
#   %neg_212 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_466,), kwargs = {})
#   %constant_pad_nd_88 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_212, [0, 0, -1, 0]), kwargs = {})
#   %constant_pad_nd_89 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_466, [0, 0, 0, -1]), kwargs = {})
#   %add_802 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_88, %constant_pad_nd_89), kwargs = {})
#   %div_488 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_802, %div_131), kwargs = {})
#   return %add_802,%div_488
triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_39 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_39', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_39', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_39(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp82 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = 1 + x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (3 + x2), tmp6 & xmask, other=0.0)
    tmp8 = 1 + x1
    tmp9 = tl.full([1], 1, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = tmp10 & tmp6
    tmp12 = 1 + x1
    tmp13 = tl.full([1], 1, tl.int64)
    tmp14 = tmp12 >= tmp13
    tmp15 = tmp14 & tmp11
    tmp16 = tl.load(in_ptr1 + (3 + x2), tmp15 & xmask, other=0.0)
    tmp17 = tl.full([1], 0.0, tl.float32)
    tmp18 = tl.where(tmp14, tmp16, tmp17)
    tmp19 = tl.full([1], 4e-05, tl.float32)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp11, tmp20, tmp21)
    tmp23 = tl.full([1], 0.0, tl.float32)
    tmp24 = tl.where(tmp10, tmp22, tmp23)
    tmp25 = tmp7 + tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp6, tmp25, tmp26)
    tmp28 = tl.full([1], 0.0, tl.float32)
    tmp29 = tl.where(tmp5, tmp27, tmp28)
    tmp30 = tl.load(in_ptr2 + (0))
    tmp31 = tl.broadcast_to(tmp30, [XBLOCK])
    tmp32 = tl.where(tmp2, tmp31, 0.0)
    tmp33 = tmp29 * tmp32
    tmp34 = tl.full([1], 8e-05, tl.float32)
    tmp35 = tmp33 * tmp34
    tmp36 = tl.load(in_ptr3 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = (tmp35 / tmp36)
    tmp38 = -tmp37
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp2, tmp38, tmp39)
    tmp41 = x1
    tmp42 = tl.full([1], 16, tl.int64)
    tmp43 = tmp41 < tmp42
    tmp44 = x1
    tmp45 = tl.full([1], 1, tl.int64)
    tmp46 = tmp44 >= tmp45
    tmp47 = tmp46 & tmp43
    tmp48 = tl.load(in_ptr0 + (x2), tmp47 & xmask, other=0.0)
    tmp49 = x1
    tmp50 = tl.full([1], 1, tl.int64)
    tmp51 = tmp49 >= tmp50
    tmp52 = tmp51 & tmp47
    tmp53 = x1
    tmp54 = tl.full([1], 1, tl.int64)
    tmp55 = tmp53 >= tmp54
    tmp56 = tmp55 & tmp52
    tmp57 = tl.load(in_ptr1 + (x2), tmp56 & xmask, other=0.0)
    tmp58 = tl.full([1], 0.0, tl.float32)
    tmp59 = tl.where(tmp55, tmp57, tmp58)
    tmp60 = tl.full([1], 4e-05, tl.float32)
    tmp61 = tmp59 * tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp52, tmp61, tmp62)
    tmp64 = tl.full([1], 0.0, tl.float32)
    tmp65 = tl.where(tmp51, tmp63, tmp64)
    tmp66 = tmp48 + tmp65
    tmp67 = tl.full(tmp66.shape, 0.0, tmp66.dtype)
    tmp68 = tl.where(tmp47, tmp66, tmp67)
    tmp69 = tl.full([1], 0.0, tl.float32)
    tmp70 = tl.where(tmp46, tmp68, tmp69)
    tmp71 = tl.load(in_ptr2 + (0))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp73 = tl.where(tmp43, tmp72, 0.0)
    tmp74 = tmp70 * tmp73
    tmp75 = tl.full([1], 8e-05, tl.float32)
    tmp76 = tmp74 * tmp75
    tmp77 = tl.load(in_ptr3 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp78 = (tmp76 / tmp77)
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp43, tmp78, tmp79)
    tmp81 = tmp40 + tmp80
    tmp83 = tl.full([1], 50.76142131979695, tl.float32)
    tmp84 = tmp82 * tmp83
    tmp85 = (tmp81 / tmp84)
    tl.store(out_ptr0 + (x2), tmp81, xmask)
    tl.store(out_ptr1 + (x2), tmp85, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/dr/cdrs7jy26wfhcfoblf6dwky6f4x7zlkjhkc66xu2pgkiji76j7km.py
# Topologically Sorted Source Nodes: [full_default_34, getitem_187, getitem_188, edges_5, stretch_5, sum_123, add_753, add_754, div_471, neg_202, mul_865, mul_866, div_474, neg_204, mul_869, sum_127, add_767, add_789, add_790, div_487, neg_213, mul_903, sum_130, add_803, mul_905, matmul_43, tangent_5, mul_907, sum_131, add_806, truediv_132, view_378, squeeze_51, div_490, neg_215, mul_909, sum_132, add_810, div_492, add_811], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.div, aten.sum, aten.add, aten.neg, aten.mul, aten.view, aten.squeeze]
# Source node to ATen node mapping:
#   add_753 => add_753
#   add_754 => add_754
#   add_767 => add_767
#   add_789 => add_789
#   add_790 => add_790
#   add_803 => add_803
#   add_806 => add_806
#   add_810 => add_810
#   add_811 => add_811
#   div_471 => div_471
#   div_474 => div_474
#   div_487 => div_487
#   div_490 => div_490
#   div_492 => div_492
#   edges_5 => sub_94
#   full_default_34 => full_default_34
#   getitem_187 => slice_135
#   getitem_188 => slice_136
#   matmul_43 => view_142
#   mul_865 => mul_865
#   mul_866 => mul_866
#   mul_869 => mul_869
#   mul_903 => mul_903
#   mul_905 => mul_905
#   mul_907 => mul_907
#   mul_909 => mul_909
#   neg_202 => neg_202
#   neg_204 => neg_204
#   neg_213 => neg_213
#   neg_215 => neg_215
#   squeeze_51 => squeeze_51
#   stretch_5 => div_131
#   sum_123 => sum_123
#   sum_127 => sum_127
#   sum_130 => sum_130
#   sum_131 => sum_131
#   sum_132 => sum_132
#   tangent_5 => squeeze_10
#   truediv_132 => div_132
#   view_378 => view_378
# Graph fragment:
#   %mul_852 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_852]
#   %sum_124 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_124]
#   %sum_125 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_125]
#   %add_763 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_763]
#   %div_139 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_139]
#   %pow_76 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_76]
#   %add_767 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_767]
#   %mul_885 : Tensor "f32[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=mul_885]
#   %add_802 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_802]
#   %div_133 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_133]
#   %add_804 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_804]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %bmm_37 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_37]
#   %bmm_125 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_125]
#   %cat_58 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_58]
#   %sum_126 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_126]
#   %div_140 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_140]
#   %mul_225 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_225]
#   %sum_132 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_132]
#   %add_803 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_803]
#   %sum_131 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_131]
#   %full_default_34 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=18] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 1], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_135 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_58, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_136 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_58, 1, 0, -1), kwargs = {})
#   %sub_94 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_135, %slice_136), kwargs = {})
#   %div_131 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_76, 0.019700000000000002), kwargs = {})
#   %sum_123 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_852, [2], True), kwargs = {})
#   %add_753 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_123, %sum_124), kwargs = {})
#   %add_754 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_753, %sum_125), kwargs = {})
#   %div_471 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_140, %mul_225), kwargs = {})
#   %neg_202 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_126,), kwargs = {})
#   %mul_865 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_202, %div_471), kwargs = {})
#   %mul_866 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_865, 0.019700000000000002), kwargs = {})
#   %div_474 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_139, %div_131), kwargs = {})
#   %neg_204 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_763,), kwargs = {})
#   %mul_869 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_204, %div_474), kwargs = {})
#   %sum_127 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_869, [2], True), kwargs = {})
#   %add_767 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_754, %sum_127), kwargs = {})
#   %slice_scatter_default_92 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_34, %mul_885, 1, 0, -1), kwargs = {})
#   %add_789 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_767, %slice_scatter_default_92), kwargs = {})
#   %slice_scatter_default_93 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_34, %mul_885, 1, 1, 9223372036854775807), kwargs = {})
#   %add_790 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_789, %slice_scatter_default_93), kwargs = {})
#   %div_487 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_133, %div_131), kwargs = {})
#   %neg_213 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_802,), kwargs = {})
#   %mul_903 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_213, %div_487), kwargs = {})
#   %sum_130 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_903, [2], True), kwargs = {})
#   %add_803 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_790, %sum_130), kwargs = {})
#   %mul_905 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_804, %primals_13), kwargs = {})
#   %view_142 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_37, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_10 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_142, -1), kwargs = {})
#   %mul_907 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_905, %squeeze_10), kwargs = {})
#   %sum_131 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_907, [2], True), kwargs = {})
#   %add_806 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_803, %sum_131), kwargs = {})
#   %div_132 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_94, %pow_76), kwargs = {})
#   %view_378 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_125, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_51 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_378, -1), kwargs = {})
#   %div_490 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_132, %pow_76), kwargs = {})
#   %neg_215 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%squeeze_51,), kwargs = {})
#   %mul_909 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_215, %div_490), kwargs = {})
#   %sum_132 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_909, [2], True), kwargs = {})
#   %add_810 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_866, %sum_132), kwargs = {})
#   %div_492 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_806, 0.019700000000000002), kwargs = {})
#   %add_811 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_810, %div_492), kwargs = {})
#   return %add_767,%add_803,%sum_131,%sum_132,%add_811
triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_40 = async_compile.triton('triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_40', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 41, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 592}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_40(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp7 = tl.load(in_ptr1 + (x0), xmask)
    tmp9 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr3 + (3*x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask)
    tmp17 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr3 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr3 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr6 + (3*x0), xmask, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr6 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp53 = tl.load(in_ptr6 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp60 = tl.load(in_ptr8 + (3*x0), xmask, eviction_policy='evict_last')
    tmp61 = tl.load(in_ptr9 + (0))
    tmp62 = tl.broadcast_to(tmp61, [XBLOCK])
    tmp64 = tl.load(in_ptr10 + (3*x0), xmask, eviction_policy='evict_last')
    tmp66 = tl.load(in_ptr8 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp67 = tl.load(in_ptr9 + (1))
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK])
    tmp70 = tl.load(in_ptr10 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp73 = tl.load(in_ptr8 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp74 = tl.load(in_ptr9 + (2))
    tmp75 = tl.broadcast_to(tmp74, [XBLOCK])
    tmp77 = tl.load(in_ptr10 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp80 = tl.load(in_ptr11 + (3*x0), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr12 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp83 = tl.load(in_ptr12 + (3*x0), xmask, eviction_policy='evict_last')
    tmp88 = tl.load(in_ptr11 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp90 = tl.load(in_ptr12 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp91 = tl.load(in_ptr12 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp97 = tl.load(in_ptr11 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr12 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp100 = tl.load(in_ptr12 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp106 = tl.load(in_ptr13 + (x0), xmask)
    tmp108 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp109 = tl.load(in_ptr14 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 + tmp7
    tmp10 = -tmp9
    tmp13 = tl.full([1], 50.76142131979695, tl.float32)
    tmp14 = tmp12 * tmp13
    tmp15 = (tmp11 / tmp14)
    tmp16 = tmp10 * tmp15
    tmp18 = -tmp17
    tmp20 = (tmp19 / tmp14)
    tmp21 = tmp18 * tmp20
    tmp22 = tmp16 + tmp21
    tmp24 = -tmp23
    tmp26 = (tmp25 / tmp14)
    tmp27 = tmp24 * tmp26
    tmp28 = tmp22 + tmp27
    tmp29 = tmp8 + tmp28
    tmp30 = x0
    tmp31 = tl.full([1], 14, tl.int64)
    tmp32 = tmp30 < tmp31
    tmp33 = tl.load(in_ptr5 + (x0), tmp32 & xmask, other=0.0)
    tmp34 = tl.full([1], 0.0, tl.float32)
    tmp35 = tl.where(tmp32, tmp33, tmp34)
    tmp36 = tmp29 + tmp35
    tmp37 = tl.full([1], 1, tl.int64)
    tmp38 = tmp30 >= tmp37
    tmp39 = tl.load(in_ptr5 + ((-1) + x0), tmp38 & xmask, other=0.0)
    tmp40 = tl.where(tmp38, tmp39, tmp34)
    tmp41 = tmp36 + tmp40
    tmp43 = -tmp42
    tmp45 = (tmp44 / tmp14)
    tmp46 = tmp43 * tmp45
    tmp48 = -tmp47
    tmp50 = (tmp49 / tmp14)
    tmp51 = tmp48 * tmp50
    tmp52 = tmp46 + tmp51
    tmp54 = -tmp53
    tmp56 = (tmp55 / tmp14)
    tmp57 = tmp54 * tmp56
    tmp58 = tmp52 + tmp57
    tmp59 = tmp41 + tmp58
    tmp63 = tmp60 * tmp62
    tmp65 = tmp63 * tmp64
    tmp69 = tmp66 * tmp68
    tmp71 = tmp69 * tmp70
    tmp72 = tmp65 + tmp71
    tmp76 = tmp73 * tmp75
    tmp78 = tmp76 * tmp77
    tmp79 = tmp72 + tmp78
    tmp81 = -tmp80
    tmp84 = tmp82 - tmp83
    tmp85 = (tmp84 / tmp12)
    tmp86 = (tmp85 / tmp12)
    tmp87 = tmp81 * tmp86
    tmp89 = -tmp88
    tmp92 = tmp90 - tmp91
    tmp93 = (tmp92 / tmp12)
    tmp94 = (tmp93 / tmp12)
    tmp95 = tmp89 * tmp94
    tmp96 = tmp87 + tmp95
    tmp98 = -tmp97
    tmp101 = tmp99 - tmp100
    tmp102 = (tmp101 / tmp12)
    tmp103 = (tmp102 / tmp12)
    tmp104 = tmp98 * tmp103
    tmp105 = tmp96 + tmp104
    tmp107 = -tmp106
    tmp110 = (tmp108 / tmp109)
    tmp111 = tmp107 * tmp110
    tmp112 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp113 = tmp111 * tmp112
    tmp114 = tmp113 + tmp105
    tmp115 = tmp59 + tmp79
    tmp116 = tmp115 * tmp13
    tmp117 = tmp114 + tmp116
    tl.store(in_out_ptr1 + (x0), tmp117, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/73/c73neotwhy6phaylddd4xyavfl5su3rjwf7tqbbnbhlefvcb4kpz.py
# Topologically Sorted Source Nodes: [full_default_21, full_default_26, full_default_41, stretch_6, getitem_229, getitem_230, add_147, joint_stretch_6, pow_13, div_427, mul_777, neg_176, slice_305, mul_825, add_733, getitem_187, getitem_188, edges_5, stretch_5, div_471, neg_202, mul_865, div_472, mul_866, expand_211, mul_868, getitem_194, getitem_195, add_124, joint_stretch_5, pow_11, div_478, mul_884, neg_207, add_806, truediv_132, view_378, squeeze_51, div_491, add_809, add_810, div_492, add_811, eq_34, where_124, mul_910, add_812, slice_319, mul_932, add_830], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.select_backward, aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sub, aten.expand, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
# Source node to ATen node mapping:
#   add_124 => add_184
#   add_147 => add_219
#   add_733 => add_733
#   add_806 => add_806
#   add_809 => add_809
#   add_810 => add_810
#   add_811 => add_811
#   add_812 => add_812
#   add_830 => add_830
#   div_427 => div_427
#   div_471 => div_471
#   div_472 => div_472
#   div_478 => div_478
#   div_491 => div_491
#   div_492 => div_492
#   edges_5 => sub_94
#   eq_34 => eq_34
#   expand_211 => expand_211
#   full_default_21 => full_default_21
#   full_default_26 => full_default_26
#   full_default_41 => full_default_41
#   getitem_187 => slice_135
#   getitem_188 => slice_136
#   getitem_194 => slice_139
#   getitem_195 => slice_140
#   getitem_229 => slice_164
#   getitem_230 => slice_165
#   joint_stretch_5 => mul_215
#   joint_stretch_6 => mul_255
#   mul_777 => mul_777
#   mul_825 => mul_825
#   mul_865 => mul_865
#   mul_866 => mul_866
#   mul_868 => mul_868
#   mul_884 => mul_884
#   mul_910 => mul_910
#   mul_932 => mul_932
#   neg_176 => neg_176
#   neg_202 => neg_202
#   neg_207 => neg_207
#   pow_11 => pow_79
#   pow_13 => pow_93
#   slice_305 => slice_305
#   slice_319 => slice_319
#   squeeze_51 => squeeze_51
#   stretch_5 => div_131
#   stretch_6 => div_156
#   truediv_132 => div_132
#   view_378 => view_378
#   where_124 => where_124
# Graph fragment:
#   %sum_126 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_126]
#   %mul_225 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_225]
#   %sub_104 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_104]
#   %bmm_125 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_125]
#   %pow_76 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_76]
#   %add_811 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=add_811]
#   %cat_58 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_58]
#   %add_690 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=add_690]
#   %pow_90 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_90]
#   %primals_14 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %add_787 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=add_787]
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=149] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_41 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=37] = call_function[target=torch.ops.aten.full.default](args = ([1, 14, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_156 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_90, 0.019700000000000002), kwargs = {})
#   %slice_164 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_156, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_165 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_156, 1, 0, -1), kwargs = {})
#   %add_219 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_164, %slice_165), kwargs = {})
#   %mul_255 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_219, 0.5), kwargs = {})
#   %pow_93 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_255, 3), kwargs = {})
#   %div_427 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_690, %pow_93), kwargs = {})
#   %mul_777 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_427, %primals_14), kwargs = {})
#   %neg_176 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_777,), kwargs = {})
#   %slice_305 : Tensor "f32[1, 14, 2][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%neg_176, 2, 0, 2), kwargs = {})
#   %mul_825 : Tensor "f32[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_305, 0.5), kwargs = {})
#   %slice_scatter_default_81 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_41, %mul_825, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_82 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_81, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_83 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_81, 1, 0, -1), kwargs = {})
#   %add_733 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_82, %slice_scatter_default_83), kwargs = {})
#   %slice_135 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_58, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_136 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_58, 1, 0, -1), kwargs = {})
#   %sub_94 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_135, %slice_136), kwargs = {})
#   %div_131 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_76, 0.019700000000000002), kwargs = {})
#   %div_471 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_140, %mul_225), kwargs = {})
#   %neg_202 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%sum_126,), kwargs = {})
#   %mul_865 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%neg_202, %div_471), kwargs = {})
#   %div_472 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_126, %mul_225), kwargs = {})
#   %mul_866 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_865, 0.019700000000000002), kwargs = {})
#   %expand_211 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_472, [1, 15, 3]), kwargs = {})
#   %mul_868 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_211, %sub_104), kwargs = {})
#   %slice_139 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_131, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_140 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_131, 1, 0, -1), kwargs = {})
#   %add_184 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_139, %slice_140), kwargs = {})
#   %mul_215 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_184, 0.5), kwargs = {})
#   %pow_79 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_215, 3), kwargs = {})
#   %div_478 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_787, %pow_79), kwargs = {})
#   %mul_884 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_478, %primals_14), kwargs = {})
#   %neg_207 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_884,), kwargs = {})
#   %add_806 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_803, %sum_131), kwargs = {})
#   %div_132 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_94, %pow_76), kwargs = {})
#   %view_378 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_125, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_51 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_378, -1), kwargs = {})
#   %div_491 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_51, %pow_76), kwargs = {})
#   %add_809 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_868, %div_491), kwargs = {})
#   %add_810 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_866, %sum_132), kwargs = {})
#   %div_492 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_806, 0.019700000000000002), kwargs = {})
#   %add_811 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_810, %div_492), kwargs = {})
#   %eq_34 : Tensor "b8[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%pow_76, 0), kwargs = {})
#   %where_124 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_34, %full_default_21, %div_132), kwargs = {})
#   %mul_910 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_811, %where_124), kwargs = {})
#   %add_812 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_809, %mul_910), kwargs = {})
#   %slice_319 : Tensor "f32[1, 14, 2][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%neg_207, 2, 0, 2), kwargs = {})
#   %mul_932 : Tensor "f32[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_319, 0.5), kwargs = {})
#   %slice_scatter_default_102 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_41, %mul_932, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_103 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_102, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_104 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_102, 1, 0, -1), kwargs = {})
#   %add_830 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_103, %slice_scatter_default_104), kwargs = {})
#   return %add_812,%add_733,%add_830
triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_41 = async_compile.triton('triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 22, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2808}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_41(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp6 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (3 + x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp7 = (tmp5 / tmp6)
    tmp8 = tmp4 + tmp7
    tmp10 = tl.full([1], 0.0, tl.float32)
    tmp11 = tmp6 == tmp10
    tmp14 = tmp12 - tmp13
    tmp15 = (tmp14 / tmp6)
    tmp16 = tl.where(tmp11, tmp10, tmp15)
    tmp17 = tmp9 * tmp16
    tmp18 = tmp8 + tmp17
    tmp19 = x1
    tmp20 = tl.full([1], 1, tl.int64)
    tmp21 = tmp19 >= tmp20
    tmp22 = x0
    tmp23 = tl.full([1], 1, tl.int64)
    tmp24 = tmp22 >= tmp23
    tmp25 = tmp24 & tmp21
    tmp26 = tl.load(in_ptr6 + ((-4) + x2), tmp25 & xmask, other=0.0)
    tmp27 = tl.load(in_ptr7 + (x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.full([1], 50.76142131979695, tl.float32)
    tmp29 = tmp27 * tmp28
    tmp30 = tl.load(in_ptr7 + ((-1) + x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp30 * tmp28
    tmp32 = tmp29 + tmp31
    tmp33 = tl.full([1], 0.5, tl.float32)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 * tmp34
    tmp36 = tmp35 * tmp34
    tmp37 = (tmp26 / tmp36)
    tmp38 = tl.load(in_ptr8 + ((-4) + x2), tmp25 & xmask, other=0.0)
    tmp39 = tmp37 * tmp38
    tmp40 = -tmp39
    tmp41 = tmp40 * tmp33
    tmp42 = tl.full(tmp41.shape, 0.0, tmp41.dtype)
    tmp43 = tl.where(tmp25, tmp41, tmp42)
    tmp44 = tl.full([1], 0.0, tl.float32)
    tmp45 = tl.where(tmp24, tmp43, tmp44)
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp21, tmp45, tmp46)
    tmp48 = tl.where(tmp21, tmp47, tmp10)
    tmp49 = tl.full([1], 14, tl.int64)
    tmp50 = tmp19 < tmp49
    tmp51 = x0
    tmp52 = tl.full([1], 1, tl.int64)
    tmp53 = tmp51 >= tmp52
    tmp54 = tmp53 & tmp50
    tmp55 = tl.load(in_ptr6 + ((-1) + x2), tmp54 & xmask, other=0.0)
    tmp56 = tl.load(in_ptr7 + (1 + x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp57 = tl.full([1], 50.76142131979695, tl.float32)
    tmp58 = tmp56 * tmp57
    tmp59 = tl.load(in_ptr7 + (x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp60 = tmp59 * tmp57
    tmp61 = tmp58 + tmp60
    tmp62 = tl.full([1], 0.5, tl.float32)
    tmp63 = tmp61 * tmp62
    tmp64 = tmp63 * tmp63
    tmp65 = tmp64 * tmp63
    tmp66 = (tmp55 / tmp65)
    tmp67 = tl.load(in_ptr8 + ((-1) + x2), tmp54 & xmask, other=0.0)
    tmp68 = tmp66 * tmp67
    tmp69 = -tmp68
    tmp70 = tmp69 * tmp62
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp54, tmp70, tmp71)
    tmp73 = tl.full([1], 0.0, tl.float32)
    tmp74 = tl.where(tmp53, tmp72, tmp73)
    tmp75 = tl.full(tmp74.shape, 0.0, tmp74.dtype)
    tmp76 = tl.where(tmp50, tmp74, tmp75)
    tmp77 = tl.where(tmp50, tmp76, tmp10)
    tmp78 = tmp48 + tmp77
    tmp79 = tl.load(in_ptr9 + ((-4) + x2), tmp25 & xmask, other=0.0)
    tmp80 = tl.load(in_ptr3 + (x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp81 = tmp80 * tmp28
    tmp82 = tl.load(in_ptr3 + ((-1) + x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp83 = tmp82 * tmp28
    tmp84 = tmp81 + tmp83
    tmp85 = tmp84 * tmp33
    tmp86 = tmp85 * tmp85
    tmp87 = tmp86 * tmp85
    tmp88 = (tmp79 / tmp87)
    tmp89 = tmp88 * tmp38
    tmp90 = -tmp89
    tmp91 = tmp90 * tmp33
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp25, tmp91, tmp92)
    tmp94 = tl.where(tmp24, tmp93, tmp44)
    tmp95 = tl.full(tmp94.shape, 0.0, tmp94.dtype)
    tmp96 = tl.where(tmp21, tmp94, tmp95)
    tmp97 = tl.where(tmp21, tmp96, tmp10)
    tmp98 = tl.load(in_ptr9 + ((-1) + x2), tmp54 & xmask, other=0.0)
    tmp99 = tl.load(in_ptr3 + (1 + x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp100 = tmp99 * tmp57
    tmp101 = tl.load(in_ptr3 + (x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp102 = tmp101 * tmp57
    tmp103 = tmp100 + tmp102
    tmp104 = tmp103 * tmp62
    tmp105 = tmp104 * tmp104
    tmp106 = tmp105 * tmp104
    tmp107 = (tmp98 / tmp106)
    tmp108 = tmp107 * tmp67
    tmp109 = -tmp108
    tmp110 = tmp109 * tmp62
    tmp111 = tl.full(tmp110.shape, 0.0, tmp110.dtype)
    tmp112 = tl.where(tmp54, tmp110, tmp111)
    tmp113 = tl.where(tmp53, tmp112, tmp73)
    tmp114 = tl.full(tmp113.shape, 0.0, tmp113.dtype)
    tmp115 = tl.where(tmp50, tmp113, tmp114)
    tmp116 = tl.where(tmp50, tmp115, tmp10)
    tmp117 = tmp97 + tmp116
    tl.store(in_out_ptr0 + (x2), tmp18, xmask)
    tl.store(out_ptr0 + (x2), tmp78, xmask)
    tl.store(out_ptr1 + (x2), tmp117, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ki/ckiyutjcx5l7bxita6gxcurdnv2id27kzlvmweua35agzudkohth.py
# Topologically Sorted Source Nodes: [full_default_27, slice_304, slice_310, neg_216, add_813, add_814, slice_318, mul_931, add_829, slice_324, mul_955, add_849], Original ATen: [aten.slice_backward, aten.slice, aten.neg, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add_813 => add_813
#   add_814 => add_814
#   add_829 => add_829
#   add_849 => add_849
#   full_default_27 => full_default_27
#   mul_931 => mul_931
#   mul_955 => mul_955
#   neg_216 => neg_216
#   slice_304 => slice_304
#   slice_310 => slice_310
#   slice_318 => slice_318
#   slice_324 => slice_324
# Graph fragment:
#   %add_766 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_766]
#   %add_717 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_717]
#   %add_812 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_812]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_304 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_717, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_80 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_304, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_310 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_80, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_87 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_310, 1, 1, 9223372036854775807), kwargs = {})
#   %neg_216 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_812,), kwargs = {})
#   %slice_scatter_default_96 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_216, 1, 0, -1), kwargs = {})
#   %add_813 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_87, %slice_scatter_default_96), kwargs = {})
#   %slice_scatter_default_97 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_812, 1, 1, 9223372036854775807), kwargs = {})
#   %add_814 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_813, %slice_scatter_default_97), kwargs = {})
#   %slice_318 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_814, 1, 1, 16), kwargs = {})
#   %mul_931 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_318, 4e-05), kwargs = {})
#   %slice_scatter_default_100 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_931, 1, 1, 9223372036854775807), kwargs = {})
#   %add_829 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_766, %slice_scatter_default_100), kwargs = {})
#   %slice_scatter_default_101 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_318, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_324 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_101, 1, 1, 16), kwargs = {})
#   %mul_955 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_324, 4e-05), kwargs = {})
#   %slice_scatter_default_107 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_955, 1, 1, 9223372036854775807), kwargs = {})
#   %add_849 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_829, %slice_scatter_default_107), kwargs = {})
#   return %add_849
triton_poi_fused_add_mul_neg_slice_slice_backward_42 = async_compile.triton('triton_poi_fused_add_mul_neg_slice_slice_backward_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_slice_slice_backward_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1128}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_slice_slice_backward_42(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = x1
    tmp2 = tl.full([1], 1, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp3
    tmp8 = x1
    tmp9 = tl.full([1], 1, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = tmp10 & tmp7
    tmp12 = tl.load(in_ptr0 + (x2), tmp11 & xmask, other=0.0)
    tmp13 = tl.full([1], 0.0, tl.float32)
    tmp14 = tl.where(tmp10, tmp12, tmp13)
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp7, tmp14, tmp15)
    tmp17 = tl.full([1], 0.0, tl.float32)
    tmp18 = tl.where(tmp6, tmp16, tmp17)
    tmp19 = tl.full([1], 15, tl.int64)
    tmp20 = tmp4 < tmp19
    tmp21 = tmp20 & tmp3
    tmp22 = tl.load(in_ptr1 + (x2), tmp21 & xmask, other=0.0)
    tmp23 = -tmp22
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp21, tmp23, tmp24)
    tmp26 = tl.where(tmp20, tmp25, tmp17)
    tmp27 = tmp18 + tmp26
    tmp28 = tl.load(in_ptr1 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp29 = tl.where(tmp6, tmp28, tmp17)
    tmp30 = tmp27 + tmp29
    tmp31 = tl.full([1], 4e-05, tl.float32)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp3, tmp32, tmp33)
    tmp35 = tl.full([1], 0.0, tl.float32)
    tmp36 = tl.where(tmp3, tmp34, tmp35)
    tmp37 = tmp0 + tmp36
    tmp38 = x1
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 >= tmp39
    tmp41 = tmp40 & tmp11
    tmp42 = tl.load(in_ptr0 + (x2), tmp41 & xmask, other=0.0)
    tmp43 = tl.full([1], 0.0, tl.float32)
    tmp44 = tl.where(tmp40, tmp42, tmp43)
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp11, tmp44, tmp45)
    tmp47 = tl.where(tmp10, tmp46, tmp13)
    tmp48 = tl.full([1], 15, tl.int64)
    tmp49 = tmp8 < tmp48
    tmp50 = tmp49 & tmp7
    tmp51 = tl.load(in_ptr1 + (x2), tmp50 & xmask, other=0.0)
    tmp52 = -tmp51
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp50, tmp52, tmp53)
    tmp55 = tl.where(tmp49, tmp54, tmp13)
    tmp56 = tmp47 + tmp55
    tmp57 = tl.load(in_ptr1 + ((-3) + x2), tmp11 & xmask, other=0.0)
    tmp58 = tl.where(tmp10, tmp57, tmp13)
    tmp59 = tmp56 + tmp58
    tmp60 = tl.full(tmp59.shape, 0.0, tmp59.dtype)
    tmp61 = tl.where(tmp7, tmp59, tmp60)
    tmp62 = tl.where(tmp6, tmp61, tmp17)
    tmp63 = tmp62 * tmp31
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp3, tmp63, tmp64)
    tmp66 = tl.where(tmp3, tmp65, tmp35)
    tmp67 = tmp37 + tmp66
    tl.store(in_out_ptr0 + (x2), tmp67, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/um/cumo5hdtzsty3ry3wcp5g2hzme33ejx5pds6yvyqpyzcx4y3e6n7.py
# Topologically Sorted Source Nodes: [full_default_27, slice_328, stretch_4, mul_963, mul_964, div_517, neg_243, constant_pad_nd_94, constant_pad_nd_95, add_899, div_539], Original ATen: [aten.slice_backward, aten.slice, aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add]
# Source node to ATen node mapping:
#   add_899 => add_899
#   constant_pad_nd_94 => constant_pad_nd_94
#   constant_pad_nd_95 => constant_pad_nd_95
#   div_517 => div_517
#   div_539 => div_539
#   full_default_27 => full_default_27
#   mul_963 => mul_963
#   mul_964 => mul_964
#   neg_243 => neg_243
#   slice_328 => slice_328
#   stretch_4 => div_106
# Graph fragment:
#   %add_849 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_849]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_16 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %add_899 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_899]
#   %pow_62 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_62]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_328 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_849, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_110 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_328, 1, 1, 9223372036854775807), kwargs = {})
#   %div_106 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_62, 0.019700000000000002), kwargs = {})
#   %mul_963 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_110, %primals_18), kwargs = {})
#   %mul_964 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_963, 8e-05), kwargs = {})
#   %div_517 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_964, %primals_16), kwargs = {})
#   %neg_243 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_517,), kwargs = {})
#   %constant_pad_nd_94 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_243, [0, 0, -1, 0]), kwargs = {})
#   %constant_pad_nd_95 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_517, [0, 0, 0, -1]), kwargs = {})
#   %add_899 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_94, %constant_pad_nd_95), kwargs = {})
#   %div_539 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_899, %div_106), kwargs = {})
#   return %add_899,%div_539
triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1080}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp42 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = 1 + x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (3 + x2), tmp6 & xmask, other=0.0)
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.where(tmp5, tmp7, tmp8)
    tmp10 = tl.load(in_ptr1 + (0))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp12 = tl.where(tmp2, tmp11, 0.0)
    tmp13 = tmp9 * tmp12
    tmp14 = tl.full([1], 8e-05, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.load(in_ptr2 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = (tmp15 / tmp16)
    tmp18 = -tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp2, tmp18, tmp19)
    tmp21 = x1
    tmp22 = tl.full([1], 16, tl.int64)
    tmp23 = tmp21 < tmp22
    tmp24 = x1
    tmp25 = tl.full([1], 1, tl.int64)
    tmp26 = tmp24 >= tmp25
    tmp27 = tmp26 & tmp23
    tmp28 = tl.load(in_ptr0 + (x2), tmp27 & xmask, other=0.0)
    tmp29 = tl.full([1], 0.0, tl.float32)
    tmp30 = tl.where(tmp26, tmp28, tmp29)
    tmp31 = tl.load(in_ptr1 + (0))
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK])
    tmp33 = tl.where(tmp23, tmp32, 0.0)
    tmp34 = tmp30 * tmp33
    tmp35 = tl.full([1], 8e-05, tl.float32)
    tmp36 = tmp34 * tmp35
    tmp37 = tl.load(in_ptr2 + (x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = (tmp36 / tmp37)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp23, tmp38, tmp39)
    tmp41 = tmp20 + tmp40
    tmp43 = tl.full([1], 50.76142131979695, tl.float32)
    tmp44 = tmp42 * tmp43
    tmp45 = (tmp41 / tmp44)
    tl.store(out_ptr0 + (x2), tmp41, xmask)
    tl.store(out_ptr1 + (x2), tmp45, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/vz/cvz2mxte4qzwi7fndgc2nseuqqmyxfaxyhzycwt3okskmwkbzpdy.py
# Topologically Sorted Source Nodes: [full_default_27, slice_328, getitem_152, getitem_153, edges_4, mul_963, div_523, expand_216, mul_974, neg_234, add_862, add_863], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.mul, aten.div, aten.expand, aten.neg, aten.add]
# Source node to ATen node mapping:
#   add_862 => add_862
#   add_863 => add_863
#   div_523 => div_523
#   edges_4 => sub_76
#   expand_216 => expand_216
#   full_default_27 => full_default_27
#   getitem_152 => slice_110
#   getitem_153 => slice_111
#   mul_963 => mul_963
#   mul_974 => mul_974
#   neg_234 => neg_234
#   slice_328 => slice_328
# Graph fragment:
#   %add_849 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_849]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %sum_141 : Tensor "f32[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_141]
#   %mul_185 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_185]
#   %cat_47 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_47]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_328 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_849, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_110 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_328, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_110 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_47, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_111 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_47, 1, 0, -1), kwargs = {})
#   %sub_76 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_110, %slice_111), kwargs = {})
#   %mul_963 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_110, %primals_18), kwargs = {})
#   %div_523 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_141, %mul_185), kwargs = {})
#   %expand_216 : Tensor "f32[1, 15, 3][15, 1, 0]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%div_523, [1, 15, 3]), kwargs = {})
#   %mul_974 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_216, %sub_76), kwargs = {})
#   %neg_234 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_974,), kwargs = {})
#   %slice_scatter_default_111 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_234, 1, 0, -1), kwargs = {})
#   %add_862 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_963, %slice_scatter_default_111), kwargs = {})
#   %slice_scatter_default_112 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %mul_974, 1, 1, 9223372036854775807), kwargs = {})
#   %add_863 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_862, %slice_scatter_default_112), kwargs = {})
#   return %add_863
triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_44 = async_compile.triton('triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_44', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_44(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp6 = tl.load(in_ptr0 + (0))
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_out_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.full([1], 0.0, tl.float32)
    tmp5 = tl.where(tmp2, tmp3, tmp4)
    tmp8 = tmp5 * tmp7
    tmp9 = tl.full([1], 15, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (x1), tmp10 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr2 + (x1), tmp10 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tl.load(in_ptr3 + (3 + x2), tmp10 & xmask, other=0.0)
    tmp15 = tl.load(in_ptr3 + (x2), tmp10 & xmask, other=0.0)
    tmp16 = tmp14 - tmp15
    tmp17 = tmp13 * tmp16
    tmp18 = -tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp10, tmp18, tmp19)
    tmp21 = tl.where(tmp10, tmp20, tmp4)
    tmp22 = tmp8 + tmp21
    tmp23 = tl.load(in_ptr1 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr2 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = (tmp23 / tmp24)
    tmp26 = tl.load(in_ptr3 + (x2), tmp2 & xmask, other=0.0)
    tmp27 = tl.load(in_ptr3 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp28 = tmp26 - tmp27
    tmp29 = tmp25 * tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp2, tmp29, tmp30)
    tmp32 = tl.where(tmp2, tmp31, tmp4)
    tmp33 = tmp22 + tmp32
    tl.store(in_out_ptr0 + (x2), tmp33, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/qo/cqoplvdbxz6p7mxb2bjj2zzo6mvbrf4b2l2jt5cssxetaz25vsml.py
# Topologically Sorted Source Nodes: [full_default_27, slice_304, slice_310, neg_216, add_813, add_814, slice_318, slice_324, neg_247, add_910, add_911], Original ATen: [aten.slice_backward, aten.slice, aten.neg, aten.add]
# Source node to ATen node mapping:
#   add_813 => add_813
#   add_814 => add_814
#   add_910 => add_910
#   add_911 => add_911
#   full_default_27 => full_default_27
#   neg_216 => neg_216
#   neg_247 => neg_247
#   slice_304 => slice_304
#   slice_310 => slice_310
#   slice_318 => slice_318
#   slice_324 => slice_324
# Graph fragment:
#   %add_717 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_717]
#   %add_812 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_812]
#   %add_909 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_909]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_304 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_717, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_80 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_304, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_310 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_80, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_87 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_310, 1, 1, 9223372036854775807), kwargs = {})
#   %neg_216 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_812,), kwargs = {})
#   %slice_scatter_default_96 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_216, 1, 0, -1), kwargs = {})
#   %add_813 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_87, %slice_scatter_default_96), kwargs = {})
#   %slice_scatter_default_97 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_812, 1, 1, 9223372036854775807), kwargs = {})
#   %add_814 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_813, %slice_scatter_default_97), kwargs = {})
#   %slice_318 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_814, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_101 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_318, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_324 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_101, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_108 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_324, 1, 1, 9223372036854775807), kwargs = {})
#   %neg_247 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_909,), kwargs = {})
#   %slice_scatter_default_117 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %neg_247, 1, 0, -1), kwargs = {})
#   %add_910 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_108, %slice_scatter_default_117), kwargs = {})
#   %slice_scatter_default_118 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %add_909, 1, 1, 9223372036854775807), kwargs = {})
#   %add_911 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_910, %slice_scatter_default_118), kwargs = {})
#   return %add_911
triton_poi_fused_add_neg_slice_slice_backward_45 = async_compile.triton('triton_poi_fused_add_neg_slice_slice_backward_45', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_neg_slice_slice_backward_45', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1296}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_neg_slice_slice_backward_45(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = x1
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp9 & tmp6
    tmp11 = x1
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 >= tmp12
    tmp14 = tmp13 & tmp10
    tmp15 = tl.load(in_out_ptr0 + (x2), tmp14 & xmask, other=0.0)
    tmp16 = tl.full([1], 0.0, tl.float32)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp10, tmp17, tmp18)
    tmp20 = tl.full([1], 0.0, tl.float32)
    tmp21 = tl.where(tmp9, tmp19, tmp20)
    tmp22 = tl.full([1], 15, tl.int64)
    tmp23 = tmp7 < tmp22
    tmp24 = tmp23 & tmp6
    tmp25 = tl.load(in_ptr0 + (x2), tmp24 & xmask, other=0.0)
    tmp26 = -tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp24, tmp26, tmp27)
    tmp29 = tl.where(tmp23, tmp28, tmp20)
    tmp30 = tmp21 + tmp29
    tmp31 = tl.load(in_ptr0 + ((-3) + x2), tmp10 & xmask, other=0.0)
    tmp32 = tl.where(tmp9, tmp31, tmp20)
    tmp33 = tmp30 + tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp6, tmp33, tmp34)
    tmp36 = tl.full([1], 0.0, tl.float32)
    tmp37 = tl.where(tmp5, tmp35, tmp36)
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp2, tmp37, tmp38)
    tmp40 = tl.full([1], 0.0, tl.float32)
    tmp41 = tl.where(tmp2, tmp39, tmp40)
    tmp42 = tl.full([1], 15, tl.int64)
    tmp43 = tmp0 < tmp42
    tmp44 = tl.load(in_ptr1 + (x2), tmp43 & xmask, other=0.0)
    tmp45 = -tmp44
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp43, tmp45, tmp46)
    tmp48 = tl.where(tmp43, tmp47, tmp40)
    tmp49 = tmp41 + tmp48
    tmp50 = tl.load(in_ptr1 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp51 = tl.where(tmp2, tmp50, tmp40)
    tmp52 = tmp49 + tmp51
    tl.store(in_out_ptr0 + (x2), tmp52, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/zp/czped5bfa23ugvblc27xwt4kmbjlpt2itxtawjzn2hynijcopmc3.py
# Topologically Sorted Source Nodes: [full_default_26, squeeze_80, squeeze_81, unsqueeze_426, expand_234, pow_239, mul_1356, mul_1357, add_1215, mul_1358, add_1216, squeeze_83, squeeze_84, unsqueeze_430, expand_235, mul_1381, add_1235, mul_1382, add_1236, slice_382, mul_1384, div_720], Original ATen: [aten.slice_backward, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice, aten.div]
# Source node to ATen node mapping:
#   add_1215 => add_1215
#   add_1216 => add_1216
#   add_1235 => add_1235
#   add_1236 => add_1236
#   div_720 => div_720
#   expand_234 => expand_234
#   expand_235 => expand_235
#   full_default_26 => full_default_26
#   mul_1356 => mul_1356
#   mul_1357 => mul_1357
#   mul_1358 => mul_1358
#   mul_1381 => mul_1381
#   mul_1382 => mul_1382
#   mul_1384 => mul_1384
#   pow_239 => pow_239
#   slice_382 => slice_382
#   squeeze_80 => squeeze_80
#   squeeze_81 => squeeze_81
#   squeeze_83 => squeeze_83
#   squeeze_84 => squeeze_84
#   unsqueeze_426 => unsqueeze_426
#   unsqueeze_430 => unsqueeze_430
# Graph fragment:
#   %add_1156 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_1156]
#   %add_1211 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_1211]
#   %mul_35 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_35]
#   %cat_127 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_127]
#   %add_1231 : Tensor "f32[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=add_1231]
#   %cat_128 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_128]
#   %pow_10 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_10]
#   %primals_15 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %squeeze_80 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_1211, 3), kwargs = {})
#   %squeeze_81 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_80, 2), kwargs = {})
#   %unsqueeze_426 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_81, -1), kwargs = {})
#   %expand_234 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_426, [1, 14, 3]), kwargs = {})
#   %pow_239 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_35, 1.0), kwargs = {})
#   %mul_1356 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Scalar](args = (%pow_239, 2.0), kwargs = {})
#   %mul_1357 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_234, %mul_1356), kwargs = {})
#   %add_1215 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1357, %cat_127), kwargs = {})
#   %mul_1358 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1215, -4e-05), kwargs = {})
#   %slice_scatter_default_183 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_1358, 1, 1, 9223372036854775807), kwargs = {})
#   %add_1216 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1156, %slice_scatter_default_183), kwargs = {})
#   %squeeze_83 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%add_1231, 3), kwargs = {})
#   %squeeze_84 : Tensor "f32[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_83, 2), kwargs = {})
#   %unsqueeze_430 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_84, -1), kwargs = {})
#   %expand_235 : Tensor "f32[1, 14, 3][14, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_430, [1, 14, 3]), kwargs = {})
#   %mul_1381 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand_235, %mul_1356), kwargs = {})
#   %add_1235 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1381, %cat_128), kwargs = {})
#   %mul_1382 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1235, -4e-05), kwargs = {})
#   %slice_scatter_default_189 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %mul_1382, 1, 1, 9223372036854775807), kwargs = {})
#   %add_1236 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1216, %slice_scatter_default_189), kwargs = {})
#   %slice_382 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_1236, 1, 1, 15), kwargs = {})
#   %slice_scatter_default_191 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_382, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_1384 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_191, %pow_10), kwargs = {})
#   %div_720 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_1384, %primals_15), kwargs = {})
#   return %div_720
triton_poi_fused_add_div_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_46 = async_compile.triton('triton_poi_fused_add_div_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1236}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp35 = tl.load(in_ptr5 + (x2), xmask)
    tmp37 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_out_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr0 + ((-1) + x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr1 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp10 = tl.full([1], 2.0, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp8 * tmp11
    tmp13 = tl.load(in_ptr2 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], -4e-05, tl.float32)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp7, tmp16, tmp17)
    tmp19 = tl.full([1], 0.0, tl.float32)
    tmp20 = tl.where(tmp6, tmp18, tmp19)
    tmp21 = tmp3 + tmp20
    tmp22 = tl.load(in_ptr3 + ((-1) + x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp23 = tmp22 * tmp11
    tmp24 = tl.load(in_ptr4 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp25 = tmp23 + tmp24
    tmp26 = tmp25 * tmp15
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp7, tmp26, tmp27)
    tmp29 = tl.where(tmp6, tmp28, tmp19)
    tmp30 = tmp21 + tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp2, tmp30, tmp31)
    tmp33 = tl.full([1], 0.0, tl.float32)
    tmp34 = tl.where(tmp2, tmp32, tmp33)
    tmp36 = tmp34 * tmp35
    tmp38 = (tmp36 / tmp37)
    tl.store(in_out_ptr0 + (x2), tmp38, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/wf/cwfidchfeucxzbdhgsmdcitddnlh4n2ds6qzdibgnao3jijf3co4.py
# Topologically Sorted Source Nodes: [cross, mul_1385, mul_1386, constant_pad_nd_114, constant_pad_nd_115, add_1242, mul_1392, index_340, mul_1393, index_342, mul_1394, sub_235], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd, aten.add]
# Source node to ATen node mapping:
#   add_1242 => add_1242
#   constant_pad_nd_114 => constant_pad_nd_114
#   constant_pad_nd_115 => constant_pad_nd_115
#   cross => add_10, add_11, index, index_2, iota_2, remainder, remainder_1
#   index_340 => index_340
#   index_342 => index_342
#   mul_1385 => mul_1385
#   mul_1386 => mul_1386
#   mul_1392 => mul_1392
#   mul_1393 => mul_1393
#   mul_1394 => mul_1394
#   sub_235 => sub_235
# Graph fragment:
#   %div_720 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_720]
#   %div_6 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_6]
#   %div_12 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_12]
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %mul_1385 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_720, %div_6), kwargs = {})
#   %mul_1386 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1385, 8e-05), kwargs = {})
#   %constant_pad_nd_114 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_1386, [0, 0, 0, -1]), kwargs = {})
#   %constant_pad_nd_115 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_1386, [0, 0, -1, 0]), kwargs = {})
#   %add_1242 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_114, %constant_pad_nd_115), kwargs = {})
#   %mul_1392 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1242, 0.009850000000000001), kwargs = {})
#   %index_340 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_1392, [None, None, %remainder]), kwargs = {})
#   %index_2 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_12, [None, None, %remainder_1]), kwargs = {})
#   %mul_1393 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_340, %index_2), kwargs = {})
#   %index_342 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_1392, [None, None, %remainder_1]), kwargs = {})
#   %index : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_12, [None, None, %remainder]), kwargs = {})
#   %mul_1394 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_342, %index), kwargs = {})
#   %sub_235 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_1393, %mul_1394), kwargs = {})
#   return %sub_235
triton_poi_fused_add_constant_pad_nd_linalg_cross_mul_47 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_linalg_cross_mul_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_linalg_cross_mul_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 336}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_linalg_cross_mul_47(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp23 = tl.load(in_ptr2 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr2 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 15, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), tmp2 & xmask, other=0.0)
    tmp4 = tl.load(in_ptr1 + (x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp5 = tmp3 * tmp4
    tmp6 = tl.full([1], 8e-05, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tl.full(tmp7.shape, 0.0, tmp7.dtype)
    tmp9 = tl.where(tmp2, tmp7, tmp8)
    tmp10 = 1 + x1
    tmp11 = tl.full([1], 0, tl.int64)
    tmp12 = tmp10 >= tmp11
    tmp13 = tl.load(in_ptr0 + (3 + 3*x1 + (((1 + x0) % 3))), tmp12 & xmask, other=0.0)
    tmp14 = tl.load(in_ptr1 + (1 + x1), tmp12 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1], 8e-05, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp12, tmp17, tmp18)
    tmp20 = tmp9 + tmp19
    tmp21 = tl.full([1], 0.009850000000000001, tl.float32)
    tmp22 = tmp20 * tmp21
    tmp24 = tmp22 * tmp23
    tmp25 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tmp25 * tmp4
    tmp27 = tmp26 * tmp6
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp2, tmp27, tmp28)
    tmp30 = tl.load(in_ptr0 + (3 + 3*x1 + (((2 + x0) % 3))), tmp12 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp30 * tmp14
    tmp32 = tmp31 * tmp16
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp12, tmp32, tmp33)
    tmp35 = tmp29 + tmp34
    tmp36 = tmp35 * tmp21
    tmp38 = tmp36 * tmp37
    tmp39 = tmp24 - tmp38
    tl.store(out_ptr0 + (x2), tmp39, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ho/cho6spposvzcwj4jcfxe522x2b3hbojhviufsu4m7akvtgylst62.py
# Topologically Sorted Source Nodes: [mul_1385, mul_1386, constant_pad_nd_114, neg_356, constant_pad_nd_116, add_1243, add_1248, getitem_19, getitem_20, add_9, joint_stretch, pow_1, div_722, mul_1395, neg_357, slice_385, mul_1397], Original ATen: [aten.mul, aten.constant_pad_nd, aten.neg, aten.add, aten.slice, aten.pow, aten.div]
# Source node to ATen node mapping:
#   add_1243 => add_1243
#   add_1248 => add_1248
#   add_9 => add_9
#   constant_pad_nd_114 => constant_pad_nd_114
#   constant_pad_nd_116 => constant_pad_nd_116
#   div_722 => div_722
#   getitem_19 => slice_14
#   getitem_20 => slice_15
#   joint_stretch => mul_15
#   mul_1385 => mul_1385
#   mul_1386 => mul_1386
#   mul_1395 => mul_1395
#   mul_1397 => mul_1397
#   neg_356 => neg_356
#   neg_357 => neg_357
#   pow_1 => pow_9
#   slice_385 => slice_385
# Graph fragment:
#   %div_720 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_720]
#   %div_6 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_6]
#   %sub_235 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=sub_235]
#   %primals_14 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %mul_1385 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_720, %div_6), kwargs = {})
#   %mul_1386 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1385, 8e-05), kwargs = {})
#   %constant_pad_nd_114 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_1386, [0, 0, 0, -1]), kwargs = {})
#   %neg_356 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_1386,), kwargs = {})
#   %constant_pad_nd_116 : Tensor "f32[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_356, [0, 0, -1, 0]), kwargs = {})
#   %add_1243 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_116, %constant_pad_nd_114), kwargs = {})
#   %add_1248 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1243, %sub_235), kwargs = {})
#   %slice_14 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_15 : Tensor "f32[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 0, -1), kwargs = {})
#   %add_9 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_14, %slice_15), kwargs = {})
#   %mul_15 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, 0.5), kwargs = {})
#   %pow_9 : Tensor "f32[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_15, 3), kwargs = {})
#   %div_722 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1248, %pow_9), kwargs = {})
#   %mul_1395 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_722, %primals_14), kwargs = {})
#   %neg_357 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_1395,), kwargs = {})
#   %slice_385 : Tensor "f32[1, 14, 2][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%neg_357, 2, 0, 2), kwargs = {})
#   %mul_1397 : Tensor "f32[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_385, 0.5), kwargs = {})
#   return %mul_1397
triton_poi_fused_add_constant_pad_nd_div_mul_neg_pow_slice_48 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_neg_pow_slice_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_pow_slice_48', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_pow_slice_48(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 28
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 2
    x0 = (xindex % 2)
    x2 = xindex
    tmp22 = tl.load(in_ptr2 + (x0 + 3*x1), xmask)
    tmp24 = tl.load(in_ptr1 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr3 + (x0 + 3*x1), xmask)
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (3 + x0 + 3*x1), tmp2 & xmask, other=0.0)
    tmp4 = tl.load(in_ptr1 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp5 = tmp3 * tmp4
    tmp6 = tl.full([1], 8e-05, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = -tmp7
    tmp9 = tl.full(tmp8.shape, 0.0, tmp8.dtype)
    tmp10 = tl.where(tmp2, tmp8, tmp9)
    tmp11 = x1
    tmp12 = tl.full([1], 15, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tl.load(in_ptr0 + (x0 + 3*x1), tmp13 & xmask, other=0.0)
    tmp15 = tl.load(in_ptr1 + (x1), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full([1], 8e-05, tl.float32)
    tmp18 = tmp16 * tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp13, tmp18, tmp19)
    tmp21 = tmp10 + tmp20
    tmp23 = tmp21 + tmp22
    tmp26 = tmp24 + tmp25
    tmp27 = tl.full([1], 0.5, tl.float32)
    tmp28 = tmp26 * tmp27
    tmp29 = tmp28 * tmp28
    tmp30 = tmp29 * tmp28
    tmp31 = (tmp23 / tmp30)
    tmp33 = tmp31 * tmp32
    tmp34 = -tmp33
    tmp35 = tmp34 * tmp27
    tl.store(out_ptr0 + (x2), tmp35, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ug/cugofrnox3daidcbwrqrvkqeiudx6ql7cvyjzyow7y2murmsp26m.py
# Topologically Sorted Source Nodes: [full_default_27, slice_384, mul_1387, mul_1388, div_721, neg_358, constant_pad_nd_118, constant_pad_nd_119, add_1249, div_723], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.div, aten.neg, aten.constant_pad_nd, aten.add]
# Source node to ATen node mapping:
#   add_1249 => add_1249
#   constant_pad_nd_118 => constant_pad_nd_118
#   constant_pad_nd_119 => constant_pad_nd_119
#   div_721 => div_721
#   div_723 => div_723
#   full_default_27 => full_default_27
#   mul_1387 => mul_1387
#   mul_1388 => mul_1388
#   neg_358 => neg_358
#   slice_384 => slice_384
# Graph fragment:
#   %add_1237 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=add_1237]
#   %primals_18 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_16 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %div_6 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_6]
#   %full_default_27 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=83] = call_function[target=torch.ops.aten.full.default](args = ([1, 16, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_384 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_1237, 1, 1, 16), kwargs = {})
#   %slice_scatter_default_192 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_27, %slice_384, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_1387 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_scatter_default_192, %primals_18), kwargs = {})
#   %mul_1388 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1387, 8e-05), kwargs = {})
#   %div_721 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_1388, %primals_16), kwargs = {})
#   %neg_358 : Tensor "f32[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%div_721,), kwargs = {})
#   %constant_pad_nd_118 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%neg_358, [0, 0, -1, 0]), kwargs = {})
#   %constant_pad_nd_119 : Tensor "f32[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_721, [0, 0, 0, -1]), kwargs = {})
#   %add_1249 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%constant_pad_nd_118, %constant_pad_nd_119), kwargs = {})
#   %div_723 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1249, %div_6), kwargs = {})
#   return %div_723
triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_49 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_49', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 720}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_49(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp42 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = 1 + x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (3 + x2), tmp6 & xmask, other=0.0)
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.where(tmp5, tmp7, tmp8)
    tmp10 = tl.load(in_ptr1 + (0))
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK])
    tmp12 = tl.where(tmp2, tmp11, 0.0)
    tmp13 = tmp9 * tmp12
    tmp14 = tl.full([1], 8e-05, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.load(in_ptr2 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = (tmp15 / tmp16)
    tmp18 = -tmp17
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp2, tmp18, tmp19)
    tmp21 = x1
    tmp22 = tl.full([1], 16, tl.int64)
    tmp23 = tmp21 < tmp22
    tmp24 = x1
    tmp25 = tl.full([1], 1, tl.int64)
    tmp26 = tmp24 >= tmp25
    tmp27 = tmp26 & tmp23
    tmp28 = tl.load(in_ptr0 + (x2), tmp27 & xmask, other=0.0)
    tmp29 = tl.full([1], 0.0, tl.float32)
    tmp30 = tl.where(tmp26, tmp28, tmp29)
    tmp31 = tl.load(in_ptr1 + (0))
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK])
    tmp33 = tl.where(tmp23, tmp32, 0.0)
    tmp34 = tmp30 * tmp33
    tmp35 = tl.full([1], 8e-05, tl.float32)
    tmp36 = tmp34 * tmp35
    tmp37 = tl.load(in_ptr2 + (x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = (tmp36 / tmp37)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp23, tmp38, tmp39)
    tmp41 = tmp20 + tmp40
    tmp43 = (tmp41 / tmp42)
    tl.store(out_ptr0 + (x2), tmp43, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/wl/cwlvv4uax2do5lmahgmuqjdaxlfmlxokaqv332v3beh4wzkvd4jm.py
# Topologically Sorted Source Nodes: [cross, mul_1385, mul_1386, mul_1389, index_336, mul_1390, index_338, mul_1391, sub_234, view_501, squeeze_85, add_1250, mul_1396, neg_359], Original ATen: [aten.linalg_cross, aten.mul, aten.view, aten.squeeze, aten.add, aten.neg]
# Source node to ATen node mapping:
#   add_1250 => add_1250
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   index_336 => index_336
#   index_338 => index_338
#   mul_1385 => mul_1385
#   mul_1386 => mul_1386
#   mul_1389 => mul_1389
#   mul_1390 => mul_1390
#   mul_1391 => mul_1391
#   mul_1396 => mul_1396
#   neg_359 => neg_359
#   squeeze_85 => squeeze_85
#   sub_234 => sub_234
#   view_501 => view_501
# Graph fragment:
#   %div_720 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_720]
#   %div_6 : Tensor "f32[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_6]
#   %index_6 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_6]
#   %index_4 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_4]
#   %bmm_181 : Tensor "f32[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_181]
#   %primals_13 : Tensor "f32[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_13]
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %mul_1385 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_720, %div_6), kwargs = {})
#   %mul_1386 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1385, 8e-05), kwargs = {})
#   %mul_1389 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1386, 0.019700000000000002), kwargs = {})
#   %index_336 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_1389, [None, None, %remainder]), kwargs = {})
#   %mul_1390 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_336, %index_6), kwargs = {})
#   %index_338 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_1389, [None, None, %remainder_1]), kwargs = {})
#   %mul_1391 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_338, %index_4), kwargs = {})
#   %sub_234 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_1390, %mul_1391), kwargs = {})
#   %view_501 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_181, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_85 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_501, -1), kwargs = {})
#   %add_1250 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_234, %squeeze_85), kwargs = {})
#   %mul_1396 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1250, %primals_13), kwargs = {})
#   %neg_359 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_1396,), kwargs = {})
#   return %neg_359
triton_poi_fused_add_linalg_cross_mul_neg_squeeze_view_50 = async_compile.triton('triton_poi_fused_add_linalg_cross_mul_neg_squeeze_view_50', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_linalg_cross_mul_neg_squeeze_view_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 912}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_linalg_cross_mul_neg_squeeze_view_50(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp9 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr2 + (x2), xmask)
    tmp16 = tl.load(in_ptr3 + (x2), xmask)
    tmp18 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.full([1], 8e-05, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 * tmp7
    tmp10 = tmp9 * tmp1
    tmp11 = tmp10 * tmp3
    tmp12 = tmp11 * tmp5
    tmp14 = tmp12 * tmp13
    tmp15 = tmp8 - tmp14
    tmp17 = tmp15 + tmp16
    tmp19 = tmp17 * tmp18
    tmp20 = -tmp19
    tl.store(in_out_ptr0 + (x2), tmp20, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/kd/ckdwjtihexgmluumyjznpwkuzk2ciq5rpdooxzpk3wy2voxdng66.py
# Topologically Sorted Source Nodes: [full_default_26, cross, full_default_41, mul_1385, mul_1386, mul_1389, index_336, mul_1390, index_338, mul_1391, sub_234, view_501, squeeze_85, add_1250, mul_1396, neg_359, add_1251, select_297, add_1252, view_502, sum_198], Original ATen: [aten.slice_backward, aten.linalg_cross, aten.select_backward, aten.mul, aten.view, aten.squeeze, aten.add, aten.neg, aten.select, aten.sum]
# Source node to ATen node mapping:
#   add_1250 => add_1250
#   add_1251 => add_1251
#   add_1252 => add_1252
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   full_default_26 => full_default_26
#   full_default_41 => full_default_41
#   index_336 => index_336
#   index_338 => index_338
#   mul_1385 => mul_1385
#   mul_1386 => mul_1386
#   mul_1389 => mul_1389
#   mul_1390 => mul_1390
#   mul_1391 => mul_1391
#   mul_1396 => mul_1396
#   neg_359 => neg_359
#   select_297 => select_297
#   squeeze_85 => squeeze_85
#   sub_234 => sub_234
#   sum_198 => sum_198
#   view_501 => view_501
#   view_502 => view_502
# Graph fragment:
#   %mul_1397 : Tensor "f32[1, 14, 2][28, 2, 1]cuda:0" = PlaceHolder[target=mul_1397]
#   %neg_359 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=neg_359]
#   %full_default_26 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=59] = call_function[target=torch.ops.aten.full.default](args = ([1, 15, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=30] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %full_default_41 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=37] = call_function[target=torch.ops.aten.full.default](args = ([1, 14, 3], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_1385 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_720, %div_6), kwargs = {})
#   %mul_1386 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1385, 8e-05), kwargs = {})
#   %mul_1389 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1386, 0.019700000000000002), kwargs = {})
#   %index_336 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_1389, [None, None, %remainder]), kwargs = {})
#   %mul_1390 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_336, %index_6), kwargs = {})
#   %index_338 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_1389, [None, None, %remainder_1]), kwargs = {})
#   %mul_1391 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_338, %index_4), kwargs = {})
#   %sub_234 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_1390, %mul_1391), kwargs = {})
#   %view_501 : Tensor "f32[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_181, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_85 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_501, -1), kwargs = {})
#   %add_1250 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_234, %squeeze_85), kwargs = {})
#   %mul_1396 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1250, %primals_13), kwargs = {})
#   %neg_359 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_1396,), kwargs = {})
#   %slice_scatter_default_193 : Tensor "f32[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_41, %mul_1397, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_194 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_193, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_195 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_default_26, %slice_scatter_default_193, 1, 0, -1), kwargs = {})
#   %add_1251 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_scatter_default_194, %slice_scatter_default_195), kwargs = {})
#   %select_297 : Tensor "f32[1, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%neg_359, -1, 2), kwargs = {})
#   %select_scatter_default_63 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select_scatter.default](args = (%full_default_26, %select_297, 2, 0), kwargs = {})
#   %add_1252 : Tensor "f32[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1251, %select_scatter_default_63), kwargs = {})
#   %view_502 : Tensor "f32[1, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_1252, [1, 3, 5, 3]), kwargs = {})
#   %sum_198 : Tensor "f32[1, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%view_502, [2], True), kwargs = {})
#   return %sum_198
triton_poi_fused_add_linalg_cross_mul_neg_select_select_backward_slice_backward_squeeze_sum_view_51 = async_compile.triton('triton_poi_fused_add_linalg_cross_mul_neg_select_select_backward_slice_backward_squeeze_sum_view_51', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_linalg_cross_mul_neg_select_select_backward_slice_backward_squeeze_sum_view_51', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 288}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_linalg_cross_mul_neg_select_select_backward_slice_backward_squeeze_sum_view_51(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp30 = tl.load(in_ptr1 + (2 + 15*x1), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr1 + (5 + 15*x1), xmask, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr1 + (8 + 15*x1), xmask, eviction_policy='evict_last')
    tmp113 = tl.load(in_ptr1 + (11 + 15*x1), xmask, eviction_policy='evict_last')
    tmp141 = tl.load(in_ptr1 + (14 + 15*x1), xmask, eviction_policy='evict_last')
    tmp0 = 5*x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = x0
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + ((-3) + x0 + 10*x1), tmp6 & xmask, other=0.0)
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.where(tmp5, tmp7, tmp8)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp2, tmp9, tmp10)
    tmp12 = tl.full([1], 0.0, tl.float32)
    tmp13 = tl.where(tmp2, tmp11, tmp12)
    tmp14 = tl.full([1], 14, tl.int64)
    tmp15 = tmp0 < tmp14
    tmp16 = x0
    tmp17 = tl.full([1], 1, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = tmp18 & tmp15
    tmp20 = tl.load(in_ptr0 + ((-1) + x0 + 10*x1), tmp19 & xmask, other=0.0)
    tmp21 = tl.full([1], 0.0, tl.float32)
    tmp22 = tl.where(tmp18, tmp20, tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp15, tmp22, tmp23)
    tmp25 = tl.where(tmp15, tmp24, tmp12)
    tmp26 = tmp13 + tmp25
    tmp27 = x0
    tmp28 = tl.full([1], 0, tl.int32)
    tmp29 = tmp27 == tmp28
    tmp31 = tl.where(tmp29, tmp30, tmp12)
    tmp32 = tmp26 + tmp31
    tmp33 = 1 + 5*x1
    tmp34 = tmp33 >= tmp1
    tmp35 = x0
    tmp36 = tl.full([1], 1, tl.int64)
    tmp37 = tmp35 >= tmp36
    tmp38 = tmp37 & tmp34
    tmp39 = tl.load(in_ptr0 + ((-1) + x0 + 10*x1), tmp38 & xmask, other=0.0)
    tmp40 = tl.full([1], 0.0, tl.float32)
    tmp41 = tl.where(tmp37, tmp39, tmp40)
    tmp42 = tl.full(tmp41.shape, 0.0, tmp41.dtype)
    tmp43 = tl.where(tmp34, tmp41, tmp42)
    tmp44 = tl.where(tmp34, tmp43, tmp12)
    tmp45 = tmp33 < tmp14
    tmp46 = x0
    tmp47 = tl.full([1], 1, tl.int64)
    tmp48 = tmp46 >= tmp47
    tmp49 = tmp48 & tmp45
    tmp50 = tl.load(in_ptr0 + (1 + x0 + 10*x1), tmp49 & xmask, other=0.0)
    tmp51 = tl.full([1], 0.0, tl.float32)
    tmp52 = tl.where(tmp48, tmp50, tmp51)
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp45, tmp52, tmp53)
    tmp55 = tl.where(tmp45, tmp54, tmp12)
    tmp56 = tmp44 + tmp55
    tmp58 = tl.where(tmp29, tmp57, tmp12)
    tmp59 = tmp56 + tmp58
    tmp60 = tmp32 + tmp59
    tmp61 = 2 + 5*x1
    tmp62 = tmp61 >= tmp1
    tmp63 = x0
    tmp64 = tl.full([1], 1, tl.int64)
    tmp65 = tmp63 >= tmp64
    tmp66 = tmp65 & tmp62
    tmp67 = tl.load(in_ptr0 + (1 + x0 + 10*x1), tmp66 & xmask, other=0.0)
    tmp68 = tl.full([1], 0.0, tl.float32)
    tmp69 = tl.where(tmp65, tmp67, tmp68)
    tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
    tmp71 = tl.where(tmp62, tmp69, tmp70)
    tmp72 = tl.where(tmp62, tmp71, tmp12)
    tmp73 = tmp61 < tmp14
    tmp74 = x0
    tmp75 = tl.full([1], 1, tl.int64)
    tmp76 = tmp74 >= tmp75
    tmp77 = tmp76 & tmp73
    tmp78 = tl.load(in_ptr0 + (3 + x0 + 10*x1), tmp77 & xmask, other=0.0)
    tmp79 = tl.full([1], 0.0, tl.float32)
    tmp80 = tl.where(tmp76, tmp78, tmp79)
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp73, tmp80, tmp81)
    tmp83 = tl.where(tmp73, tmp82, tmp12)
    tmp84 = tmp72 + tmp83
    tmp86 = tl.where(tmp29, tmp85, tmp12)
    tmp87 = tmp84 + tmp86
    tmp88 = tmp60 + tmp87
    tmp89 = 3 + 5*x1
    tmp90 = tmp89 >= tmp1
    tmp91 = x0
    tmp92 = tl.full([1], 1, tl.int64)
    tmp93 = tmp91 >= tmp92
    tmp94 = tmp93 & tmp90
    tmp95 = tl.load(in_ptr0 + (3 + x0 + 10*x1), tmp94 & xmask, other=0.0)
    tmp96 = tl.full([1], 0.0, tl.float32)
    tmp97 = tl.where(tmp93, tmp95, tmp96)
    tmp98 = tl.full(tmp97.shape, 0.0, tmp97.dtype)
    tmp99 = tl.where(tmp90, tmp97, tmp98)
    tmp100 = tl.where(tmp90, tmp99, tmp12)
    tmp101 = tmp89 < tmp14
    tmp102 = x0
    tmp103 = tl.full([1], 1, tl.int64)
    tmp104 = tmp102 >= tmp103
    tmp105 = tmp104 & tmp101
    tmp106 = tl.load(in_ptr0 + (5 + x0 + 10*x1), tmp105 & xmask, other=0.0)
    tmp107 = tl.full([1], 0.0, tl.float32)
    tmp108 = tl.where(tmp104, tmp106, tmp107)
    tmp109 = tl.full(tmp108.shape, 0.0, tmp108.dtype)
    tmp110 = tl.where(tmp101, tmp108, tmp109)
    tmp111 = tl.where(tmp101, tmp110, tmp12)
    tmp112 = tmp100 + tmp111
    tmp114 = tl.where(tmp29, tmp113, tmp12)
    tmp115 = tmp112 + tmp114
    tmp116 = tmp88 + tmp115
    tmp117 = 4 + 5*x1
    tmp118 = tmp117 >= tmp1
    tmp119 = x0
    tmp120 = tl.full([1], 1, tl.int64)
    tmp121 = tmp119 >= tmp120
    tmp122 = tmp121 & tmp118
    tmp123 = tl.load(in_ptr0 + (5 + x0 + 10*x1), tmp122 & xmask, other=0.0)
    tmp124 = tl.full([1], 0.0, tl.float32)
    tmp125 = tl.where(tmp121, tmp123, tmp124)
    tmp126 = tl.full(tmp125.shape, 0.0, tmp125.dtype)
    tmp127 = tl.where(tmp118, tmp125, tmp126)
    tmp128 = tl.where(tmp118, tmp127, tmp12)
    tmp129 = tmp117 < tmp14
    tmp130 = x0
    tmp131 = tl.full([1], 1, tl.int64)
    tmp132 = tmp130 >= tmp131
    tmp133 = tmp132 & tmp129
    tmp134 = tl.load(in_ptr0 + (7 + x0 + 10*x1), tmp133 & xmask, other=0.0)
    tmp135 = tl.full([1], 0.0, tl.float32)
    tmp136 = tl.where(tmp132, tmp134, tmp135)
    tmp137 = tl.full(tmp136.shape, 0.0, tmp136.dtype)
    tmp138 = tl.where(tmp129, tmp136, tmp137)
    tmp139 = tl.where(tmp129, tmp138, tmp12)
    tmp140 = tmp128 + tmp139
    tmp142 = tl.where(tmp29, tmp141, tmp12)
    tmp143 = tmp140 + tmp142
    tmp144 = tmp116 + tmp143
    tl.store(out_ptr0 + (x2), tmp144, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/cf/ccfaxomhirmzhnxusykuupxc76gmkjnjbf6t6jy6nbaoc6sgvdfy.py
# Topologically Sorted Source Nodes: [view_285, sub_1, mul_505, add_445, mul_506, neg_100, add_446, view_311, mul_612, add_541, mul_613, neg_131, add_542, add_543, view_337, mul_719, add_638, mul_720, neg_162, add_639, add_640, view_363, mul_826, add_735, mul_827, neg_193, add_736, add_737, view_389, mul_933, add_832, mul_934, neg_224, add_833, add_834, view_415, mul_1040, add_929, mul_1041, neg_255, add_930, add_931, view_441, mul_1147, add_1026, mul_1148, neg_286, add_1027, add_1028, view_467, mul_1254, add_1123, mul_1255, neg_317, add_1124, add_1125, view_493, mul_1361, add_1220, mul_1362, neg_348, add_1221, add_1222, view_504, mul_1398, add_1253, mul_1399, add_1254], Original ATen: [aten.view, aten.sub, aten.mul, aten.add, aten.neg]
# Source node to ATen node mapping:
#   add_1026 => add_1026
#   add_1027 => add_1027
#   add_1028 => add_1028
#   add_1123 => add_1123
#   add_1124 => add_1124
#   add_1125 => add_1125
#   add_1220 => add_1220
#   add_1221 => add_1221
#   add_1222 => add_1222
#   add_1253 => add_1253
#   add_1254 => add_1254
#   add_445 => add_445
#   add_446 => add_446
#   add_541 => add_541
#   add_542 => add_542
#   add_543 => add_543
#   add_638 => add_638
#   add_639 => add_639
#   add_640 => add_640
#   add_735 => add_735
#   add_736 => add_736
#   add_737 => add_737
#   add_832 => add_832
#   add_833 => add_833
#   add_834 => add_834
#   add_929 => add_929
#   add_930 => add_930
#   add_931 => add_931
#   mul_1040 => mul_1040
#   mul_1041 => mul_1041
#   mul_1147 => mul_1147
#   mul_1148 => mul_1148
#   mul_1254 => mul_1254
#   mul_1255 => mul_1255
#   mul_1361 => mul_1361
#   mul_1362 => mul_1362
#   mul_1398 => mul_1398
#   mul_1399 => mul_1399
#   mul_505 => mul_505
#   mul_506 => mul_506
#   mul_612 => mul_612
#   mul_613 => mul_613
#   mul_719 => mul_719
#   mul_720 => mul_720
#   mul_826 => mul_826
#   mul_827 => mul_827
#   mul_933 => mul_933
#   mul_934 => mul_934
#   neg_100 => neg_100
#   neg_131 => neg_131
#   neg_162 => neg_162
#   neg_193 => neg_193
#   neg_224 => neg_224
#   neg_255 => neg_255
#   neg_286 => neg_286
#   neg_317 => neg_317
#   neg_348 => neg_348
#   sub_1 => sub_1
#   view_285 => view_285
#   view_311 => view_311
#   view_337 => view_337
#   view_363 => view_363
#   view_389 => view_389
#   view_415 => view_415
#   view_441 => view_441
#   view_467 => view_467
#   view_493 => view_493
#   view_504 => view_504
# Graph fragment:
#   %tangents_5 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=tangents_5]
#   %mm_10 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_10]
#   %primals_4 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_3 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %mm_11 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_11]
#   %add_541 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=add_541]
#   %mm_12 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_12]
#   %mm_13 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_13]
#   %add_735 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=add_735]
#   %mm_14 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_14]
#   %mm_15 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_15]
#   %add_929 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=add_929]
#   %mm_16 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_16]
#   %mm_17 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_17]
#   %add_930 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=add_930]
#   %add_1123 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=add_1123]
#   %mm_18 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_18]
#   %mm_19 : Tensor "f32[3, 4][4, 1]cuda:0" = PlaceHolder[target=mm_19]
#   %view_285 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [1, 3, 4]), kwargs = {})
#   %sub_1 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %mul_505 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_285, %sub_1), kwargs = {})
#   %add_445 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%tangents_5, %mul_505), kwargs = {})
#   %mul_506 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_445, %primals_3), kwargs = {})
#   %neg_100 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_506,), kwargs = {})
#   %add_446 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_445, %neg_100), kwargs = {})
#   %view_311 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_11, [1, 3, 4]), kwargs = {})
#   %mul_612 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_311, %sub_1), kwargs = {})
#   %add_541 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_446, %mul_612), kwargs = {})
#   %mul_613 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_541, %primals_3), kwargs = {})
#   %neg_131 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_613,), kwargs = {})
#   %add_542 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_506, %mul_613), kwargs = {})
#   %add_543 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_541, %neg_131), kwargs = {})
#   %view_337 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_12, [1, 3, 4]), kwargs = {})
#   %mul_719 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_337, %sub_1), kwargs = {})
#   %add_638 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_543, %mul_719), kwargs = {})
#   %mul_720 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_638, %primals_3), kwargs = {})
#   %neg_162 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_720,), kwargs = {})
#   %add_639 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_542, %mul_720), kwargs = {})
#   %add_640 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_638, %neg_162), kwargs = {})
#   %view_363 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_13, [1, 3, 4]), kwargs = {})
#   %mul_826 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_363, %sub_1), kwargs = {})
#   %add_735 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_640, %mul_826), kwargs = {})
#   %mul_827 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_735, %primals_3), kwargs = {})
#   %neg_193 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_827,), kwargs = {})
#   %add_736 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_639, %mul_827), kwargs = {})
#   %add_737 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_735, %neg_193), kwargs = {})
#   %view_389 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_14, [1, 3, 4]), kwargs = {})
#   %mul_933 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_389, %sub_1), kwargs = {})
#   %add_832 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_737, %mul_933), kwargs = {})
#   %mul_934 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_832, %primals_3), kwargs = {})
#   %neg_224 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_934,), kwargs = {})
#   %add_833 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_736, %mul_934), kwargs = {})
#   %add_834 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_832, %neg_224), kwargs = {})
#   %view_415 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_15, [1, 3, 4]), kwargs = {})
#   %mul_1040 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_415, %sub_1), kwargs = {})
#   %add_929 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_834, %mul_1040), kwargs = {})
#   %mul_1041 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_929, %primals_3), kwargs = {})
#   %neg_255 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_1041,), kwargs = {})
#   %add_930 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_833, %mul_1041), kwargs = {})
#   %add_931 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_929, %neg_255), kwargs = {})
#   %view_441 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_16, [1, 3, 4]), kwargs = {})
#   %mul_1147 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_441, %sub_1), kwargs = {})
#   %add_1026 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_931, %mul_1147), kwargs = {})
#   %mul_1148 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1026, %primals_3), kwargs = {})
#   %neg_286 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_1148,), kwargs = {})
#   %add_1027 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_930, %mul_1148), kwargs = {})
#   %add_1028 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1026, %neg_286), kwargs = {})
#   %view_467 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_17, [1, 3, 4]), kwargs = {})
#   %mul_1254 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_467, %sub_1), kwargs = {})
#   %add_1123 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1028, %mul_1254), kwargs = {})
#   %mul_1255 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1123, %primals_3), kwargs = {})
#   %neg_317 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_1255,), kwargs = {})
#   %add_1124 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1027, %mul_1255), kwargs = {})
#   %add_1125 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1123, %neg_317), kwargs = {})
#   %view_493 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_18, [1, 3, 4]), kwargs = {})
#   %mul_1361 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_493, %sub_1), kwargs = {})
#   %add_1220 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1125, %mul_1361), kwargs = {})
#   %mul_1362 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1220, %primals_3), kwargs = {})
#   %neg_348 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_1362,), kwargs = {})
#   %add_1221 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1124, %mul_1362), kwargs = {})
#   %add_1222 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1220, %neg_348), kwargs = {})
#   %view_504 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_19, [1, 3, 4]), kwargs = {})
#   %mul_1398 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_504, %sub_1), kwargs = {})
#   %add_1253 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1222, %mul_1398), kwargs = {})
#   %mul_1399 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1253, %primals_3), kwargs = {})
#   %add_1254 : Tensor "f32[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1221, %mul_1399), kwargs = {})
#   return %add_541,%add_735,%add_929,%add_930,%add_1123,%add_1254
triton_poi_fused_add_mul_neg_sub_view_52 = async_compile.triton('triton_poi_fused_add_mul_neg_sub_view_52', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_out_ptr2': '*fp32', 'in_out_ptr3': '*fp32', 'in_out_ptr4': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_sub_view_52', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3', 'in_out_ptr4'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 13, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 624}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_sub_view_52(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_out_ptr4, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_out_ptr3 + (x0), xmask)
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp8 = tl.load(in_ptr2 + (0))
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK])
    tmp13 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp19 = tl.load(in_ptr3 + (x0), xmask)
    tmp25 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp31 = tl.load(in_ptr4 + (x0), xmask)
    tmp37 = tl.load(in_out_ptr2 + (x0), xmask)
    tmp48 = tl.load(in_ptr5 + (x0), xmask)
    tmp54 = tl.load(in_out_ptr4 + (x0), xmask)
    tmp62 = tl.load(in_ptr6 + (x0), xmask)
    tmp69 = tl.load(in_ptr7 + (x0), xmask)
    tmp4 = tl.full([1], 1.0, tl.float32)
    tmp5 = tmp3 - tmp4
    tmp6 = tmp1 * tmp5
    tmp7 = tmp0 + tmp6
    tmp10 = tmp7 * tmp9
    tmp11 = -tmp10
    tmp12 = tmp7 + tmp11
    tmp14 = tmp13 * tmp5
    tmp15 = tmp12 + tmp14
    tmp16 = tmp15 * tmp9
    tmp17 = -tmp16
    tmp18 = tmp15 + tmp17
    tmp20 = tmp19 * tmp5
    tmp21 = tmp18 + tmp20
    tmp22 = tmp21 * tmp9
    tmp23 = -tmp22
    tmp24 = tmp21 + tmp23
    tmp26 = tmp25 * tmp5
    tmp27 = tmp24 + tmp26
    tmp28 = tmp27 * tmp9
    tmp29 = -tmp28
    tmp30 = tmp27 + tmp29
    tmp32 = tmp31 * tmp5
    tmp33 = tmp30 + tmp32
    tmp34 = tmp33 * tmp9
    tmp35 = -tmp34
    tmp36 = tmp33 + tmp35
    tmp38 = tmp37 * tmp5
    tmp39 = tmp36 + tmp38
    tmp40 = tmp10 + tmp16
    tmp41 = tmp40 + tmp22
    tmp42 = tmp41 + tmp28
    tmp43 = tmp42 + tmp34
    tmp44 = tmp39 * tmp9
    tmp45 = tmp43 + tmp44
    tmp46 = -tmp44
    tmp47 = tmp39 + tmp46
    tmp49 = tmp48 * tmp5
    tmp50 = tmp47 + tmp49
    tmp51 = tmp50 * tmp9
    tmp52 = -tmp51
    tmp53 = tmp50 + tmp52
    tmp55 = tmp54 * tmp5
    tmp56 = tmp53 + tmp55
    tmp57 = tmp45 + tmp51
    tmp58 = tmp56 * tmp9
    tmp59 = tmp57 + tmp58
    tmp60 = -tmp58
    tmp61 = tmp56 + tmp60
    tmp63 = tmp62 * tmp5
    tmp64 = tmp61 + tmp63
    tmp65 = tmp64 * tmp9
    tmp66 = tmp59 + tmp65
    tmp67 = -tmp65
    tmp68 = tmp64 + tmp67
    tmp70 = tmp69 * tmp5
    tmp71 = tmp68 + tmp70
    tmp72 = tmp71 * tmp9
    tmp73 = tmp66 + tmp72
    tl.store(in_out_ptr3 + (x0), tmp73, xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        primals_3, primals_4, primals_13, primals_14, primals_15, primals_16, primals_18, primals_19, cat_4, div_6, div_12, index_4, index_6, pow_10, mul_35, cat_8, unsqueeze_32, bmm_5, cat_14, cat_15, bmm_9, view_40, div_33, cat_16, mul_52, div_38, index_12, index_13, index_14, index_15, index_16, index_17, index_18, index_19, div_39, sub_32, mul_65, div_40, index_20, index_21, index_22, index_23, mul_71, add_64, pow_24, mul_75, cat_19, unsqueeze_66, bmm_12, cat_25, cat_26, bmm_16, view_66, div_58, cat_27, mul_92, div_63, index_24, index_25, index_26, index_27, index_28, index_29, index_30, index_31, div_64, sub_50, mul_105, div_65, index_32, index_33, index_34, index_35, mul_111, add_99, pow_38, mul_115, cat_30, unsqueeze_100, bmm_19, cat_36, cat_37, bmm_23, view_92, div_83, cat_38, mul_132, div_88, index_36, index_37, index_38, index_39, index_40, index_41, index_42, index_43, div_89, sub_68, mul_145, div_90, index_44, index_45, index_46, index_47, mul_151, add_134, pow_52, mul_155, cat_41, unsqueeze_134, bmm_26, cat_47, cat_48, bmm_30, view_118, div_108, cat_49, mul_172, div_113, index_48, index_49, index_50, index_51, index_52, index_53, index_54, index_55, div_114, sub_86, mul_185, div_115, index_56, index_57, index_58, index_59, mul_191, add_169, pow_66, mul_195, cat_52, unsqueeze_168, bmm_33, cat_58, cat_59, bmm_37, view_144, div_133, cat_60, mul_212, div_138, index_60, index_61, index_62, index_63, index_64, index_65, index_66, index_67, div_139, sub_104, mul_225, div_140, index_68, index_69, index_70, index_71, mul_231, add_204, pow_80, mul_235, cat_63, unsqueeze_202, bmm_40, cat_69, cat_70, bmm_44, view_170, div_158, cat_71, mul_252, div_163, index_72, index_73, index_74, index_75, index_76, index_77, index_78, index_79, div_164, sub_122, mul_265, div_165, index_80, index_81, index_82, index_83, mul_271, add_239, pow_94, mul_275, cat_74, unsqueeze_236, bmm_47, cat_80, cat_81, bmm_51, view_196, div_183, cat_82, mul_292, div_188, index_84, index_85, index_86, index_87, index_88, index_89, index_90, index_91, div_189, sub_140, mul_305, div_190, index_92, index_93, index_94, index_95, mul_311, add_274, pow_108, mul_315, cat_85, unsqueeze_270, bmm_54, cat_91, cat_92, bmm_58, view_222, div_208, cat_93, mul_332, div_213, index_96, index_97, index_98, index_99, index_100, index_101, index_102, index_103, div_214, sub_158, mul_345, div_215, index_104, index_105, index_106, index_107, mul_351, add_309, pow_122, mul_355, cat_96, unsqueeze_304, bmm_61, cat_102, cat_103, bmm_65, view_248, div_233, cat_104, mul_372, div_238, index_108, index_109, index_110, index_111, index_112, index_113, index_114, index_115, div_239, sub_176, mul_385, div_240, index_116, index_117, index_118, index_119, mul_391, add_344, pow_136, mul_395, cat_107, unsqueeze_338, bmm_68, permute_40, div_264, permute_53, permute_54, permute_57, div_315, permute_71, permute_72, div_366, permute_89, permute_90, div_417, permute_107, permute_108, div_468, permute_125, permute_126, div_519, permute_143, permute_144, div_570, permute_161, permute_162, div_621, permute_179, permute_180, div_672, permute_197, permute_198, tangents_1, tangents_2, tangents_3, tangents_4, tangents_5 = args
        args.clear()
        assert_size_stride(permute_40, (14, 3, 3), (9, 1, 3))
        assert_size_stride(tangents_2, (1, 15, 3, 3), (135, 9, 3, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            tangents_2 = copy_misaligned(tangents_2)
            buf0 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [slice_252, view_260, bmm_70], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_40, reinterpret_tensor(tangents_2, (14, 3, 3), (9, 3, 1), 9), out=buf0)
            del permute_40
            assert_size_stride(cat_103, (1, 15, 3, 3), (135, 9, 3, 1))
            buf1 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [slice_252, view_260, getitem_329, relative_9, permute_41, bmm_71], Original ATen: [aten.slice, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(tangents_2, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_103, (14, 3, 3), (9, 1, 3), 9), out=buf1)
            del tangents_2
            assert_size_stride(bmm_68, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_107, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_338, (1, 14, 1, 1), (14, 1, 1, 1))
            buf2 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 14, 14), torch.float32)
            buf3 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float32)
            buf8 = reinterpret_tensor(buf2, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf2  # reuse
            # Topologically Sorted Source Nodes: [view_262, clamp_min_29, angle_19, small_19, square_97, truediv_247, sub_149, truediv_248, add_227, mul_336, sin_39, truediv_249, square_99, mul_337, second_19, mul_400, matmul_78, mul_401, sum_61, skew_49, sin_38, truediv_246, mul_403, sum_62, full_default_21, where_50, where_51, mul_404, pow_141, mul_405, mul_406, div_251, neg_70, mul_407, div_252, cos, mul_408, mul_409, add_353, div_253, pow_142, mul_410, mul_411, neg_71, div_254, add_354, where_52, where_53, div_256, neg_72, mul_412, div_257, add_355, cos_1, mul_413, add_356, div_258, mul_415, add_357, neg_73, div_259, add_358, mul_416, div_260, ge, where_54, add_359], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.scalar_tensor, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_0.run(buf8, buf1, bmm_68, cat_107, unsqueeze_338, buf3, 14, 9, stream=raw_stream0)
            del bmm_68
            buf4 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_262, clamp_min_29, angle_19, small_19, square_97, truediv_247, sub_149, truediv_248, add_227, mul_336, sin_39, truediv_249, square_99, mul_337, second_19, mul_400, view_263, skew_49, matmul_78, permute_42, bmm_72], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_107, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf3, (14, 3, 3), (9, 3, 1), 0), out=buf4)
            buf5 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_262, clamp_min_29, angle_19, small_19, square_97, truediv_247, sub_149, truediv_248, add_227, mul_336, sin_39, truediv_249, square_99, mul_337, second_19, mul_400, view_263, skew_49, matmul_78, permute_42, bmm_73], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf3, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_107, (14, 3, 3), (9, 1, 3), 0), out=buf5)
            del buf3
            del cat_107
            buf9 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_262, clamp_min_29, angle_19, small_19, square_97, view_264, view_265, add_351, truediv_244, sub_148, truediv_245, add_226, sin_38, truediv_246, first_19, mul_402, add_352, view_266, select_71, select_72, select_73, select_75, select_76, select_77, neg_74, add_360, neg_75, add_361, neg_76, add_362, unsqueeze_341, unsqueeze_342, unsqueeze_343, cat_110], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_1.run(buf4, buf5, buf1, unsqueeze_338, buf9, 42, stream=raw_stream0)
            del buf1
            del unsqueeze_338
            assert_size_stride(cat_102, (1, 16, 3), (48, 3, 1))
            buf11 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, lengths_9], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_102, buf11, 15, stream=raw_stream0)
            assert_size_stride(tangents_4, (1, 15, 3), (45, 3, 1))
            assert_size_stride(mul_395, (1, 14, 3), (42, 3, 1))
            assert_size_stride(pow_136, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_344, (1, 15, 3), (45, 3, 1))
            assert_size_stride(primals_19, (1, 1, 3), (3, 3, 1))
            assert_size_stride(tangents_3, (1, 16, 3), (48, 3, 1))
            assert_size_stride(tangents_1, (1, 16, 3), (48, 3, 1))
            assert_size_stride(primals_18, (1, 1, 1), (1, 1, 1))
            assert_size_stride(primals_16, (1, 16, 1), (16, 1, 1))
            tangents_4 = copy_misaligned(tangents_4)
            tangents_3 = copy_misaligned(tangents_3)
            tangents_1 = copy_misaligned(tangents_1)
            buf10 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float32)
            buf12 = add_344; del add_344  # reuse
            buf37 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float32)
            buf39 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [slice_254, full_default_21, squeeze_20, squeeze_21, unsqueeze_340, expand_190, pow_144, mul_417, mul_418, add_363, mul_419, full_default_26, add_364, mul_420, full_default_27, add_365, slice_256, slice_258, mul_421, mul_422, stretch_9, ge_1, eq_20, logical_and, log, mul_423, where_55, mul_424, mul_428, mul_429, div_262, neg_88, constant_pad_nd_64, constant_pad_nd_65, add_415, div_284], Original ATen: [aten.slice, aten.scalar_tensor, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice_backward, aten.div, aten.ge, aten.eq, aten.logical_and, aten.log, aten.where, aten.neg, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_3.run(buf12, tangents_4, buf8, mul_395, buf9, pow_136, primals_19, buf11, tangents_3, tangents_1, primals_18, primals_16, buf10, buf37, buf39, 45, stream=raw_stream0)
            del mul_395
            del pow_136
            del tangents_4
            buf40 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [stretch_9, div_284, unsqueeze_344, view_270, transpose_27, matmul_76, permute_48, bmm_76], Original ATen: [aten.div, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_103, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf39, (15, 3, 1), (3, 1, 0), 0), out=buf40)
            assert_size_stride(primals_15, (1, 1, 3), (3, 3, 1))
            assert_size_stride(div_240, (1, 15, 1), (15, 1, 1))
            assert_size_stride(index_119, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_117, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_118, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_116, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_114, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_112, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_115, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_113, (1, 15, 3), (45, 3, 1))
            assert_size_stride(primals_13, (1, 1, 3), (3, 3, 1))
            buf16 = index_119; del index_119  # reuse
            buf19 = index_118; del index_118  # reuse
            buf41 = index_114; del index_114  # reuse
            buf43 = index_115; del index_115  # reuse
            # Topologically Sorted Source Nodes: [stretch_9, div_261, mul_426, mul_427, div_265, mul_432, cross, index_120, mul_433, index_122, mul_434, sub_180, mul_435, mul_436, sub_181, add_376, add_377, div_271, mul_442, add_381, mul_443, index_128, mul_444, index_130, mul_445, sub_182, mul_446, mul_447, sub_183, view_271, squeeze_22, add_417, mul_477, mul_478, add_420], Original ATen: [aten.div, aten.mul, aten.linalg_cross, aten.add, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4.run(buf16, buf19, buf41, buf43, buf10, primals_15, buf11, div_240, index_117, index_116, index_112, buf40, index_113, primals_13, 45, stream=raw_stream0)
            del index_112
            del index_113
            del index_116
            del index_117
            buf20 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [stretch_9, div_261, mul_426, mul_427, constant_pad_nd_60, constant_pad_nd_61, add_390, mul_448], Original ATen: [aten.div, aten.mul, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_5.run(buf10, primals_15, buf11, buf20, 42, stream=raw_stream0)
            assert_size_stride(index_110, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_108, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_111, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_109, (1, 14, 3), (42, 3, 1))
            assert_size_stride(primals_14, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_104, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_372, (1, 14, 1), (14, 1, 1))
            buf21 = index_110; del index_110  # reuse
            buf23 = index_111; del index_111  # reuse
            buf24 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [stretch_9, div_261, mul_426, mul_427, neg_77, cross, constant_pad_nd_60, constant_pad_nd_62, add_391, index_136, mul_449, index_138, mul_450, sub_184, mul_451, mul_452, sub_185, add_400, getitem_334, getitem_335, add_216, joint_stretch_9, pow_19, div_274, mul_456, add_401, div_275, neg_84, square_94, squared_28, clamp_min_28, sine_9, lt_28, gt_9, and__9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, atan2_9, truediv_236, factor_9, mul_459], Original ATen: [aten.div, aten.mul, aten.neg, aten.linalg_cross, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6.run(buf21, buf23, buf10, primals_15, buf11, buf20, index_108, index_109, primals_14, cat_104, mul_372, buf24, 42, stream=raw_stream0)
            del buf20
            del index_108
            del index_109
            assert_size_stride(div_238, (1, 14, 3), (42, 3, 1))
            buf22 = reinterpret_tensor(buf8, (1, 14, 1), (14, 1, 14), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [stretch_9, getitem_334, getitem_335, add_216, joint_stretch_9, pow_19, div_273, neg_82, mul_453, sum_68, pow_145, mul_454, mul_455, mul_457], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf21, div_238, buf11, buf22, 14, stream=raw_stream0)
            del div_238
            buf44 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze_345, view_273, matmul_75, permute_51, bmm_77], Original ATen: [aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_103, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf43, (15, 3, 1), (3, 1, 1), 0), out=buf44)
            assert_size_stride(mul_391, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_264, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_239, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_233, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_65, (15, 3, 1), (3, 1, 1))
            assert_size_stride(mul_385, (1, 15, 1), (15, 1, 1))
            buf15 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float32)
            buf47 = reinterpret_tensor(div_240, (1, 15, 1), (15, 1, 15), 0); del div_240  # reuse
            # Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, stretch_9, sum_63, div_261, mul_425, mul_426, sum_64, add_366, mul_427, neg_77, mul_430, div_265, sum_65, add_367, mul_431, sum_66, div_267, neg_78, mul_437, mul_438, div_270, neg_80, mul_441, sum_67, add_380, full_default_34, add_402, add_403, div_283, neg_89, mul_475, sum_70, add_416, mul_477, matmul_75, tangent_9, mul_479, sum_71, add_419, truediv_232, view_274, squeeze_23, div_286, neg_91, mul_481, sum_72, add_423, div_288, add_424], Original ATen: [aten.slice, aten.sub, aten.div, aten.sum, aten.mul, aten.add, aten.neg, aten.slice_backward, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8.run(buf47, buf10, primals_15, mul_391, buf11, div_264, div_239, buf12, buf16, buf22, buf37, div_233, buf41, primals_13, bmm_65, buf44, cat_102, mul_385, buf15, 15, stream=raw_stream0)
            del bmm_65
            del buf10
            del buf12
            del buf16
            del div_233
            del div_239
            del div_264
            del mul_391
            assert_size_stride(sub_176, (1, 15, 3), (45, 3, 1))
            buf48 = sub_176; del sub_176  # reuse
            buf59 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, getitem_327, getitem_328, edges_9, stretch_9, div_267, neg_78, mul_437, div_268, mul_438, expand_191, mul_440, getitem_334, getitem_335, add_216, joint_stretch_9, pow_19, div_274, mul_456, neg_83, full_default_41, add_419, truediv_232, view_274, squeeze_23, div_287, add_422, add_423, div_288, add_424, eq_22, where_60, mul_482, add_425, slice_263, mul_504, add_443], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.slice, aten.sub, aten.div, aten.neg, aten.mul, aten.expand, aten.add, aten.pow, aten.select_backward, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_9.run(buf48, buf15, mul_385, buf44, buf11, buf47, cat_102, buf21, primals_14, buf59, 45, stream=raw_stream0)
            del buf21
            del buf44
            buf17 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float32)
            buf74 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [slice_254, mul_420, full_default_27, add_365, slice_258, getitem_327, getitem_328, edges_9, mul_428, div_268, expand_191, mul_439, neg_79, add_378, add_379, neg_92, add_426, add_427, slice_262, mul_503, add_442, slice_268, mul_527, add_461, slice_272], Original ATen: [aten.slice, aten.mul, aten.slice_backward, aten.add, aten.sub, aten.div, aten.expand, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_10.run(buf74, tangents_3, tangents_1, primals_18, buf15, mul_385, cat_102, buf48, 48, stream=raw_stream0)
            del mul_385
            del tangents_3
            buf27 = buf22; del buf22  # reuse
            buf30 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float32)
            buf29 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_84, mul_458, square_94, squared_28, clamp_min_28, sine_9, lt_28, gt_9, and__9, atan2_9, truediv_236, sum_69, where_56, where_57, div_277, neg_85, mul_460, div_278, mul_461, mul_462, add_404, reciprocal, eq_21, where_58, mul_463, mul_464, neg_86, mul_465, mul_466, add_405, div_279, mul_467, pow_146, mul_468, mul_469, div_280, add_406, mul_470, div_281, ge_2, where_59, add_407, mul_473], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf29, buf23, cat_104, mul_372, buf30, 14, stream=raw_stream0)
            del mul_372
            buf31 = reinterpret_tensor(buf5, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf31, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, square_94, squared_28, clamp_min_28, sine_9, div_278, mul_461, mul_462, add_404, reciprocal, eq_21, where_58, neg_86, mul_465, mul_466, mul_473, expand_193, full_default_40], Original ATen: [aten.scalar_tensor, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand, aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf30, buf31, 14, 3, stream=raw_stream0)
            buf33 = reinterpret_tensor(buf4, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf4  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, square_94, squared_28, div_279, mul_467, pow_146, mul_468, mul_469, div_280, add_406, ge_2, where_59, add_407, expand_192, pow_147, mul_471, mul_472, add_408, full_default_40, select_79, select_80, select_81, full_default_41, add_409, add_410], Original ATen: [aten.scalar_tensor, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.diagonal_backward, aten.select, aten.select_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf24, buf29, cat_104, buf33, 14, 9, stream=raw_stream0)
            del cat_104
            buf34 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_474, neg_87, add_411, permute_44, add_412], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf31, buf33, buf34, 126, stream=raw_stream0)
            buf35 = reinterpret_tensor(buf33, (14, 3, 3), (9, 3, 1), 0); del buf33  # reuse
            # Topologically Sorted Source Nodes: [getitem_329, relative_9, permute_41, mul_474, neg_87, add_411, permute_44, add_412, view_267, bmm_74], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_103, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf34, (14, 3, 3), (9, 3, 1), 0), out=buf35)
            buf36 = reinterpret_tensor(buf31, (14, 3, 3), (9, 3, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [mul_474, neg_87, add_411, permute_44, add_412, view_267, getitem_330, transpose_28, relative_9, permute_46, bmm_75], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf34, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_103, (14, 3, 3), (9, 3, 1), 0), out=buf36)
            del cat_103
            assert_size_stride(view_248, (15, 3, 1), (3, 1, 1))
            buf45 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_261, full_default_20, getitem_327, getitem_328, edges_9, stretch_9, view_268, view_269, permute_47, add_413, add_414, div_284, unsqueeze_344, view_270, permute_49, mul_476, view_272, permute_50, add_418, unsqueeze_345, view_273, truediv_232, unsqueeze_18, matmul_75, permute_52, mul_480, view_275, add_421], Original ATen: [aten.view, aten.slice_backward, aten.slice, aten.sub, aten.div, aten.transpose, aten.add, aten.unsqueeze, aten.bmm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf0, buf35, buf36, buf39, view_248, buf43, cat_102, buf11, buf45, 135, stream=raw_stream0)
            del cat_102
            del view_248
            assert_size_stride(permute_53, (14, 3, 3), (9, 1, 3))
            buf49 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [slice_260, view_276, bmm_78], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_53, reinterpret_tensor(buf45, (14, 3, 3), (9, 3, 1), 9), out=buf49)
            assert_size_stride(permute_54, (14, 3, 3), (9, 1, 3))
            buf50 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [slice_260, view_276, bmm_79], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf45, (14, 3, 3), (9, 3, 1), 9), permute_54, out=buf50)
            del permute_54
            buf62 = buf45; del buf45  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_277], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf49, buf62, 135, stream=raw_stream0)
            assert_size_stride(cat_92, (1, 15, 3, 3), (135, 9, 3, 1))
            buf64 = buf49; del buf49  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_277, slice_266, view_286, getitem_294, relative_8, permute_59, bmm_83], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf62, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_92, (14, 3, 3), (9, 1, 3), 9), out=buf64)
            assert_size_stride(bmm_61, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_96, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_304, (1, 14, 1, 1), (14, 1, 1, 1))
            buf51 = reinterpret_tensor(buf29, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf29  # reuse
            buf65 = reinterpret_tensor(buf30, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf30  # reuse
            buf52 = reinterpret_tensor(buf0, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf0  # reuse
            buf66 = buf34; del buf34  # reuse
            buf57 = reinterpret_tensor(buf51, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf51  # reuse
            buf71 = reinterpret_tensor(buf65, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_278, clamp_min_26, angle_17, small_17, square_87, truediv_222, sub_134, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17, mul_483, matmul_70, mul_484, sum_73, skew_44, sin_34, truediv_221, mul_486, sum_74, where_61, where_62, mul_487, pow_148, mul_488, mul_489, div_291, neg_93, mul_490, div_292, cos_2, mul_491, mul_492, add_430, div_293, pow_149, mul_493, mul_494, neg_94, div_294, add_431, where_63, where_64, div_296, neg_95, mul_495, div_297, add_432, cos_3, mul_496, add_433, div_298, mul_498, add_434, neg_96, div_299, add_435, mul_499, div_300, ge_3, where_65, add_436, view_288, mul_507, mul_508, sum_76, mul_510, sum_77, where_66, where_67, mul_511, mul_513, neg_101, mul_514, div_303, mul_515, mul_516, add_449, div_304, mul_518, neg_102, div_305, add_450, where_68, where_69, neg_103, mul_519, div_308, add_451, mul_520, add_452, div_309, mul_522, add_453, neg_104, div_310, add_454, div_311, where_70, add_455], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf57, buf71, buf50, bmm_61, cat_96, buf64, unsqueeze_304, buf52, buf66, 14, 9, stream=raw_stream0)
            del bmm_61
            buf53 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_278, clamp_min_26, angle_17, small_17, square_87, truediv_222, sub_134, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17, mul_483, view_279, skew_44, matmul_70, permute_55, bmm_80], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_96, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf52, (14, 3, 3), (9, 3, 1), 0), out=buf53)
            buf54 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view_278, clamp_min_26, angle_17, small_17, square_87, truediv_222, sub_134, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17, mul_483, view_279, skew_44, matmul_70, permute_55, bmm_81], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf52, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_96, (14, 3, 3), (9, 1, 3), 0), out=buf54)
            buf67 = reinterpret_tensor(buf52, (14, 3, 3), (9, 3, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_26, angle_17, small_17, square_87, truediv_222, sub_134, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17, skew_44, matmul_70, permute_55, view_288, mul_507, view_289, bmm_84], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_96, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf66, (14, 3, 3), (9, 3, 1), 0), out=buf67)
            buf68 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [clamp_min_26, angle_17, small_17, square_87, truediv_222, sub_134, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17, skew_44, matmul_70, permute_55, view_288, mul_507, view_289, bmm_85], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf66, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_96, (14, 3, 3), (9, 1, 3), 0), out=buf68)
            del cat_96
            buf58 = buf24; del buf24  # reuse
            buf72 = buf23; del buf23  # reuse
            # Topologically Sorted Source Nodes: [view_278, clamp_min_26, angle_17, small_17, square_87, view_280, view_281, add_428, truediv_219, sub_133, truediv_220, add_203, sin_34, truediv_221, first_17, mul_485, add_429, view_282, select_83, select_84, select_85, select_87, select_88, select_89, neg_97, add_437, neg_98, add_438, neg_99, add_439, unsqueeze_347, unsqueeze_348, unsqueeze_349, cat_111, view_288, view_290, view_291, add_447, mul_509, add_448, view_292, select_95, select_96, select_97, select_99, select_100, select_101, neg_105, add_456, neg_106, add_457, neg_107, add_458, unsqueeze_351, unsqueeze_352, unsqueeze_353, cat_112], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf53, buf54, buf50, unsqueeze_304, buf67, buf68, buf64, buf58, buf72, 42, stream=raw_stream0)
            del unsqueeze_304
            buf60 = empty_strided_cuda((1, 3, 1, 3), (9, 3, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full_default_26, mul_477, neg_90, select_93, add_444, view_283, sum_75], Original ATen: [aten.slice_backward, aten.mul, aten.neg, aten.select, aten.add, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20.run(buf59, buf41, primals_13, buf60, 9, stream=raw_stream0)
            assert_size_stride(permute_57, (3, 4), (4, 1))
            buf61 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_26, view_284, mm_10], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf60, (3, 3), (3, 1), 0), permute_57, out=buf61)
            buf63 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_277, slice_266, view_286, bmm_82], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(permute_53, reinterpret_tensor(buf62, (14, 3, 3), (9, 3, 1), 9), out=buf63)
            del permute_53
            assert_size_stride(mul_355, (1, 14, 3), (42, 3, 1))
            buf73 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, squeeze_24, squeeze_25, unsqueeze_346, expand_194, pow_151, mul_500, mul_501, add_440, mul_502, add_441, squeeze_27, squeeze_28, unsqueeze_350, expand_195, mul_525, add_459, mul_526, add_460, slice_270], Original ATen: [aten.slice_backward, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_21.run(buf73, buf57, mul_355, buf58, buf71, buf72, 45, stream=raw_stream0)
            del mul_355
            assert_size_stride(cat_91, (1, 16, 3), (48, 3, 1))
            buf75 = buf11; del buf11  # reuse
            # Topologically Sorted Source Nodes: [getitem_292, getitem_293, edges_8, lengths_8], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_91, buf75, 15, stream=raw_stream0)
            buf104 = buf59; del buf59  # reuse
            buf106 = buf41; del buf41  # reuse
            # Topologically Sorted Source Nodes: [stretch_8, mul_535, mul_536, div_313, neg_119, constant_pad_nd_70, constant_pad_nd_71, add_511, div_335], Original ATen: [aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_22.run(buf74, primals_18, primals_16, buf75, buf104, buf106, 45, stream=raw_stream0)
            buf107 = reinterpret_tensor(buf43, (15, 3, 1), (3, 1, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [stretch_8, div_335, unsqueeze_354, view_296, transpose_24, matmul_68, permute_66, bmm_88], Original ATen: [aten.div, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_92, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf106, (15, 3, 1), (3, 1, 0), 0), out=buf107)
            assert_size_stride(pow_122, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_106, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_104, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_107, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_105, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_102, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_100, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_103, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_101, (1, 15, 3), (45, 3, 1))
            buf80 = index_106; del index_106  # reuse
            buf81 = index_107; del index_107  # reuse
            buf85 = index_102; del index_102  # reuse
            buf86 = index_103; del index_103  # reuse
            buf109 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_529, stretch_8, div_312, mul_533, mul_534, index_144, mul_540, index_146, mul_541, sub_186, mul_542, mul_543, sub_187, mul_550, index_152, mul_551, index_154, mul_552, sub_188, mul_553, mul_554, sub_189, view_297, squeeze_29, add_513, mul_584, mul_585, add_516], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.view, aten.squeeze, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_23.run(buf80, buf81, buf85, buf109, buf73, pow_122, primals_15, buf75, index_104, index_105, index_100, index_101, buf107, primals_13, 45, stream=raw_stream0)
            del index_100
            del index_101
            del index_104
            del index_105
            buf110 = reinterpret_tensor(buf39, (15, 3, 1), (3, 1, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [stretch_8, view_297, squeeze_29, add_513, mul_584, mul_585, add_516, unsqueeze_355, view_299, matmul_67, permute_69, bmm_89], Original ATen: [aten.div, aten.view, aten.squeeze, aten.add, aten.mul, aten.unsqueeze, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_92, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf109, (15, 3, 1), (3, 1, 0), 0), out=buf110)
            buf87 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [mul_529, stretch_8, div_312, mul_533, mul_534, constant_pad_nd_66, constant_pad_nd_67, add_486, mul_555], Original ATen: [aten.mul, aten.div, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_24.run(buf73, pow_122, primals_15, buf75, buf87, 42, stream=raw_stream0)
            assert_size_stride(index_98, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_96, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_99, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_97, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_93, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_332, (1, 14, 1), (14, 1, 1))
            buf88 = index_98; del index_98  # reuse
            buf90 = index_99; del index_99  # reuse
            buf91 = buf58; del buf58  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_529, stretch_8, div_312, mul_533, mul_534, neg_108, constant_pad_nd_66, constant_pad_nd_68, add_487, index_160, mul_556, index_162, mul_557, sub_190, mul_558, mul_559, sub_191, add_496, getitem_299, getitem_300, add_193, joint_stretch_8, pow_17, div_325, mul_563, add_497, div_326, neg_115, square_84, squared_25, clamp_min_25, sine_8, lt_25, gt_8, and__8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, atan2_8, truediv_211, factor_8, mul_566], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_25.run(buf88, buf90, buf73, pow_122, primals_15, buf75, buf87, index_96, index_97, primals_14, cat_93, mul_332, buf91, 42, stream=raw_stream0)
            del buf87
            del index_96
            del index_97
            buf94 = reinterpret_tensor(buf71, (1, 14, 1), (14, 1, 14), 0); del buf71  # reuse
            buf97 = reinterpret_tensor(buf57, (1, 14, 1), (14, 1, 14), 0); del buf57  # reuse
            buf96 = buf94; del buf94  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_115, mul_565, square_84, squared_25, clamp_min_25, sine_8, lt_25, gt_8, and__8, atan2_8, truediv_211, sum_84, where_72, where_73, div_328, neg_116, mul_567, div_329, mul_568, mul_569, add_500, reciprocal_1, eq_24, where_74, mul_570, mul_571, neg_117, mul_572, mul_573, add_501, div_330, mul_574, pow_157, mul_575, mul_576, div_331, add_502, mul_577, div_332, ge_6, where_75, add_503, mul_580], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf96, buf90, cat_93, mul_332, buf97, 14, stream=raw_stream0)
            del mul_332
            buf100 = reinterpret_tensor(buf67, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf67  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, full_default_41, square_84, squared_25, div_330, mul_574, pow_157, mul_575, mul_576, div_331, add_502, ge_6, where_75, add_503, expand_197, pow_158, mul_578, mul_579, add_504, select_103, select_104, select_105, add_505, add_506], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.select_backward, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf91, buf96, cat_93, buf100, 14, 9, stream=raw_stream0)
            del cat_93
            buf98 = reinterpret_tensor(buf64, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf98, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, square_84, squared_25, clamp_min_25, sine_8, div_329, mul_568, mul_569, add_500, reciprocal_1, eq_24, where_74, neg_117, mul_572, mul_573, mul_580, expand_198], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf97, buf98, 14, 3, stream=raw_stream0)
            buf101 = reinterpret_tensor(buf54, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [mul_581, neg_118, add_507, permute_62, add_508], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf98, buf100, buf101, 126, stream=raw_stream0)
            buf102 = reinterpret_tensor(buf98, (14, 3, 3), (9, 3, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [getitem_294, relative_8, permute_59, mul_581, neg_118, add_507, permute_62, add_508, view_293, bmm_86], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_92, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf101, (14, 3, 3), (9, 3, 1), 0), out=buf102)
            buf103 = reinterpret_tensor(buf100, (14, 3, 3), (9, 3, 1), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [mul_581, neg_118, add_507, permute_62, add_508, view_293, getitem_295, transpose_25, relative_8, permute_64, bmm_87], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf101, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_92, (14, 3, 3), (9, 3, 1), 0), out=buf103)
            del cat_92
            assert_size_stride(view_222, (15, 3, 1), (3, 1, 1))
            buf111 = buf62; del buf62  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_287, getitem_292, getitem_293, edges_8, stretch_8, view_294, view_295, permute_65, add_509, add_510, div_335, unsqueeze_354, view_296, permute_67, mul_583, view_297, view_298, squeeze_29, add_513, permute_68, add_514, mul_584, mul_585, add_516, unsqueeze_355, view_299, truediv_207, unsqueeze_16, matmul_67, permute_70, mul_587, view_301, add_517], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.sub, aten.div, aten.transpose, aten.add, aten.unsqueeze, aten.bmm, aten.squeeze, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf63, buf102, buf103, buf106, view_222, buf109, cat_91, buf75, buf111, 135, stream=raw_stream0)
            del view_222
            assert_size_stride(permute_72, (14, 3, 3), (9, 1, 3))
            buf117 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [slice_274, view_302, bmm_91], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf111, (14, 3, 3), (9, 3, 1), 9), permute_72, out=buf117)
            del permute_72
            assert_size_stride(permute_71, (14, 3, 3), (9, 1, 3))
            buf116 = buf103; del buf103  # reuse
            # Topologically Sorted Source Nodes: [slice_274, view_302, bmm_90], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_71, reinterpret_tensor(buf111, (14, 3, 3), (9, 3, 1), 9), out=buf116)
            buf131 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_303], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf116, buf131, 135, stream=raw_stream0)
            assert_size_stride(cat_81, (1, 15, 3, 3), (135, 9, 3, 1))
            buf133 = buf116; del buf116  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_303, slice_280, view_312, getitem_259, relative_7, permute_77, bmm_95], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf131, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_81, (14, 3, 3), (9, 1, 3), 9), out=buf133)
            assert_size_stride(bmm_54, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_85, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_270, (1, 14, 1, 1), (14, 1, 1, 1))
            buf118 = reinterpret_tensor(buf97, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf97  # reuse
            buf134 = reinterpret_tensor(buf96, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf96  # reuse
            buf119 = reinterpret_tensor(buf102, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf102  # reuse
            buf135 = buf101; del buf101  # reuse
            buf124 = reinterpret_tensor(buf118, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf118  # reuse
            buf140 = reinterpret_tensor(buf134, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf134  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_304, clamp_min_23, angle_15, small_15, square_77, truediv_197, sub_119, truediv_198, add_181, mul_268, sin_31, truediv_199, square_79, mul_269, second_15, mul_590, matmul_62, mul_591, sum_88, skew_39, sin_30, truediv_196, mul_593, sum_89, where_77, where_78, mul_594, pow_159, mul_595, mul_596, div_342, neg_124, mul_597, div_343, cos_6, mul_598, mul_599, add_526, div_344, pow_160, mul_600, mul_601, neg_125, div_345, add_527, where_79, where_80, div_347, neg_126, mul_602, div_348, add_528, cos_7, mul_603, add_529, div_349, mul_605, add_530, neg_127, div_350, add_531, mul_606, div_351, ge_7, where_81, add_532, view_314, mul_614, mul_615, sum_91, mul_617, sum_92, where_82, where_83, mul_618, mul_620, neg_132, mul_621, div_354, mul_622, mul_623, add_546, div_355, mul_625, neg_133, div_356, add_547, where_84, where_85, neg_134, mul_626, div_359, add_548, mul_627, add_549, div_360, mul_629, add_550, neg_135, div_361, add_551, div_362, where_86, add_552], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf124, buf140, buf117, bmm_54, cat_85, buf133, unsqueeze_270, buf119, buf135, 14, 9, stream=raw_stream0)
            del bmm_54
            buf120 = buf53; del buf53  # reuse
            # Topologically Sorted Source Nodes: [view_304, clamp_min_23, angle_15, small_15, square_77, truediv_197, sub_119, truediv_198, add_181, mul_268, sin_31, truediv_199, square_79, mul_269, second_15, mul_590, view_305, skew_39, matmul_62, permute_73, bmm_92], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_85, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf119, (14, 3, 3), (9, 3, 1), 0), out=buf120)
            buf121 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [view_304, clamp_min_23, angle_15, small_15, square_77, truediv_197, sub_119, truediv_198, add_181, mul_268, sin_31, truediv_199, square_79, mul_269, second_15, mul_590, view_305, skew_39, matmul_62, permute_73, bmm_93], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf119, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_85, (14, 3, 3), (9, 1, 3), 0), out=buf121)
            buf136 = reinterpret_tensor(buf119, (14, 3, 3), (9, 3, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_23, angle_15, small_15, square_77, truediv_197, sub_119, truediv_198, add_181, mul_268, sin_31, truediv_199, square_79, mul_269, second_15, skew_39, matmul_62, permute_73, view_314, mul_614, view_315, bmm_96], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_85, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf135, (14, 3, 3), (9, 3, 1), 0), out=buf136)
            buf137 = reinterpret_tensor(buf66, (14, 3, 3), (9, 3, 1), 0); del buf66  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_23, angle_15, small_15, square_77, truediv_197, sub_119, truediv_198, add_181, mul_268, sin_31, truediv_199, square_79, mul_269, second_15, skew_39, matmul_62, permute_73, view_314, mul_614, view_315, bmm_97], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf135, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_85, (14, 3, 3), (9, 1, 3), 0), out=buf137)
            del cat_85
            buf125 = buf91; del buf91  # reuse
            buf141 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [view_304, clamp_min_23, angle_15, small_15, square_77, view_306, view_307, add_524, truediv_194, sub_118, truediv_195, add_180, sin_30, truediv_196, first_15, mul_592, add_525, view_308, select_107, select_108, select_109, select_111, select_112, select_113, neg_128, add_533, neg_129, add_534, neg_130, add_535, unsqueeze_357, unsqueeze_358, unsqueeze_359, cat_113, view_314, view_316, view_317, add_544, mul_616, add_545, view_318, select_119, select_120, select_121, select_123, select_124, select_125, neg_136, add_553, neg_137, add_554, neg_138, add_555, unsqueeze_361, unsqueeze_362, unsqueeze_363, cat_114], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf120, buf121, buf117, unsqueeze_270, buf136, buf137, buf133, buf125, buf141, 42, stream=raw_stream0)
            del unsqueeze_270
            assert_size_stride(cat_80, (1, 16, 3), (48, 3, 1))
            buf143 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, lengths_7], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_80, buf143, 15, stream=raw_stream0)
            assert_size_stride(div_215, (1, 15, 1), (15, 1, 1))
            assert_size_stride(mul_315, (1, 14, 3), (42, 3, 1))
            assert_size_stride(pow_108, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_274, (1, 15, 3), (45, 3, 1))
            buf82 = buf81; del buf81  # reuse
            buf126 = buf80; del buf80  # reuse
            buf142 = buf109; del buf109  # reuse
            buf144 = add_274; del add_274  # reuse
            buf127 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, eq_20, log, full_default_41, mul_529, stretch_8, div_312, mul_533, mul_534, div_316, mul_539, add_472, add_473, div_322, mul_549, add_477, getitem_299, getitem_300, add_193, joint_stretch_8, pow_17, div_325, mul_563, neg_114, squeeze_31, squeeze_32, unsqueeze_356, expand_199, pow_162, mul_607, mul_608, add_536, mul_609, add_537, slice_277, mul_611, add_539, squeeze_34, squeeze_35, unsqueeze_360, expand_200, mul_632, add_556, mul_633, add_557, slice_284, mul_635, mul_636, stretch_7, ge_9, logical_and_2, mul_637, where_87, mul_638], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.eq, aten.log, aten.select_backward, aten.mul, aten.div, aten.add, aten.slice, aten.pow, aten.neg, aten.squeeze, aten.unsqueeze, aten.expand, aten.ge, aten.logical_and, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_unsqueeze_where_26.run(buf82, buf126, buf144, buf73, pow_122, primals_15, buf75, div_215, buf124, mul_315, buf125, buf140, buf141, pow_108, primals_19, buf143, buf88, primals_14, buf142, buf127, 45, stream=raw_stream0)
            del buf125
            del buf126
            del mul_315
            del pow_108
            assert_size_stride(div_213, (1, 14, 3), (42, 3, 1))
            buf89 = reinterpret_tensor(buf140, (1, 14, 1), (14, 1, 14), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [stretch_8, getitem_299, getitem_300, add_193, joint_stretch_8, pow_17, div_324, neg_113, mul_560, sum_83, pow_156, mul_561, mul_562, mul_564], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf88, div_213, buf75, buf89, 14, stream=raw_stream0)
            del div_213
            assert_size_stride(mul_351, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_309, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_315, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_214, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_208, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_58, (15, 3, 1), (3, 1, 1))
            assert_size_stride(mul_345, (1, 15, 1), (15, 1, 1))
            buf79 = buf47; del buf47  # reuse
            buf113 = reinterpret_tensor(div_215, (1, 15, 1), (15, 1, 15), 0); del div_215  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, eq_20, log, full_default_34, mul_528, mul_529, getitem_292, getitem_293, edges_8, stretch_8, ge_5, logical_and_1, mul_530, where_71, mul_531, sum_78, div_312, mul_532, mul_533, sum_79, add_462, mul_534, neg_108, mul_537, div_316, sum_80, add_463, mul_538, sum_81, div_318, neg_109, mul_544, mul_545, div_321, neg_111, mul_548, sum_82, add_476, add_498, add_499, div_334, neg_120, mul_582, sum_85, add_512, view_297, squeeze_29, add_513, mul_584, matmul_67, tangent_8, mul_586, sum_86, add_515, truediv_207, view_300, squeeze_30, div_337, neg_122, mul_588, sum_87, add_519, div_339, add_520], Original ATen: [aten.scalar_tensor, aten.eq, aten.log, aten.slice_backward, aten.mul, aten.slice, aten.sub, aten.div, aten.ge, aten.logical_and, aten.where, aten.sum, aten.add, aten.neg, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_27.run(buf113, buf73, pow_122, primals_15, mul_351, add_309, primals_19, buf75, div_315, div_214, buf82, buf89, buf104, div_208, buf85, buf107, primals_13, bmm_58, buf110, cat_91, mul_345, buf79, 15, stream=raw_stream0)
            del add_309
            del bmm_58
            del buf104
            del buf73
            del buf82
            del div_208
            del div_214
            del div_315
            del mul_351
            del pow_122
            buf83 = buf74; del buf74  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, getitem_292, getitem_293, edges_8, mul_535, div_319, expand_196, mul_546, neg_110, add_474, add_475], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.mul, aten.div, aten.expand, aten.neg, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_28.run(buf83, primals_18, buf79, mul_345, cat_91, 48, stream=raw_stream0)
            assert_size_stride(sub_158, (1, 15, 3), (45, 3, 1))
            buf114 = sub_158; del sub_158  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, getitem_292, getitem_293, edges_8, div_318, neg_109, mul_544, div_319, mul_545, expand_196, mul_547, add_515, truediv_207, view_300, squeeze_30, div_338, add_518, add_519, div_339, add_520, eq_25, where_76, mul_589, add_521], Original ATen: [aten.scalar_tensor, aten.slice, aten.sub, aten.div, aten.neg, aten.mul, aten.expand, aten.add, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_squeeze_sub_view_29.run(buf114, buf79, mul_345, buf110, buf75, buf113, cat_91, 45, stream=raw_stream0)
            del buf110
            del cat_91
            del mul_345
            buf115 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [slice_254, full_default_27, neg_92, add_426, add_427, slice_262, slice_268, neg_123, add_522, add_523], Original ATen: [aten.slice, aten.slice_backward, aten.neg, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_neg_slice_slice_backward_30.run(tangents_1, buf48, buf114, buf115, 48, stream=raw_stream0)
            del buf114
            del buf48
            del tangents_1
            buf128 = buf60; del buf60  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, view_297, squeeze_29, add_513, mul_584, neg_121, select_117, add_540, view_309, sum_90], Original ATen: [aten.slice_backward, aten.view, aten.squeeze, aten.add, aten.mul, aten.neg, aten.select, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_31.run(buf127, buf85, buf107, primals_13, buf128, 9, stream=raw_stream0)
            buf129 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_33, view_310, mm_11], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf128, (3, 3), (3, 1), 0), permute_57, out=buf129)
            buf169 = buf85; del buf85  # reuse
            buf171 = buf127; del buf127  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_276, mul_610, add_538, slice_282, mul_634, add_558, slice_286, stretch_7, mul_642, mul_643, div_364, neg_150, constant_pad_nd_76, constant_pad_nd_77, add_608, div_386], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.div, aten.neg, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_32.run(buf83, buf115, primals_18, primals_16, buf143, buf169, buf171, 45, stream=raw_stream0)
            buf172 = buf107; del buf107  # reuse
            # Topologically Sorted Source Nodes: [stretch_7, div_386, unsqueeze_364, view_322, transpose_21, matmul_60, permute_84, bmm_100], Original ATen: [aten.div, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_81, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf171, (15, 3, 1), (3, 1, 0), 0), out=buf172)
            assert_size_stride(div_190, (1, 15, 1), (15, 1, 1))
            assert_size_stride(index_95, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_93, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_94, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_92, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_90, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_88, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_91, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_89, (1, 15, 3), (45, 3, 1))
            buf148 = index_95; del index_95  # reuse
            buf151 = index_94; del index_94  # reuse
            buf173 = index_90; del index_90  # reuse
            buf175 = index_91; del index_91  # reuse
            # Topologically Sorted Source Nodes: [cross, stretch_7, div_363, mul_640, mul_641, div_367, mul_646, index_168, mul_647, index_170, mul_648, sub_192, mul_649, mul_650, sub_193, add_569, add_570, div_373, mul_656, add_574, mul_657, index_176, mul_658, index_178, mul_659, sub_194, mul_660, mul_661, sub_195, view_323, squeeze_36, add_610, mul_691, mul_692, add_613], Original ATen: [aten.linalg_cross, aten.div, aten.mul, aten.add, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4.run(buf148, buf151, buf173, buf175, buf142, primals_15, buf143, div_190, index_93, index_92, index_88, buf172, index_89, primals_13, 45, stream=raw_stream0)
            del index_88
            del index_89
            del index_92
            del index_93
            buf152 = buf88; del buf88  # reuse
            # Topologically Sorted Source Nodes: [stretch_7, div_363, mul_640, mul_641, constant_pad_nd_72, constant_pad_nd_73, add_583, mul_662], Original ATen: [aten.div, aten.mul, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_5.run(buf142, primals_15, buf143, buf152, 42, stream=raw_stream0)
            assert_size_stride(index_86, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_84, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_87, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_85, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_82, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_292, (1, 14, 1), (14, 1, 1))
            buf153 = index_86; del index_86  # reuse
            buf155 = index_87; del index_87  # reuse
            buf156 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [cross, stretch_7, div_363, mul_640, mul_641, neg_139, constant_pad_nd_72, constant_pad_nd_74, add_584, index_184, mul_663, index_186, mul_664, sub_196, mul_665, mul_666, sub_197, add_593, getitem_264, getitem_265, add_170, joint_stretch_7, pow_15, div_376, mul_670, add_594, div_377, neg_146, square_74, squared_22, clamp_min_22, sine_7, lt_22, gt_7, and__7, truediv_184, add_168, square_75, mul_251, truediv_185, add_169, atan2_7, truediv_186, factor_7, mul_673], Original ATen: [aten.linalg_cross, aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6.run(buf153, buf155, buf142, primals_15, buf143, buf152, index_84, index_85, primals_14, cat_82, mul_292, buf156, 42, stream=raw_stream0)
            del buf152
            del index_84
            del index_85
            assert_size_stride(div_188, (1, 14, 3), (42, 3, 1))
            buf154 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [stretch_7, getitem_264, getitem_265, add_170, joint_stretch_7, pow_15, div_375, neg_144, mul_667, sum_98, pow_167, mul_668, mul_669, mul_671], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf153, div_188, buf143, buf154, 14, stream=raw_stream0)
            del div_188
            buf176 = buf172; del buf172  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze_365, view_325, matmul_59, permute_87, bmm_101], Original ATen: [aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_81, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf175, (15, 3, 1), (3, 1, 1), 0), out=buf176)
            assert_size_stride(mul_311, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_366, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_189, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_183, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_51, (15, 3, 1), (3, 1, 1))
            assert_size_stride(mul_305, (1, 15, 1), (15, 1, 1))
            buf147 = buf79; del buf79  # reuse
            buf179 = reinterpret_tensor(div_190, (1, 15, 1), (15, 1, 15), 0); del div_190  # reuse
            # Topologically Sorted Source Nodes: [full_default_34, getitem_257, getitem_258, edges_7, stretch_7, sum_93, div_363, mul_639, mul_640, sum_94, add_559, mul_641, neg_139, mul_644, div_367, sum_95, add_560, mul_645, sum_96, div_369, neg_140, mul_651, mul_652, div_372, neg_142, mul_655, sum_97, add_573, add_595, add_596, div_385, neg_151, mul_689, sum_100, add_609, mul_691, matmul_59, tangent_7, mul_693, sum_101, add_612, truediv_182, view_326, squeeze_37, div_388, neg_153, mul_695, sum_102, add_616, div_390, add_617], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.div, aten.sum, aten.mul, aten.add, aten.neg, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8.run(buf179, buf142, primals_15, mul_311, buf143, div_366, div_189, buf144, buf148, buf154, buf169, div_183, buf173, primals_13, bmm_51, buf176, cat_80, mul_305, buf147, 15, stream=raw_stream0)
            del bmm_51
            del buf142
            del buf144
            del buf148
            del div_183
            del div_189
            del div_366
            del mul_311
            assert_size_stride(sub_140, (1, 15, 3), (45, 3, 1))
            buf180 = sub_140; del sub_140  # reuse
            buf192 = buf169; del buf169  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, full_default_41, getitem_257, getitem_258, edges_7, stretch_7, div_369, neg_140, mul_651, div_370, mul_652, expand_201, mul_654, getitem_264, getitem_265, add_170, joint_stretch_7, pow_15, div_376, mul_670, neg_145, add_612, truediv_182, view_326, squeeze_37, div_389, add_615, add_616, div_390, add_617, eq_28, where_92, mul_696, add_618, slice_291, mul_718, add_636], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.select_backward, aten.slice, aten.sub, aten.div, aten.neg, aten.mul, aten.expand, aten.add, aten.pow, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_9.run(buf180, buf147, mul_305, buf176, buf143, buf179, cat_80, buf153, primals_14, buf192, 45, stream=raw_stream0)
            del buf153
            del buf176
            buf193 = buf128; del buf128  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, mul_691, neg_152, select_141, add_637, view_335, sum_105], Original ATen: [aten.slice_backward, aten.mul, aten.neg, aten.select, aten.add, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20.run(buf192, buf173, primals_13, buf193, 9, stream=raw_stream0)
            del buf173
            del buf192
            buf194 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_40, view_336, mm_12], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf193, (3, 3), (3, 1), 0), permute_57, out=buf194)
            buf132 = buf137; del buf137  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_303, slice_280, view_312, bmm_94], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(permute_71, reinterpret_tensor(buf131, (14, 3, 3), (9, 3, 1), 9), out=buf132)
            del permute_71
            buf159 = buf154; del buf154  # reuse
            buf162 = reinterpret_tensor(buf124, (1, 14, 1), (14, 1, 14), 0); del buf124  # reuse
            buf161 = buf159; del buf159  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_146, mul_672, square_74, squared_22, clamp_min_22, sine_7, lt_22, gt_7, and__7, atan2_7, truediv_186, sum_99, where_88, where_89, div_379, neg_147, mul_674, div_380, mul_675, mul_676, add_597, reciprocal_2, eq_27, where_90, mul_677, mul_678, neg_148, mul_679, mul_680, add_598, div_381, mul_681, pow_168, mul_682, mul_683, div_382, add_599, mul_684, div_383, ge_10, where_91, add_600, mul_687], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf161, buf155, cat_82, mul_292, buf162, 14, stream=raw_stream0)
            del mul_292
            buf163 = reinterpret_tensor(buf136, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf163, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, square_74, squared_22, clamp_min_22, sine_7, div_380, mul_675, mul_676, add_597, reciprocal_2, eq_27, where_90, neg_148, mul_679, mul_680, mul_687, expand_203], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf162, buf163, 14, 3, stream=raw_stream0)
            buf165 = reinterpret_tensor(buf133, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf133  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, full_default_41, square_74, squared_22, div_381, mul_681, pow_168, mul_682, mul_683, div_382, add_599, ge_10, where_91, add_600, expand_202, pow_169, mul_685, mul_686, add_601, select_127, select_128, select_129, add_602, add_603], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.select_backward, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf156, buf161, cat_82, buf165, 14, 9, stream=raw_stream0)
            del cat_82
            buf166 = reinterpret_tensor(buf121, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [mul_688, neg_149, add_604, permute_80, add_605], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf163, buf165, buf166, 126, stream=raw_stream0)
            buf167 = reinterpret_tensor(buf165, (14, 3, 3), (9, 3, 1), 0); del buf165  # reuse
            # Topologically Sorted Source Nodes: [getitem_259, relative_7, permute_77, mul_688, neg_149, add_604, permute_80, add_605, view_319, bmm_98], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_81, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf166, (14, 3, 3), (9, 3, 1), 0), out=buf167)
            buf168 = reinterpret_tensor(buf163, (14, 3, 3), (9, 3, 1), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [mul_688, neg_149, add_604, permute_80, add_605, view_319, getitem_260, transpose_22, relative_7, permute_82, bmm_99], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf166, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_81, (14, 3, 3), (9, 3, 1), 0), out=buf168)
            del cat_81
            assert_size_stride(view_196, (15, 3, 1), (3, 1, 1))
            buf177 = buf131; del buf131  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_313, getitem_257, getitem_258, edges_7, stretch_7, view_320, view_321, permute_83, add_606, add_607, div_386, unsqueeze_364, view_322, permute_85, mul_690, view_324, permute_86, add_611, unsqueeze_365, view_325, truediv_182, unsqueeze_14, matmul_59, permute_88, mul_694, view_327, add_614], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.sub, aten.div, aten.transpose, aten.add, aten.unsqueeze, aten.bmm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf132, buf167, buf168, buf171, view_196, buf175, cat_80, buf143, buf177, 135, stream=raw_stream0)
            del view_196
            assert_size_stride(permute_90, (14, 3, 3), (9, 1, 3))
            buf182 = buf168; del buf168  # reuse
            # Topologically Sorted Source Nodes: [slice_288, view_328, bmm_103], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf177, (14, 3, 3), (9, 3, 1), 9), permute_90, out=buf182)
            del permute_90
            assert_size_stride(permute_89, (14, 3, 3), (9, 1, 3))
            buf181 = buf167; del buf167  # reuse
            # Topologically Sorted Source Nodes: [slice_288, view_328, bmm_102], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_89, reinterpret_tensor(buf177, (14, 3, 3), (9, 3, 1), 9), out=buf181)
            buf195 = buf177; del buf177  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_329], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf181, buf195, 135, stream=raw_stream0)
            assert_size_stride(cat_70, (1, 15, 3, 3), (135, 9, 3, 1))
            buf197 = buf181; del buf181  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_329, slice_294, view_338, getitem_224, relative_6, permute_95, bmm_107], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf195, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_70, (14, 3, 3), (9, 1, 3), 9), out=buf197)
            assert_size_stride(bmm_47, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_74, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_236, (1, 14, 1, 1), (14, 1, 1, 1))
            buf183 = reinterpret_tensor(buf161, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf161  # reuse
            buf198 = reinterpret_tensor(buf162, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf162  # reuse
            buf184 = reinterpret_tensor(buf132, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf132  # reuse
            buf199 = buf166; del buf166  # reuse
            buf189 = reinterpret_tensor(buf183, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf183  # reuse
            buf204 = reinterpret_tensor(buf198, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_330, clamp_min_20, angle_13, small_13, square_67, truediv_172, sub_104, truediv_173, add_158, mul_234, sin_27, truediv_174, square_69, mul_235, second_13, mul_697, matmul_54, mul_698, sum_103, skew_34, sin_26, truediv_171, mul_700, sum_104, where_93, where_94, mul_701, pow_170, mul_702, mul_703, div_393, neg_155, mul_704, div_394, cos_10, mul_705, mul_706, add_623, div_395, pow_171, mul_707, mul_708, neg_156, div_396, add_624, where_95, where_96, div_398, neg_157, mul_709, div_399, add_625, cos_11, mul_710, add_626, div_400, mul_712, add_627, neg_158, div_401, add_628, mul_713, div_402, ge_11, where_97, add_629, view_340, mul_721, mul_722, sum_106, mul_724, sum_107, where_98, where_99, mul_725, mul_727, neg_163, mul_728, div_405, mul_729, mul_730, add_643, div_406, mul_732, neg_164, div_407, add_644, where_100, where_101, neg_165, mul_733, div_410, add_645, mul_734, add_646, div_411, mul_736, add_647, neg_166, div_412, add_648, div_413, where_102, add_649], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf189, buf204, buf182, bmm_47, cat_74, buf197, unsqueeze_236, buf184, buf199, 14, 9, stream=raw_stream0)
            del bmm_47
            buf185 = buf120; del buf120  # reuse
            # Topologically Sorted Source Nodes: [view_330, clamp_min_20, angle_13, small_13, square_67, truediv_172, sub_104, truediv_173, add_158, mul_234, sin_27, truediv_174, square_69, mul_235, second_13, mul_697, view_331, skew_34, matmul_54, permute_91, bmm_104], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_74, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf184, (14, 3, 3), (9, 3, 1), 0), out=buf185)
            buf186 = buf117; del buf117  # reuse
            # Topologically Sorted Source Nodes: [view_330, clamp_min_20, angle_13, small_13, square_67, truediv_172, sub_104, truediv_173, add_158, mul_234, sin_27, truediv_174, square_69, mul_235, second_13, mul_697, view_331, skew_34, matmul_54, permute_91, bmm_105], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf184, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_74, (14, 3, 3), (9, 1, 3), 0), out=buf186)
            buf200 = reinterpret_tensor(buf184, (14, 3, 3), (9, 3, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_20, angle_13, small_13, square_67, truediv_172, sub_104, truediv_173, add_158, mul_234, sin_27, truediv_174, square_69, mul_235, second_13, skew_34, matmul_54, permute_91, view_340, mul_721, view_341, bmm_108], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_74, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf199, (14, 3, 3), (9, 3, 1), 0), out=buf200)
            buf201 = reinterpret_tensor(buf135, (14, 3, 3), (9, 3, 1), 0); del buf135  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_20, angle_13, small_13, square_67, truediv_172, sub_104, truediv_173, add_158, mul_234, sin_27, truediv_174, square_69, mul_235, second_13, skew_34, matmul_54, permute_91, view_340, mul_721, view_341, bmm_109], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf199, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_74, (14, 3, 3), (9, 1, 3), 0), out=buf201)
            del cat_74
            buf190 = buf156; del buf156  # reuse
            buf205 = buf155; del buf155  # reuse
            # Topologically Sorted Source Nodes: [view_330, clamp_min_20, angle_13, small_13, square_67, view_332, view_333, add_621, truediv_169, sub_103, truediv_170, add_157, sin_26, truediv_171, first_13, mul_699, add_622, view_334, select_131, select_132, select_133, select_135, select_136, select_137, neg_159, add_630, neg_160, add_631, neg_161, add_632, unsqueeze_367, unsqueeze_368, unsqueeze_369, cat_115, view_340, view_342, view_343, add_641, mul_723, add_642, view_344, select_143, select_144, select_145, select_147, select_148, select_149, neg_167, add_650, neg_168, add_651, neg_169, add_652, unsqueeze_371, unsqueeze_372, unsqueeze_373, cat_116], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf185, buf186, buf182, unsqueeze_236, buf200, buf201, buf197, buf190, buf205, 42, stream=raw_stream0)
            del unsqueeze_236
            assert_size_stride(mul_275, (1, 14, 3), (42, 3, 1))
            buf206 = buf151; del buf151  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, squeeze_38, squeeze_39, unsqueeze_366, expand_204, pow_173, mul_714, mul_715, add_633, mul_716, add_634, squeeze_41, squeeze_42, unsqueeze_370, expand_205, mul_739, add_653, mul_740, add_654, slice_298], Original ATen: [aten.slice_backward, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_21.run(buf206, buf189, mul_275, buf190, buf204, buf205, 45, stream=raw_stream0)
            del mul_275
            assert_size_stride(cat_69, (1, 16, 3), (48, 3, 1))
            buf207 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [getitem_222, getitem_223, edges_6, lengths_6], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_69, buf207, 15, stream=raw_stream0)
            buf149 = buf83; del buf83  # reuse
            buf191 = buf149; del buf149  # reuse
            buf210 = buf191; del buf191  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_276, mul_610, add_538, slice_282, mul_634, add_558, slice_286, getitem_257, getitem_258, edges_7, mul_642, div_370, expand_201, mul_653, neg_141, add_571, add_572, neg_154, add_619, add_620, slice_290, mul_717, add_635, slice_296, mul_741, add_655, slice_300, mul_749], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.sub, aten.div, aten.expand, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_33.run(buf210, buf115, primals_18, buf147, mul_305, cat_80, buf180, 48, stream=raw_stream0)
            del cat_80
            del mul_305
            buf237 = buf175; del buf175  # reuse
            # Topologically Sorted Source Nodes: [stretch_6, mul_750, div_415, neg_181, constant_pad_nd_82, constant_pad_nd_83, add_705, div_437], Original ATen: [aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_34.run(buf210, primals_16, buf207, buf237, 45, stream=raw_stream0)
            buf238 = reinterpret_tensor(buf171, (15, 3, 1), (3, 1, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [stretch_6, mul_750, div_415, neg_181, constant_pad_nd_82, constant_pad_nd_83, add_705, div_437, unsqueeze_374, view_348, transpose_18, matmul_52, permute_102, bmm_112], Original ATen: [aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_70, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf237, (15, 3, 1), (3, 1, 0), 0), out=buf238)
            assert_size_stride(pow_94, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_82, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_80, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_83, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_81, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_78, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_76, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_79, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_77, (1, 15, 3), (45, 3, 1))
            buf213 = index_82; del index_82  # reuse
            buf214 = index_83; del index_83  # reuse
            buf217 = index_78; del index_78  # reuse
            buf218 = index_79; del index_79  # reuse
            buf240 = buf218; del buf218  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_743, stretch_6, div_414, mul_747, mul_748, index_192, mul_754, index_194, mul_755, sub_198, mul_756, mul_757, sub_199, mul_764, index_200, mul_765, index_202, mul_766, sub_200, mul_767, mul_768, sub_201, view_349, squeeze_43, add_707, mul_798, mul_799, add_710], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.view, aten.squeeze, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_23.run(buf213, buf214, buf217, buf240, buf206, pow_94, primals_15, buf207, index_80, index_81, index_76, index_77, buf238, primals_13, 45, stream=raw_stream0)
            del index_76
            del index_77
            del index_80
            del index_81
            buf219 = buf205; del buf205  # reuse
            # Topologically Sorted Source Nodes: [mul_743, stretch_6, div_414, mul_747, mul_748, constant_pad_nd_78, constant_pad_nd_79, add_680, mul_769], Original ATen: [aten.mul, aten.div, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_24.run(buf206, pow_94, primals_15, buf207, buf219, 42, stream=raw_stream0)
            assert_size_stride(index_74, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_72, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_75, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_73, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_71, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_252, (1, 14, 1), (14, 1, 1))
            buf220 = index_74; del index_74  # reuse
            buf222 = index_75; del index_75  # reuse
            buf223 = buf190; del buf190  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_743, stretch_6, div_414, mul_747, mul_748, neg_170, constant_pad_nd_78, constant_pad_nd_80, add_681, index_208, mul_770, index_210, mul_771, sub_202, mul_772, mul_773, sub_203, add_690, getitem_229, getitem_230, add_147, joint_stretch_6, pow_13, div_427, mul_777, add_691, div_428, neg_177, square_64, squared_19, clamp_min_19, sine_6, lt_19, gt_6, and__6, truediv_159, add_145, square_65, mul_217, truediv_160, add_146, atan2_6, truediv_161, factor_6, mul_780], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_25.run(buf220, buf222, buf206, pow_94, primals_15, buf207, buf219, index_72, index_73, primals_14, cat_71, mul_252, buf223, 42, stream=raw_stream0)
            del buf219
            del index_72
            del index_73
            assert_size_stride(cat_58, (1, 16, 3), (48, 3, 1))
            buf275 = buf147; del buf147  # reuse
            # Topologically Sorted Source Nodes: [getitem_187, getitem_188, edges_5, lengths_5], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_58, buf275, 15, stream=raw_stream0)
            buf196 = buf201; del buf201  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_329, slice_294, view_338, bmm_106], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(permute_89, reinterpret_tensor(buf195, (14, 3, 3), (9, 3, 1), 9), out=buf196)
            del permute_89
            buf226 = reinterpret_tensor(buf204, (1, 14, 1), (14, 1, 14), 0); del buf204  # reuse
            buf229 = reinterpret_tensor(buf189, (1, 14, 1), (14, 1, 14), 0); del buf189  # reuse
            buf228 = buf226; del buf226  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_177, mul_779, square_64, squared_19, clamp_min_19, sine_6, lt_19, gt_6, and__6, atan2_6, truediv_161, sum_114, where_104, where_105, div_430, neg_178, mul_781, div_431, mul_782, mul_783, add_694, reciprocal_3, eq_30, where_106, mul_784, mul_785, neg_179, mul_786, mul_787, add_695, div_432, mul_788, pow_179, mul_789, mul_790, div_433, add_696, mul_791, div_434, ge_14, where_107, add_697, mul_794], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf228, buf222, cat_71, mul_252, buf229, 14, stream=raw_stream0)
            del mul_252
            buf230 = reinterpret_tensor(buf200, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf230, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, square_64, squared_19, clamp_min_19, sine_6, div_431, mul_782, mul_783, add_694, reciprocal_3, eq_30, where_106, neg_179, mul_786, mul_787, mul_794, expand_208], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf229, buf230, 14, 3, stream=raw_stream0)
            buf232 = reinterpret_tensor(buf197, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf197  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, full_default_41, square_64, squared_19, div_432, mul_788, pow_179, mul_789, mul_790, div_433, add_696, ge_14, where_107, add_697, expand_207, pow_180, mul_792, mul_793, add_698, select_151, select_152, select_153, add_699, add_700], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.select_backward, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf223, buf228, cat_71, buf232, 14, 9, stream=raw_stream0)
            del cat_71
            buf233 = reinterpret_tensor(buf186, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf186  # reuse
            # Topologically Sorted Source Nodes: [mul_795, neg_180, add_701, permute_98, add_702], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf230, buf232, buf233, 126, stream=raw_stream0)
            buf234 = reinterpret_tensor(buf232, (14, 3, 3), (9, 3, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [getitem_224, relative_6, permute_95, mul_795, neg_180, add_701, permute_98, add_702, view_345, bmm_110], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_70, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf233, (14, 3, 3), (9, 3, 1), 0), out=buf234)
            buf235 = reinterpret_tensor(buf230, (14, 3, 3), (9, 3, 1), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [mul_795, neg_180, add_701, permute_98, add_702, view_345, getitem_225, transpose_19, relative_6, permute_100, bmm_111], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf233, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_70, (14, 3, 3), (9, 3, 1), 0), out=buf235)
            assert_size_stride(view_170, (15, 3, 1), (3, 1, 1))
            buf242 = buf195; del buf195  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_339, getitem_222, getitem_223, edges_6, stretch_6, mul_750, div_415, view_346, view_347, permute_101, add_703, add_704, neg_181, constant_pad_nd_82, constant_pad_nd_83, add_705, div_437, unsqueeze_374, view_348, permute_103, mul_797, view_349, view_350, squeeze_43, add_707, permute_104, add_708, mul_798, mul_799, add_710, unsqueeze_375, view_351, truediv_157, unsqueeze_12, matmul_51, permute_106, mul_801, view_353, add_711], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.sub, aten.div, aten.mul, aten.transpose, aten.add, aten.neg, aten.constant_pad_nd, aten.unsqueeze, aten.bmm, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf196, buf234, buf235, buf237, view_170, buf240, cat_69, buf207, buf242, 135, stream=raw_stream0)
            del view_170
            assert_size_stride(permute_108, (14, 3, 3), (9, 1, 3))
            buf248 = buf235; del buf235  # reuse
            # Topologically Sorted Source Nodes: [slice_302, view_354, bmm_115], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf242, (14, 3, 3), (9, 3, 1), 9), permute_108, out=buf248)
            del permute_108
            assert_size_stride(permute_107, (14, 3, 3), (9, 1, 3))
            buf247 = buf234; del buf234  # reuse
            # Topologically Sorted Source Nodes: [slice_302, view_354, bmm_114], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_107, reinterpret_tensor(buf242, (14, 3, 3), (9, 3, 1), 9), out=buf247)
            buf263 = buf242; del buf242  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_355], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf247, buf263, 135, stream=raw_stream0)
            assert_size_stride(cat_59, (1, 15, 3, 3), (135, 9, 3, 1))
            buf265 = buf247; del buf247  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_355, slice_308, view_364, getitem_189, relative_5, permute_113, bmm_119], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf263, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_59, (14, 3, 3), (9, 1, 3), 9), out=buf265)
            assert_size_stride(bmm_40, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_63, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_202, (1, 14, 1, 1), (14, 1, 1, 1))
            buf249 = reinterpret_tensor(buf228, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf228  # reuse
            buf266 = reinterpret_tensor(buf229, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf229  # reuse
            buf250 = reinterpret_tensor(buf196, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf196  # reuse
            buf267 = buf233; del buf233  # reuse
            buf255 = reinterpret_tensor(buf249, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf249  # reuse
            buf272 = reinterpret_tensor(buf266, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf266  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_356, clamp_min_17, angle_11, small_11, square_57, truediv_147, sub_89, truediv_148, add_135, mul_200, sin_23, truediv_149, square_59, mul_201, second_11, mul_804, matmul_46, mul_805, sum_118, skew_29, sin_22, truediv_146, mul_807, sum_119, where_109, where_110, mul_808, pow_181, mul_809, mul_810, div_444, neg_186, mul_811, div_445, cos_14, mul_812, mul_813, add_720, div_446, pow_182, mul_814, mul_815, neg_187, div_447, add_721, where_111, where_112, div_449, neg_188, mul_816, div_450, add_722, cos_15, mul_817, add_723, div_451, mul_819, add_724, neg_189, div_452, add_725, mul_820, div_453, ge_15, where_113, add_726, view_366, mul_828, mul_829, sum_121, mul_831, sum_122, where_114, where_115, mul_832, mul_834, neg_194, mul_835, div_456, mul_836, mul_837, add_740, div_457, mul_839, neg_195, div_458, add_741, where_116, where_117, neg_196, mul_840, div_461, add_742, mul_841, add_743, div_462, mul_843, add_744, neg_197, div_463, add_745, div_464, where_118, add_746], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf255, buf272, buf248, bmm_40, cat_63, buf265, unsqueeze_202, buf250, buf267, 14, 9, stream=raw_stream0)
            del bmm_40
            buf251 = buf185; del buf185  # reuse
            # Topologically Sorted Source Nodes: [view_356, clamp_min_17, angle_11, small_11, square_57, truediv_147, sub_89, truediv_148, add_135, mul_200, sin_23, truediv_149, square_59, mul_201, second_11, mul_804, view_357, skew_29, matmul_46, permute_109, bmm_116], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_63, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf250, (14, 3, 3), (9, 3, 1), 0), out=buf251)
            buf252 = buf182; del buf182  # reuse
            # Topologically Sorted Source Nodes: [view_356, clamp_min_17, angle_11, small_11, square_57, truediv_147, sub_89, truediv_148, add_135, mul_200, sin_23, truediv_149, square_59, mul_201, second_11, mul_804, view_357, skew_29, matmul_46, permute_109, bmm_117], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf250, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_63, (14, 3, 3), (9, 1, 3), 0), out=buf252)
            buf268 = reinterpret_tensor(buf250, (14, 3, 3), (9, 3, 1), 0); del buf250  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_17, angle_11, small_11, square_57, truediv_147, sub_89, truediv_148, add_135, mul_200, sin_23, truediv_149, square_59, mul_201, second_11, skew_29, matmul_46, permute_109, view_366, mul_828, view_367, bmm_120], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_63, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf267, (14, 3, 3), (9, 3, 1), 0), out=buf268)
            buf269 = reinterpret_tensor(buf199, (14, 3, 3), (9, 3, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_17, angle_11, small_11, square_57, truediv_147, sub_89, truediv_148, add_135, mul_200, sin_23, truediv_149, square_59, mul_201, second_11, skew_29, matmul_46, permute_109, view_366, mul_828, view_367, bmm_121], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf267, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_63, (14, 3, 3), (9, 1, 3), 0), out=buf269)
            del cat_63
            buf256 = buf223; del buf223  # reuse
            buf273 = buf222; del buf222  # reuse
            # Topologically Sorted Source Nodes: [view_356, clamp_min_17, angle_11, small_11, square_57, view_358, view_359, add_718, truediv_144, sub_88, truediv_145, add_134, sin_22, truediv_146, first_11, mul_806, add_719, view_360, select_155, select_156, select_157, select_159, select_160, select_161, neg_190, add_727, neg_191, add_728, neg_192, add_729, unsqueeze_377, unsqueeze_378, unsqueeze_379, cat_117, view_366, view_368, view_369, add_738, mul_830, add_739, view_370, select_167, select_168, select_169, select_171, select_172, select_173, neg_198, add_747, neg_199, add_748, neg_200, add_749, unsqueeze_381, unsqueeze_382, unsqueeze_383, cat_118], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf251, buf252, buf248, unsqueeze_202, buf268, buf269, buf265, buf256, buf273, 42, stream=raw_stream0)
            del unsqueeze_202
            assert_size_stride(div_165, (1, 15, 1), (15, 1, 1))
            assert_size_stride(mul_235, (1, 14, 3), (42, 3, 1))
            assert_size_stride(pow_80, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_204, (1, 15, 3), (45, 3, 1))
            buf215 = buf214; del buf214  # reuse
            buf257 = buf213; del buf213  # reuse
            buf274 = buf237; del buf237  # reuse
            buf276 = add_204; del add_204  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, eq_20, log, mul_743, stretch_6, div_414, mul_747, mul_748, div_418, mul_753, add_666, add_667, div_424, mul_763, add_671, squeeze_45, squeeze_46, unsqueeze_376, expand_209, pow_184, mul_821, mul_822, add_730, mul_823, add_731, squeeze_48, squeeze_49, unsqueeze_380, expand_210, mul_846, add_750, mul_847, add_751, slice_312, mul_849, mul_850, stretch_5, ge_17, logical_and_4, mul_851, where_119, mul_852], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.eq, aten.log, aten.mul, aten.div, aten.add, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.slice, aten.ge, aten.logical_and, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_35.run(buf215, buf257, buf276, buf206, pow_94, primals_15, buf207, div_165, buf255, mul_235, buf256, buf272, buf273, pow_80, primals_19, buf275, buf274, 45, stream=raw_stream0)
            del mul_235
            del pow_80
            assert_size_stride(mul_231, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_468, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_139, (1, 15, 3), (45, 3, 1))
            buf277 = buf179; del buf179  # reuse
            buf278 = buf75; del buf75  # reuse
            buf279 = buf113; del buf113  # reuse
            # Topologically Sorted Source Nodes: [stretch_5, div_465, mul_853, mul_854, sum_124, mul_855, neg_201, mul_858, div_469, sum_125, mul_859, sum_126], Original ATen: [aten.div, aten.mul, aten.sum, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_neg_sum_36.run(buf274, primals_15, mul_231, buf275, div_468, div_139, buf277, buf278, buf279, 15, stream=raw_stream0)
            del div_468
            del mul_231
            buf284 = buf273; del buf273  # reuse
            # Topologically Sorted Source Nodes: [stretch_5, div_465, mul_854, mul_855, constant_pad_nd_84, constant_pad_nd_85, add_777, mul_876], Original ATen: [aten.div, aten.mul, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_5.run(buf274, primals_15, buf275, buf284, 42, stream=raw_stream0)
            assert_size_stride(index_62, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_60, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_63, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_61, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_60, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_212, (1, 14, 1), (14, 1, 1))
            buf285 = index_62; del index_62  # reuse
            buf287 = index_63; del index_63  # reuse
            buf288 = buf256; del buf256  # reuse
            # Topologically Sorted Source Nodes: [cross, stretch_5, div_465, mul_854, mul_855, neg_201, constant_pad_nd_84, constant_pad_nd_86, add_778, index_232, mul_877, index_234, mul_878, sub_208, mul_879, mul_880, sub_209, add_787, getitem_194, getitem_195, add_124, joint_stretch_5, pow_11, div_478, mul_884, add_788, div_479, neg_208, square_54, squared_16, clamp_min_16, sine_5, lt_16, gt_5, and__5, truediv_134, add_122, square_55, mul_183, truediv_135, add_123, atan2_5, truediv_136, factor_5, mul_887], Original ATen: [aten.linalg_cross, aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6.run(buf285, buf287, buf274, primals_15, buf275, buf284, index_60, index_61, primals_14, cat_60, mul_212, buf288, 42, stream=raw_stream0)
            del buf284
            del index_60
            del index_61
            assert_size_stride(div_163, (1, 14, 3), (42, 3, 1))
            buf221 = reinterpret_tensor(buf272, (1, 14, 1), (14, 1, 14), 0); del buf272  # reuse
            # Topologically Sorted Source Nodes: [stretch_6, getitem_229, getitem_230, add_147, joint_stretch_6, pow_13, div_426, neg_175, mul_774, sum_113, pow_178, mul_775, mul_776, mul_778], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf220, div_163, buf207, buf221, 14, stream=raw_stream0)
            del div_163
            buf241 = reinterpret_tensor(buf257, (15, 3, 1), (3, 1, 1), 0); del buf257  # reuse
            # Topologically Sorted Source Nodes: [stretch_6, view_349, squeeze_43, add_707, mul_798, mul_799, add_710, unsqueeze_375, view_351, matmul_51, permute_105, bmm_113], Original ATen: [aten.div, aten.view, aten.squeeze, aten.add, aten.mul, aten.unsqueeze, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_70, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf240, (15, 3, 1), (3, 1, 0), 0), out=buf241)
            del buf240
            del cat_70
            assert_size_stride(mul_271, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_239, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_417, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_164, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_158, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_44, (15, 3, 1), (3, 1, 1))
            assert_size_stride(mul_265, (1, 15, 1), (15, 1, 1))
            buf212 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float32)
            buf244 = reinterpret_tensor(div_165, (1, 15, 1), (15, 1, 15), 0); del div_165  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, eq_20, log, full_default_34, mul_742, mul_743, getitem_222, getitem_223, edges_6, stretch_6, ge_13, logical_and_3, mul_744, where_103, mul_745, sum_108, div_414, mul_746, mul_747, sum_109, add_656, mul_748, mul_750, div_415, neg_170, mul_751, div_418, sum_110, add_657, mul_752, sum_111, div_420, neg_171, mul_758, mul_759, div_423, neg_173, mul_762, sum_112, add_670, add_692, add_693, neg_181, constant_pad_nd_82, constant_pad_nd_83, add_705, div_436, neg_182, mul_796, sum_115, add_706, view_349, squeeze_43, add_707, mul_798, matmul_51, tangent_6, mul_800, sum_116, add_709, truediv_157, view_352, squeeze_44, div_439, neg_184, mul_802, sum_117, add_713, div_441, add_714], Original ATen: [aten.scalar_tensor, aten.eq, aten.log, aten.slice_backward, aten.mul, aten.slice, aten.sub, aten.div, aten.ge, aten.logical_and, aten.where, aten.sum, aten.add, aten.neg, aten.constant_pad_nd, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_37.run(buf244, buf206, pow_94, primals_15, mul_271, add_239, primals_19, buf207, div_417, div_164, buf215, buf210, primals_16, div_158, buf217, buf238, primals_13, bmm_44, buf241, cat_69, mul_265, buf221, buf212, 15, stream=raw_stream0)
            del add_239
            del bmm_44
            del buf206
            del buf215
            del div_158
            del div_164
            del div_417
            del mul_271
            del pow_94
            assert_size_stride(sub_122, (1, 15, 3), (45, 3, 1))
            buf245 = sub_122; del sub_122  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, getitem_222, getitem_223, edges_6, div_421, expand_206, mul_761, truediv_157, view_352, squeeze_44, div_440, add_712, eq_31, where_108, mul_803, add_715], Original ATen: [aten.scalar_tensor, aten.slice, aten.sub, aten.div, aten.expand, aten.mul, aten.view, aten.squeeze, aten.add, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_squeeze_sub_view_29.run(buf245, buf212, mul_265, buf241, buf207, buf244, cat_69, 45, stream=raw_stream0)
            del buf244
            assert_size_stride(mul_225, (1, 15, 1), (15, 1, 1))
            buf246 = buf115; del buf115  # reuse
            buf258 = buf210; del buf210  # reuse
            buf281 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float32)
            # Topologically Sorted Source Nodes: [full_default_27, slice_276, slice_282, neg_154, add_619, add_620, slice_290, slice_296, getitem_222, getitem_223, edges_6, div_421, expand_206, mul_760, neg_172, add_668, add_669, neg_185, add_716, add_717, slice_304, mul_824, add_732, slice_310, mul_848, add_752, slice_314, getitem_187, getitem_188, edges_5, mul_856, div_472, expand_211, mul_867, neg_203, add_765, add_766], Original ATen: [aten.slice_backward, aten.slice, aten.neg, aten.add, aten.sub, aten.div, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_38.run(buf246, buf258, buf180, buf245, buf212, mul_265, cat_69, primals_18, buf279, mul_225, cat_58, buf281, 48, stream=raw_stream0)
            del buf212
            del cat_69
            del mul_265
            buf301 = buf245; del buf245  # reuse
            buf303 = buf180; del buf180  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_304, slice_310, mul_848, add_752, slice_314, stretch_5, mul_856, mul_857, div_466, neg_212, constant_pad_nd_88, constant_pad_nd_89, add_802, div_488], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.div, aten.neg, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_39.run(buf258, buf246, primals_18, primals_16, buf275, buf301, buf303, 45, stream=raw_stream0)
            buf304 = buf241; del buf241  # reuse
            # Topologically Sorted Source Nodes: [stretch_5, div_488, unsqueeze_384, view_374, transpose_15, matmul_44, permute_120, bmm_124], Original ATen: [aten.div, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_59, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf303, (15, 3, 1), (3, 1, 0), 0), out=buf304)
            assert_size_stride(div_140, (1, 15, 1), (15, 1, 1))
            assert_size_stride(index_71, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_69, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_70, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_68, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_66, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_64, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_67, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_65, (1, 15, 3), (45, 3, 1))
            buf280 = index_71; del index_71  # reuse
            buf283 = index_70; del index_70  # reuse
            buf305 = index_66; del index_66  # reuse
            buf307 = index_67; del index_67  # reuse
            # Topologically Sorted Source Nodes: [cross, stretch_5, div_465, mul_854, mul_855, div_469, mul_860, index_216, mul_861, index_218, mul_862, sub_204, mul_863, mul_864, sub_205, add_763, add_764, div_475, mul_870, add_768, mul_871, index_224, mul_872, index_226, mul_873, sub_206, mul_874, mul_875, sub_207, view_375, squeeze_50, add_804, mul_905, mul_906, add_807], Original ATen: [aten.linalg_cross, aten.div, aten.mul, aten.add, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4.run(buf280, buf283, buf305, buf307, buf274, primals_15, buf275, div_140, index_69, index_68, index_64, buf304, index_65, primals_13, 45, stream=raw_stream0)
            del buf274
            del index_64
            del index_65
            del index_68
            del index_69
            buf308 = buf304; del buf304  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze_385, view_377, matmul_43, permute_123, bmm_125], Original ATen: [aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_59, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf307, (15, 3, 1), (3, 1, 1), 0), out=buf308)
            assert_size_stride(div_138, (1, 14, 3), (42, 3, 1))
            buf286 = buf221; del buf221  # reuse
            # Topologically Sorted Source Nodes: [stretch_5, getitem_194, getitem_195, add_124, joint_stretch_5, pow_11, div_477, neg_206, mul_881, sum_128, pow_189, mul_882, mul_883, mul_885], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf285, div_138, buf275, buf286, 14, stream=raw_stream0)
            del div_138
            assert_size_stride(div_133, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_37, (15, 3, 1), (3, 1, 1))
            buf282 = buf277; del buf277  # reuse
            buf302 = buf282; del buf282  # reuse
            buf311 = reinterpret_tensor(div_140, (1, 15, 1), (15, 1, 15), 0); del div_140  # reuse
            # Topologically Sorted Source Nodes: [full_default_34, getitem_187, getitem_188, edges_5, stretch_5, sum_123, add_753, add_754, div_471, neg_202, mul_865, mul_866, div_474, neg_204, mul_869, sum_127, add_767, add_789, add_790, div_487, neg_213, mul_903, sum_130, add_803, mul_905, matmul_43, tangent_5, mul_907, sum_131, add_806, truediv_132, view_378, squeeze_51, div_490, neg_215, mul_909, sum_132, add_810, div_492, add_811], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.div, aten.sum, aten.add, aten.neg, aten.mul, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_40.run(buf302, buf311, buf276, buf278, buf280, div_139, buf275, buf286, buf301, div_133, buf305, primals_13, bmm_37, buf308, cat_58, buf279, mul_225, 15, stream=raw_stream0)
            del bmm_37
            del buf276
            del buf278
            del buf302
            del div_133
            del div_139
            assert_size_stride(sub_104, (1, 15, 3), (45, 3, 1))
            buf312 = sub_104; del sub_104  # reuse
            buf259 = buf301; del buf301  # reuse
            buf323 = buf280; del buf280  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, full_default_41, stretch_6, getitem_229, getitem_230, add_147, joint_stretch_6, pow_13, div_427, mul_777, neg_176, slice_305, mul_825, add_733, getitem_187, getitem_188, edges_5, stretch_5, div_471, neg_202, mul_865, div_472, mul_866, expand_211, mul_868, getitem_194, getitem_195, add_124, joint_stretch_5, pow_11, div_478, mul_884, neg_207, add_806, truediv_132, view_378, squeeze_51, div_491, add_809, add_810, div_492, add_811, eq_34, where_124, mul_910, add_812, slice_319, mul_932, add_830], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.select_backward, aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sub, aten.expand, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_41.run(buf312, buf279, mul_225, buf308, buf275, buf311, cat_58, buf220, buf207, primals_14, buf285, buf259, buf323, 45, stream=raw_stream0)
            del buf220
            del buf285
            del buf308
            del mul_225
            buf260 = buf193; del buf193  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, view_349, squeeze_43, add_707, mul_798, neg_183, select_165, add_734, view_361, sum_120], Original ATen: [aten.slice_backward, aten.view, aten.squeeze, aten.add, aten.mul, aten.neg, aten.select, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_31.run(buf259, buf217, buf238, primals_13, buf260, 9, stream=raw_stream0)
            del buf217
            del buf238
            del buf259
            buf261 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_47, view_362, mm_13], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf260, (3, 3), (3, 1), 0), permute_57, out=buf261)
            buf324 = buf260; del buf260  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, mul_905, neg_214, select_189, add_831, view_387, sum_135], Original ATen: [aten.slice_backward, aten.mul, aten.neg, aten.select, aten.add, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20.run(buf323, buf305, primals_13, buf324, 9, stream=raw_stream0)
            buf325 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_54, view_388, mm_14], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf324, (3, 3), (3, 1), 0), permute_57, out=buf325)
            buf264 = buf269; del buf269  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_355, slice_308, view_364, bmm_118], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(permute_107, reinterpret_tensor(buf263, (14, 3, 3), (9, 3, 1), 9), out=buf264)
            del permute_107
            buf291 = buf286; del buf286  # reuse
            buf294 = reinterpret_tensor(buf255, (1, 14, 1), (14, 1, 14), 0); del buf255  # reuse
            buf293 = buf291; del buf291  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_208, mul_886, square_54, squared_16, clamp_min_16, sine_5, lt_16, gt_5, and__5, atan2_5, truediv_136, sum_129, where_120, where_121, div_481, neg_209, mul_888, div_482, mul_889, mul_890, add_791, reciprocal_4, eq_33, where_122, mul_891, mul_892, neg_210, mul_893, mul_894, add_792, div_483, mul_895, pow_190, mul_896, mul_897, div_484, add_793, mul_898, div_485, ge_18, where_123, add_794, mul_901], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf293, buf287, cat_60, mul_212, buf294, 14, stream=raw_stream0)
            del mul_212
            buf295 = reinterpret_tensor(buf268, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf268  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf295, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, square_54, squared_16, clamp_min_16, sine_5, div_482, mul_889, mul_890, add_791, reciprocal_4, eq_33, where_122, neg_210, mul_893, mul_894, mul_901, expand_213], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf294, buf295, 14, 3, stream=raw_stream0)
            buf297 = reinterpret_tensor(buf265, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf265  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, full_default_41, square_54, squared_16, div_483, mul_895, pow_190, mul_896, mul_897, div_484, add_793, ge_18, where_123, add_794, expand_212, pow_191, mul_899, mul_900, add_795, select_175, select_176, select_177, add_796, add_797], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.select_backward, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf288, buf293, cat_60, buf297, 14, 9, stream=raw_stream0)
            del cat_60
            buf298 = reinterpret_tensor(buf252, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf252  # reuse
            # Topologically Sorted Source Nodes: [mul_902, neg_211, add_798, permute_116, add_799], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf295, buf297, buf298, 126, stream=raw_stream0)
            buf299 = reinterpret_tensor(buf297, (14, 3, 3), (9, 3, 1), 0); del buf297  # reuse
            # Topologically Sorted Source Nodes: [getitem_189, relative_5, permute_113, mul_902, neg_211, add_798, permute_116, add_799, view_371, bmm_122], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_59, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf298, (14, 3, 3), (9, 3, 1), 0), out=buf299)
            buf300 = reinterpret_tensor(buf295, (14, 3, 3), (9, 3, 1), 0); del buf295  # reuse
            # Topologically Sorted Source Nodes: [mul_902, neg_211, add_798, permute_116, add_799, view_371, getitem_190, transpose_16, relative_5, permute_118, bmm_123], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf298, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_59, (14, 3, 3), (9, 3, 1), 0), out=buf300)
            del cat_59
            assert_size_stride(view_144, (15, 3, 1), (3, 1, 1))
            buf309 = buf263; del buf263  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_365, getitem_187, getitem_188, edges_5, stretch_5, view_372, view_373, permute_119, add_800, add_801, div_488, unsqueeze_384, view_374, permute_121, mul_904, view_376, permute_122, add_805, unsqueeze_385, view_377, truediv_132, unsqueeze_10, matmul_43, permute_124, mul_908, view_379, add_808], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.sub, aten.div, aten.transpose, aten.add, aten.unsqueeze, aten.bmm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf264, buf299, buf300, buf303, view_144, buf307, cat_58, buf275, buf309, 135, stream=raw_stream0)
            del cat_58
            del view_144
            assert_size_stride(permute_126, (14, 3, 3), (9, 1, 3))
            buf314 = buf300; del buf300  # reuse
            # Topologically Sorted Source Nodes: [slice_316, view_380, bmm_127], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf309, (14, 3, 3), (9, 3, 1), 9), permute_126, out=buf314)
            del permute_126
            assert_size_stride(permute_125, (14, 3, 3), (9, 1, 3))
            buf313 = buf299; del buf299  # reuse
            # Topologically Sorted Source Nodes: [slice_316, view_380, bmm_126], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_125, reinterpret_tensor(buf309, (14, 3, 3), (9, 3, 1), 9), out=buf313)
            buf326 = buf309; del buf309  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_381], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf313, buf326, 135, stream=raw_stream0)
            assert_size_stride(cat_48, (1, 15, 3, 3), (135, 9, 3, 1))
            buf328 = buf313; del buf313  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_381, slice_322, view_390, getitem_154, relative_4, permute_131, bmm_131], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf326, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_48, (14, 3, 3), (9, 1, 3), 9), out=buf328)
            assert_size_stride(bmm_33, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_52, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_168, (1, 14, 1, 1), (14, 1, 1, 1))
            buf315 = reinterpret_tensor(buf293, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf293  # reuse
            buf329 = reinterpret_tensor(buf294, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf294  # reuse
            buf316 = reinterpret_tensor(buf264, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf264  # reuse
            buf330 = buf298; del buf298  # reuse
            buf321 = reinterpret_tensor(buf315, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf315  # reuse
            buf335 = reinterpret_tensor(buf329, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf329  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_382, clamp_min_14, angle_9, small_9, square_47, truediv_122, sub_74, truediv_123, add_112, mul_166, sin_19, truediv_124, square_49, mul_167, second_9, mul_911, matmul_38, mul_912, sum_133, skew_24, sin_18, truediv_121, mul_914, sum_134, where_125, where_126, mul_915, pow_192, mul_916, mul_917, div_495, neg_217, mul_918, div_496, cos_18, mul_919, mul_920, add_817, div_497, pow_193, mul_921, mul_922, neg_218, div_498, add_818, where_127, where_128, div_500, neg_219, mul_923, div_501, add_819, cos_19, mul_924, add_820, div_502, mul_926, add_821, neg_220, div_503, add_822, mul_927, div_504, ge_19, where_129, add_823, view_392, mul_935, mul_936, sum_136, mul_938, sum_137, where_130, where_131, mul_939, mul_941, neg_225, mul_942, div_507, mul_943, mul_944, add_837, div_508, mul_946, neg_226, div_509, add_838, where_132, where_133, neg_227, mul_947, div_512, add_839, mul_948, add_840, div_513, mul_950, add_841, neg_228, div_514, add_842, div_515, where_134, add_843], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf321, buf335, buf314, bmm_33, cat_52, buf328, unsqueeze_168, buf316, buf330, 14, 9, stream=raw_stream0)
            del bmm_33
            buf317 = buf251; del buf251  # reuse
            # Topologically Sorted Source Nodes: [view_382, clamp_min_14, angle_9, small_9, square_47, truediv_122, sub_74, truediv_123, add_112, mul_166, sin_19, truediv_124, square_49, mul_167, second_9, mul_911, view_383, skew_24, matmul_38, permute_127, bmm_128], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_52, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf316, (14, 3, 3), (9, 3, 1), 0), out=buf317)
            buf318 = buf248; del buf248  # reuse
            # Topologically Sorted Source Nodes: [view_382, clamp_min_14, angle_9, small_9, square_47, truediv_122, sub_74, truediv_123, add_112, mul_166, sin_19, truediv_124, square_49, mul_167, second_9, mul_911, view_383, skew_24, matmul_38, permute_127, bmm_129], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf316, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_52, (14, 3, 3), (9, 1, 3), 0), out=buf318)
            buf331 = reinterpret_tensor(buf316, (14, 3, 3), (9, 3, 1), 0); del buf316  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_14, angle_9, small_9, square_47, truediv_122, sub_74, truediv_123, add_112, mul_166, sin_19, truediv_124, square_49, mul_167, second_9, skew_24, matmul_38, permute_127, view_392, mul_935, view_393, bmm_132], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_52, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf330, (14, 3, 3), (9, 3, 1), 0), out=buf331)
            buf332 = reinterpret_tensor(buf267, (14, 3, 3), (9, 3, 1), 0); del buf267  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_14, angle_9, small_9, square_47, truediv_122, sub_74, truediv_123, add_112, mul_166, sin_19, truediv_124, square_49, mul_167, second_9, skew_24, matmul_38, permute_127, view_392, mul_935, view_393, bmm_133], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf330, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_52, (14, 3, 3), (9, 1, 3), 0), out=buf332)
            del cat_52
            buf322 = buf288; del buf288  # reuse
            buf336 = buf287; del buf287  # reuse
            # Topologically Sorted Source Nodes: [view_382, clamp_min_14, angle_9, small_9, square_47, view_384, view_385, add_815, truediv_119, sub_73, truediv_120, add_111, sin_18, truediv_121, first_9, mul_913, add_816, view_386, select_179, select_180, select_181, select_183, select_184, select_185, neg_221, add_824, neg_222, add_825, neg_223, add_826, unsqueeze_387, unsqueeze_388, unsqueeze_389, cat_119, view_392, view_394, view_395, add_835, mul_937, add_836, view_396, select_191, select_192, select_193, select_195, select_196, select_197, neg_229, add_844, neg_230, add_845, neg_231, add_846, unsqueeze_391, unsqueeze_392, unsqueeze_393, cat_120], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf317, buf318, buf314, unsqueeze_168, buf331, buf332, buf328, buf322, buf336, 42, stream=raw_stream0)
            del unsqueeze_168
            assert_size_stride(mul_195, (1, 14, 3), (42, 3, 1))
            buf338 = buf283; del buf283  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, squeeze_52, squeeze_53, unsqueeze_386, expand_214, pow_195, mul_928, mul_929, add_827, mul_930, add_828, squeeze_55, squeeze_56, unsqueeze_390, expand_215, mul_953, add_847, mul_954, add_848, slice_326], Original ATen: [aten.slice_backward, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_21.run(buf338, buf321, mul_195, buf322, buf335, buf336, 45, stream=raw_stream0)
            del mul_195
            assert_size_stride(cat_47, (1, 16, 3), (48, 3, 1))
            buf339 = buf275; del buf275  # reuse
            # Topologically Sorted Source Nodes: [getitem_152, getitem_153, edges_4, lengths_4], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_47, buf339, 15, stream=raw_stream0)
            buf337 = buf281; del buf281  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_304, slice_310, neg_216, add_813, add_814, slice_318, mul_931, add_829, slice_324, mul_955, add_849], Original ATen: [aten.slice_backward, aten.slice, aten.neg, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_slice_slice_backward_42.run(buf337, buf246, buf312, 48, stream=raw_stream0)
            buf368 = buf307; del buf307  # reuse
            buf370 = buf303; del buf303  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_328, stretch_4, mul_963, mul_964, div_517, neg_243, constant_pad_nd_94, constant_pad_nd_95, add_899, div_539], Original ATen: [aten.slice_backward, aten.slice, aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43.run(buf337, primals_18, primals_16, buf339, buf368, buf370, 45, stream=raw_stream0)
            buf371 = reinterpret_tensor(buf323, (15, 3, 1), (3, 1, 1), 0); del buf323  # reuse
            # Topologically Sorted Source Nodes: [stretch_4, div_539, unsqueeze_394, view_400, transpose_12, matmul_36, permute_138, bmm_136], Original ATen: [aten.div, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_48, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf370, (15, 3, 1), (3, 1, 0), 0), out=buf371)
            assert_size_stride(pow_66, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_58, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_56, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_59, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_57, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_54, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_52, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_55, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_53, (1, 15, 3), (45, 3, 1))
            buf344 = index_58; del index_58  # reuse
            buf345 = index_59; del index_59  # reuse
            buf349 = index_54; del index_54  # reuse
            buf350 = index_55; del index_55  # reuse
            buf373 = buf350; del buf350  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_957, stretch_4, div_516, mul_961, mul_962, index_240, mul_968, index_242, mul_969, sub_210, mul_970, mul_971, sub_211, mul_978, index_248, mul_979, index_250, mul_980, sub_212, mul_981, mul_982, sub_213, view_401, squeeze_57, add_901, mul_1012, mul_1013, add_904], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.view, aten.squeeze, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_23.run(buf344, buf345, buf349, buf373, buf338, pow_66, primals_15, buf339, index_56, index_57, index_52, index_53, buf371, primals_13, 45, stream=raw_stream0)
            del index_52
            del index_53
            del index_56
            del index_57
            buf351 = buf336; del buf336  # reuse
            # Topologically Sorted Source Nodes: [mul_957, stretch_4, div_516, mul_961, mul_962, constant_pad_nd_90, constant_pad_nd_91, add_874, mul_983], Original ATen: [aten.mul, aten.div, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_24.run(buf338, pow_66, primals_15, buf339, buf351, 42, stream=raw_stream0)
            assert_size_stride(index_50, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_48, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_51, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_49, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_49, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_172, (1, 14, 1), (14, 1, 1))
            buf352 = index_50; del index_50  # reuse
            buf354 = index_51; del index_51  # reuse
            buf355 = buf322; del buf322  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_957, stretch_4, div_516, mul_961, mul_962, neg_232, constant_pad_nd_90, constant_pad_nd_92, add_875, index_256, mul_984, index_258, mul_985, sub_214, mul_986, mul_987, sub_215, add_884, getitem_159, getitem_160, add_101, joint_stretch_4, pow_9, div_529, mul_991, add_885, div_530, neg_239, square_44, squared_13, clamp_min_13, sine_4, lt_13, gt_4, and__4, truediv_109, add_99, square_45, mul_149, truediv_110, add_100, atan2_4, truediv_111, factor_4, mul_994], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_25.run(buf352, buf354, buf338, pow_66, primals_15, buf339, buf351, index_48, index_49, primals_14, cat_49, mul_172, buf355, 42, stream=raw_stream0)
            del buf351
            del index_48
            del index_49
            buf327 = buf332; del buf332  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_381, slice_322, view_390, bmm_130], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(permute_125, reinterpret_tensor(buf326, (14, 3, 3), (9, 3, 1), 9), out=buf327)
            del permute_125
            buf358 = reinterpret_tensor(buf335, (1, 14, 1), (14, 1, 14), 0); del buf335  # reuse
            buf361 = reinterpret_tensor(buf321, (1, 14, 1), (14, 1, 14), 0); del buf321  # reuse
            buf360 = buf358; del buf358  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_239, mul_993, square_44, squared_13, clamp_min_13, sine_4, lt_13, gt_4, and__4, atan2_4, truediv_111, sum_144, where_136, where_137, div_532, neg_240, mul_995, div_533, mul_996, mul_997, add_888, reciprocal_5, eq_36, where_138, mul_998, mul_999, neg_241, mul_1000, mul_1001, add_889, div_534, mul_1002, pow_201, mul_1003, mul_1004, div_535, add_890, mul_1005, div_536, ge_22, where_139, add_891, mul_1008], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf360, buf354, cat_49, mul_172, buf361, 14, stream=raw_stream0)
            del mul_172
            buf362 = reinterpret_tensor(buf331, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf331  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf362, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, square_44, squared_13, clamp_min_13, sine_4, div_533, mul_996, mul_997, add_888, reciprocal_5, eq_36, where_138, neg_241, mul_1000, mul_1001, mul_1008, expand_218], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf361, buf362, 14, 3, stream=raw_stream0)
            buf364 = reinterpret_tensor(buf328, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf328  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, full_default_41, square_44, squared_13, div_534, mul_1002, pow_201, mul_1003, mul_1004, div_535, add_890, ge_22, where_139, add_891, expand_217, pow_202, mul_1006, mul_1007, add_892, select_199, select_200, select_201, add_893, add_894], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.select_backward, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf355, buf360, cat_49, buf364, 14, 9, stream=raw_stream0)
            del cat_49
            buf365 = reinterpret_tensor(buf318, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf318  # reuse
            # Topologically Sorted Source Nodes: [mul_1009, neg_242, add_895, permute_134, add_896], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf362, buf364, buf365, 126, stream=raw_stream0)
            buf366 = reinterpret_tensor(buf364, (14, 3, 3), (9, 3, 1), 0); del buf364  # reuse
            # Topologically Sorted Source Nodes: [getitem_154, relative_4, permute_131, mul_1009, neg_242, add_895, permute_134, add_896, view_397, bmm_134], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_48, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf365, (14, 3, 3), (9, 3, 1), 0), out=buf366)
            buf367 = reinterpret_tensor(buf362, (14, 3, 3), (9, 3, 1), 0); del buf362  # reuse
            # Topologically Sorted Source Nodes: [mul_1009, neg_242, add_895, permute_134, add_896, view_397, getitem_155, transpose_13, relative_4, permute_136, bmm_135], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf365, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_48, (14, 3, 3), (9, 3, 1), 0), out=buf367)
            assert_size_stride(view_118, (15, 3, 1), (3, 1, 1))
            buf375 = buf326; del buf326  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_391, getitem_152, getitem_153, edges_4, stretch_4, view_398, view_399, permute_137, add_897, add_898, div_539, unsqueeze_394, view_400, permute_139, mul_1011, view_401, view_402, squeeze_57, add_901, permute_140, add_902, mul_1012, mul_1013, add_904, unsqueeze_395, view_403, truediv_107, unsqueeze_8, matmul_35, permute_142, mul_1015, view_405, add_905], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.sub, aten.div, aten.transpose, aten.add, aten.unsqueeze, aten.bmm, aten.squeeze, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf327, buf366, buf367, buf370, view_118, buf373, cat_47, buf339, buf375, 135, stream=raw_stream0)
            del view_118
            assert_size_stride(permute_144, (14, 3, 3), (9, 1, 3))
            buf381 = buf367; del buf367  # reuse
            # Topologically Sorted Source Nodes: [slice_330, view_406, bmm_139], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf375, (14, 3, 3), (9, 3, 1), 9), permute_144, out=buf381)
            del permute_144
            assert_size_stride(permute_143, (14, 3, 3), (9, 1, 3))
            buf380 = buf366; del buf366  # reuse
            # Topologically Sorted Source Nodes: [slice_330, view_406, bmm_138], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_143, reinterpret_tensor(buf375, (14, 3, 3), (9, 3, 1), 9), out=buf380)
            buf396 = buf375; del buf375  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_407], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf380, buf396, 135, stream=raw_stream0)
            assert_size_stride(cat_37, (1, 15, 3, 3), (135, 9, 3, 1))
            buf398 = buf380; del buf380  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_407, slice_336, view_416, getitem_119, relative_3, permute_149, bmm_143], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf396, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_37, (14, 3, 3), (9, 1, 3), 9), out=buf398)
            assert_size_stride(bmm_26, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_41, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_134, (1, 14, 1, 1), (14, 1, 1, 1))
            buf382 = reinterpret_tensor(buf360, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf360  # reuse
            buf399 = reinterpret_tensor(buf361, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf361  # reuse
            buf383 = reinterpret_tensor(buf327, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf327  # reuse
            buf400 = buf365; del buf365  # reuse
            buf388 = reinterpret_tensor(buf382, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf382  # reuse
            buf405 = reinterpret_tensor(buf399, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf399  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_408, clamp_min_11, angle_7, small_7, square_37, truediv_97, sub_59, truediv_98, add_89, mul_132, sin_15, truediv_99, square_39, mul_133, second_7, mul_1018, matmul_30, mul_1019, sum_148, skew_19, sin_14, truediv_96, mul_1021, sum_149, where_141, where_142, mul_1022, pow_203, mul_1023, mul_1024, div_546, neg_248, mul_1025, div_547, cos_22, mul_1026, mul_1027, add_914, div_548, pow_204, mul_1028, mul_1029, neg_249, div_549, add_915, where_143, where_144, div_551, neg_250, mul_1030, div_552, add_916, cos_23, mul_1031, add_917, div_553, mul_1033, add_918, neg_251, div_554, add_919, mul_1034, div_555, ge_23, where_145, add_920, view_418, mul_1042, mul_1043, sum_151, mul_1045, sum_152, where_146, where_147, mul_1046, mul_1048, neg_256, mul_1049, div_558, mul_1050, mul_1051, add_934, div_559, mul_1053, neg_257, div_560, add_935, where_148, where_149, neg_258, mul_1054, div_563, add_936, mul_1055, add_937, div_564, mul_1057, add_938, neg_259, div_565, add_939, div_566, where_150, add_940], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf388, buf405, buf381, bmm_26, cat_41, buf398, unsqueeze_134, buf383, buf400, 14, 9, stream=raw_stream0)
            del bmm_26
            buf384 = buf317; del buf317  # reuse
            # Topologically Sorted Source Nodes: [view_408, clamp_min_11, angle_7, small_7, square_37, truediv_97, sub_59, truediv_98, add_89, mul_132, sin_15, truediv_99, square_39, mul_133, second_7, mul_1018, view_409, skew_19, matmul_30, permute_145, bmm_140], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_41, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf383, (14, 3, 3), (9, 3, 1), 0), out=buf384)
            buf385 = buf314; del buf314  # reuse
            # Topologically Sorted Source Nodes: [view_408, clamp_min_11, angle_7, small_7, square_37, truediv_97, sub_59, truediv_98, add_89, mul_132, sin_15, truediv_99, square_39, mul_133, second_7, mul_1018, view_409, skew_19, matmul_30, permute_145, bmm_141], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf383, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_41, (14, 3, 3), (9, 1, 3), 0), out=buf385)
            buf401 = reinterpret_tensor(buf383, (14, 3, 3), (9, 3, 1), 0); del buf383  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_11, angle_7, small_7, square_37, truediv_97, sub_59, truediv_98, add_89, mul_132, sin_15, truediv_99, square_39, mul_133, second_7, skew_19, matmul_30, permute_145, view_418, mul_1042, view_419, bmm_144], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_41, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf400, (14, 3, 3), (9, 3, 1), 0), out=buf401)
            buf402 = reinterpret_tensor(buf330, (14, 3, 3), (9, 3, 1), 0); del buf330  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_11, angle_7, small_7, square_37, truediv_97, sub_59, truediv_98, add_89, mul_132, sin_15, truediv_99, square_39, mul_133, second_7, skew_19, matmul_30, permute_145, view_418, mul_1042, view_419, bmm_145], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf400, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_41, (14, 3, 3), (9, 1, 3), 0), out=buf402)
            del cat_41
            buf389 = buf355; del buf355  # reuse
            buf406 = buf354; del buf354  # reuse
            # Topologically Sorted Source Nodes: [view_408, clamp_min_11, angle_7, small_7, square_37, view_410, view_411, add_912, truediv_94, sub_58, truediv_95, add_88, sin_14, truediv_96, first_7, mul_1020, add_913, view_412, select_203, select_204, select_205, select_207, select_208, select_209, neg_252, add_921, neg_253, add_922, neg_254, add_923, unsqueeze_397, unsqueeze_398, unsqueeze_399, cat_121, view_418, view_420, view_421, add_932, mul_1044, add_933, view_422, select_215, select_216, select_217, select_219, select_220, select_221, neg_260, add_941, neg_261, add_942, neg_262, add_943, unsqueeze_401, unsqueeze_402, unsqueeze_403, cat_122], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf384, buf385, buf381, unsqueeze_134, buf401, buf402, buf398, buf389, buf406, 42, stream=raw_stream0)
            del unsqueeze_134
            assert_size_stride(cat_36, (1, 16, 3), (48, 3, 1))
            buf408 = buf311; del buf311  # reuse
            # Topologically Sorted Source Nodes: [getitem_117, getitem_118, edges_3, lengths_3], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_36, buf408, 15, stream=raw_stream0)
            assert_size_stride(div_115, (1, 15, 1), (15, 1, 1))
            assert_size_stride(mul_155, (1, 14, 3), (42, 3, 1))
            assert_size_stride(pow_52, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_134, (1, 15, 3), (45, 3, 1))
            buf346 = buf345; del buf345  # reuse
            buf390 = buf344; del buf344  # reuse
            buf407 = buf370; del buf370  # reuse
            buf409 = add_134; del add_134  # reuse
            buf391 = buf305; del buf305  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, eq_20, log, full_default_41, mul_957, stretch_4, div_516, mul_961, mul_962, div_520, mul_967, add_860, add_861, div_526, mul_977, add_865, getitem_159, getitem_160, add_101, joint_stretch_4, pow_9, div_529, mul_991, neg_238, squeeze_59, squeeze_60, unsqueeze_396, expand_219, pow_206, mul_1035, mul_1036, add_924, mul_1037, add_925, slice_333, mul_1039, add_927, squeeze_62, squeeze_63, unsqueeze_400, expand_220, mul_1060, add_944, mul_1061, add_945, slice_340, mul_1063, mul_1064, stretch_3, ge_25, logical_and_6, mul_1065, where_151, mul_1066], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.eq, aten.log, aten.select_backward, aten.mul, aten.div, aten.add, aten.slice, aten.pow, aten.neg, aten.squeeze, aten.unsqueeze, aten.expand, aten.ge, aten.logical_and, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_unsqueeze_where_26.run(buf346, buf390, buf409, buf338, pow_66, primals_15, buf339, div_115, buf388, mul_155, buf389, buf405, buf406, pow_52, primals_19, buf408, buf352, primals_14, buf407, buf391, 45, stream=raw_stream0)
            del buf389
            del buf390
            del mul_155
            del pow_52
            buf392 = buf324; del buf324  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, view_401, squeeze_57, add_901, mul_1012, neg_245, select_213, add_928, view_413, sum_150], Original ATen: [aten.slice_backward, aten.view, aten.squeeze, aten.add, aten.mul, aten.neg, aten.select, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_31.run(buf391, buf349, buf371, primals_13, buf392, 9, stream=raw_stream0)
            buf393 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_61, view_414, mm_15], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf392, (3, 3), (3, 1), 0), permute_57, out=buf393)
            assert_size_stride(div_113, (1, 14, 3), (42, 3, 1))
            buf353 = reinterpret_tensor(buf405, (1, 14, 1), (14, 1, 14), 0); del buf405  # reuse
            # Topologically Sorted Source Nodes: [stretch_4, getitem_159, getitem_160, add_101, joint_stretch_4, pow_9, div_528, neg_237, mul_988, sum_143, pow_200, mul_989, mul_990, mul_992], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf352, div_113, buf339, buf353, 14, stream=raw_stream0)
            del div_113
            buf374 = reinterpret_tensor(buf391, (15, 3, 1), (3, 1, 1), 0); del buf391  # reuse
            # Topologically Sorted Source Nodes: [stretch_4, view_401, squeeze_57, add_901, mul_1012, mul_1013, add_904, unsqueeze_395, view_403, matmul_35, permute_141, bmm_137], Original ATen: [aten.div, aten.view, aten.squeeze, aten.add, aten.mul, aten.unsqueeze, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_48, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf373, (15, 3, 1), (3, 1, 0), 0), out=buf374)
            del buf373
            del cat_48
            assert_size_stride(mul_191, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_169, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_519, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_114, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_108, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_30, (15, 3, 1), (3, 1, 1))
            assert_size_stride(mul_185, (1, 15, 1), (15, 1, 1))
            buf343 = buf279; del buf279  # reuse
            buf377 = reinterpret_tensor(div_115, (1, 15, 1), (15, 1, 15), 0); del div_115  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, eq_20, log, full_default_34, mul_956, mul_957, getitem_152, getitem_153, edges_4, stretch_4, ge_21, logical_and_5, mul_958, where_135, mul_959, sum_138, div_516, mul_960, mul_961, sum_139, add_850, mul_962, neg_232, mul_965, div_520, sum_140, add_851, mul_966, sum_141, div_522, neg_233, mul_972, mul_973, div_525, neg_235, mul_976, sum_142, add_864, add_886, add_887, div_538, neg_244, mul_1010, sum_145, add_900, view_401, squeeze_57, add_901, mul_1012, matmul_35, tangent_4, mul_1014, sum_146, add_903, truediv_107, view_404, squeeze_58, div_541, neg_246, mul_1016, sum_147, add_907, div_543, add_908], Original ATen: [aten.scalar_tensor, aten.eq, aten.log, aten.slice_backward, aten.mul, aten.slice, aten.sub, aten.div, aten.ge, aten.logical_and, aten.where, aten.sum, aten.add, aten.neg, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_27.run(buf377, buf338, pow_66, primals_15, mul_191, add_169, primals_19, buf339, div_519, div_114, buf346, buf353, buf368, div_108, buf349, buf371, primals_13, bmm_30, buf374, cat_47, mul_185, buf343, 15, stream=raw_stream0)
            del add_169
            del bmm_30
            del buf338
            del buf346
            del buf349
            del buf368
            del buf371
            del div_108
            del div_114
            del div_519
            del mul_191
            del pow_66
            buf347 = buf337; del buf337  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_328, getitem_152, getitem_153, edges_4, mul_963, div_523, expand_216, mul_974, neg_234, add_862, add_863], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.mul, aten.div, aten.expand, aten.neg, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_44.run(buf347, primals_18, buf343, mul_185, cat_47, 48, stream=raw_stream0)
            assert_size_stride(sub_86, (1, 15, 3), (45, 3, 1))
            buf378 = sub_86; del sub_86  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, getitem_152, getitem_153, edges_4, div_522, neg_233, mul_972, div_523, mul_973, expand_216, mul_975, add_903, truediv_107, view_404, squeeze_58, div_542, add_906, add_907, div_543, add_908, eq_37, where_140, mul_1017, add_909], Original ATen: [aten.scalar_tensor, aten.slice, aten.sub, aten.div, aten.neg, aten.mul, aten.expand, aten.add, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_squeeze_sub_view_29.run(buf378, buf343, mul_185, buf374, buf339, buf377, cat_47, 45, stream=raw_stream0)
            del cat_47
            del mul_185
            buf379 = buf246; del buf246  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_304, slice_310, neg_216, add_813, add_814, slice_318, slice_324, neg_247, add_910, add_911], Original ATen: [aten.slice_backward, aten.slice, aten.neg, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_neg_slice_slice_backward_45.run(buf379, buf312, buf378, 48, stream=raw_stream0)
            buf434 = buf378; del buf378  # reuse
            buf436 = buf312; del buf312  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_332, mul_1038, add_926, slice_338, mul_1062, add_946, slice_342, stretch_3, mul_1070, mul_1071, div_568, neg_274, constant_pad_nd_100, constant_pad_nd_101, add_996, div_590], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.div, aten.neg, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_32.run(buf347, buf379, primals_18, primals_16, buf408, buf434, buf436, 45, stream=raw_stream0)
            buf437 = buf374; del buf374  # reuse
            # Topologically Sorted Source Nodes: [stretch_3, div_590, unsqueeze_404, view_426, transpose_9, matmul_28, permute_156, bmm_148], Original ATen: [aten.div, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_37, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf436, (15, 3, 1), (3, 1, 0), 0), out=buf437)
            assert_size_stride(div_90, (1, 15, 1), (15, 1, 1))
            assert_size_stride(index_47, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_45, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_46, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_44, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_42, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_40, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_43, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_41, (1, 15, 3), (45, 3, 1))
            buf413 = index_47; del index_47  # reuse
            buf416 = index_46; del index_46  # reuse
            buf438 = index_42; del index_42  # reuse
            buf440 = index_43; del index_43  # reuse
            # Topologically Sorted Source Nodes: [cross, stretch_3, div_567, mul_1068, mul_1069, div_571, mul_1074, index_264, mul_1075, index_266, mul_1076, sub_216, mul_1077, mul_1078, sub_217, add_957, add_958, div_577, mul_1084, add_962, mul_1085, index_272, mul_1086, index_274, mul_1087, sub_218, mul_1088, mul_1089, sub_219, view_427, squeeze_64, add_998, mul_1119, mul_1120, add_1001], Original ATen: [aten.linalg_cross, aten.div, aten.mul, aten.add, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4.run(buf413, buf416, buf438, buf440, buf407, primals_15, buf408, div_90, index_45, index_44, index_40, buf437, index_41, primals_13, 45, stream=raw_stream0)
            del index_40
            del index_41
            del index_44
            del index_45
            buf417 = buf352; del buf352  # reuse
            # Topologically Sorted Source Nodes: [stretch_3, div_567, mul_1068, mul_1069, constant_pad_nd_96, constant_pad_nd_97, add_971, mul_1090], Original ATen: [aten.div, aten.mul, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_5.run(buf407, primals_15, buf408, buf417, 42, stream=raw_stream0)
            assert_size_stride(index_38, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_36, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_39, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_37, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_38, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_132, (1, 14, 1), (14, 1, 1))
            buf418 = index_38; del index_38  # reuse
            buf420 = index_39; del index_39  # reuse
            buf421 = buf406; del buf406  # reuse
            # Topologically Sorted Source Nodes: [cross, stretch_3, div_567, mul_1068, mul_1069, neg_263, constant_pad_nd_96, constant_pad_nd_98, add_972, index_280, mul_1091, index_282, mul_1092, sub_220, mul_1093, mul_1094, sub_221, add_981, getitem_124, getitem_125, add_78, joint_stretch_3, pow_7, div_580, mul_1098, add_982, div_581, neg_270, square_34, squared_10, clamp_min_10, sine_3, lt_10, gt_3, and__3, truediv_84, add_76, square_35, mul_115, truediv_85, add_77, atan2_3, truediv_86, factor_3, mul_1101], Original ATen: [aten.linalg_cross, aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6.run(buf418, buf420, buf407, primals_15, buf408, buf417, index_36, index_37, primals_14, cat_38, mul_132, buf421, 42, stream=raw_stream0)
            del buf417
            del index_36
            del index_37
            assert_size_stride(div_88, (1, 14, 3), (42, 3, 1))
            buf419 = buf353; del buf353  # reuse
            # Topologically Sorted Source Nodes: [stretch_3, getitem_124, getitem_125, add_78, joint_stretch_3, pow_7, div_579, neg_268, mul_1095, sum_158, pow_211, mul_1096, mul_1097, mul_1099], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf418, div_88, buf408, buf419, 14, stream=raw_stream0)
            del div_88
            buf441 = buf437; del buf437  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze_405, view_429, matmul_27, permute_159, bmm_149], Original ATen: [aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_37, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf440, (15, 3, 1), (3, 1, 1), 0), out=buf441)
            assert_size_stride(mul_151, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_570, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_89, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_83, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_23, (15, 3, 1), (3, 1, 1))
            assert_size_stride(mul_145, (1, 15, 1), (15, 1, 1))
            buf412 = buf377; del buf377  # reuse
            buf444 = reinterpret_tensor(div_90, (1, 15, 1), (15, 1, 15), 0); del div_90  # reuse
            # Topologically Sorted Source Nodes: [full_default_34, getitem_117, getitem_118, edges_3, stretch_3, sum_153, div_567, mul_1067, mul_1068, sum_154, add_947, mul_1069, neg_263, mul_1072, div_571, sum_155, add_948, mul_1073, sum_156, div_573, neg_264, mul_1079, mul_1080, div_576, neg_266, mul_1083, sum_157, add_961, add_983, add_984, div_589, neg_275, mul_1117, sum_160, add_997, mul_1119, matmul_27, tangent_3, mul_1121, sum_161, add_1000, truediv_82, view_430, squeeze_65, div_592, neg_277, mul_1123, sum_162, add_1004, div_594, add_1005], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.div, aten.sum, aten.mul, aten.add, aten.neg, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8.run(buf444, buf407, primals_15, mul_151, buf408, div_570, div_89, buf409, buf413, buf419, buf434, div_83, buf438, primals_13, bmm_23, buf441, cat_36, mul_145, buf412, 15, stream=raw_stream0)
            del bmm_23
            del buf407
            del buf409
            del buf413
            del div_570
            del div_83
            del div_89
            del mul_151
            assert_size_stride(sub_68, (1, 15, 3), (45, 3, 1))
            buf445 = sub_68; del sub_68  # reuse
            buf457 = buf434; del buf434  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, full_default_41, getitem_117, getitem_118, edges_3, stretch_3, div_573, neg_264, mul_1079, div_574, mul_1080, expand_221, mul_1082, getitem_124, getitem_125, add_78, joint_stretch_3, pow_7, div_580, mul_1098, neg_269, add_1000, truediv_82, view_430, squeeze_65, div_593, add_1003, add_1004, div_594, add_1005, eq_40, where_156, mul_1124, add_1006, slice_347, mul_1146, add_1024], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.select_backward, aten.slice, aten.sub, aten.div, aten.neg, aten.mul, aten.expand, aten.add, aten.pow, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_9.run(buf445, buf412, mul_145, buf441, buf408, buf444, cat_36, buf418, primals_14, buf457, 45, stream=raw_stream0)
            del buf418
            del buf441
            buf458 = buf392; del buf392  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, mul_1119, neg_276, select_237, add_1025, view_439, sum_165], Original ATen: [aten.slice_backward, aten.mul, aten.neg, aten.select, aten.add, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20.run(buf457, buf438, primals_13, buf458, 9, stream=raw_stream0)
            del buf438
            del buf457
            buf459 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_68, view_440, mm_16], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf458, (3, 3), (3, 1), 0), permute_57, out=buf459)
            buf397 = buf402; del buf402  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_407, slice_336, view_416, bmm_142], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(permute_143, reinterpret_tensor(buf396, (14, 3, 3), (9, 3, 1), 9), out=buf397)
            del permute_143
            buf424 = buf419; del buf419  # reuse
            buf427 = reinterpret_tensor(buf388, (1, 14, 1), (14, 1, 14), 0); del buf388  # reuse
            buf426 = buf424; del buf424  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_270, mul_1100, square_34, squared_10, clamp_min_10, sine_3, lt_10, gt_3, and__3, atan2_3, truediv_86, sum_159, where_152, where_153, div_583, neg_271, mul_1102, div_584, mul_1103, mul_1104, add_985, reciprocal_6, eq_39, where_154, mul_1105, mul_1106, neg_272, mul_1107, mul_1108, add_986, div_585, mul_1109, pow_212, mul_1110, mul_1111, div_586, add_987, mul_1112, div_587, ge_26, where_155, add_988, mul_1115], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf426, buf420, cat_38, mul_132, buf427, 14, stream=raw_stream0)
            del mul_132
            buf428 = reinterpret_tensor(buf401, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf401  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf428, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, square_34, squared_10, clamp_min_10, sine_3, div_584, mul_1103, mul_1104, add_985, reciprocal_6, eq_39, where_154, neg_272, mul_1107, mul_1108, mul_1115, expand_223], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf427, buf428, 14, 3, stream=raw_stream0)
            buf430 = reinterpret_tensor(buf398, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf398  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, full_default_41, square_34, squared_10, div_585, mul_1109, pow_212, mul_1110, mul_1111, div_586, add_987, ge_26, where_155, add_988, expand_222, pow_213, mul_1113, mul_1114, add_989, select_223, select_224, select_225, add_990, add_991], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.select_backward, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf421, buf426, cat_38, buf430, 14, 9, stream=raw_stream0)
            del cat_38
            buf431 = reinterpret_tensor(buf385, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf385  # reuse
            # Topologically Sorted Source Nodes: [mul_1116, neg_273, add_992, permute_152, add_993], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf428, buf430, buf431, 126, stream=raw_stream0)
            buf432 = reinterpret_tensor(buf430, (14, 3, 3), (9, 3, 1), 0); del buf430  # reuse
            # Topologically Sorted Source Nodes: [getitem_119, relative_3, permute_149, mul_1116, neg_273, add_992, permute_152, add_993, view_423, bmm_146], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_37, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf431, (14, 3, 3), (9, 3, 1), 0), out=buf432)
            buf433 = reinterpret_tensor(buf428, (14, 3, 3), (9, 3, 1), 0); del buf428  # reuse
            # Topologically Sorted Source Nodes: [mul_1116, neg_273, add_992, permute_152, add_993, view_423, getitem_120, transpose_10, relative_3, permute_154, bmm_147], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf431, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_37, (14, 3, 3), (9, 3, 1), 0), out=buf433)
            del cat_37
            assert_size_stride(view_92, (15, 3, 1), (3, 1, 1))
            buf442 = buf396; del buf396  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_417, getitem_117, getitem_118, edges_3, stretch_3, view_424, view_425, permute_155, add_994, add_995, div_590, unsqueeze_404, view_426, permute_157, mul_1118, view_428, permute_158, add_999, unsqueeze_405, view_429, truediv_82, unsqueeze_6, matmul_27, permute_160, mul_1122, view_431, add_1002], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.sub, aten.div, aten.transpose, aten.add, aten.unsqueeze, aten.bmm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf397, buf432, buf433, buf436, view_92, buf440, cat_36, buf408, buf442, 135, stream=raw_stream0)
            del view_92
            assert_size_stride(permute_162, (14, 3, 3), (9, 1, 3))
            buf447 = buf433; del buf433  # reuse
            # Topologically Sorted Source Nodes: [slice_344, view_432, bmm_151], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf442, (14, 3, 3), (9, 3, 1), 9), permute_162, out=buf447)
            del permute_162
            assert_size_stride(permute_161, (14, 3, 3), (9, 1, 3))
            buf446 = buf432; del buf432  # reuse
            # Topologically Sorted Source Nodes: [slice_344, view_432, bmm_150], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_161, reinterpret_tensor(buf442, (14, 3, 3), (9, 3, 1), 9), out=buf446)
            buf460 = buf442; del buf442  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_433], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf446, buf460, 135, stream=raw_stream0)
            assert_size_stride(cat_26, (1, 15, 3, 3), (135, 9, 3, 1))
            buf462 = buf446; del buf446  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_433, slice_350, view_442, getitem_84, relative_2, permute_167, bmm_155], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf460, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_26, (14, 3, 3), (9, 1, 3), 9), out=buf462)
            assert_size_stride(bmm_19, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_30, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_100, (1, 14, 1, 1), (14, 1, 1, 1))
            buf448 = reinterpret_tensor(buf426, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf426  # reuse
            buf463 = reinterpret_tensor(buf427, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf427  # reuse
            buf449 = reinterpret_tensor(buf397, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf397  # reuse
            buf464 = buf431; del buf431  # reuse
            buf454 = reinterpret_tensor(buf448, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf448  # reuse
            buf469 = reinterpret_tensor(buf463, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf463  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_434, clamp_min_8, angle_5, small_5, square_27, truediv_72, sub_44, truediv_73, add_66, mul_98, sin_11, truediv_74, square_29, mul_99, second_5, mul_1125, matmul_22, mul_1126, sum_163, skew_14, sin_10, truediv_71, mul_1128, sum_164, where_157, where_158, mul_1129, pow_214, mul_1130, mul_1131, div_597, neg_279, mul_1132, div_598, cos_26, mul_1133, mul_1134, add_1011, div_599, pow_215, mul_1135, mul_1136, neg_280, div_600, add_1012, where_159, where_160, div_602, neg_281, mul_1137, div_603, add_1013, cos_27, mul_1138, add_1014, div_604, mul_1140, add_1015, neg_282, div_605, add_1016, mul_1141, div_606, ge_27, where_161, add_1017, view_444, mul_1149, mul_1150, sum_166, mul_1152, sum_167, where_162, where_163, mul_1153, mul_1155, neg_287, mul_1156, div_609, mul_1157, mul_1158, add_1031, div_610, mul_1160, neg_288, div_611, add_1032, where_164, where_165, neg_289, mul_1161, div_614, add_1033, mul_1162, add_1034, div_615, mul_1164, add_1035, neg_290, div_616, add_1036, div_617, where_166, add_1037], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf454, buf469, buf447, bmm_19, cat_30, buf462, unsqueeze_100, buf449, buf464, 14, 9, stream=raw_stream0)
            del bmm_19
            buf450 = buf384; del buf384  # reuse
            # Topologically Sorted Source Nodes: [view_434, clamp_min_8, angle_5, small_5, square_27, truediv_72, sub_44, truediv_73, add_66, mul_98, sin_11, truediv_74, square_29, mul_99, second_5, mul_1125, view_435, skew_14, matmul_22, permute_163, bmm_152], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_30, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf449, (14, 3, 3), (9, 3, 1), 0), out=buf450)
            buf451 = buf381; del buf381  # reuse
            # Topologically Sorted Source Nodes: [view_434, clamp_min_8, angle_5, small_5, square_27, truediv_72, sub_44, truediv_73, add_66, mul_98, sin_11, truediv_74, square_29, mul_99, second_5, mul_1125, view_435, skew_14, matmul_22, permute_163, bmm_153], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf449, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_30, (14, 3, 3), (9, 1, 3), 0), out=buf451)
            buf465 = reinterpret_tensor(buf449, (14, 3, 3), (9, 3, 1), 0); del buf449  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_8, angle_5, small_5, square_27, truediv_72, sub_44, truediv_73, add_66, mul_98, sin_11, truediv_74, square_29, mul_99, second_5, skew_14, matmul_22, permute_163, view_444, mul_1149, view_445, bmm_156], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_30, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf464, (14, 3, 3), (9, 3, 1), 0), out=buf465)
            buf466 = reinterpret_tensor(buf400, (14, 3, 3), (9, 3, 1), 0); del buf400  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_8, angle_5, small_5, square_27, truediv_72, sub_44, truediv_73, add_66, mul_98, sin_11, truediv_74, square_29, mul_99, second_5, skew_14, matmul_22, permute_163, view_444, mul_1149, view_445, bmm_157], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf464, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_30, (14, 3, 3), (9, 1, 3), 0), out=buf466)
            del cat_30
            buf455 = buf421; del buf421  # reuse
            buf470 = buf420; del buf420  # reuse
            # Topologically Sorted Source Nodes: [view_434, clamp_min_8, angle_5, small_5, square_27, view_436, view_437, add_1009, truediv_69, sub_43, truediv_70, add_65, sin_10, truediv_71, first_5, mul_1127, add_1010, view_438, select_227, select_228, select_229, select_231, select_232, select_233, neg_283, add_1018, neg_284, add_1019, neg_285, add_1020, unsqueeze_407, unsqueeze_408, unsqueeze_409, cat_123, view_444, view_446, view_447, add_1029, mul_1151, add_1030, view_448, select_239, select_240, select_241, select_243, select_244, select_245, neg_291, add_1038, neg_292, add_1039, neg_293, add_1040, unsqueeze_411, unsqueeze_412, unsqueeze_413, cat_124], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf450, buf451, buf447, unsqueeze_100, buf465, buf466, buf462, buf455, buf470, 42, stream=raw_stream0)
            del unsqueeze_100
            assert_size_stride(mul_115, (1, 14, 3), (42, 3, 1))
            buf471 = buf416; del buf416  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, squeeze_66, squeeze_67, unsqueeze_406, expand_224, pow_217, mul_1142, mul_1143, add_1021, mul_1144, add_1022, squeeze_69, squeeze_70, unsqueeze_410, expand_225, mul_1167, add_1041, mul_1168, add_1042, slice_354], Original ATen: [aten.slice_backward, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_21.run(buf471, buf454, mul_115, buf455, buf469, buf470, 45, stream=raw_stream0)
            del mul_115
            assert_size_stride(cat_25, (1, 16, 3), (48, 3, 1))
            buf472 = buf408; del buf408  # reuse
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, lengths_2], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_25, buf472, 15, stream=raw_stream0)
            buf414 = buf347; del buf347  # reuse
            buf456 = buf414; del buf414  # reuse
            buf475 = buf456; del buf456  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_332, mul_1038, add_926, slice_338, mul_1062, add_946, slice_342, getitem_117, getitem_118, edges_3, mul_1070, div_574, expand_221, mul_1081, neg_265, add_959, add_960, neg_278, add_1007, add_1008, slice_346, mul_1145, add_1023, slice_352, mul_1169, add_1043, slice_356, mul_1177], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.sub, aten.div, aten.expand, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_33.run(buf475, buf379, primals_18, buf412, mul_145, cat_36, buf445, 48, stream=raw_stream0)
            del cat_36
            del mul_145
            buf502 = buf440; del buf440  # reuse
            # Topologically Sorted Source Nodes: [stretch_2, mul_1178, div_619, neg_305, constant_pad_nd_106, constant_pad_nd_107, add_1093, div_641], Original ATen: [aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_34.run(buf475, primals_16, buf472, buf502, 45, stream=raw_stream0)
            buf503 = reinterpret_tensor(buf436, (15, 3, 1), (3, 1, 1), 0); del buf436  # reuse
            # Topologically Sorted Source Nodes: [stretch_2, mul_1178, div_619, neg_305, constant_pad_nd_106, constant_pad_nd_107, add_1093, div_641, unsqueeze_414, view_452, transpose_6, matmul_20, permute_174, bmm_160], Original ATen: [aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_26, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf502, (15, 3, 1), (3, 1, 0), 0), out=buf503)
            assert_size_stride(pow_38, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_34, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_32, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_35, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_33, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_30, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_28, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_31, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_29, (1, 15, 3), (45, 3, 1))
            buf478 = index_34; del index_34  # reuse
            buf479 = index_35; del index_35  # reuse
            buf482 = index_30; del index_30  # reuse
            buf483 = index_31; del index_31  # reuse
            buf505 = buf483; del buf483  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_1171, stretch_2, div_618, mul_1175, mul_1176, index_288, mul_1182, index_290, mul_1183, sub_222, mul_1184, mul_1185, sub_223, mul_1192, index_296, mul_1193, index_298, mul_1194, sub_224, mul_1195, mul_1196, sub_225, view_453, squeeze_71, add_1095, mul_1226, mul_1227, add_1098], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.view, aten.squeeze, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_23.run(buf478, buf479, buf482, buf505, buf471, pow_38, primals_15, buf472, index_32, index_33, index_28, index_29, buf503, primals_13, 45, stream=raw_stream0)
            del index_28
            del index_29
            del index_32
            del index_33
            buf484 = buf470; del buf470  # reuse
            # Topologically Sorted Source Nodes: [mul_1171, stretch_2, div_618, mul_1175, mul_1176, constant_pad_nd_102, constant_pad_nd_103, add_1068, mul_1197], Original ATen: [aten.mul, aten.div, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_24.run(buf471, pow_38, primals_15, buf472, buf484, 42, stream=raw_stream0)
            assert_size_stride(index_26, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_24, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_27, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_25, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_27, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_92, (1, 14, 1), (14, 1, 1))
            buf485 = index_26; del index_26  # reuse
            buf487 = index_27; del index_27  # reuse
            buf488 = buf455; del buf455  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_1171, stretch_2, div_618, mul_1175, mul_1176, neg_294, constant_pad_nd_102, constant_pad_nd_104, add_1069, index_304, mul_1198, index_306, mul_1199, sub_226, mul_1200, mul_1201, sub_227, add_1078, getitem_89, getitem_90, add_55, joint_stretch_2, pow_5, div_631, mul_1205, add_1079, div_632, neg_301, square_24, squared_7, clamp_min_7, sine_2, lt_7, gt_2, and__2, truediv_59, add_53, square_25, mul_81, truediv_60, add_54, atan2_2, truediv_61, factor_2, mul_1208], Original ATen: [aten.linalg_cross, aten.mul, aten.div, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_25.run(buf485, buf487, buf471, pow_38, primals_15, buf472, buf484, index_24, index_25, primals_14, cat_27, mul_92, buf488, 42, stream=raw_stream0)
            del buf484
            del index_24
            del index_25
            assert_size_stride(cat_14, (1, 16, 3), (48, 3, 1))
            buf540 = buf412; del buf412  # reuse
            # Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, lengths_1], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_slice_sub_2.run(cat_14, buf540, 15, stream=raw_stream0)
            buf461 = buf466; del buf466  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_433, slice_350, view_442, bmm_154], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(permute_161, reinterpret_tensor(buf460, (14, 3, 3), (9, 3, 1), 9), out=buf461)
            del permute_161
            buf491 = reinterpret_tensor(buf469, (1, 14, 1), (14, 1, 14), 0); del buf469  # reuse
            buf494 = reinterpret_tensor(buf454, (1, 14, 1), (14, 1, 14), 0); del buf454  # reuse
            buf493 = buf491; del buf491  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_301, mul_1207, square_24, squared_7, clamp_min_7, sine_2, lt_7, gt_2, and__2, atan2_2, truediv_61, sum_174, where_168, where_169, div_634, neg_302, mul_1209, div_635, mul_1210, mul_1211, add_1082, reciprocal_7, eq_42, where_170, mul_1212, mul_1213, neg_303, mul_1214, mul_1215, add_1083, div_636, mul_1216, pow_223, mul_1217, mul_1218, div_637, add_1084, mul_1219, div_638, ge_30, where_171, add_1085, mul_1222], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf493, buf487, cat_27, mul_92, buf494, 14, stream=raw_stream0)
            del mul_92
            buf495 = reinterpret_tensor(buf465, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf465  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf495, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, square_24, squared_7, clamp_min_7, sine_2, div_635, mul_1210, mul_1211, add_1082, reciprocal_7, eq_42, where_170, neg_303, mul_1214, mul_1215, mul_1222, expand_228], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf494, buf495, 14, 3, stream=raw_stream0)
            buf497 = reinterpret_tensor(buf462, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf462  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, full_default_41, square_24, squared_7, div_636, mul_1216, pow_223, mul_1217, mul_1218, div_637, add_1084, ge_30, where_171, add_1085, expand_227, pow_224, mul_1220, mul_1221, add_1086, select_247, select_248, select_249, add_1087, add_1088], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.select_backward, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf488, buf493, cat_27, buf497, 14, 9, stream=raw_stream0)
            del cat_27
            buf498 = reinterpret_tensor(buf451, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf451  # reuse
            # Topologically Sorted Source Nodes: [mul_1223, neg_304, add_1089, permute_170, add_1090], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf495, buf497, buf498, 126, stream=raw_stream0)
            buf499 = reinterpret_tensor(buf497, (14, 3, 3), (9, 3, 1), 0); del buf497  # reuse
            # Topologically Sorted Source Nodes: [getitem_84, relative_2, permute_167, mul_1223, neg_304, add_1089, permute_170, add_1090, view_449, bmm_158], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_26, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf498, (14, 3, 3), (9, 3, 1), 0), out=buf499)
            buf500 = reinterpret_tensor(buf495, (14, 3, 3), (9, 3, 1), 0); del buf495  # reuse
            # Topologically Sorted Source Nodes: [mul_1223, neg_304, add_1089, permute_170, add_1090, view_449, getitem_85, transpose_7, relative_2, permute_172, bmm_159], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf498, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_26, (14, 3, 3), (9, 3, 1), 0), out=buf500)
            assert_size_stride(view_66, (15, 3, 1), (3, 1, 1))
            buf507 = buf460; del buf460  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_443, getitem_82, getitem_83, edges_2, stretch_2, mul_1178, div_619, view_450, view_451, permute_173, add_1091, add_1092, neg_305, constant_pad_nd_106, constant_pad_nd_107, add_1093, div_641, unsqueeze_414, view_452, permute_175, mul_1225, view_453, view_454, squeeze_71, add_1095, permute_176, add_1096, mul_1226, mul_1227, add_1098, unsqueeze_415, view_455, truediv_57, unsqueeze_4, matmul_19, permute_178, mul_1229, view_457, add_1099], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.sub, aten.div, aten.mul, aten.transpose, aten.add, aten.neg, aten.constant_pad_nd, aten.unsqueeze, aten.bmm, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf461, buf499, buf500, buf502, view_66, buf505, cat_25, buf472, buf507, 135, stream=raw_stream0)
            del view_66
            assert_size_stride(permute_180, (14, 3, 3), (9, 1, 3))
            buf513 = buf500; del buf500  # reuse
            # Topologically Sorted Source Nodes: [slice_358, view_458, bmm_163], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf507, (14, 3, 3), (9, 3, 1), 9), permute_180, out=buf513)
            del permute_180
            assert_size_stride(permute_179, (14, 3, 3), (9, 1, 3))
            buf512 = buf499; del buf499  # reuse
            # Topologically Sorted Source Nodes: [slice_358, view_458, bmm_162], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_179, reinterpret_tensor(buf507, (14, 3, 3), (9, 3, 1), 9), out=buf512)
            buf528 = buf507; del buf507  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_459], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf512, buf528, 135, stream=raw_stream0)
            assert_size_stride(cat_15, (1, 15, 3, 3), (135, 9, 3, 1))
            buf530 = buf512; del buf512  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_459, slice_364, view_468, getitem_49, relative_1, permute_185, bmm_167], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf528, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_15, (14, 3, 3), (9, 1, 3), 9), out=buf530)
            assert_size_stride(bmm_12, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_19, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_66, (1, 14, 1, 1), (14, 1, 1, 1))
            buf514 = reinterpret_tensor(buf493, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf493  # reuse
            buf531 = reinterpret_tensor(buf494, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf494  # reuse
            buf515 = reinterpret_tensor(buf461, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf461  # reuse
            buf532 = buf498; del buf498  # reuse
            buf520 = reinterpret_tensor(buf514, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf514  # reuse
            buf537 = reinterpret_tensor(buf531, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf531  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_460, clamp_min_5, angle_3, small_3, square_17, truediv_47, sub_29, truediv_48, add_43, mul_64, sin_7, truediv_49, square_19, mul_65, second_3, mul_1232, matmul_14, mul_1233, sum_178, skew_9, sin_6, truediv_46, mul_1235, sum_179, where_173, where_174, mul_1236, pow_225, mul_1237, mul_1238, div_648, neg_310, mul_1239, div_649, cos_30, mul_1240, mul_1241, add_1108, div_650, pow_226, mul_1242, mul_1243, neg_311, div_651, add_1109, where_175, where_176, div_653, neg_312, mul_1244, div_654, add_1110, cos_31, mul_1245, add_1111, div_655, mul_1247, add_1112, neg_313, div_656, add_1113, mul_1248, div_657, ge_31, where_177, add_1114, view_470, mul_1256, mul_1257, sum_181, mul_1259, sum_182, where_178, where_179, mul_1260, mul_1262, neg_318, mul_1263, div_660, mul_1264, mul_1265, add_1128, div_661, mul_1267, neg_319, div_662, add_1129, where_180, where_181, neg_320, mul_1268, div_665, add_1130, mul_1269, add_1131, div_666, mul_1271, add_1132, neg_321, div_667, add_1133, div_668, where_182, add_1134], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf520, buf537, buf513, bmm_12, cat_19, buf530, unsqueeze_66, buf515, buf532, 14, 9, stream=raw_stream0)
            del bmm_12
            buf516 = buf450; del buf450  # reuse
            # Topologically Sorted Source Nodes: [view_460, clamp_min_5, angle_3, small_3, square_17, truediv_47, sub_29, truediv_48, add_43, mul_64, sin_7, truediv_49, square_19, mul_65, second_3, mul_1232, view_461, skew_9, matmul_14, permute_181, bmm_164], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_19, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf515, (14, 3, 3), (9, 3, 1), 0), out=buf516)
            buf517 = buf447; del buf447  # reuse
            # Topologically Sorted Source Nodes: [view_460, clamp_min_5, angle_3, small_3, square_17, truediv_47, sub_29, truediv_48, add_43, mul_64, sin_7, truediv_49, square_19, mul_65, second_3, mul_1232, view_461, skew_9, matmul_14, permute_181, bmm_165], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf515, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_19, (14, 3, 3), (9, 1, 3), 0), out=buf517)
            buf533 = reinterpret_tensor(buf515, (14, 3, 3), (9, 3, 1), 0); del buf515  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_5, angle_3, small_3, square_17, truediv_47, sub_29, truediv_48, add_43, mul_64, sin_7, truediv_49, square_19, mul_65, second_3, skew_9, matmul_14, permute_181, view_470, mul_1256, view_471, bmm_168], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_19, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf532, (14, 3, 3), (9, 3, 1), 0), out=buf533)
            buf534 = reinterpret_tensor(buf464, (14, 3, 3), (9, 3, 1), 0); del buf464  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_5, angle_3, small_3, square_17, truediv_47, sub_29, truediv_48, add_43, mul_64, sin_7, truediv_49, square_19, mul_65, second_3, skew_9, matmul_14, permute_181, view_470, mul_1256, view_471, bmm_169], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf532, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_19, (14, 3, 3), (9, 1, 3), 0), out=buf534)
            del cat_19
            buf521 = buf488; del buf488  # reuse
            buf538 = buf487; del buf487  # reuse
            # Topologically Sorted Source Nodes: [view_460, clamp_min_5, angle_3, small_3, square_17, view_462, view_463, add_1106, truediv_44, sub_28, truediv_45, add_42, sin_6, truediv_46, first_3, mul_1234, add_1107, view_464, select_251, select_252, select_253, select_255, select_256, select_257, neg_314, add_1115, neg_315, add_1116, neg_316, add_1117, unsqueeze_417, unsqueeze_418, unsqueeze_419, cat_125, view_470, view_472, view_473, add_1126, mul_1258, add_1127, view_474, select_263, select_264, select_265, select_267, select_268, select_269, neg_322, add_1135, neg_323, add_1136, neg_324, add_1137, unsqueeze_421, unsqueeze_422, unsqueeze_423, cat_126], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf516, buf517, buf513, unsqueeze_66, buf533, buf534, buf530, buf521, buf538, 42, stream=raw_stream0)
            del unsqueeze_66
            assert_size_stride(div_65, (1, 15, 1), (15, 1, 1))
            assert_size_stride(mul_75, (1, 14, 3), (42, 3, 1))
            assert_size_stride(pow_24, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_64, (1, 15, 3), (45, 3, 1))
            buf480 = buf479; del buf479  # reuse
            buf522 = buf478; del buf478  # reuse
            buf539 = buf502; del buf502  # reuse
            buf541 = add_64; del add_64  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, eq_20, log, mul_1171, stretch_2, div_618, mul_1175, mul_1176, div_622, mul_1181, add_1054, add_1055, div_628, mul_1191, add_1059, squeeze_73, squeeze_74, unsqueeze_416, expand_229, pow_228, mul_1249, mul_1250, add_1118, mul_1251, add_1119, squeeze_76, squeeze_77, unsqueeze_420, expand_230, mul_1274, add_1138, mul_1275, add_1139, slice_368, mul_1277, mul_1278, stretch_1, ge_33, logical_and_8, mul_1279, where_183, mul_1280], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.eq, aten.log, aten.mul, aten.div, aten.add, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.slice, aten.ge, aten.logical_and, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_ge_log_logical_and_mul_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_35.run(buf480, buf522, buf541, buf471, pow_38, primals_15, buf472, div_65, buf520, mul_75, buf521, buf537, buf538, pow_24, primals_19, buf540, buf539, 45, stream=raw_stream0)
            del mul_75
            del pow_24
            assert_size_stride(mul_71, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_672, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_39, (1, 15, 3), (45, 3, 1))
            buf542 = buf444; del buf444  # reuse
            buf543 = buf343; del buf343  # reuse
            buf544 = buf339; del buf339  # reuse
            # Topologically Sorted Source Nodes: [stretch_1, div_669, mul_1281, mul_1282, sum_184, mul_1283, neg_325, mul_1286, div_673, sum_185, mul_1287, sum_186], Original ATen: [aten.div, aten.mul, aten.sum, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_neg_sum_36.run(buf539, primals_15, mul_71, buf540, div_672, div_39, buf542, buf543, buf544, 15, stream=raw_stream0)
            del div_672
            del mul_71
            buf549 = buf538; del buf538  # reuse
            # Topologically Sorted Source Nodes: [stretch_1, div_669, mul_1282, mul_1283, constant_pad_nd_108, constant_pad_nd_109, add_1165, mul_1304], Original ATen: [aten.div, aten.mul, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_5.run(buf539, primals_15, buf540, buf549, 42, stream=raw_stream0)
            assert_size_stride(index_14, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_12, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_15, (1, 14, 3), (42, 3, 1))
            assert_size_stride(index_13, (1, 14, 3), (42, 3, 1))
            assert_size_stride(cat_16, (1, 14, 3), (42, 3, 1))
            assert_size_stride(mul_52, (1, 14, 1), (14, 1, 1))
            buf550 = index_14; del index_14  # reuse
            buf552 = index_15; del index_15  # reuse
            buf553 = buf521; del buf521  # reuse
            # Topologically Sorted Source Nodes: [cross, stretch_1, div_669, mul_1282, mul_1283, neg_325, constant_pad_nd_108, constant_pad_nd_110, add_1166, index_328, mul_1305, index_330, mul_1306, sub_232, mul_1307, mul_1308, sub_233, add_1175, getitem_54, getitem_55, add_32, joint_stretch_1, pow_3, div_682, mul_1312, add_1176, div_683, neg_332, square_14, squared_4, clamp_min_4, sine_1, lt_4, gt_1, and__1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1, mul_1315], Original ATen: [aten.linalg_cross, aten.div, aten.mul, aten.neg, aten.constant_pad_nd, aten.add, aten.slice, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_constant_pad_nd_div_gt_linalg_cross_lt_mul_neg_pow_slice_sqrt_sum_where_6.run(buf550, buf552, buf539, primals_15, buf540, buf549, index_12, index_13, primals_14, cat_16, mul_52, buf553, 42, stream=raw_stream0)
            del buf549
            del index_12
            del index_13
            assert_size_stride(div_63, (1, 14, 3), (42, 3, 1))
            buf486 = reinterpret_tensor(buf537, (1, 14, 1), (14, 1, 14), 0); del buf537  # reuse
            # Topologically Sorted Source Nodes: [stretch_2, getitem_89, getitem_90, add_55, joint_stretch_2, pow_5, div_630, neg_299, mul_1202, sum_173, pow_222, mul_1203, mul_1204, mul_1206], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf485, div_63, buf472, buf486, 14, stream=raw_stream0)
            del div_63
            buf506 = reinterpret_tensor(buf522, (15, 3, 1), (3, 1, 1), 0); del buf522  # reuse
            # Topologically Sorted Source Nodes: [stretch_2, view_453, squeeze_71, add_1095, mul_1226, mul_1227, add_1098, unsqueeze_415, view_455, matmul_19, permute_177, bmm_161], Original ATen: [aten.div, aten.view, aten.squeeze, aten.add, aten.mul, aten.unsqueeze, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_26, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf505, (15, 3, 1), (3, 1, 0), 0), out=buf506)
            del buf505
            del cat_26
            assert_size_stride(mul_111, (1, 15, 3), (45, 3, 1))
            assert_size_stride(add_99, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_621, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_64, (1, 15, 3), (45, 3, 1))
            assert_size_stride(div_58, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_16, (15, 3, 1), (3, 1, 1))
            assert_size_stride(mul_105, (1, 15, 1), (15, 1, 1))
            buf477 = buf207; del buf207  # reuse
            buf509 = reinterpret_tensor(div_65, (1, 15, 1), (15, 1, 15), 0); del div_65  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, eq_20, log, full_default_34, mul_1170, mul_1171, getitem_82, getitem_83, edges_2, stretch_2, ge_29, logical_and_7, mul_1172, where_167, mul_1173, sum_168, div_618, mul_1174, mul_1175, sum_169, add_1044, mul_1176, mul_1178, div_619, neg_294, mul_1179, div_622, sum_170, add_1045, mul_1180, sum_171, div_624, neg_295, mul_1186, mul_1187, div_627, neg_297, mul_1190, sum_172, add_1058, add_1080, add_1081, neg_305, constant_pad_nd_106, constant_pad_nd_107, add_1093, div_640, neg_306, mul_1224, sum_175, add_1094, view_453, squeeze_71, add_1095, mul_1226, matmul_19, tangent_2, mul_1228, sum_176, add_1097, truediv_57, view_456, squeeze_72, div_643, neg_308, mul_1230, sum_177, add_1101, div_645, add_1102], Original ATen: [aten.scalar_tensor, aten.eq, aten.log, aten.slice_backward, aten.mul, aten.slice, aten.sub, aten.div, aten.ge, aten.logical_and, aten.where, aten.sum, aten.add, aten.neg, aten.constant_pad_nd, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_37.run(buf509, buf471, pow_38, primals_15, mul_111, add_99, primals_19, buf472, div_621, div_64, buf480, buf475, primals_16, div_58, buf482, buf503, primals_13, bmm_16, buf506, cat_25, mul_105, buf486, buf477, 15, stream=raw_stream0)
            del add_99
            del bmm_16
            del buf471
            del buf480
            del div_58
            del div_621
            del div_64
            del mul_111
            del pow_38
            del primals_19
            assert_size_stride(sub_50, (1, 15, 3), (45, 3, 1))
            buf510 = sub_50; del sub_50  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, getitem_82, getitem_83, edges_2, div_625, expand_226, mul_1189, truediv_57, view_456, squeeze_72, div_644, add_1100, eq_43, where_172, mul_1231, add_1103], Original ATen: [aten.scalar_tensor, aten.slice, aten.sub, aten.div, aten.expand, aten.mul, aten.view, aten.squeeze, aten.add, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_squeeze_sub_view_29.run(buf510, buf477, mul_105, buf506, buf472, buf509, cat_25, 45, stream=raw_stream0)
            del buf509
            assert_size_stride(mul_65, (1, 15, 1), (15, 1, 1))
            buf511 = buf379; del buf379  # reuse
            buf523 = buf475; del buf475  # reuse
            buf546 = buf258; del buf258  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_332, slice_338, neg_278, add_1007, add_1008, slice_346, slice_352, getitem_82, getitem_83, edges_2, div_625, expand_226, mul_1188, neg_296, add_1056, add_1057, neg_309, add_1104, add_1105, slice_360, mul_1252, add_1120, slice_366, mul_1276, add_1140, slice_370, getitem_47, getitem_48, edges_1, mul_1284, div_676, expand_231, mul_1295, neg_327, add_1153, add_1154], Original ATen: [aten.slice_backward, aten.slice, aten.neg, aten.add, aten.sub, aten.div, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_38.run(buf511, buf523, buf445, buf510, buf477, mul_105, cat_25, primals_18, buf544, mul_65, cat_14, buf546, 48, stream=raw_stream0)
            del buf477
            del cat_25
            del mul_105
            buf566 = buf510; del buf510  # reuse
            buf568 = buf445; del buf445  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_360, slice_366, mul_1276, add_1140, slice_370, stretch_1, mul_1284, mul_1285, div_670, neg_336, constant_pad_nd_112, constant_pad_nd_113, add_1190, div_692], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.add, aten.div, aten.neg, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_39.run(buf523, buf511, primals_18, primals_16, buf540, buf566, buf568, 45, stream=raw_stream0)
            del buf523
            buf569 = buf506; del buf506  # reuse
            # Topologically Sorted Source Nodes: [stretch_1, div_692, unsqueeze_424, view_478, transpose_3, matmul_12, permute_192, bmm_172], Original ATen: [aten.div, aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_15, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf568, (15, 3, 1), (3, 1, 0), 0), out=buf569)
            assert_size_stride(div_40, (1, 15, 1), (15, 1, 1))
            assert_size_stride(index_23, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_21, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_22, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_20, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_18, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_16, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_19, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_17, (1, 15, 3), (45, 3, 1))
            buf545 = index_23; del index_23  # reuse
            buf548 = index_22; del index_22  # reuse
            buf570 = index_18; del index_18  # reuse
            buf572 = index_19; del index_19  # reuse
            # Topologically Sorted Source Nodes: [cross, stretch_1, div_669, mul_1282, mul_1283, div_673, mul_1288, index_312, mul_1289, index_314, mul_1290, sub_228, mul_1291, mul_1292, sub_229, add_1151, add_1152, div_679, mul_1298, add_1156, mul_1299, index_320, mul_1300, index_322, mul_1301, sub_230, mul_1302, mul_1303, sub_231, view_479, squeeze_78, add_1192, mul_1333, mul_1334, add_1195], Original ATen: [aten.linalg_cross, aten.div, aten.mul, aten.add, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_cross_mul_squeeze_view_4.run(buf545, buf548, buf570, buf572, buf539, primals_15, buf540, div_40, index_21, index_20, index_16, buf569, index_17, primals_13, 45, stream=raw_stream0)
            del buf539
            del index_16
            del index_17
            del index_20
            del index_21
            buf573 = buf569; del buf569  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze_425, view_481, matmul_11, permute_195, bmm_173], Original ATen: [aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_15, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf572, (15, 3, 1), (3, 1, 1), 0), out=buf573)
            assert_size_stride(div_38, (1, 14, 3), (42, 3, 1))
            buf551 = buf486; del buf486  # reuse
            # Topologically Sorted Source Nodes: [stretch_1, getitem_54, getitem_55, add_32, joint_stretch_1, pow_3, div_681, neg_330, mul_1309, sum_188, pow_233, mul_1310, mul_1311, mul_1313], Original ATen: [aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sum_7.run(buf550, div_38, buf540, buf551, 14, stream=raw_stream0)
            del div_38
            assert_size_stride(div_33, (1, 15, 3), (45, 3, 1))
            assert_size_stride(bmm_9, (15, 3, 1), (3, 1, 1))
            buf547 = buf542; del buf542  # reuse
            buf567 = buf547; del buf547  # reuse
            buf576 = reinterpret_tensor(div_40, (1, 15, 1), (15, 1, 15), 0); del div_40  # reuse
            # Topologically Sorted Source Nodes: [full_default_34, getitem_47, getitem_48, edges_1, stretch_1, sum_183, add_1141, add_1142, div_675, neg_326, mul_1293, mul_1294, div_678, neg_328, mul_1297, sum_187, add_1155, add_1177, add_1178, div_691, neg_337, mul_1331, sum_190, add_1191, mul_1333, matmul_11, tangent_1, mul_1335, sum_191, add_1194, truediv_32, view_482, squeeze_79, div_694, neg_339, mul_1337, sum_192, add_1198, div_696, add_1199], Original ATen: [aten.slice_backward, aten.slice, aten.sub, aten.div, aten.sum, aten.add, aten.neg, aten.mul, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_40.run(buf567, buf576, buf541, buf543, buf545, div_39, buf540, buf551, buf566, div_33, buf570, primals_13, bmm_9, buf573, cat_14, buf544, mul_65, 15, stream=raw_stream0)
            del bmm_9
            del buf541
            del buf543
            del buf567
            del div_33
            del div_39
            assert_size_stride(sub_32, (1, 15, 3), (45, 3, 1))
            buf577 = sub_32; del sub_32  # reuse
            buf524 = buf566; del buf566  # reuse
            buf588 = buf545; del buf545  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_26, full_default_41, stretch_2, getitem_89, getitem_90, add_55, joint_stretch_2, pow_5, div_631, mul_1205, neg_300, slice_361, mul_1253, add_1121, getitem_47, getitem_48, edges_1, stretch_1, div_675, neg_326, mul_1293, div_676, mul_1294, expand_231, mul_1296, getitem_54, getitem_55, add_32, joint_stretch_1, pow_3, div_682, mul_1312, neg_331, add_1194, truediv_32, view_482, squeeze_79, div_695, add_1197, add_1198, div_696, add_1199, eq_46, where_188, mul_1338, add_1200, slice_375, mul_1360, add_1218], Original ATen: [aten.scalar_tensor, aten.slice_backward, aten.select_backward, aten.div, aten.slice, aten.add, aten.mul, aten.pow, aten.neg, aten.sub, aten.expand, aten.view, aten.squeeze, aten.eq, aten.masked_fill]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_41.run(buf577, buf544, mul_65, buf573, buf540, buf576, cat_14, buf485, buf472, primals_14, buf550, buf524, buf588, 45, stream=raw_stream0)
            del buf472
            del buf485
            del buf544
            del buf550
            del buf573
            del buf576
            del mul_65
            buf525 = buf458; del buf458  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, view_453, squeeze_71, add_1095, mul_1226, neg_307, select_261, add_1122, view_465, sum_180], Original ATen: [aten.slice_backward, aten.view, aten.squeeze, aten.add, aten.mul, aten.neg, aten.select, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_31.run(buf524, buf482, buf503, primals_13, buf525, 9, stream=raw_stream0)
            del buf482
            del buf503
            del buf524
            buf526 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_75, view_466, mm_17], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf525, (3, 3), (3, 1), 0), permute_57, out=buf526)
            buf589 = buf525; del buf525  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, mul_1333, neg_338, select_285, add_1219, view_491, sum_195], Original ATen: [aten.slice_backward, aten.mul, aten.neg, aten.select, aten.add, aten.view, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20.run(buf588, buf570, primals_13, buf589, 9, stream=raw_stream0)
            del buf570
            del buf588
            buf590 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_82, view_492, mm_18], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf589, (3, 3), (3, 1), 0), permute_57, out=buf590)
            buf529 = buf534; del buf534  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_459, slice_364, view_468, bmm_166], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(permute_179, reinterpret_tensor(buf528, (14, 3, 3), (9, 3, 1), 9), out=buf529)
            del permute_179
            buf556 = buf551; del buf551  # reuse
            buf559 = reinterpret_tensor(buf520, (1, 14, 1), (14, 1, 14), 0); del buf520  # reuse
            buf558 = buf556; del buf556  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, neg_332, mul_1314, square_14, squared_4, clamp_min_4, sine_1, lt_4, gt_1, and__1, atan2_1, truediv_36, sum_189, where_184, where_185, div_685, neg_333, mul_1316, div_686, mul_1317, mul_1318, add_1179, reciprocal_8, eq_45, where_186, mul_1319, mul_1320, neg_334, mul_1321, mul_1322, add_1180, div_687, mul_1323, pow_234, mul_1324, mul_1325, div_688, add_1181, mul_1326, div_689, ge_34, where_187, add_1182, mul_1329], Original ATen: [aten.scalar_tensor, aten.neg, aten.mul, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.atan2, aten.div, aten.where, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_eq_ge_gt_lt_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_11.run(buf558, buf552, cat_16, mul_52, buf559, 14, stream=raw_stream0)
            del mul_52
            buf560 = reinterpret_tensor(buf533, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf533  # reuse
            # Topologically Sorted Source Nodes: [full_default_40], Original ATen: [aten.diagonal_backward]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_diagonal_backward_12.run(buf560, 126, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, square_14, squared_4, clamp_min_4, sine_1, div_686, mul_1317, mul_1318, add_1179, reciprocal_8, eq_45, where_186, neg_334, mul_1321, mul_1322, mul_1329, expand_233], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.mul, aten.add, aten.reciprocal, aten.eq, aten.masked_fill, aten.neg, aten.expand]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_diagonal_backward_div_eq_expand_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_13.run(buf559, buf560, 14, 3, stream=raw_stream0)
            buf562 = reinterpret_tensor(buf530, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf530  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, full_default_40, full_default_41, square_14, squared_4, div_687, mul_1323, pow_234, mul_1324, mul_1325, div_688, add_1181, ge_34, where_187, add_1182, expand_232, pow_235, mul_1327, mul_1328, add_1183, select_271, select_272, select_273, add_1184, add_1185], Original ATen: [aten.scalar_tensor, aten.diagonal_backward, aten.select_backward, aten.pow, aten.sum, aten.div, aten.mul, aten.add, aten.ge, aten.where, aten.expand, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14.run(buf553, buf558, cat_16, buf562, 14, 9, stream=raw_stream0)
            del cat_16
            buf563 = reinterpret_tensor(buf517, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf517  # reuse
            # Topologically Sorted Source Nodes: [mul_1330, neg_335, add_1186, permute_188, add_1187], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_transpose_15.run(buf560, buf562, buf563, 126, stream=raw_stream0)
            buf564 = reinterpret_tensor(buf562, (14, 3, 3), (9, 3, 1), 0); del buf562  # reuse
            # Topologically Sorted Source Nodes: [getitem_49, relative_1, permute_185, mul_1330, neg_335, add_1186, permute_188, add_1187, view_475, bmm_170], Original ATen: [aten.slice, aten.view, aten.transpose, aten.mul, aten.neg, aten.add, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_15, (14, 3, 3), (9, 1, 3), 9), reinterpret_tensor(buf563, (14, 3, 3), (9, 3, 1), 0), out=buf564)
            buf565 = reinterpret_tensor(buf560, (14, 3, 3), (9, 3, 1), 0); del buf560  # reuse
            # Topologically Sorted Source Nodes: [mul_1330, neg_335, add_1186, permute_188, add_1187, view_475, getitem_50, transpose_4, relative_1, permute_190, bmm_171], Original ATen: [aten.mul, aten.neg, aten.add, aten.transpose, aten.view, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf563, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_15, (14, 3, 3), (9, 3, 1), 0), out=buf565)
            del cat_15
            assert_size_stride(view_40, (15, 3, 1), (3, 1, 1))
            buf574 = buf528; del buf528  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_469, getitem_47, getitem_48, edges_1, stretch_1, view_476, view_477, permute_191, add_1188, add_1189, div_692, unsqueeze_424, view_478, permute_193, mul_1332, view_480, permute_194, add_1193, unsqueeze_425, view_481, truediv_32, unsqueeze_2, matmul_11, permute_196, mul_1336, view_483, add_1196], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.sub, aten.div, aten.transpose, aten.add, aten.unsqueeze, aten.bmm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_bmm_div_slice_slice_backward_sub_transpose_unsqueeze_view_16.run(buf529, buf564, buf565, buf568, view_40, buf572, cat_14, buf540, buf574, 135, stream=raw_stream0)
            del buf540
            del buf568
            del cat_14
            del view_40
            assert_size_stride(permute_198, (14, 3, 3), (9, 1, 3))
            buf579 = buf565; del buf565  # reuse
            # Topologically Sorted Source Nodes: [slice_372, view_484, bmm_175], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf574, (14, 3, 3), (9, 3, 1), 9), permute_198, out=buf579)
            del permute_198
            assert_size_stride(permute_197, (14, 3, 3), (9, 1, 3))
            buf578 = buf564; del buf564  # reuse
            # Topologically Sorted Source Nodes: [slice_372, view_484, bmm_174], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(permute_197, reinterpret_tensor(buf574, (14, 3, 3), (9, 3, 1), 9), out=buf578)
            del permute_197
            buf591 = buf574; del buf574  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_485], Original ATen: [aten.slice_backward, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_backward_view_17.run(buf578, buf591, 135, stream=raw_stream0)
            assert_size_stride(cat_4, (1, 15, 3, 3), (135, 9, 3, 1))
            buf592 = buf578; del buf578  # reuse
            # Topologically Sorted Source Nodes: [full_default_20, view_485, slice_378, view_494, getitem_14, relative, permute_202, bmm_178], Original ATen: [aten.slice_backward, aten.view, aten.slice, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf591, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(cat_4, (14, 3, 3), (9, 1, 3), 9), out=buf592)
            del buf591
            assert_size_stride(bmm_5, (14, 3, 3), (9, 3, 1))
            assert_size_stride(cat_8, (1, 14, 9), (126, 9, 1))
            assert_size_stride(unsqueeze_32, (1, 14, 1, 1), (14, 1, 1, 1))
            buf580 = reinterpret_tensor(buf558, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf558  # reuse
            buf593 = reinterpret_tensor(buf559, (1, 14, 1, 1), (14, 1, 14, 14), 0); del buf559  # reuse
            buf581 = reinterpret_tensor(buf529, (1, 14, 3, 3), (126, 9, 3, 1), 0); del buf529  # reuse
            buf594 = buf563; del buf563  # reuse
            buf586 = reinterpret_tensor(buf580, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf580  # reuse
            buf599 = reinterpret_tensor(buf593, (1, 14, 1, 1), (14, 1, 1, 1), 0); del buf593  # reuse
            # Topologically Sorted Source Nodes: [full_default_21, view_486, clamp_min_2, angle_1, small_1, square_7, truediv_22, sub_14, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1, mul_1339, matmul_6, mul_1340, sum_193, skew_4, sin_2, truediv_21, mul_1342, sum_194, where_189, where_190, mul_1343, pow_236, mul_1344, mul_1345, div_699, neg_341, mul_1346, div_700, cos_34, mul_1347, mul_1348, add_1205, div_701, pow_237, mul_1349, mul_1350, neg_342, div_702, add_1206, where_191, where_192, div_704, neg_343, mul_1351, div_705, add_1207, cos_35, mul_1352, add_1208, div_706, mul_1354, add_1209, neg_344, div_707, add_1210, mul_1355, div_708, ge_35, where_193, add_1211, view_495, mul_1363, mul_1364, sum_196, mul_1366, sum_197, where_194, where_195, mul_1367, mul_1369, neg_349, mul_1370, div_711, mul_1371, mul_1372, add_1225, div_712, mul_1374, neg_350, div_713, add_1226, where_196, where_197, neg_351, mul_1375, div_716, add_1227, mul_1376, add_1228, div_717, mul_1378, add_1229, neg_352, div_718, add_1230, div_719, where_198, add_1231], Original ATen: [aten.scalar_tensor, aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.sum, aten.neg, aten.cos, aten.ge]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18.run(buf586, buf599, buf579, bmm_5, cat_8, buf592, unsqueeze_32, buf581, buf594, 14, 9, stream=raw_stream0)
            del bmm_5
            buf582 = buf516; del buf516  # reuse
            # Topologically Sorted Source Nodes: [view_486, clamp_min_2, angle_1, small_1, square_7, truediv_22, sub_14, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1, mul_1339, view_487, skew_4, matmul_6, permute_199, bmm_176], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_8, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf581, (14, 3, 3), (9, 3, 1), 0), out=buf582)
            buf583 = buf513; del buf513  # reuse
            # Topologically Sorted Source Nodes: [view_486, clamp_min_2, angle_1, small_1, square_7, truediv_22, sub_14, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1, mul_1339, view_487, skew_4, matmul_6, permute_199, bmm_177], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf581, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_8, (14, 3, 3), (9, 1, 3), 0), out=buf583)
            buf595 = reinterpret_tensor(buf581, (14, 3, 3), (9, 3, 1), 0); del buf581  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_2, angle_1, small_1, square_7, truediv_22, sub_14, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1, skew_4, matmul_6, permute_199, view_495, mul_1363, view_496, bmm_179], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_8, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf594, (14, 3, 3), (9, 3, 1), 0), out=buf595)
            buf596 = reinterpret_tensor(buf532, (14, 3, 3), (9, 3, 1), 0); del buf532  # reuse
            # Topologically Sorted Source Nodes: [clamp_min_2, angle_1, small_1, square_7, truediv_22, sub_14, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1, skew_4, matmul_6, permute_199, view_495, mul_1363, view_496, bmm_180], Original ATen: [aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.div, aten.rsub, aten.add, aten.mul, aten.sin, aten.where, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf594, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(cat_8, (14, 3, 3), (9, 1, 3), 0), out=buf596)
            del buf594
            del cat_8
            buf587 = buf553; del buf553  # reuse
            buf600 = buf552; del buf552  # reuse
            # Topologically Sorted Source Nodes: [view_486, clamp_min_2, angle_1, small_1, square_7, view_488, view_489, add_1203, truediv_19, sub_13, truediv_20, add_19, sin_2, truediv_21, first_1, mul_1341, add_1204, view_490, select_275, select_276, select_277, select_279, select_280, select_281, neg_345, add_1212, neg_346, add_1213, neg_347, add_1214, unsqueeze_427, unsqueeze_428, unsqueeze_429, cat_127, view_495, view_497, view_498, add_1223, mul_1365, add_1224, view_499, select_287, select_288, select_289, select_291, select_292, select_293, neg_353, add_1232, neg_354, add_1233, neg_355, add_1234, unsqueeze_431, unsqueeze_432, unsqueeze_433, cat_128], Original ATen: [aten.view, aten.clamp_min, aten.sqrt, aten.lt, aten.pow, aten.add, aten.div, aten.rsub, aten.sin, aten.where, aten.mul, aten.select, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_19.run(buf582, buf583, buf579, unsqueeze_32, buf595, buf596, buf592, buf587, buf600, 42, stream=raw_stream0)
            del buf579
            del buf582
            del buf583
            del buf592
            del buf595
            del buf596
            del unsqueeze_32
            assert_size_stride(mul_35, (1, 14, 3), (42, 3, 1))
            assert_size_stride(pow_10, (1, 15, 3), (45, 3, 1))
            buf602 = buf548; del buf548  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, squeeze_80, squeeze_81, unsqueeze_426, expand_234, pow_239, mul_1356, mul_1357, add_1215, mul_1358, add_1216, squeeze_83, squeeze_84, unsqueeze_430, expand_235, mul_1381, add_1235, mul_1382, add_1236, slice_382, mul_1384, div_720], Original ATen: [aten.slice_backward, aten.squeeze, aten.unsqueeze, aten.expand, aten.pow, aten.mul, aten.add, aten.slice, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_expand_mul_pow_slice_slice_backward_squeeze_unsqueeze_46.run(buf602, buf586, mul_35, buf587, buf599, buf600, pow_10, primals_15, 45, stream=raw_stream0)
            del buf586
            del buf587
            del buf599
            del mul_35
            del pow_10
            del primals_15
            assert_size_stride(div_6, (1, 15, 1), (15, 1, 1))
            assert_size_stride(div_12, (1, 14, 3), (42, 3, 1))
            buf603 = buf600; del buf600  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_1385, mul_1386, constant_pad_nd_114, constant_pad_nd_115, add_1242, mul_1392, index_340, mul_1393, index_342, mul_1394, sub_235], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_linalg_cross_mul_47.run(buf602, div_6, div_12, buf603, 42, stream=raw_stream0)
            del div_12
            buf606 = empty_strided_cuda((1, 14, 2), (28, 2, 1), torch.float32)
            # Topologically Sorted Source Nodes: [mul_1385, mul_1386, constant_pad_nd_114, neg_356, constant_pad_nd_116, add_1243, add_1248, getitem_19, getitem_20, add_9, joint_stretch, pow_1, div_722, mul_1395, neg_357, slice_385, mul_1397], Original ATen: [aten.mul, aten.constant_pad_nd, aten.neg, aten.add, aten.slice, aten.pow, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_pow_slice_48.run(buf602, div_6, buf603, primals_14, buf606, 28, stream=raw_stream0)
            del buf603
            del primals_14
            buf601 = buf546; del buf546  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_360, slice_366, neg_340, add_1201, add_1202, slice_374, mul_1359, add_1217, slice_380, mul_1383, add_1237], Original ATen: [aten.slice_backward, aten.slice, aten.neg, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_slice_slice_backward_42.run(buf601, buf511, buf577, 48, stream=raw_stream0)
            del buf511
            buf604 = buf577; del buf577  # reuse
            # Topologically Sorted Source Nodes: [full_default_27, slice_384, mul_1387, mul_1388, div_721, neg_358, constant_pad_nd_118, constant_pad_nd_119, add_1249, div_723], Original ATen: [aten.slice_backward, aten.slice, aten.mul, aten.div, aten.neg, aten.constant_pad_nd, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_49.run(buf601, primals_18, primals_16, div_6, buf604, 45, stream=raw_stream0)
            del buf601
            del primals_16
            del primals_18
            buf605 = reinterpret_tensor(buf572, (15, 3, 1), (3, 1, 1), 0); del buf572  # reuse
            # Topologically Sorted Source Nodes: [unsqueeze_434, view_500, transpose, matmul_4, permute_205, bmm_181], Original ATen: [aten.unsqueeze, aten.view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(cat_4, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf604, (15, 3, 1), (3, 1, 1), 0), out=buf605)
            del buf604
            del cat_4
            assert_size_stride(index_6, (1, 15, 3), (45, 3, 1))
            assert_size_stride(index_4, (1, 15, 3), (45, 3, 1))
            buf607 = index_6; del index_6  # reuse
            # Topologically Sorted Source Nodes: [cross, mul_1385, mul_1386, mul_1389, index_336, mul_1390, index_338, mul_1391, sub_234, view_501, squeeze_85, add_1250, mul_1396, neg_359], Original ATen: [aten.linalg_cross, aten.mul, aten.view, aten.squeeze, aten.add, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_linalg_cross_mul_neg_squeeze_view_50.run(buf607, buf602, div_6, index_4, buf605, primals_13, 45, stream=raw_stream0)
            del buf602
            del buf605
            del div_6
            del index_4
            del primals_13
            buf608 = buf589; del buf589  # reuse
            # Topologically Sorted Source Nodes: [full_default_26, cross, full_default_41, mul_1385, mul_1386, mul_1389, index_336, mul_1390, index_338, mul_1391, sub_234, view_501, squeeze_85, add_1250, mul_1396, neg_359, add_1251, select_297, add_1252, view_502, sum_198], Original ATen: [aten.slice_backward, aten.linalg_cross, aten.select_backward, aten.mul, aten.view, aten.squeeze, aten.add, aten.neg, aten.select, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_linalg_cross_mul_neg_select_select_backward_slice_backward_squeeze_sum_view_51.run(buf606, buf607, buf608, 9, stream=raw_stream0)
            del buf606
            del buf607
            buf609 = empty_strided_cuda((3, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [squeeze_86, view_503, mm_19], Original ATen: [aten.squeeze, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf608, (3, 3), (3, 1), 0), permute_57, out=buf609)
            del buf608
            del permute_57
            assert_size_stride(tangents_5, (1, 3, 4), (12, 4, 1))
            assert_size_stride(primals_4, (1, 1, 1), (1, 1, 1))
            assert_size_stride(primals_3, (1, 1, 1), (1, 1, 1))
            tangents_5 = copy_misaligned(tangents_5)
            buf130 = reinterpret_tensor(buf129, (1, 3, 4), (12, 4, 1), 0); del buf129  # reuse
            buf262 = reinterpret_tensor(buf261, (1, 3, 4), (12, 4, 1), 0); del buf261  # reuse
            buf394 = reinterpret_tensor(buf393, (1, 3, 4), (12, 4, 1), 0); del buf393  # reuse
            buf395 = reinterpret_tensor(buf61, (1, 3, 4), (12, 4, 1), 0); del buf61  # reuse
            buf527 = reinterpret_tensor(buf526, (1, 3, 4), (12, 4, 1), 0); del buf526  # reuse
            buf610 = buf395; del buf395  # reuse
            # Topologically Sorted Source Nodes: [view_285, sub_1, mul_505, add_445, mul_506, neg_100, add_446, view_311, mul_612, add_541, mul_613, neg_131, add_542, add_543, view_337, mul_719, add_638, mul_720, neg_162, add_639, add_640, view_363, mul_826, add_735, mul_827, neg_193, add_736, add_737, view_389, mul_933, add_832, mul_934, neg_224, add_833, add_834, view_415, mul_1040, add_929, mul_1041, neg_255, add_930, add_931, view_441, mul_1147, add_1026, mul_1148, neg_286, add_1027, add_1028, view_467, mul_1254, add_1123, mul_1255, neg_317, add_1124, add_1125, view_493, mul_1361, add_1220, mul_1362, neg_348, add_1221, add_1222, view_504, mul_1398, add_1253, mul_1399, add_1254], Original ATen: [aten.view, aten.sub, aten.mul, aten.add, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_neg_sub_view_52.run(buf130, buf262, buf394, buf610, buf527, tangents_5, primals_4, primals_3, buf194, buf325, buf459, buf590, buf609, 12, stream=raw_stream0)
            del buf130
            del buf194
            del buf262
            del buf325
            del buf394
            del buf459
            del buf527
            del buf590
            del buf609
            del primals_3
            del primals_4
            del tangents_5
        return (buf610, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_3 = rand_strided((1, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_4 = rand_strided((1, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((1, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_14 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_15 = rand_strided((1, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_16 = rand_strided((1, 16, 1), (16, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_18 = rand_strided((1, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_19 = rand_strided((1, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_4 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    div_6 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_12 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_4 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_6 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_10 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_35 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_8 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_32 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_5 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_14 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_15 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_9 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_40 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_33 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_16 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_52 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_38 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_12 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_13 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_14 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_15 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_16 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_17 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_18 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_19 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_39 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_32 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_65 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_40 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_20 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_21 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_22 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_23 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_71 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_64 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_24 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_75 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_19 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_66 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_12 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_25 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_26 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_16 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_66 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_58 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_27 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_92 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_63 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_24 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_25 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_26 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_27 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_28 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_29 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_30 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_31 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_64 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_50 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_105 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_65 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_32 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_33 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_34 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_35 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_111 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_99 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_38 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_115 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_30 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_100 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_19 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_36 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_37 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_23 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_92 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_83 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_38 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_132 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_88 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_36 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_37 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_38 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_39 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_40 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_41 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_42 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_43 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_89 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_68 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_145 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_90 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_44 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_45 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_46 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_47 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_151 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_134 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_52 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_155 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_41 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_134 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_26 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_47 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_48 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_30 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_118 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_108 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_49 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_172 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_113 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_48 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_49 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_50 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_51 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_52 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_53 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_54 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_55 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_114 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_86 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_185 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_115 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_56 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_57 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_58 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_59 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_191 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_169 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_66 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_195 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_52 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_168 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_33 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_58 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_59 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_37 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_144 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_133 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_60 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_212 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_138 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_60 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_61 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_62 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_63 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_64 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_65 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_66 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_67 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_139 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_104 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_225 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_140 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_68 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_69 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_70 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_71 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_231 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_204 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_80 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_235 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_63 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_202 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_40 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_69 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_70 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_44 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_170 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_158 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_71 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_252 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_163 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_72 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_73 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_74 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_75 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_76 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_77 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_78 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_79 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_164 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_122 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_265 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_165 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_80 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_81 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_82 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_83 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_271 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_239 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_94 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_275 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_74 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_236 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_47 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_80 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_81 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_51 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_196 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_183 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_82 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_292 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_188 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_84 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_85 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_86 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_87 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_88 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_89 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_90 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_91 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_189 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_140 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_305 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_190 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_92 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_93 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_94 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_95 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_311 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_274 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_108 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_315 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_85 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_270 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_54 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_91 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_92 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_58 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_222 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_208 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_93 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_332 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_213 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_96 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_97 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_98 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_99 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_100 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_101 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_102 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_103 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_214 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_158 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_345 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_215 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_104 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_105 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_106 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_107 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_351 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_309 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_122 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_355 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_96 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_304 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_61 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_102 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_103 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    bmm_65 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    view_248 = rand_strided((15, 3, 1), (3, 1, 1), device='cuda:0', dtype=torch.float32)
    div_233 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_104 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_372 = rand_strided((1, 14, 1), (14, 1, 1), device='cuda:0', dtype=torch.float32)
    div_238 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_108 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_109 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_110 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_111 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    index_112 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_113 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_114 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_115 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    div_239 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    sub_176 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_385 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    div_240 = rand_strided((1, 15, 1), (15, 1, 1), device='cuda:0', dtype=torch.float32)
    index_116 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_117 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_118 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    index_119 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_391 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    add_344 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    pow_136 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    mul_395 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float32)
    cat_107 = rand_strided((1, 14, 9), (126, 9, 1), device='cuda:0', dtype=torch.float32)
    unsqueeze_338 = rand_strided((1, 14, 1, 1), (14, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    bmm_68 = rand_strided((14, 3, 3), (9, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_40 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    div_264 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_53 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_54 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_57 = rand_strided((3, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    div_315 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_71 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_72 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    div_366 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_89 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_90 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    div_417 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_107 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_108 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    div_468 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_125 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_126 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    div_519 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_143 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_144 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    div_570 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_161 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_162 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    div_621 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_179 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_180 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    div_672 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    permute_197 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    permute_198 = rand_strided((14, 3, 3), (9, 1, 3), device='cuda:0', dtype=torch.float32)
    tangents_1 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    tangents_2 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    tangents_3 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float32)
    tangents_4 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float32)
    tangents_5 = rand_strided((1, 3, 4), (12, 4, 1), device='cuda:0', dtype=torch.float32)
    return [primals_3, primals_4, primals_13, primals_14, primals_15, primals_16, primals_18, primals_19, cat_4, div_6, div_12, index_4, index_6, pow_10, mul_35, cat_8, unsqueeze_32, bmm_5, cat_14, cat_15, bmm_9, view_40, div_33, cat_16, mul_52, div_38, index_12, index_13, index_14, index_15, index_16, index_17, index_18, index_19, div_39, sub_32, mul_65, div_40, index_20, index_21, index_22, index_23, mul_71, add_64, pow_24, mul_75, cat_19, unsqueeze_66, bmm_12, cat_25, cat_26, bmm_16, view_66, div_58, cat_27, mul_92, div_63, index_24, index_25, index_26, index_27, index_28, index_29, index_30, index_31, div_64, sub_50, mul_105, div_65, index_32, index_33, index_34, index_35, mul_111, add_99, pow_38, mul_115, cat_30, unsqueeze_100, bmm_19, cat_36, cat_37, bmm_23, view_92, div_83, cat_38, mul_132, div_88, index_36, index_37, index_38, index_39, index_40, index_41, index_42, index_43, div_89, sub_68, mul_145, div_90, index_44, index_45, index_46, index_47, mul_151, add_134, pow_52, mul_155, cat_41, unsqueeze_134, bmm_26, cat_47, cat_48, bmm_30, view_118, div_108, cat_49, mul_172, div_113, index_48, index_49, index_50, index_51, index_52, index_53, index_54, index_55, div_114, sub_86, mul_185, div_115, index_56, index_57, index_58, index_59, mul_191, add_169, pow_66, mul_195, cat_52, unsqueeze_168, bmm_33, cat_58, cat_59, bmm_37, view_144, div_133, cat_60, mul_212, div_138, index_60, index_61, index_62, index_63, index_64, index_65, index_66, index_67, div_139, sub_104, mul_225, div_140, index_68, index_69, index_70, index_71, mul_231, add_204, pow_80, mul_235, cat_63, unsqueeze_202, bmm_40, cat_69, cat_70, bmm_44, view_170, div_158, cat_71, mul_252, div_163, index_72, index_73, index_74, index_75, index_76, index_77, index_78, index_79, div_164, sub_122, mul_265, div_165, index_80, index_81, index_82, index_83, mul_271, add_239, pow_94, mul_275, cat_74, unsqueeze_236, bmm_47, cat_80, cat_81, bmm_51, view_196, div_183, cat_82, mul_292, div_188, index_84, index_85, index_86, index_87, index_88, index_89, index_90, index_91, div_189, sub_140, mul_305, div_190, index_92, index_93, index_94, index_95, mul_311, add_274, pow_108, mul_315, cat_85, unsqueeze_270, bmm_54, cat_91, cat_92, bmm_58, view_222, div_208, cat_93, mul_332, div_213, index_96, index_97, index_98, index_99, index_100, index_101, index_102, index_103, div_214, sub_158, mul_345, div_215, index_104, index_105, index_106, index_107, mul_351, add_309, pow_122, mul_355, cat_96, unsqueeze_304, bmm_61, cat_102, cat_103, bmm_65, view_248, div_233, cat_104, mul_372, div_238, index_108, index_109, index_110, index_111, index_112, index_113, index_114, index_115, div_239, sub_176, mul_385, div_240, index_116, index_117, index_118, index_119, mul_391, add_344, pow_136, mul_395, cat_107, unsqueeze_338, bmm_68, permute_40, div_264, permute_53, permute_54, permute_57, div_315, permute_71, permute_72, div_366, permute_89, permute_90, div_417, permute_107, permute_108, div_468, permute_125, permute_126, div_519, permute_143, permute_144, div_570, permute_161, permute_162, div_621, permute_179, permute_180, div_672, permute_197, permute_198, tangents_1, tangents_2, tangents_3, tangents_4, tangents_5]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
