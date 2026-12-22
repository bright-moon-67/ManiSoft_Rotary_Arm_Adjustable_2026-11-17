# AOT ID: ['19_inference']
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/d7/cd7nz3y7oegb7vjxn6b333virdwf3gmx3gi4fukminkfzwimjlbx.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, skew, neg, neg_1, neg_2], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   getitem_6 => slice_8
#   mul_4 => mul_4
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8, unsqueeze_9
#   unbind => unbind
#   zero_1 => full_1
# Graph fragment:
#   %slice_8 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg8_1, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_4 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_4, -1), kwargs = {})
#   %full_1 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_5 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %neg : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_2,), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 2), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 2), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %neg_1 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 2), kwargs = {})
#   %neg_2 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_1,), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 2), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 2), kwargs = {})
#   %unsqueeze_13 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_9, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_13], -1), kwargs = {})
#   return %buf0
triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0 = async_compile.triton('triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (9*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/js/cjsirwa6m3obhurw5f6oh7t6m7q5xg2komlldam4fa3fwlhjfqdy.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, square, sum_1, squared, small, clamp_min, angle, zero_1, skew, neg, neg_1, neg_2, truediv_3, sub_3, square_2, truediv_4, add_4, mul_5, sin_1, truediv_5, square_3, mul_6, second], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
# Source node to ATen node mapping:
#   add_4 => add_4
#   angle => sqrt
#   clamp_min => clamp_min
#   getitem_6 => slice_8
#   mul_4 => mul_4
#   mul_5 => mul_5
#   mul_6 => mul_6
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   second => where_1
#   sin_1 => sin_1
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8, unsqueeze_9
#   small => lt
#   square => pow_1
#   square_2 => pow_3
#   square_3 => pow_4
#   squared => unsqueeze_14, unsqueeze_15
#   sub_3 => sub_3
#   sum_1 => sum_1
#   truediv_3 => div_3
#   truediv_4 => div_4
#   truediv_5 => div_5
#   unbind => unbind
#   zero_1 => full_1
# Graph fragment:
#   %arg8_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg8_1]
#   %slice_8 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg8_1, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_4 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_4, -1), kwargs = {})
#   %pow_1 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_4, 2), kwargs = {})
#   %sum_1 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1]), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, 2), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, 3), kwargs = {})
#   %lt : Tensor "b8[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %clamp_min : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %sqrt : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min,), kwargs = {})
#   %full_1 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_5 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %neg : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_2,), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 2), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 2), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %neg_1 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 2), kwargs = {})
#   %neg_2 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_1,), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 2), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 2), kwargs = {})
#   %unsqueeze_13 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_9, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_13], -1), kwargs = {})
#   %div_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_15, 24), kwargs = {})
#   %sub_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.5, %div_3), kwargs = {})
#   %pow_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_15, 2), kwargs = {})
#   %div_4 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_3, 720), kwargs = {})
#   %add_4 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_3, %div_4), kwargs = {})
#   %mul_5 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt, 0.5), kwargs = {})
#   %sin_1 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_5,), kwargs = {})
#   %div_5 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_1, %sqrt), kwargs = {})
#   %pow_4 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_5, 2), kwargs = {})
#   %mul_6 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_4, 2), kwargs = {})
#   %where_1 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %add_4, %mul_6), kwargs = {})
#   return %buf1,%buf3,%buf2,%buf6,%buf5,%buf7,%where_1
triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_1 = async_compile.triton('triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 7, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 229376}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_1(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 14)
    x1 = xindex // 14
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (5 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (4 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (3 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], -4e-05, tl.float64)
    tmp2 = tmp0 * tmp1
    tmp3 = -tmp2
    tmp5 = tmp4 * tmp1
    tmp6 = -tmp5
    tmp8 = tmp7 * tmp1
    tmp9 = -tmp8
    tmp10 = tmp8 * tmp8
    tmp11 = tmp5 * tmp5
    tmp12 = tmp10 + tmp11
    tmp13 = tmp2 * tmp2
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], 1e-06, tl.float64)
    tmp16 = tmp14 < tmp15
    tmp17 = tl.full([1], 0.041666666666666664, tl.float64)
    tmp18 = tmp14 * tmp17
    tmp19 = tl.full([1], 0.5, tl.float64)
    tmp20 = tmp19 - tmp18
    tmp21 = tmp14 * tmp14
    tmp22 = tl.full([1], 0.001388888888888889, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = triton_helpers.maximum(tmp14, tmp15)
    tmp26 = libdevice.sqrt(tmp25)
    tmp27 = tmp26 * tmp19
    tmp28 = libdevice.sin(tmp27)
    tmp29 = (tmp28 / tmp26)
    tmp30 = tmp29 * tmp29
    tmp31 = tl.full([1], 2.0, tl.float64)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.where(tmp16, tmp24, tmp32)
    tl.store(out_ptr0 + (9*x2), tmp3, xmask)
    tl.store(out_ptr1 + (9*x2), tmp2, xmask)
    tl.store(out_ptr2 + (9*x2), tmp5, xmask)
    tl.store(out_ptr3 + (9*x2), tmp6, xmask)
    tl.store(out_ptr4 + (9*x2), tmp9, xmask)
    tl.store(out_ptr5 + (9*x2), tmp8, xmask)
    tl.store(out_ptr6 + (x2), tmp33, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/72/c72asjl6aglnhsmgx2zsafqs7so366eokmcvlqkktmxphe54kjla.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, skew, neg, neg_1, neg_2], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
# Source node to ATen node mapping:
#   getitem_6 => slice_8
#   mul_4 => mul_4
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8, unsqueeze_9
#   unbind => unbind
#   zero_1 => full_1
# Graph fragment:
#   %slice_8 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg8_1, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_4 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_4, -1), kwargs = {})
#   %full_1 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_5 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %neg : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_2,), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 2), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 2), kwargs = {})
#   %unsqueeze_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %neg_1 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem,), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 2), kwargs = {})
#   %neg_2 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_1,), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 2), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 2), kwargs = {})
#   %unsqueeze_13 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_9, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_13], -1), kwargs = {})
#   return %buf4
triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2 = async_compile.triton('triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (9*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ar/caruyd5j2qotmt4zhfqspd2gmgiuu4wmebxmxtnwqhhy5qimpqqx.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4, identity, square, sum_1, squared, small, truediv, sub_2, square_1, truediv_1, add_3, clamp_min, angle, sin, truediv_2, first, skew_1, mul_7, add_5, matmul_1, mul_8, add_6], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
# Source node to ATen node mapping:
#   add_3 => add_3
#   add_5 => add_5
#   add_6 => add_6
#   angle => sqrt
#   clamp_min => clamp_min
#   first => where
#   getitem_6 => slice_8
#   identity => convert_element_type, eq, iota, iota_1, unsqueeze_16
#   matmul_1 => view_6
#   mul_4 => mul_4
#   mul_7 => mul_7
#   mul_8 => mul_8
#   sin => sin
#   skew_1 => view_3
#   small => lt
#   square => pow_1
#   square_1 => pow_2
#   squared => unsqueeze_14, unsqueeze_15
#   sub_2 => sub_2
#   sum_1 => sum_1
#   truediv => div
#   truediv_1 => div_1
#   truediv_2 => div_2
# Graph fragment:
#   %arg8_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg8_1]
#   %cat_2 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_2]
#   %add_5 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0" = PlaceHolder[target=add_5]
#   %where_1 : Tensor "f64[1024, 14, 1, 1][14, 1, 14336, 14336]cuda:0" = PlaceHolder[target=where_1]
#   %bmm : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm]
#   %slice_8 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg8_1, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_4 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
#   %iota : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_16 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %iota_1 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_16, %iota_1), kwargs = {})
#   %convert_element_type : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float64), kwargs = {})
#   %pow_1 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_4, 2), kwargs = {})
#   %sum_1 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1]), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, 2), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, 3), kwargs = {})
#   %lt : Tensor "b8[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %div : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_15, 6), kwargs = {})
#   %sub_2 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div), kwargs = {})
#   %pow_2 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_15, 2), kwargs = {})
#   %div_1 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_2, 120), kwargs = {})
#   %add_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_2, %div_1), kwargs = {})
#   %clamp_min : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %sqrt : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min,), kwargs = {})
#   %sin : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt,), kwargs = {})
#   %div_2 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin, %sqrt), kwargs = {})
#   %where : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %add_3, %div_2), kwargs = {})
#   %view_3 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_2, [1024, 14, 3, 3]), kwargs = {})
#   %mul_7 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %view_3), kwargs = {})
#   %add_5 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, %mul_7), kwargs = {})
#   %view_6 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1024, 14, 3, 3]), kwargs = {})
#   %mul_8 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %view_6), kwargs = {})
#   %add_6 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %mul_8), kwargs = {})
#   return %add_5,%expand_3
triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_3 = async_compile.triton('triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16384, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 114688, 'x': 4128768}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14336
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex // 3
    x2 = (xindex % 3)
    y0 = (yindex % 14)
    y1 = yindex // 14
    x5 = xindex
    y4 = yindex
    tmp6 = tl.load(in_ptr0 + (3 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr0 + (4 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr0 + (5 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr1 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr2 + (y4), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr3 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp0 = x3
    tmp1 = tmp0.to(tl.int16).to(tl.uint8)
    tmp2 = x2
    tmp3 = tmp2.to(tl.int16).to(tl.uint8)
    tmp4 = tmp1 == tmp3
    tmp5 = tmp4.to(tl.float64)
    tmp7 = tl.full([1, 1], -4e-05, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp8 * tmp8
    tmp11 = tmp10 * tmp7
    tmp12 = tmp11 * tmp11
    tmp13 = tmp9 + tmp12
    tmp15 = tmp14 * tmp7
    tmp16 = tmp15 * tmp15
    tmp17 = tmp13 + tmp16
    tmp18 = tl.full([1, 1], 1e-06, tl.float64)
    tmp19 = tmp17 < tmp18
    tmp20 = tl.full([1, 1], 0.16666666666666666, tl.float64)
    tmp21 = tmp17 * tmp20
    tmp22 = tl.full([1, 1], 1.0, tl.float64)
    tmp23 = tmp22 - tmp21
    tmp24 = tmp17 * tmp17
    tmp25 = tl.full([1, 1], 0.008333333333333333, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 + tmp26
    tmp28 = triton_helpers.maximum(tmp17, tmp18)
    tmp29 = libdevice.sqrt(tmp28)
    tmp30 = libdevice.sin(tmp29)
    tmp31 = (tmp30 / tmp29)
    tmp32 = tl.where(tmp19, tmp27, tmp31)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp5 + tmp34
    tmp38 = tmp36 * tmp37
    tmp39 = tmp35 + tmp38
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x5 + 9*y4), tmp39, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/kc/ckcw422lht6fjaxxefylpzxjjsgkrguyrhfchm3irq4crkbougbo.py
# Topologically Sorted Source Nodes: [getitem_11, rotated], Original ATen: [aten.slice, aten.clone]
# Source node to ATen node mapping:
#   getitem_11 => slice_9
#   rotated => clone_1
# Graph fragment:
#   %arg9_1 : Tensor "f64[1024, 15, 3, 3][135, 9, 3, 1]cuda:0" = PlaceHolder[target=arg9_1]
#   %slice_9 : Tensor "f64[1024, 14, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg9_1, 1, 1, 9223372036854775807), kwargs = {})
#   %clone_1 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1
triton_poi_fused_clone_slice_4 = async_compile.triton('triton_poi_fused_clone_slice_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clone_slice_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3096576}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_slice_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 129024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 126)
    x1 = xindex // 126
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (9 + x0 + 135*x1), xmask)
    tl.store(out_ptr0 + (x2), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/5g/c5gauvv2dy42klfpx2ttqlbsi2dthgiueenaesblct43bxgg5oss.py
# Topologically Sorted Source Nodes: [expand_1, rotated, directors, getitem_14, relative, getitem_15, transpose_1], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
# Source node to ATen node mapping:
#   directors => cat_4
#   expand_1 => expand_6
#   getitem_14 => slice_12
#   getitem_15 => slice_13
#   relative => clone_2, clone_3
#   rotated => view_9
#   transpose_1 => permute_2
# Graph fragment:
#   %arg11_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %bmm_1 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %expand_6 : Tensor "f64[1024, 1, 3, 3][0, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg11_1, [1024, 1, 3, 3]), kwargs = {})
#   %view_9 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1024, 14, 3, 3]), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_6, %view_9], 1), kwargs = {})
#   %slice_12 : Tensor "f64[1024, 14, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_4, 1, 1, 9223372036854775807), kwargs = {})
#   %clone_2 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_11,), kwargs = {memory_format: torch.contiguous_format})
#   %slice_13 : Tensor "f64[1024, 14, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_4, 1, 0, -1), kwargs = {})
#   %permute_2 : Tensor "f64[1024, 14, 3, 3][135, 9, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%slice_13, [0, 1, 3, 2]), kwargs = {})
#   %clone_3 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_12,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_2,%clone_3
triton_poi_fused_cat_clone_expand_slice_transpose_view_5 = async_compile.triton('triton_poi_fused_cat_clone_expand_slice_transpose_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_clone_expand_slice_transpose_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4128840}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_clone_expand_slice_transpose_view_5(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 129024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 9) % 14)
    x0 = (xindex % 9)
    x2 = xindex // 126
    x5 = xindex
    x3 = (xindex % 3)
    x4 = ((xindex // 3) % 3)
    x6 = xindex // 9
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + 9*(x1) + 126*x2), tmp6 & xmask, other=0.0)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tmp11 = x1
    tmp12 = tmp11 >= tmp1
    tmp13 = tmp11 < tmp3
    tmp14 = tl.load(in_ptr0 + (x0), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp11 >= tmp3
    tmp16 = tmp11 < tmp7
    tmp17 = tl.load(in_ptr1 + (x0 + 9*((-1) + x1) + 126*x2), tmp15 & xmask, other=0.0)
    tmp18 = tl.where(tmp13, tmp14, tmp17)
    tl.store(out_ptr0 + (x5), tmp10, xmask)
    tl.store(out_ptr1 + (x4 + 3*x3 + 9*x6), tmp18, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/rc/crcephebhr5szcf74s2txcbwtgdf6drhzm7dnnbttve7n47snvqf.py
# Topologically Sorted Source Nodes: [relative, transpose_2, sub_8, skew_2, getitem_16, vector, getitem_17, getitem_18], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
# Source node to ATen node mapping:
#   getitem_16 => select_1, select_2
#   getitem_17 => select_3, select_4
#   getitem_18 => select_5, select_6
#   relative => view_18
#   skew_2 => mul_11
#   sub_8 => sub_8
#   transpose_2 => permute_3
#   vector => cat_5, unsqueeze_19, unsqueeze_20, unsqueeze_21
# Graph fragment:
#   %bmm_4 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %view_18 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 14, 3, 3]), kwargs = {})
#   %permute_3 : Tensor "f64[1024, 14, 3, 3][126, 9, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_18, [0, 1, 3, 2]), kwargs = {})
#   %sub_8 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_18, %permute_3), kwargs = {})
#   %mul_11 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, 0.5), kwargs = {})
#   %select_1 : Tensor "f64[1024, 14, 3][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%mul_11, 2, 2), kwargs = {})
#   %select_2 : Tensor "f64[1024, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_1, 2, 1), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1024, 14, 1][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_2, 2), kwargs = {})
#   %select_3 : Tensor "f64[1024, 14, 3][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%mul_11, 2, 0), kwargs = {})
#   %select_4 : Tensor "f64[1024, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_3, 2, 2), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[1024, 14, 1][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_4, 2), kwargs = {})
#   %select_5 : Tensor "f64[1024, 14, 3][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%mul_11, 2, 1), kwargs = {})
#   %select_6 : Tensor "f64[1024, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_5, 2, 0), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[1024, 14, 1][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_6, 2), kwargs = {})
#   %cat_5 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_19, %unsqueeze_20, %unsqueeze_21], -1), kwargs = {})
#   return %cat_5
triton_poi_fused_mul_select_stack_sub_transpose_view_6 = async_compile.triton('triton_poi_fused_mul_select_stack_sub_transpose_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_select_stack_sub_transpose_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 688128}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_select_stack_sub_transpose_view_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43008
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
    tmp6 = tl.load(in_ptr0 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tmp5 - tmp6
    tmp8 = tl.full([1], 0.5, tl.float64)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp4, tmp9, tmp10)
    tmp12 = tmp0 >= tmp3
    tmp13 = tl.full([1], 2, tl.int64)
    tmp14 = tmp0 < tmp13
    tmp15 = tmp12 & tmp14
    tmp16 = tl.load(in_ptr0 + (2 + 9*x1), tmp15 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tl.load(in_ptr0 + (6 + 9*x1), tmp15 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp16 - tmp17
    tmp19 = tl.full([1], 0.5, tl.float64)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp15, tmp20, tmp21)
    tmp23 = tmp0 >= tmp13
    tmp24 = tl.full([1], 3, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tl.load(in_ptr0 + (3 + 9*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr0 + (1 + 9*x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp26 - tmp27
    tmp29 = tl.full([1], 0.5, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp23, tmp30, tmp31)
    tmp33 = tl.where(tmp15, tmp22, tmp32)
    tmp34 = tl.where(tmp4, tmp11, tmp33)
    tl.store(out_ptr0 + (x2), tmp34, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/lu/cluk24bnogd4kymkhaljf3ni6nbje5nh6b6xgq4ghbd5pwnsq52e.py
# Topologically Sorted Source Nodes: [relative, square_4, squared_1, lt_1, diagonal, sum_2, sub_9, cosine, gt, and_, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, clamp_min_1, sine, atan2, truediv_11, factor], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
# Source node to ATen node mapping:
#   add_7 => add_7
#   add_8 => add_8
#   and_ => bitwise_and
#   atan2 => atan2
#   clamp_min_1 => clamp_min_1
#   cosine => mul_12
#   diagonal => diagonal
#   factor => where_2
#   gt => gt
#   lt_1 => lt_1
#   mul_13 => mul_13
#   relative => view_18
#   sine => sqrt_1
#   square_4 => pow_7
#   square_5 => pow_8
#   squared_1 => sum_4
#   sub_9 => sub_9
#   sum_2 => sum_3
#   truediv_10 => div_10
#   truediv_11 => div_11
#   truediv_9 => div_9
# Graph fragment:
#   %cat_5 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %bmm_4 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %view_18 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1024, 14, 3, 3]), kwargs = {})
#   %pow_7 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_5, 2), kwargs = {})
#   %sum_4 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_7, [-1], True), kwargs = {})
#   %lt_1 : Tensor "b8[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%sum_4, 1e-06), kwargs = {})
#   %diagonal : Tensor "f64[1024, 14, 3][126, 9, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.diagonal.default](args = (%view_18, 0, -2, -1), kwargs = {})
#   %sum_3 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%diagonal, [-1], True), kwargs = {})
#   %sub_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_3, 1), kwargs = {})
#   %mul_12 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, 0.5), kwargs = {})
#   %gt : Tensor "b8[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%mul_12, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt_1, %gt), kwargs = {})
#   %div_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_4, 6), kwargs = {})
#   %add_7 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_9, 1), kwargs = {})
#   %pow_8 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 2), kwargs = {})
#   %mul_13 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_8, 3), kwargs = {})
#   %div_10 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_13, 40), kwargs = {})
#   %add_8 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %div_10), kwargs = {})
#   %clamp_min_1 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_4, 2.2250738585072014e-308), kwargs = {})
#   %sqrt_1 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_1,), kwargs = {})
#   %atan2 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_1, %mul_12), kwargs = {})
#   %div_11 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2, %sqrt_1), kwargs = {})
#   %where_2 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and, %add_8, %div_11), kwargs = {})
#   return %where_2
triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7 = async_compile.triton('triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 229376}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr1 + (9*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (4 + 9*x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr1 + (8 + 9*x0), xmask, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp3 = tmp2 * tmp2
    tmp4 = tmp1 + tmp3
    tmp6 = tmp5 * tmp5
    tmp7 = tmp4 + tmp6
    tmp8 = tl.full([1], 1e-06, tl.float64)
    tmp9 = tmp7 < tmp8
    tmp12 = tmp10 + tmp11
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], 1.0, tl.float64)
    tmp16 = tmp14 - tmp15
    tmp17 = tl.full([1], 0.5, tl.float64)
    tmp18 = tmp16 * tmp17
    tmp19 = tl.full([1], 0.0, tl.float64)
    tmp20 = tmp18 > tmp19
    tmp21 = tmp9 & tmp20
    tmp22 = tl.full([1], 0.16666666666666666, tl.float64)
    tmp23 = tmp7 * tmp22
    tmp24 = tmp23 + tmp15
    tmp25 = tmp7 * tmp7
    tmp26 = tl.full([1], 3.0, tl.float64)
    tmp27 = tmp25 * tmp26
    tmp28 = tl.full([1], 0.025, tl.float64)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp24 + tmp29
    tmp31 = tl.full([1], 2.2250738585072014e-308, tl.float64)
    tmp32 = triton_helpers.maximum(tmp7, tmp31)
    tmp33 = libdevice.sqrt(tmp32)
    tmp34 = libdevice.atan2(tmp33, tmp18)
    tmp35 = (tmp34 / tmp33)
    tmp36 = tl.where(tmp21, tmp30, tmp35)
    tl.store(out_ptr0 + (x0), tmp36, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/qy/cqy2kx5fnynvkpdt4ww5ie5wvybchzodcy45nttzcvlaomfp6iys.py
# Topologically Sorted Source Nodes: [sub_1, sub, mul, activation, mul_1, sub_16, sub_15, mul_34, activation_1, mul_35], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   mul => mul
#   mul_1 => mul_1
#   mul_34 => mul_40
#   mul_35 => mul_41
#   sub => sub
#   sub_1 => sub_1
#   sub_15 => sub_18
#   sub_16 => sub_19
# Graph fragment:
#   %arg4_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg2_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg1_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sub_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %arg2_1), kwargs = {})
#   %mul : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub), kwargs = {})
#   %add : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add), kwargs = {})
#   %sub_19 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add), kwargs = {})
#   %mul_40 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_40), kwargs = {})
#   %mul_41 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %add_35), kwargs = {})
#   return %mul_1,%mul_41
triton_poi_fused_add_mul_sub_8 = async_compile.triton('triton_poi_fused_add_mul_sub_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 16384, 'x': 589824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 12
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = yindex
    x1 = xindex
    tmp0 = tl.load(in_ptr0 + (y0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (y0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1, 1], 1.0, tl.float64)
    tmp2 = tmp0 - tmp1
    tmp6 = tmp5 - tmp3
    tmp7 = tmp4 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = tmp2 * tmp8
    tmp10 = tmp5 - tmp8
    tmp11 = tmp4 * tmp10
    tmp12 = tmp8 + tmp11
    tmp13 = tmp2 * tmp12
    tl.store(out_ptr0 + (x1 + 12*y0), tmp9, xmask)
    tl.store(out_ptr1 + (x1 + 12*y0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/b4/cb4jbseyzwqk6z3mr7nsjbuqciq6iahof6tmmdpeln36b54ns6om.py
# Topologically Sorted Source Nodes: [expand, getitem_4, getitem_5, mul_3, moved, position, getitem_12, getitem_13, edges], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat, aten.sub]
# Source node to ATen node mapping:
#   edges => sub_4
#   expand => expand_5
#   getitem_12 => slice_10
#   getitem_13 => slice_11
#   getitem_4 => slice_6
#   getitem_5 => slice_7
#   moved => add_2
#   mul_3 => mul_3
#   position => cat_3
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg6_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %expand_5 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg6_1, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg7_1, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_3 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_7, 4e-05), kwargs = {})
#   %add_2 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_6, %mul_3), kwargs = {})
#   %cat_3 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_2], 1), kwargs = {})
#   %slice_10 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_11 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 0, -1), kwargs = {})
#   %sub_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_10, %slice_11), kwargs = {})
#   return %sub_4
triton_poi_fused_add_cat_expand_mul_slice_sub_9 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_sub_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_sub_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2211864}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_sub_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (3 + x0 + 3*(x1) + 48*x2), tmp6 & xmask, other=0.0)
    tmp10 = tl.load(in_ptr2 + (3 + x0 + 3*(x1) + 48*x2), tmp6 & xmask, other=0.0)
    tmp11 = tl.full([1], 4e-05, tl.float64)
    tmp12 = tmp10 * tmp11
    tmp13 = tmp9 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp6, tmp13, tmp14)
    tmp16 = tl.where(tmp4, tmp5, tmp15)
    tmp17 = x1
    tmp18 = tmp17 >= tmp1
    tmp19 = tmp17 < tmp3
    tmp20 = tl.load(in_ptr0 + (x0), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp17 >= tmp3
    tmp22 = tmp17 < tmp7
    tmp23 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp21 & xmask, other=0.0)
    tmp24 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp21 & xmask, other=0.0)
    tmp25 = tl.full([1], 4e-05, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 + tmp26
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp21, tmp27, tmp28)
    tmp30 = tl.where(tmp19, tmp20, tmp29)
    tmp31 = tmp16 - tmp30
    tl.store(out_ptr0 + (x3), tmp31, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/jy/cjyptgbspm6sbsghsfox42ib7cemtx4jq5njt55jnk6xwbl7sy4l.py
# Topologically Sorted Source Nodes: [lengths, stretch, getitem_19, getitem_20, add_9, joint_stretch, pow_1], Original ATen: [aten.linalg_vector_norm, aten.div, aten.slice, aten.add, aten.mul, aten.pow]
# Source node to ATen node mapping:
#   add_9 => add_9
#   getitem_19 => slice_14
#   getitem_20 => slice_15
#   joint_stretch => mul_15
#   lengths => pow_5, pow_6, sum_2
#   pow_1 => pow_9
#   stretch => div_6
# Graph fragment:
#   %sub_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %pow_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %slice_14 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_15 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 0, -1), kwargs = {})
#   %add_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_14, %slice_15), kwargs = {})
#   %mul_15 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, 0.5), kwargs = {})
#   %pow_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_15, 3), kwargs = {})
#   return %pow_9
triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10 = async_compile.triton('triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 229376}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 14)
    x1 = xindex // 14
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr0 + (4 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (5 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (1 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr0 + (2 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp3 = tmp2 * tmp2
    tmp4 = tmp1 + tmp3
    tmp6 = tmp5 * tmp5
    tmp7 = tmp4 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 50.76142131979695, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp12 = tmp11 * tmp11
    tmp14 = tmp13 * tmp13
    tmp15 = tmp12 + tmp14
    tmp17 = tmp16 * tmp16
    tmp18 = tmp15 + tmp17
    tmp19 = libdevice.sqrt(tmp18)
    tmp20 = tmp19 * tmp9
    tmp21 = tmp10 + tmp20
    tmp22 = tl.full([1], 0.5, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp23 * tmp23
    tmp25 = tmp24 * tmp23
    tl.store(out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/da/cdahtfl2jmgf5mu32urdhvt4q4vsvefaue2mtlt7fxxdvcl5a2uf.py
# Topologically Sorted Source Nodes: [mul_14, neg_3, kappa_1, strain, strain_1, getitem_1, getitem_2, add_1, curvature, zero, getitem_3, kappa, sub_10, mul_16, lengths, stretch, getitem_19, getitem_20, add_9, joint_stretch, pow_1, couple], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
# Source node to ATen node mapping:
#   add_1 => add_1
#   add_9 => add_9
#   couple => div_13
#   curvature => mul_2
#   getitem_1 => slice_1, slice_2
#   getitem_19 => slice_14
#   getitem_2 => slice_3, slice_4
#   getitem_20 => slice_15
#   getitem_3 => slice_5, unsqueeze_4
#   joint_stretch => mul_15
#   kappa => cat_1
#   kappa_1 => div_12
#   lengths => pow_5, pow_6, sum_2
#   mul_14 => mul_14
#   mul_16 => mul_16
#   neg_3 => neg_3
#   pow_1 => pow_9
#   strain => view_1
#   strain_1 => clone, expand, unsqueeze, view_2
#   stretch => div_6
#   sub_10 => sub_10
#   zero => full
# Graph fragment:
#   %arg14_1 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=arg14_1]
#   %cat_5 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %where_2 : Tensor "f64[1024, 14, 1][14, 1, 14336]cuda:0" = PlaceHolder[target=where_2]
#   %mm : Tensor "f64[3072, 3][3, 1]cuda:0" = PlaceHolder[target=mm]
#   %pow_9 : Tensor "f64[1024, 14, 1][14, 1, 14336]cuda:0" = PlaceHolder[target=pow_9]
#   %mul_14 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_5, %where_2), kwargs = {})
#   %neg_3 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_14,), kwargs = {})
#   %div_12 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_3, 0.019700000000000002), kwargs = {})
#   %view_1 : Tensor "f64[1024, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1024, 3, 3]), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %expand : Tensor "f64[1024, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [1024, 3, 5, 3]), kwargs = {})
#   %clone : Tensor "f64[1024, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_2 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1024, 15, 3]), kwargs = {})
#   %slice_1 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_2, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "f64[1024, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_1, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_3 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_2, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_4 : Tensor "f64[1024, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 1, 9223372036854775807), kwargs = {})
#   %add_1 : Tensor "f64[1024, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_2, %slice_4), kwargs = {})
#   %mul_2 : Tensor "f64[1024, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.5), kwargs = {})
#   %full : Tensor "f64[1024, 15][15, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_5 : Tensor "f64[1024, 14][15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%full, 1, 0, -1), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_5, 2), kwargs = {})
#   %cat_1 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%mul_2, %unsqueeze_4], -1), kwargs = {})
#   %sub_10 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_12, %cat_1), kwargs = {})
#   %mul_16 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg14_1, %sub_10), kwargs = {})
#   %pow_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %slice_14 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_15 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 0, -1), kwargs = {})
#   %add_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_14, %slice_15), kwargs = {})
#   %mul_15 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, 0.5), kwargs = {})
#   %pow_9 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_15, 3), kwargs = {})
#   %div_13 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_16, %pow_9), kwargs = {})
#   return %div_13
triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1523712}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43008
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x4 = xindex // 3
    x0 = (xindex % 3)
    x1 = ((xindex // 3) % 14)
    x2 = xindex // 42
    tmp0 = tl.load(in_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr1 + (x3), xmask)
    tmp2 = tl.load(in_ptr2 + (x4), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr4 + (x4), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 * tmp2
    tmp4 = -tmp3
    tmp5 = tl.full([1], 50.76142131979695, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = x0
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tl.full([1], 2, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.load(in_ptr3 + (1 + 3*(x1 // 5) + 9*x2 + (x0)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.load(in_ptr3 + (1 + 3*((1 + x1) // 5) + 9*x2 + (x0)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], 0.5, tl.float64)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp11, tmp16, tmp17)
    tmp19 = tmp7 >= tmp10
    tmp20 = tl.full([1], 3, tl.int64)
    tmp21 = tmp7 < tmp20
    tmp22 = tl.full([1], 0.0, tl.float64)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp19, tmp22, tmp23)
    tmp25 = tl.where(tmp11, tmp18, tmp24)
    tmp26 = tmp6 - tmp25
    tmp27 = tmp0 * tmp26
    tmp29 = (tmp27 / tmp28)
    tl.store(out_ptr0 + (x3), tmp29, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/d5/cd5nczyvf4ebmldwyj37rk5goua637umcscskrhxbecrfyjhby4z.py
# Topologically Sorted Source Nodes: [mul_14, neg_3, kappa_1, cross, moment], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
# Source node to ATen node mapping:
#   cross => add_10, add_11, add_12, add_13, index, index_1, index_2, index_3, iota_2, mul_17, mul_18, remainder, remainder_1, remainder_2, remainder_3, sub_11
#   kappa_1 => div_12
#   moment => mul_19
#   mul_14 => mul_14
#   neg_3 => neg_3
# Graph fragment:
#   %cat_5 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %where_2 : Tensor "f64[1024, 14, 1][14, 1, 14336]cuda:0" = PlaceHolder[target=where_2]
#   %div_13 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_13]
#   %mul_14 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_5, %where_2), kwargs = {})
#   %neg_3 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_14,), kwargs = {})
#   %div_12 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_3, 0.019700000000000002), kwargs = {})
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %index : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_12, [None, None, %remainder]), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %index_1 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_13, [None, None, %remainder_1]), kwargs = {})
#   %mul_17 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index, %index_1), kwargs = {})
#   %add_12 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_2 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_12, 3), kwargs = {})
#   %index_2 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_12, [None, None, %remainder_2]), kwargs = {})
#   %add_13 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder_3 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_13, 3), kwargs = {})
#   %index_3 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_13, [None, None, %remainder_3]), kwargs = {})
#   %mul_18 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %sub_11 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_17, %mul_18), kwargs = {})
#   %mul_19 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, 0.009850000000000001), kwargs = {})
#   return %mul_19
triton_poi_fused_div_linalg_cross_mul_neg_12 = async_compile.triton('triton_poi_fused_div_linalg_cross_mul_neg_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_linalg_cross_mul_neg_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 688128}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_linalg_cross_mul_neg_12(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43008
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr2 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr2 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp2 = tmp0 * tmp1
    tmp3 = -tmp2
    tmp4 = tl.full([1], 50.76142131979695, tl.float64)
    tmp5 = tmp3 * tmp4
    tmp7 = tmp5 * tmp6
    tmp9 = tmp8 * tmp1
    tmp10 = -tmp9
    tmp11 = tmp10 * tmp4
    tmp13 = tmp11 * tmp12
    tmp14 = tmp7 - tmp13
    tmp15 = tl.full([1], 0.009850000000000001, tl.float64)
    tmp16 = tmp14 * tmp15
    tl.store(out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/pb/cpby54j3zrahheccwgfpa5zlv2cnolhi4ewii3xhrbs3vwadcrlg.py
# Topologically Sorted Source Nodes: [expand_1, rotated, directors], Original ATen: [aten.expand, aten.view, aten.cat]
# Source node to ATen node mapping:
#   directors => cat_4
#   expand_1 => expand_6
#   rotated => view_9
# Graph fragment:
#   %arg11_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %bmm_1 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %expand_6 : Tensor "f64[1024, 1, 3, 3][0, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg11_1, [1024, 1, 3, 3]), kwargs = {})
#   %view_9 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1024, 14, 3, 3]), kwargs = {})
#   %cat_4 : Tensor "f64[1024, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_6, %view_9], 1), kwargs = {})
#   return %expand_7
triton_poi_fused_cat_expand_view_13 = async_compile.triton('triton_poi_fused_cat_expand_view_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_expand_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3244104}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_view_13(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 138240
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 9) % 15)
    x0 = (xindex % 9)
    x2 = xindex // 135
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + 9*((-1) + x1) + 126*x2), tmp6 & xmask, other=0.0)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tl.store(out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/al/cal5dk6oykgg32vqs7hkayhnuaogajmfqik7c3pbyhoazwv2naz7.py
# Topologically Sorted Source Nodes: [lengths, truediv_7], Original ATen: [aten.linalg_vector_norm, aten.div]
# Source node to ATen node mapping:
#   lengths => pow_5, pow_6, sum_2
#   truediv_7 => div_7
# Graph fragment:
#   %sub_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %pow_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_7 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_4, %pow_6), kwargs = {})
#   return %div_7
triton_poi_fused_div_linalg_vector_norm_14 = async_compile.triton('triton_poi_fused_div_linalg_vector_norm_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_linalg_vector_norm_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1105920}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_linalg_vector_norm_14(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (3*x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp1 * tmp1
    tmp4 = tmp3 * tmp3
    tmp5 = tmp2 + tmp4
    tmp7 = tmp6 * tmp6
    tmp8 = tmp5 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = (tmp0 / tmp9)
    tl.store(out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/rx/crxtlqjqzzjyec3hcxdd3zdnpyepb4xdghmt5lqpzeotxg3lslau.py
# Topologically Sorted Source Nodes: [strain, strain_1, zero, lengths, stretch, matmul_3, tangent, mul_9, sigma_1, sigma, axial, sub_6, stress, mul_19, momentum], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
# Source node to ATen node mapping:
#   axial => select
#   lengths => pow_5, pow_6, sum_2
#   matmul_3 => view_12
#   momentum => div_14
#   mul_19 => mul_23
#   mul_9 => mul_9
#   sigma => cat, unsqueeze_1, unsqueeze_2, unsqueeze_3
#   sigma_1 => sub_5
#   strain => view_1
#   strain_1 => clone, expand, unsqueeze, view_2
#   stress => mul_10
#   stretch => div_6
#   sub_6 => sub_6
#   tangent => squeeze
#   zero => full
# Graph fragment:
#   %sub_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %bmm_2 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %arg12_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %mm : Tensor "f64[3072, 3][3, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg15_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg8_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg13_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %sub_6 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_6]
#   %view_1 : Tensor "f64[1024, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1024, 3, 3]), kwargs = {})
#   %unsqueeze : Tensor "f64[1024, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %expand : Tensor "f64[1024, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [1024, 3, 5, 3]), kwargs = {})
#   %clone : Tensor "f64[1024, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_2 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1024, 15, 3]), kwargs = {})
#   %full : Tensor "f64[1024, 15][15, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %view_12 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_12, -1), kwargs = {})
#   %mul_9 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_6, %squeeze), kwargs = {})
#   %sub_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_9, %arg12_1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full, 2), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full, 2), kwargs = {})
#   %select : Tensor "f64[1024, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_2, 2, 0), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1024, 15, 1][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select, 2), kwargs = {})
#   %cat : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_1, %unsqueeze_2, %unsqueeze_3], -1), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_5, %cat), kwargs = {})
#   %mul_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg13_1, %sub_6), kwargs = {})
#   %mul_23 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %arg8_1), kwargs = {})
#   %div_14 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_23, %div_6), kwargs = {})
#   return %sub_6,%div_14,%mul_10
triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_15 = async_compile.triton('triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2998296}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_15(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex // 3
    x4 = xindex
    x0 = (xindex % 3)
    x1 = ((xindex // 3) % 15)
    x2 = xindex // 45
    tmp0 = tl.load(in_ptr0 + (3*x3), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr0 + (1 + 3*x3), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (2 + 3*x3), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (x4), xmask)
    tmp13 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr4 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr5 + (x4), xmask)
    tmp41 = tl.load(in_ptr6 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp3 = tmp2 * tmp2
    tmp4 = tmp1 + tmp3
    tmp6 = tmp5 * tmp5
    tmp7 = tmp4 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 50.76142131979695, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 - tmp13
    tmp15 = x0
    tmp16 = tl.full([1], 0, tl.int64)
    tmp17 = tmp15 >= tmp16
    tmp18 = tl.full([1], 1, tl.int64)
    tmp19 = tmp15 < tmp18
    tmp20 = tl.full([1], 0.0, tl.float64)
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp19, tmp20, tmp21)
    tmp23 = tmp15 >= tmp18
    tmp24 = tl.full([1], 2, tl.int64)
    tmp25 = tmp15 < tmp24
    tmp26 = tmp23 & tmp25
    tmp27 = tl.full([1], 0.0, tl.float64)
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp26, tmp27, tmp28)
    tmp30 = tmp15 >= tmp24
    tmp31 = tl.full([1], 3, tl.int64)
    tmp32 = tmp15 < tmp31
    tmp33 = tl.load(in_ptr3 + (3*(x1 // 5) + 9*x2), tmp30 & xmask, eviction_policy='evict_last', other=0.0)
    tmp34 = tl.where(tmp26, tmp29, tmp33)
    tmp35 = tl.where(tmp19, tmp22, tmp34)
    tmp36 = tmp14 - tmp35
    tmp39 = tmp37 * tmp38
    tmp40 = (tmp39 / tmp10)
    tmp42 = tmp41 * tmp36
    tl.store(out_ptr0 + (x4), tmp36, xmask)
    tl.store(out_ptr1 + (x4), tmp40, xmask)
    tl.store(out_ptr2 + (x4), tmp42, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ke/ckesn7u3ydp72diyb32xiefcqthnx43jtkvts2jsw6w2exwi54nt.py
# Topologically Sorted Source Nodes: [getitem_21, getitem_22, delta_v, mul_20, sum_4], Original ATen: [aten.slice, aten.sub, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   delta_v => sub_14
#   getitem_21 => slice_16
#   getitem_22 => slice_17
#   mul_20 => mul_24
#   sum_4 => sum_5
# Graph fragment:
#   %sub_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %arg7_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %slice_16 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg7_1, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_17 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg7_1, 1, 0, -1), kwargs = {})
#   %sub_14 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_16, %slice_17), kwargs = {})
#   %mul_24 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %sub_14), kwargs = {})
#   %sum_5 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_24, [-1], True), kwargs = {})
#   return %sum_5
triton_poi_fused_mul_slice_sub_sum_16 = async_compile.triton('triton_poi_fused_mul_slice_sub_sum_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_slice_sub_sum_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 245760}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_slice_sub_sum_16(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 15)
    x1 = xindex // 15
    tmp0 = tl.load(in_ptr0 + (3*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (3 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (1 + 3*x2), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr1 + (4 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (2 + 3*x2), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (5 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr1 + (2 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 - tmp2
    tmp4 = tmp0 * tmp3
    tmp8 = tmp6 - tmp7
    tmp9 = tmp5 * tmp8
    tmp10 = tmp4 + tmp9
    tmp14 = tmp12 - tmp13
    tmp15 = tmp11 * tmp14
    tmp16 = tmp10 + tmp15
    tl.store(out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/mf/cmfwszmhloekifrrlxbog4khog6wfbyfovsw36uicollfwu6ggus.py
# Topologically Sorted Source Nodes: [lengths, stretch, pad_2, pad_3, sub_11, pad_4, add_10, pad_5, torques, matmul_3, tangent, cross_1, stress, mul_18, torques_1, cross_2, add_13, mul_21, stretch_rate, mul_22, truediv_16, torques_2, matmul_4, squeeze_1, truediv_8], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
# Source node to ATen node mapping:
#   add_10 => add_14
#   add_13 => add_25
#   cross_1 => add_16, add_17, add_18, add_19, index_4, index_5, index_6, index_7, iota_3, mul_20, mul_21, remainder_4, remainder_5, remainder_6, remainder_7, sub_13
#   cross_2 => add_21, add_22, add_23, add_24, index_10, index_11, index_8, index_9, iota_4, mul_26, mul_27, remainder_10, remainder_11, remainder_8, remainder_9, sub_15
#   lengths => pow_5, pow_6, sum_2
#   matmul_3 => view_12
#   matmul_4 => view_15
#   mul_18 => mul_22
#   mul_21 => mul_25
#   mul_22 => mul_28
#   pad_2 => constant_pad_nd_2
#   pad_3 => constant_pad_nd_3
#   pad_4 => constant_pad_nd_4
#   pad_5 => constant_pad_nd_5
#   squeeze_1 => squeeze_1
#   stress => mul_10
#   stretch => div_6
#   stretch_rate => div_15
#   sub_11 => sub_12
#   tangent => squeeze
#   torques => add_15
#   torques_1 => add_20
#   torques_2 => add_26
#   truediv_16 => div_16
#   truediv_8 => div_8
# Graph fragment:
#   %div_13 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_13]
#   %mul_19 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_19]
#   %bmm_2 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %arg13_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %sub_6 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_6]
#   %add_20 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_20]
#   %div_14 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_14]
#   %arg8_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg8_1]
#   %sum_5 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=sum_5]
#   %sub_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %bmm_3 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %pow_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %constant_pad_nd_2 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_13, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_3 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_13, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_12 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_2, %constant_pad_nd_3), kwargs = {})
#   %constant_pad_nd_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_19, [0, 0, 1, 0], 0.0), kwargs = {})
#   %add_14 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_12, %constant_pad_nd_4), kwargs = {})
#   %constant_pad_nd_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_19, [0, 0, 0, 1], 0.0), kwargs = {})
#   %add_15 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %constant_pad_nd_5), kwargs = {})
#   %view_12 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_12, -1), kwargs = {})
#   %iota_3 : Tensor "i64[3][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_16 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_3, 1), kwargs = {})
#   %remainder_4 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_16, 3), kwargs = {})
#   %index_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze, [None, None, %remainder_4]), kwargs = {})
#   %mul_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg13_1, %sub_6), kwargs = {})
#   %add_17 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_3, 2), kwargs = {})
#   %remainder_5 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_17, 3), kwargs = {})
#   %index_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_10, [None, None, %remainder_5]), kwargs = {})
#   %mul_20 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_4, %index_5), kwargs = {})
#   %add_18 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_3, 2), kwargs = {})
#   %remainder_6 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_18, 3), kwargs = {})
#   %index_6 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze, [None, None, %remainder_6]), kwargs = {})
#   %add_19 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_3, 1), kwargs = {})
#   %remainder_7 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_19, 3), kwargs = {})
#   %index_7 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_10, [None, None, %remainder_7]), kwargs = {})
#   %mul_21 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_6, %index_7), kwargs = {})
#   %sub_13 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_20, %mul_21), kwargs = {})
#   %mul_22 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, 0.019700000000000002), kwargs = {})
#   %add_20 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %mul_22), kwargs = {})
#   %iota_4 : Tensor "i64[3][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_21 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 1), kwargs = {})
#   %remainder_8 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_21, 3), kwargs = {})
#   %index_8 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_14, [None, None, %remainder_8]), kwargs = {})
#   %add_22 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 2), kwargs = {})
#   %remainder_9 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_22, 3), kwargs = {})
#   %index_9 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg8_1, [None, None, %remainder_9]), kwargs = {})
#   %mul_26 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_8, %index_9), kwargs = {})
#   %add_23 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 2), kwargs = {})
#   %remainder_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_23, 3), kwargs = {})
#   %index_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_14, [None, None, %remainder_10]), kwargs = {})
#   %add_24 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 1), kwargs = {})
#   %remainder_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_24, 3), kwargs = {})
#   %index_11 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg8_1, [None, None, %remainder_11]), kwargs = {})
#   %mul_27 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_10, %index_11), kwargs = {})
#   %sub_15 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_26, %mul_27), kwargs = {})
#   %add_25 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_20, %sub_15), kwargs = {})
#   %mul_25 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %div_15 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_5, %mul_25), kwargs = {})
#   %mul_28 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_14, %div_15), kwargs = {})
#   %div_16 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_28, %div_6), kwargs = {})
#   %add_26 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_25, %div_16), kwargs = {})
#   %view_15 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_15, -1), kwargs = {})
#   %div_8 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_1, %div_6), kwargs = {})
#   return %add_20,%add_26,%div_8
triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 20, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3588096}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x4 = (xindex % 45)
    x3 = xindex // 3
    x5 = xindex
    tmp22 = tl.load(in_ptr2 + (3*x3 + (((1 + x0) % 3))), xmask)
    tmp23 = tl.load(in_ptr3 + (3*x2 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr4 + (3*x3 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr2 + (3*x3 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr3 + (3*x2 + (((1 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr4 + (3*x3 + (((1 + x0) % 3))), xmask)
    tmp36 = tl.load(in_ptr5 + (3*x3 + (((1 + x0) % 3))), xmask)
    tmp37 = tl.load(in_ptr6 + (3*x3 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr5 + (3*x3 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp40 = tl.load(in_ptr6 + (3*x3 + (((1 + x0) % 3))), xmask)
    tmp44 = tl.load(in_ptr5 + (x5), xmask)
    tmp45 = tl.load(in_ptr7 + (x3), xmask, eviction_policy='evict_last')
    tmp46 = tl.load(in_ptr8 + (3*x3), xmask, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr8 + (1 + 3*x3), xmask, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr8 + (2 + 3*x3), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr9 + (x5), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 14, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 3*(x1) + 42*x2), tmp4 & xmask, other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.full([1], 0.0, tl.float64)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp6, tmp9, tmp10)
    tmp12 = tl.where(tmp4, tmp5, tmp11)
    tmp13 = (-1) + x1
    tmp14 = tmp13 >= tmp1
    tmp15 = tl.load(in_ptr0 + ((-3) + x4 + 42*x2), tmp14 & xmask, other=0.0)
    tmp16 = tmp12 - tmp15
    tmp17 = tl.load(in_ptr1 + ((-3) + x4 + 42*x2), tmp14 & xmask, other=0.0)
    tmp18 = tmp16 + tmp17
    tmp19 = tl.load(in_ptr1 + (x0 + 3*(x1) + 42*x2), tmp4 & xmask, other=0.0)
    tmp20 = tl.where(tmp4, tmp19, tmp11)
    tmp21 = tmp18 + tmp20
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 * tmp25
    tmp30 = tmp28 * tmp29
    tmp31 = tmp27 * tmp30
    tmp32 = tmp26 - tmp31
    tmp33 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp21 + tmp34
    tmp38 = tmp36 * tmp37
    tmp41 = tmp39 * tmp40
    tmp42 = tmp38 - tmp41
    tmp43 = tmp35 + tmp42
    tmp47 = tmp46 * tmp46
    tmp49 = tmp48 * tmp48
    tmp50 = tmp47 + tmp49
    tmp52 = tmp51 * tmp51
    tmp53 = tmp50 + tmp52
    tmp54 = libdevice.sqrt(tmp53)
    tmp55 = tmp54 * tmp33
    tmp56 = (tmp45 / tmp55)
    tmp57 = tmp44 * tmp56
    tmp58 = tl.full([1], 50.76142131979695, tl.float64)
    tmp59 = tmp54 * tmp58
    tmp60 = (tmp57 / tmp59)
    tmp61 = tmp43 + tmp60
    tmp63 = (tmp62 / tmp59)
    tl.store(in_out_ptr0 + (x5), tmp61, xmask)
    tl.store(out_ptr0 + (x4 + 48*x2), tmp63, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/av/cavkem43vyaalchlwansievaa4nwwu4inngv6hjhjy7vlbnholh4.py
# Topologically Sorted Source Nodes: [zeros_like_3, lengths, stretch, mul_25, mul_26, truediv_18, add_17, pow_2, omega, getitem_26, omega_1], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   add_17 => add_29
#   getitem_26 => slice_21
#   lengths => pow_5, pow_6, sum_2
#   mul_25 => mul_31
#   mul_26 => mul_32
#   omega => mul_33
#   omega_1 => cat_7
#   pow_2 => pow_10
#   stretch => div_6
#   truediv_18 => div_18
#   zeros_like_3 => full_default_1
# Graph fragment:
#   %arg8_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg8_1]
#   %add_26 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_26]
#   %sub_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %arg15_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg19_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg19_1]
#   %full_default_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %mul_31 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_26, 8e-05), kwargs = {})
#   %mul_32 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, %div_6), kwargs = {})
#   %div_18 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_32, %arg15_1), kwargs = {})
#   %add_29 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, %div_18), kwargs = {})
#   %pow_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%arg19_1, %div_6), kwargs = {})
#   %mul_33 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %pow_10), kwargs = {})
#   %slice_21 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_33, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_1, %slice_21], 1), kwargs = {})
#   return %cat_7
triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_18 = async_compile.triton('triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1523712}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.full([1], 0.0, tl.float64)
    tmp6 = tl.full(tmp5.shape, 0.0, tmp5.dtype)
    tmp7 = tl.where(tmp4, tmp5, tmp6)
    tmp8 = tmp0 >= tmp3
    tmp9 = tl.full([1], 15, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (3 + x0 + 3*((-1) + x1) + 45*x2), tmp8 & xmask, other=0.0)
    tmp12 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1) + 45*x2), tmp8 & xmask, other=0.0)
    tmp13 = tl.full([1], 8e-05, tl.float64)
    tmp14 = tmp12 * tmp13
    tmp15 = tl.load(in_ptr2 + (3 + 3*((-1) + x1) + 45*x2), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp15 * tmp15
    tmp17 = tl.load(in_ptr2 + (4 + 3*((-1) + x1) + 45*x2), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp17 * tmp17
    tmp19 = tmp16 + tmp18
    tmp20 = tl.load(in_ptr2 + (5 + 3*((-1) + x1) + 45*x2), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp20 * tmp20
    tmp22 = tmp19 + tmp21
    tmp23 = libdevice.sqrt(tmp22)
    tmp24 = tl.full([1], 50.76142131979695, tl.float64)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp14 * tmp25
    tmp27 = tl.load(in_ptr3 + (x0 + 3*x2), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = (tmp26 / tmp27)
    tmp29 = tmp11 + tmp28
    tmp30 = tl.load(in_ptr4 + (x0 + 3*x2), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = libdevice.pow(tmp30, tmp25)
    tmp32 = tmp29 * tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp8, tmp32, tmp33)
    tmp35 = tl.where(tmp4, tmp7, tmp34)
    tl.store(out_ptr0 + (x3), tmp35, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/q7/cq7qkmhmzra6sdmvsno74wxhzl32lbyv4guexign5rkczyjtj6fs.py
# Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, getitem_41, mul_38, unbind_2, square_10, sum_6, squared_3, small_2, clamp_min_3, angle_2, zero_4, skew_5, neg_7, neg_8, neg_9, truediv_28, sub_18, square_12, truediv_29, add_27, mul_39, sin_5, truediv_30, square_13, mul_40, second_2, square_6, sum_5, squared_2, small_1, clamp_min_2, angle_1, zero_2, skew_3, neg_4, neg_5, neg_6, truediv_22, sub_14, square_8, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
# Source node to ATen node mapping:
#   add_20 => add_32
#   add_27 => add_39
#   angle_1 => sqrt_2
#   angle_2 => sqrt_3
#   clamp_min_2 => clamp_min_2
#   clamp_min_3 => clamp_min_3
#   getitem_29 => slice_24
#   getitem_41 => slice_33
#   mul_29 => mul_35
#   mul_30 => mul_36
#   mul_31 => mul_37
#   mul_38 => mul_44
#   mul_39 => mul_45
#   mul_40 => mul_46
#   neg_4 => neg_4
#   neg_5 => neg_5
#   neg_6 => neg_6
#   neg_7 => neg_7
#   neg_8 => neg_8
#   neg_9 => neg_9
#   second_1 => where_4
#   second_2 => where_6
#   sin_3 => sin_3
#   sin_5 => sin_5
#   skew_3 => cat_8, unsqueeze_22, unsqueeze_23, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30
#   skew_5 => cat_13, unsqueeze_39, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   small_1 => lt_2
#   small_2 => lt_3
#   square_10 => pow_15
#   square_12 => pow_17
#   square_13 => pow_18
#   square_6 => pow_11
#   square_8 => pow_13
#   square_9 => pow_14
#   squared_2 => unsqueeze_31, unsqueeze_32
#   squared_3 => unsqueeze_48, unsqueeze_49
#   sub_14 => sub_17
#   sub_18 => sub_21
#   sum_5 => sum_6
#   sum_6 => sum_7
#   truediv_22 => div_22
#   truediv_23 => div_23
#   truediv_24 => div_24
#   truediv_28 => div_28
#   truediv_29 => div_29
#   truediv_30 => div_30
#   unbind_1 => unbind_1
#   unbind_2 => unbind_2
#   zero_2 => full_4
#   zero_4 => full_6
# Graph fragment:
#   %cat_7 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %slice_24 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_35 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_24, -4e-05), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_35, -1), kwargs = {})
#   %slice_33 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_44 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_33, -4e-05), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_44, -1), kwargs = {})
#   %pow_15 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_44, 2), kwargs = {})
#   %sum_7 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_15, [-1]), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_7, 2), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, 3), kwargs = {})
#   %lt_3 : Tensor "b8[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_49, 1e-06), kwargs = {})
#   %clamp_min_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_49, 1e-06), kwargs = {})
#   %sqrt_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_3,), kwargs = {})
#   %full_6 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_39 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 2), kwargs = {})
#   %neg_7 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_8,), kwargs = {})
#   %unsqueeze_40 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_7, 2), kwargs = {})
#   %unsqueeze_41 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_7, 2), kwargs = {})
#   %unsqueeze_42 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_8, 2), kwargs = {})
#   %unsqueeze_43 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 2), kwargs = {})
#   %neg_8 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_6,), kwargs = {})
#   %unsqueeze_44 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_8, 2), kwargs = {})
#   %neg_9 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_7,), kwargs = {})
#   %unsqueeze_45 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_9, 2), kwargs = {})
#   %unsqueeze_46 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_6, 2), kwargs = {})
#   %unsqueeze_47 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_6, 2), kwargs = {})
#   %cat_13 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_39, %unsqueeze_40, %unsqueeze_41, %unsqueeze_42, %unsqueeze_43, %unsqueeze_44, %unsqueeze_45, %unsqueeze_46, %unsqueeze_47], -1), kwargs = {})
#   %div_28 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_49, 24), kwargs = {})
#   %sub_21 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.5, %div_28), kwargs = {})
#   %pow_17 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_49, 2), kwargs = {})
#   %div_29 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_17, 720), kwargs = {})
#   %add_39 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_21, %div_29), kwargs = {})
#   %mul_45 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt_3, 0.5), kwargs = {})
#   %sin_5 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_45,), kwargs = {})
#   %div_30 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_5, %sqrt_3), kwargs = {})
#   %pow_18 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_30, 2), kwargs = {})
#   %mul_46 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_18, 2), kwargs = {})
#   %where_6 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_3, %add_39, %mul_46), kwargs = {})
#   %pow_11 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_35, 2), kwargs = {})
#   %sum_6 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_11, [-1]), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_6, 2), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_31, 3), kwargs = {})
#   %lt_2 : Tensor "b8[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_32, 1e-06), kwargs = {})
#   %clamp_min_2 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_32, 1e-06), kwargs = {})
#   %sqrt_2 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_2,), kwargs = {})
#   %full_4 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_22 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 2), kwargs = {})
#   %neg_4 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_5,), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_4, 2), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_26 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 2), kwargs = {})
#   %neg_5 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_3,), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_5, 2), kwargs = {})
#   %neg_6 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_4,), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 2), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1024, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 2), kwargs = {})
#   %unsqueeze_30 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_4, 2), kwargs = {})
#   %cat_8 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29, %unsqueeze_30], -1), kwargs = {})
#   %div_22 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_32, 24), kwargs = {})
#   %sub_17 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.5, %div_22), kwargs = {})
#   %pow_13 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_32, 2), kwargs = {})
#   %div_23 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_13, 720), kwargs = {})
#   %add_32 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_17, %div_23), kwargs = {})
#   %mul_36 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt_2, 0.5), kwargs = {})
#   %sin_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_36,), kwargs = {})
#   %div_24 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_3, %sqrt_2), kwargs = {})
#   %pow_14 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_24, 2), kwargs = {})
#   %mul_37 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_14, 2), kwargs = {})
#   %where_4 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_2, %add_32, %mul_37), kwargs = {})
#   return %buf37,%buf39,%buf38,%buf42,%buf54,%buf56,%buf41,%buf43,%where_6,%where_4,%buf50,%buf52,%buf51,%buf55
triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19 = async_compile.triton('triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'out_ptr10': '*fp64', 'out_ptr11': '*fp64', 'out_ptr12': '*fp64', 'out_ptr13': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 14, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 458752}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, out_ptr10, out_ptr11, out_ptr12, out_ptr13, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 14)
    x1 = xindex // 14
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (5 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (4 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (3 + 3*x0 + 45*x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], -4e-05, tl.float64)
    tmp2 = tmp0 * tmp1
    tmp3 = -tmp2
    tmp5 = tmp4 * tmp1
    tmp6 = -tmp5
    tmp8 = tmp7 * tmp1
    tmp9 = -tmp8
    tmp10 = tmp8 * tmp8
    tmp11 = tmp5 * tmp5
    tmp12 = tmp10 + tmp11
    tmp13 = tmp2 * tmp2
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], 1e-06, tl.float64)
    tmp16 = tmp14 < tmp15
    tmp17 = tl.full([1], 0.041666666666666664, tl.float64)
    tmp18 = tmp14 * tmp17
    tmp19 = tl.full([1], 0.5, tl.float64)
    tmp20 = tmp19 - tmp18
    tmp21 = tmp14 * tmp14
    tmp22 = tl.full([1], 0.001388888888888889, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = triton_helpers.maximum(tmp14, tmp15)
    tmp26 = libdevice.sqrt(tmp25)
    tmp27 = tmp26 * tmp19
    tmp28 = libdevice.sin(tmp27)
    tmp29 = (tmp28 / tmp26)
    tmp30 = tmp29 * tmp29
    tmp31 = tl.full([1], 2.0, tl.float64)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.where(tmp16, tmp24, tmp32)
    tl.store(out_ptr0 + (9*x2), tmp3, xmask)
    tl.store(out_ptr1 + (9*x2), tmp2, xmask)
    tl.store(out_ptr2 + (9*x2), tmp5, xmask)
    tl.store(out_ptr3 + (9*x2), tmp6, xmask)
    tl.store(out_ptr4 + (9*x2), tmp9, xmask)
    tl.store(out_ptr5 + (9*x2), tmp8, xmask)
    tl.store(out_ptr6 + (9*x2), tmp9, xmask)
    tl.store(out_ptr7 + (9*x2), tmp8, xmask)
    tl.store(out_ptr8 + (x2), tmp33, xmask)
    tl.store(out_ptr9 + (x2), tmp33, xmask)
    tl.store(out_ptr10 + (9*x2), tmp3, xmask)
    tl.store(out_ptr11 + (9*x2), tmp2, xmask)
    tl.store(out_ptr12 + (9*x2), tmp5, xmask)
    tl.store(out_ptr13 + (9*x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/mq/cmqj6uiajoqxeuxk2zuv72r26fxydcnqo7s3lvknw7ydottfolam.py
# Topologically Sorted Source Nodes: [getitem_29, mul_29, getitem_41, mul_38, identity_2, square_10, sum_6, squared_3, small_2, truediv_25, sub_17, square_11, truediv_26, add_26, clamp_min_3, angle_2, sin_4, truediv_27, first_2, skew_6, mul_41, add_28, matmul_9, mul_42, add_29, identity_1, square_6, sum_5, squared_2, small_1, truediv_19, sub_13, square_7, truediv_20, add_19, clamp_min_2, angle_1, sin_2, truediv_21, first_1, skew_4, mul_32, add_21, matmul_6, mul_33, add_22], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
# Source node to ATen node mapping:
#   add_19 => add_31
#   add_21 => add_33
#   add_22 => add_34
#   add_26 => add_38
#   add_28 => add_40
#   add_29 => add_41
#   angle_1 => sqrt_2
#   angle_2 => sqrt_3
#   clamp_min_2 => clamp_min_2
#   clamp_min_3 => clamp_min_3
#   first_1 => where_3
#   first_2 => where_5
#   getitem_29 => slice_24
#   getitem_41 => slice_33
#   identity_1 => convert_element_type_1, eq_1, iota_5, iota_6, unsqueeze_33
#   identity_2 => convert_element_type_2, eq_2, iota_7, iota_8, unsqueeze_50
#   matmul_6 => view_22
#   matmul_9 => view_32
#   mul_29 => mul_35
#   mul_32 => mul_38
#   mul_33 => mul_39
#   mul_38 => mul_44
#   mul_41 => mul_47
#   mul_42 => mul_48
#   sin_2 => sin_2
#   sin_4 => sin_4
#   skew_4 => view_19
#   skew_6 => view_29
#   small_1 => lt_2
#   small_2 => lt_3
#   square_10 => pow_15
#   square_11 => pow_16
#   square_6 => pow_11
#   square_7 => pow_12
#   squared_2 => unsqueeze_31, unsqueeze_32
#   squared_3 => unsqueeze_48, unsqueeze_49
#   sub_13 => sub_16
#   sub_17 => sub_20
#   sum_5 => sum_6
#   sum_6 => sum_7
#   truediv_19 => div_19
#   truediv_20 => div_20
#   truediv_21 => div_21
#   truediv_25 => div_25
#   truediv_26 => div_26
#   truediv_27 => div_27
# Graph fragment:
#   %cat_7 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %cat_13 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %add_40 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0" = PlaceHolder[target=add_40]
#   %where_6 : Tensor "f64[1024, 14, 1, 1][14, 1, 14336, 14336]cuda:0" = PlaceHolder[target=where_6]
#   %bmm_7 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_7]
#   %cat_8 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_8]
#   %add_33 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0" = PlaceHolder[target=add_33]
#   %where_4 : Tensor "f64[1024, 14, 1, 1][14, 1, 14336, 14336]cuda:0" = PlaceHolder[target=where_4]
#   %bmm_5 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %slice_24 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_35 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_24, -4e-05), kwargs = {})
#   %slice_33 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_44 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_33, -4e-05), kwargs = {})
#   %iota_7 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_50 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_7, -1), kwargs = {})
#   %iota_8 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_2 : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_50, %iota_8), kwargs = {})
#   %convert_element_type_2 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_2, torch.float64), kwargs = {})
#   %pow_15 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_44, 2), kwargs = {})
#   %sum_7 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_15, [-1]), kwargs = {})
#   %unsqueeze_48 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_7, 2), kwargs = {})
#   %unsqueeze_49 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, 3), kwargs = {})
#   %lt_3 : Tensor "b8[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_49, 1e-06), kwargs = {})
#   %div_25 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_49, 6), kwargs = {})
#   %sub_20 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_25), kwargs = {})
#   %pow_16 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_49, 2), kwargs = {})
#   %div_26 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_16, 120), kwargs = {})
#   %add_38 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_20, %div_26), kwargs = {})
#   %clamp_min_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_49, 1e-06), kwargs = {})
#   %sqrt_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_3,), kwargs = {})
#   %sin_4 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt_3,), kwargs = {})
#   %div_27 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_4, %sqrt_3), kwargs = {})
#   %where_5 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_3, %add_38, %div_27), kwargs = {})
#   %view_29 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_13, [1024, 14, 3, 3]), kwargs = {})
#   %mul_47 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_5, %view_29), kwargs = {})
#   %add_40 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_2, %mul_47), kwargs = {})
#   %view_32 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [1024, 14, 3, 3]), kwargs = {})
#   %mul_48 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_6, %view_32), kwargs = {})
#   %add_41 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_40, %mul_48), kwargs = {})
#   %iota_5 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_33 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_5, -1), kwargs = {})
#   %iota_6 : Tensor "u8[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %eq_1 : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_33, %iota_6), kwargs = {})
#   %convert_element_type_1 : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq_1, torch.float64), kwargs = {})
#   %pow_11 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_35, 2), kwargs = {})
#   %sum_6 : Tensor "f64[1024, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_11, [-1]), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_6, 2), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_31, 3), kwargs = {})
#   %lt_2 : Tensor "b8[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_32, 1e-06), kwargs = {})
#   %div_19 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_32, 6), kwargs = {})
#   %sub_16 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_19), kwargs = {})
#   %pow_12 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_32, 2), kwargs = {})
#   %div_20 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_12, 120), kwargs = {})
#   %add_31 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_16, %div_20), kwargs = {})
#   %clamp_min_2 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_32, 1e-06), kwargs = {})
#   %sqrt_2 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_2,), kwargs = {})
#   %sin_2 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt_2,), kwargs = {})
#   %div_21 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_2, %sqrt_2), kwargs = {})
#   %where_3 : Tensor "f64[1024, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_2, %add_31, %div_21), kwargs = {})
#   %view_19 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_8, [1024, 14, 3, 3]), kwargs = {})
#   %mul_38 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_3, %view_19), kwargs = {})
#   %add_33 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_1, %mul_38), kwargs = {})
#   %view_22 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1024, 14, 3, 3]), kwargs = {})
#   %mul_39 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_4, %view_22), kwargs = {})
#   %add_34 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_33, %mul_39), kwargs = {})
#   return %add_40,%expand_22,%add_33,%expand_15
triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20 = async_compile.triton('triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16384, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 229376, 'x': 8257536}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14336
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex // 3
    x2 = (xindex % 3)
    y0 = (yindex % 14)
    y1 = yindex // 14
    x5 = xindex
    y4 = yindex
    tmp6 = tl.load(in_ptr0 + (3 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr0 + (4 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr0 + (5 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr1 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr2 + (y4), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr3 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp40 = tl.load(in_ptr4 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (y4), None, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr6 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp0 = x3
    tmp1 = tmp0.to(tl.int16).to(tl.uint8)
    tmp2 = x2
    tmp3 = tmp2.to(tl.int16).to(tl.uint8)
    tmp4 = tmp1 == tmp3
    tmp5 = tmp4.to(tl.float64)
    tmp7 = tl.full([1, 1], -4e-05, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp8 * tmp8
    tmp11 = tmp10 * tmp7
    tmp12 = tmp11 * tmp11
    tmp13 = tmp9 + tmp12
    tmp15 = tmp14 * tmp7
    tmp16 = tmp15 * tmp15
    tmp17 = tmp13 + tmp16
    tmp18 = tl.full([1, 1], 1e-06, tl.float64)
    tmp19 = tmp17 < tmp18
    tmp20 = tl.full([1, 1], 0.16666666666666666, tl.float64)
    tmp21 = tmp17 * tmp20
    tmp22 = tl.full([1, 1], 1.0, tl.float64)
    tmp23 = tmp22 - tmp21
    tmp24 = tmp17 * tmp17
    tmp25 = tl.full([1, 1], 0.008333333333333333, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 + tmp26
    tmp28 = triton_helpers.maximum(tmp17, tmp18)
    tmp29 = libdevice.sqrt(tmp28)
    tmp30 = libdevice.sin(tmp29)
    tmp31 = (tmp30 / tmp29)
    tmp32 = tl.where(tmp19, tmp27, tmp31)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp5 + tmp34
    tmp38 = tmp36 * tmp37
    tmp39 = tmp35 + tmp38
    tmp41 = tmp32 * tmp40
    tmp42 = tmp5 + tmp41
    tmp45 = tmp43 * tmp44
    tmp46 = tmp42 + tmp45
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x5 + 9*y4), tmp39, xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr1 + (x5 + 9*y4), tmp46, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/i4/ci4soi7lzv7m2idgy7azdy5ucaeuxot7xjpfqqkcvfbhypmtvu7o.py
# Topologically Sorted Source Nodes: [expand_3, rotated_1, directors_1, getitem_46, rotated_2], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
# Source node to ATen node mapping:
#   directors_1 => cat_10
#   expand_3 => expand_18
#   getitem_46 => slice_34
#   rotated_1 => view_25
#   rotated_2 => clone_6
# Graph fragment:
#   %arg11_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %bmm_6 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_6]
#   %expand_18 : Tensor "f64[1024, 1, 3, 3][0, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg11_1, [1024, 1, 3, 3]), kwargs = {})
#   %view_25 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [1024, 14, 3, 3]), kwargs = {})
#   %cat_10 : Tensor "f64[1024, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_18, %view_25], 1), kwargs = {})
#   %slice_34 : Tensor "f64[1024, 14, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_10, 1, 1, 9223372036854775807), kwargs = {})
#   %clone_6 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_23,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_6
triton_poi_fused_cat_clone_expand_slice_view_21 = async_compile.triton('triton_poi_fused_cat_clone_expand_slice_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_clone_expand_slice_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3096648}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_clone_expand_slice_view_21(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 129024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 9) % 14)
    x0 = (xindex % 9)
    x2 = xindex // 126
    x3 = xindex
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + 9*(x1) + 126*x2), tmp6 & xmask, other=0.0)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tl.store(out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/s3/cs3jub2ljrrqzycksus5blzr2qs66s7odfopkwkwz2diwe3rc5dr.py
# Topologically Sorted Source Nodes: [lengths, stretch, matmul_4, squeeze_1, truediv_8, pad], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   lengths => pow_5, pow_6, sum_2
#   matmul_4 => view_15
#   pad => constant_pad_nd
#   squeeze_1 => squeeze_1
#   stretch => div_6
#   truediv_8 => div_8
# Graph fragment:
#   %pow_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %view_15 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_15, -1), kwargs = {})
#   %div_8 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_1, %div_6), kwargs = {})
#   %constant_pad_nd : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_8, [0, 0, 0, 1], 0.0), kwargs = {})
#   return %buf78
triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22 = async_compile.triton('triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 49152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (x0 + 48*x1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/qg/cqgoz5kijk7444pwe3t6kuelu7lz6oqgfbzby5allz7ajvswznzn.py
# Topologically Sorted Source Nodes: [zeros_like_2, pad_1, forces, truediv_17, add_15, mul_23, add_16, velocity, getitem_24, velocity_1], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   add_15 => add_27
#   add_16 => add_28
#   forces => sub_7
#   getitem_24 => slice_19
#   mul_23 => mul_29
#   pad_1 => constant_pad_nd_1
#   truediv_17 => div_17
#   velocity => mul_30
#   velocity_1 => cat_6
#   zeros_like_2 => full_default
# Graph fragment:
#   %arg7_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %constant_pad_nd : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=constant_pad_nd]
#   %div_8 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0" = PlaceHolder[target=div_8]
#   %arg16_1 : Tensor "f64[1024, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg18_1]
#   %full_default : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %constant_pad_nd_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_8, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_7 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd, %constant_pad_nd_1), kwargs = {})
#   %div_17 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_7, %arg16_1), kwargs = {})
#   %add_27 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_17, %arg17_1), kwargs = {})
#   %mul_29 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_27, 8e-05), kwargs = {})
#   %add_28 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg7_1, %mul_29), kwargs = {})
#   %mul_30 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_28, %arg18_1), kwargs = {})
#   %slice_19 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_30, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_19], 1), kwargs = {})
#   return %cat_6
triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1941528}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 3) % 16)
    x0 = (xindex % 3)
    x2 = xindex // 48
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.full([1], 0.0, tl.float64)
    tmp6 = tl.full(tmp5.shape, 0.0, tmp5.dtype)
    tmp7 = tl.where(tmp4, tmp5, tmp6)
    tmp8 = tmp0 >= tmp3
    tmp9 = tl.full([1], 16, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp8, other=0.0)
    tmp12 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp8, other=0.0)
    tmp13 = (-1) + x1
    tmp14 = tl.full([1], 0, tl.int64)
    tmp15 = tmp13 >= tmp14
    tmp16 = tmp15 & tmp8
    tmp17 = tl.load(in_ptr2 + (x0 + 3*((-1) + x1) + 48*x2), tmp16, other=0.0)
    tmp18 = tmp12 - tmp17
    tmp19 = tl.load(in_ptr3 + (1 + 16*x2 + ((-1) + x1)), tmp8, eviction_policy='evict_last', other=0.0)
    tmp20 = (tmp18 / tmp19)
    tmp21 = tl.load(in_ptr4 + (x0), tmp8, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 + tmp21
    tmp23 = tl.full([1], 8e-05, tl.float64)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp11 + tmp24
    tmp26 = tl.load(in_ptr5 + (x2), tmp8, eviction_policy='evict_last', other=0.0)
    tmp27 = tmp25 * tmp26
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp8, tmp27, tmp28)
    tmp30 = tl.where(tmp4, tmp7, tmp29)
    tl.store(out_ptr0 + (x3), tmp30, None)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/zt/cztktajgagtsx7ezarm2v5wqhu66bx5uiyocjnobdh2g6wnat3ni.py
# Topologically Sorted Source Nodes: [expand, getitem_4, getitem_5, mul_3, moved, position, expand_2, getitem_27, getitem_28, mul_28, moved_1, position_1, getitem_39, getitem_40, mul_37, moved_2], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   expand => expand_5
#   expand_2 => expand_17
#   getitem_27 => slice_22
#   getitem_28 => slice_23
#   getitem_39 => slice_31
#   getitem_4 => slice_6
#   getitem_40 => slice_32
#   getitem_5 => slice_7
#   moved => add_2
#   moved_1 => add_30
#   moved_2 => add_37
#   mul_28 => mul_34
#   mul_3 => mul_3
#   mul_37 => mul_43
#   position => cat_3
#   position_1 => cat_9
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg6_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %arg7_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %cat_6 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_6]
#   %expand_5 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg6_1, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg7_1, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_3 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_7, 4e-05), kwargs = {})
#   %add_2 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_6, %mul_3), kwargs = {})
#   %cat_3 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_2], 1), kwargs = {})
#   %expand_17 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %slice_22 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_23 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_34 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_23, 4e-05), kwargs = {})
#   %add_30 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_22, %mul_34), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_17, %add_30], 1), kwargs = {})
#   %slice_31 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_9, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_32 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_43 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_32, 4e-05), kwargs = {})
#   %add_37 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_31, %mul_43), kwargs = {})
#   return %add_37
triton_poi_fused_add_cat_expand_mul_slice_24 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1843224}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_24(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = (xindex % 45)
    x4 = xindex
    tmp35 = tl.load(in_ptr3 + (3 + x3 + 48*x2), xmask)
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = 1 + (x1)
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp9 >= tmp12
    tmp17 = tl.full([1], 16, tl.int64)
    tmp18 = tmp9 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr1 + (3 + x0 + 3*(x1) + 48*x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr2 + (3 + x0 + 3*(x1) + 48*x2), tmp19 & xmask, other=0.0)
    tmp22 = tl.full([1], 4e-05, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp19, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp15, tmp26)
    tmp28 = tl.load(in_ptr3 + (3 + x0 + 3*(x1) + 48*x2), tmp6 & xmask, other=0.0)
    tmp29 = tl.full([1], 4e-05, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp27 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tl.where(tmp4, tmp5, tmp33)
    tmp36 = tl.full([1], 4e-05, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tmp34 + tmp37
    tl.store(out_ptr0 + (x4), tmp38, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/34/c34laglbulrlx3qhmgdznt5vmn3ntui7lb4bpow67uilmtl7v35q.py
# Topologically Sorted Source Nodes: [expand_4, position_2, getitem_47, getitem_48, edges_1, lengths_1, getitem_56, getitem_57, delta_v_1, mul_54, sum_9], Original ATen: [aten.expand, aten.cat, aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   delta_v_1 => sub_32
#   edges_1 => sub_22
#   expand_4 => expand_24
#   getitem_47 => slice_35
#   getitem_48 => slice_36
#   getitem_56 => slice_41
#   getitem_57 => slice_42
#   lengths_1 => pow_19, sum_8
#   mul_54 => mul_64
#   position_2 => cat_14
#   sum_9 => sum_11
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %add_37 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_37]
#   %cat_6 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_6]
#   %expand_24 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %cat_14 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_24, %add_37], 1), kwargs = {})
#   %slice_35 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_36 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 0, -1), kwargs = {})
#   %sub_22 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_35, %slice_36), kwargs = {})
#   %pow_19 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_22, 2), kwargs = {})
#   %sum_8 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_19, [-1], True), kwargs = {})
#   %slice_41 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_42 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 0, -1), kwargs = {})
#   %sub_32 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_41, %slice_42), kwargs = {})
#   %mul_64 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %sub_32), kwargs = {})
#   %sum_11 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_64, [-1], True), kwargs = {})
#   return %sum_8,%sum_11
triton_poi_fused_cat_expand_linalg_vector_norm_mul_slice_sub_sum_25 = async_compile.triton('triton_poi_fused_cat_expand_linalg_vector_norm_mul_slice_sub_sum_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_expand_linalg_vector_norm_mul_slice_sub_sum_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 491520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_linalg_vector_norm_mul_slice_sub_sum_25(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 15)
    x1 = xindex // 15
    x2 = xindex
    tmp51 = tl.load(in_ptr2 + (3 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr2 + (3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr2 + (4 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp56 = tl.load(in_ptr2 + (1 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp60 = tl.load(in_ptr2 + (5 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp61 = tl.load(in_ptr2 + (2 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.where(tmp4, tmp6, 0.0)
    tmp8 = tmp0 >= tmp3
    tmp9 = tl.full([1], 16, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (3*(x0) + 45*x1), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.where(tmp4, tmp7, tmp11)
    tmp13 = x0
    tmp14 = tmp13 >= tmp1
    tmp15 = tmp13 < tmp3
    tmp16 = tl.load(in_ptr0 + (0))
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK])
    tmp18 = tl.where(tmp15, tmp17, 0.0)
    tmp19 = tmp13 >= tmp3
    tmp20 = tmp13 < tmp9
    tmp21 = tl.load(in_ptr1 + (3*((-1) + x0) + 45*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp15, tmp18, tmp21)
    tmp23 = tmp12 - tmp22
    tmp24 = tmp23 * tmp23
    tmp25 = tl.load(in_ptr0 + (1))
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK])
    tmp27 = tl.where(tmp4, tmp26, 0.0)
    tmp28 = tl.load(in_ptr1 + (1 + 3*(x0) + 45*x1), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.where(tmp4, tmp27, tmp28)
    tmp30 = tl.load(in_ptr0 + (1))
    tmp31 = tl.broadcast_to(tmp30, [XBLOCK])
    tmp32 = tl.where(tmp15, tmp31, 0.0)
    tmp33 = tl.load(in_ptr1 + (1 + 3*((-1) + x0) + 45*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp34 = tl.where(tmp15, tmp32, tmp33)
    tmp35 = tmp29 - tmp34
    tmp36 = tmp35 * tmp35
    tmp37 = tmp24 + tmp36
    tmp38 = tl.load(in_ptr0 + (2))
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK])
    tmp40 = tl.where(tmp4, tmp39, 0.0)
    tmp41 = tl.load(in_ptr1 + (2 + 3*(x0) + 45*x1), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.where(tmp4, tmp40, tmp41)
    tmp43 = tl.load(in_ptr0 + (2))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp45 = tl.where(tmp15, tmp44, 0.0)
    tmp46 = tl.load(in_ptr1 + (2 + 3*((-1) + x0) + 45*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tl.where(tmp15, tmp45, tmp46)
    tmp48 = tmp42 - tmp47
    tmp49 = tmp48 * tmp48
    tmp50 = tmp37 + tmp49
    tmp53 = tmp51 - tmp52
    tmp54 = tmp23 * tmp53
    tmp57 = tmp55 - tmp56
    tmp58 = tmp35 * tmp57
    tmp59 = tmp54 + tmp58
    tmp62 = tmp60 - tmp61
    tmp63 = tmp48 * tmp62
    tmp64 = tmp59 + tmp63
    tl.store(out_ptr0 + (x2), tmp50, xmask)
    tl.store(out_ptr1 + (x2), tmp64, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/52/c522b5av3sbc6i4ynijoielmcdmdy2smjidx3ocj3yamwgg5kyh7.py
# Topologically Sorted Source Nodes: [mul_48, neg_10, kappa_3, strain_2, strain_3, getitem_36, getitem_37, add_24, curvature_1, zero_3, getitem_38, kappa_2, sub_25, mul_50, lengths_1, stretch_1, getitem_54, getitem_55, add_32, joint_stretch_1, pow_3, couple_1], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
# Source node to ATen node mapping:
#   add_24 => add_36
#   add_32 => add_44
#   couple_1 => div_38
#   curvature_1 => mul_42
#   getitem_36 => slice_26, slice_27
#   getitem_37 => slice_28, slice_29
#   getitem_38 => slice_30, unsqueeze_38
#   getitem_54 => slice_39
#   getitem_55 => slice_40
#   joint_stretch_1 => mul_55
#   kappa_2 => cat_12
#   kappa_3 => div_37
#   lengths_1 => pow_20
#   mul_48 => mul_54
#   mul_50 => mul_56
#   neg_10 => neg_10
#   pow_3 => pow_23
#   strain_2 => view_27
#   strain_3 => clone_5, expand_19, unsqueeze_34, view_28
#   stretch_1 => div_31
#   sub_25 => sub_28
#   zero_3 => full_5
# Graph fragment:
#   %arg14_1 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=arg14_1]
#   %cat_16 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_16]
#   %where_7 : Tensor "f64[1024, 14, 1][14, 1, 14336]cuda:0" = PlaceHolder[target=where_7]
#   %mm_1 : Tensor "f64[3072, 3][3, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %sum_8 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=sum_8]
#   %mul_54 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_16, %where_7), kwargs = {})
#   %neg_10 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_54,), kwargs = {})
#   %div_37 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_10, 0.019700000000000002), kwargs = {})
#   %view_27 : Tensor "f64[1024, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 3, 3]), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1024, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_27, 2), kwargs = {})
#   %expand_19 : Tensor "f64[1024, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_34, [1024, 3, 5, 3]), kwargs = {})
#   %clone_5 : Tensor "f64[1024, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_19,), kwargs = {memory_format: torch.contiguous_format})
#   %view_28 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_5, [1024, 15, 3]), kwargs = {})
#   %slice_26 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_28, 1, 0, -1), kwargs = {})
#   %slice_27 : Tensor "f64[1024, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_26, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_28 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_28, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_29 : Tensor "f64[1024, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_28, 2, 1, 9223372036854775807), kwargs = {})
#   %add_36 : Tensor "f64[1024, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_27, %slice_29), kwargs = {})
#   %mul_42 : Tensor "f64[1024, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_36, 0.5), kwargs = {})
#   %full_5 : Tensor "f64[1024, 15][15, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_30 : Tensor "f64[1024, 14][15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%full_5, 1, 0, -1), kwargs = {})
#   %unsqueeze_38 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_30, 2), kwargs = {})
#   %cat_12 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%mul_42, %unsqueeze_38], -1), kwargs = {})
#   %sub_28 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_37, %cat_12), kwargs = {})
#   %mul_56 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg14_1, %sub_28), kwargs = {})
#   %pow_20 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_8, 0.5), kwargs = {})
#   %div_31 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %slice_39 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_31, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_40 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_31, 1, 0, -1), kwargs = {})
#   %add_44 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_39, %slice_40), kwargs = {})
#   %mul_55 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_44, 0.5), kwargs = {})
#   %pow_23 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_55, 3), kwargs = {})
#   %div_38 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_56, %pow_23), kwargs = {})
#   return %div_38
triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_26 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1523712}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_26(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43008
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x4 = xindex // 3
    x0 = (xindex % 3)
    x1 = ((xindex // 3) % 14)
    x2 = xindex // 42
    tmp0 = tl.load(in_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr1 + (x3), xmask)
    tmp2 = tl.load(in_ptr2 + (x4), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr4 + (1 + x1 + 15*x2), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr4 + (x1 + 15*x2), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 * tmp2
    tmp4 = -tmp3
    tmp5 = tl.full([1], 50.76142131979695, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = x0
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tl.full([1], 2, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.load(in_ptr3 + (1 + 3*(x1 // 5) + 9*x2 + (x0)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.load(in_ptr3 + (1 + 3*((1 + x1) // 5) + 9*x2 + (x0)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], 0.5, tl.float64)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp11, tmp16, tmp17)
    tmp19 = tmp7 >= tmp10
    tmp20 = tl.full([1], 3, tl.int64)
    tmp21 = tmp7 < tmp20
    tmp22 = tl.full([1], 0.0, tl.float64)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp19, tmp22, tmp23)
    tmp25 = tl.where(tmp11, tmp18, tmp24)
    tmp26 = tmp6 - tmp25
    tmp27 = tmp0 * tmp26
    tmp29 = libdevice.sqrt(tmp28)
    tmp30 = tmp29 * tmp5
    tmp32 = libdevice.sqrt(tmp31)
    tmp33 = tmp32 * tmp5
    tmp34 = tmp30 + tmp33
    tmp35 = tl.full([1], 0.5, tl.float64)
    tmp36 = tmp34 * tmp35
    tmp37 = tmp36 * tmp36
    tmp38 = tmp37 * tmp36
    tmp39 = (tmp27 / tmp38)
    tl.store(out_ptr0 + (x3), tmp39, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/et/cetr7h57ero2vk7sygzxtry2bw7bq2hd3eqovjxv27ktbttdwv6d.py
# Topologically Sorted Source Nodes: [expand_4, position_2, getitem_47, getitem_48, edges_1, lengths_1, truediv_32], Original ATen: [aten.expand, aten.cat, aten.slice, aten.sub, aten.linalg_vector_norm, aten.div]
# Source node to ATen node mapping:
#   edges_1 => sub_22
#   expand_4 => expand_24
#   getitem_47 => slice_35
#   getitem_48 => slice_36
#   lengths_1 => pow_20
#   position_2 => cat_14
#   truediv_32 => div_32
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %add_37 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_37]
#   %sum_8 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=sum_8]
#   %expand_24 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %cat_14 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_24, %add_37], 1), kwargs = {})
#   %slice_35 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_36 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 0, -1), kwargs = {})
#   %sub_22 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_35, %slice_36), kwargs = {})
#   %pow_20 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_8, 0.5), kwargs = {})
#   %div_32 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_22, %pow_20), kwargs = {})
#   return %div_32
triton_poi_fused_cat_div_expand_linalg_vector_norm_slice_sub_27 = async_compile.triton('triton_poi_fused_cat_div_expand_linalg_vector_norm_slice_sub_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_div_expand_linalg_vector_norm_slice_sub_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1474584}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_div_expand_linalg_vector_norm_slice_sub_27(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex // 3
    x4 = xindex
    tmp20 = tl.load(in_ptr2 + (x3), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + 3*(x1) + 45*x2), tmp6 & xmask, other=0.0)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tmp11 = x1
    tmp12 = tmp11 >= tmp1
    tmp13 = tmp11 < tmp3
    tmp14 = tl.load(in_ptr0 + (x0), tmp13 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp11 >= tmp3
    tmp16 = tmp11 < tmp7
    tmp17 = tl.load(in_ptr1 + (x0 + 3*((-1) + x1) + 45*x2), tmp15 & xmask, other=0.0)
    tmp18 = tl.where(tmp13, tmp14, tmp17)
    tmp19 = tmp10 - tmp18
    tmp21 = libdevice.sqrt(tmp20)
    tmp22 = (tmp19 / tmp21)
    tl.store(out_ptr0 + (x4), tmp22, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/au/cau3nj2g3syfjbsoxmnlzbzf7oqokxfrm4xera3kxezgtgbdal63.py
# Topologically Sorted Source Nodes: [strain_2, strain_3, zero_3, lengths_1, stretch_1, matmul_11, tangent_1, mul_43, sigma_3, sigma_2, axial_1, sub_21, stress_1], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
# Source node to ATen node mapping:
#   axial_1 => select_7
#   lengths_1 => pow_20
#   matmul_11 => view_38
#   mul_43 => mul_49
#   sigma_2 => cat_11, unsqueeze_35, unsqueeze_36, unsqueeze_37
#   sigma_3 => sub_23
#   strain_2 => view_27
#   strain_3 => clone_5, expand_19, unsqueeze_34, view_28
#   stress_1 => mul_50
#   stretch_1 => div_31
#   sub_21 => sub_24
#   tangent_1 => squeeze_2
#   zero_3 => full_5
# Graph fragment:
#   %arg13_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %sum_8 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=sum_8]
#   %bmm_9 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %arg12_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %mm_1 : Tensor "f64[3072, 3][3, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %view_27 : Tensor "f64[1024, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1024, 3, 3]), kwargs = {})
#   %unsqueeze_34 : Tensor "f64[1024, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_27, 2), kwargs = {})
#   %expand_19 : Tensor "f64[1024, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_34, [1024, 3, 5, 3]), kwargs = {})
#   %clone_5 : Tensor "f64[1024, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_19,), kwargs = {memory_format: torch.contiguous_format})
#   %view_28 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_5, [1024, 15, 3]), kwargs = {})
#   %full_5 : Tensor "f64[1024, 15][15, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_20 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_8, 0.5), kwargs = {})
#   %div_31 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %view_38 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_2 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_38, -1), kwargs = {})
#   %mul_49 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_31, %squeeze_2), kwargs = {})
#   %sub_23 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_49, %arg12_1), kwargs = {})
#   %unsqueeze_35 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 2), kwargs = {})
#   %unsqueeze_36 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_5, 2), kwargs = {})
#   %select_7 : Tensor "f64[1024, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_28, 2, 0), kwargs = {})
#   %unsqueeze_37 : Tensor "f64[1024, 15, 1][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_7, 2), kwargs = {})
#   %cat_11 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_35, %unsqueeze_36, %unsqueeze_37], -1), kwargs = {})
#   %sub_24 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_23, %cat_11), kwargs = {})
#   %mul_50 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg13_1, %sub_24), kwargs = {})
#   return %mul_50
triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_28 = async_compile.triton('triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1130520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_28(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex // 3
    x4 = xindex
    x1 = ((xindex // 3) % 15)
    tmp0 = tl.load(in_ptr0 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x3), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x4), xmask)
    tmp7 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = libdevice.sqrt(tmp1)
    tmp3 = tl.full([1], 50.76142131979695, tl.float64)
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 - tmp7
    tmp9 = x0
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tl.full([1], 0.0, tl.float64)
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp13, tmp14, tmp15)
    tmp17 = tmp9 >= tmp12
    tmp18 = tl.full([1], 2, tl.int64)
    tmp19 = tmp9 < tmp18
    tmp20 = tmp17 & tmp19
    tmp21 = tl.full([1], 0.0, tl.float64)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp20, tmp21, tmp22)
    tmp24 = tmp9 >= tmp18
    tmp25 = tl.full([1], 3, tl.int64)
    tmp26 = tmp9 < tmp25
    tmp27 = tl.load(in_ptr4 + (3*(x1 // 5) + 9*x2), tmp24 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.where(tmp20, tmp23, tmp27)
    tmp29 = tl.where(tmp13, tmp16, tmp28)
    tmp30 = tmp8 - tmp29
    tmp31 = tmp0 * tmp30
    tl.store(out_ptr0 + (x4), tmp31, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/fh/cfh2e5qyqzmo4tamiw3swueslalleihnocj6jsaxhse4zyn5eien.py
# Topologically Sorted Source Nodes: [lengths_1, stretch_1, pad_8, pad_9, sub_26, pad_10, add_33, pad_11, torques_3, matmul_11, tangent_1, cross_4, mul_52, torques_4, mul_53, momentum_1, cross_5, add_36, mul_55, stretch_rate_1, mul_56, truediv_41, torques_5, matmul_12, squeeze_3, truediv_33], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
# Source node to ATen node mapping:
#   add_33 => add_49
#   add_36 => add_60
#   cross_4 => add_51, add_52, add_53, add_54, index_16, index_17, index_18, index_19, iota_10, mul_60, mul_61, remainder_16, remainder_17, remainder_18, remainder_19, sub_31
#   cross_5 => add_56, add_57, add_58, add_59, index_20, index_21, index_22, index_23, iota_11, mul_66, mul_67, remainder_20, remainder_21, remainder_22, remainder_23, sub_33
#   lengths_1 => pow_20
#   matmul_11 => view_38
#   matmul_12 => view_41
#   momentum_1 => div_39
#   mul_52 => mul_62
#   mul_53 => mul_63
#   mul_55 => mul_65
#   mul_56 => mul_68
#   pad_10 => constant_pad_nd_10
#   pad_11 => constant_pad_nd_11
#   pad_8 => constant_pad_nd_8
#   pad_9 => constant_pad_nd_9
#   squeeze_3 => squeeze_3
#   stretch_1 => div_31
#   stretch_rate_1 => div_40
#   sub_26 => sub_30
#   tangent_1 => squeeze_2
#   torques_3 => add_50
#   torques_4 => add_55
#   torques_5 => add_61
#   truediv_33 => div_33
#   truediv_41 => div_41
# Graph fragment:
#   %div_38 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_38]
#   %mul_59 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_59]
#   %bmm_9 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %mul_50 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_50]
#   %add_55 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_55]
#   %arg15_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %cat_7 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %sum_8 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=sum_8]
#   %sum_11 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=sum_11]
#   %bmm_10 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_10]
#   %pow_20 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_8, 0.5), kwargs = {})
#   %div_31 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %constant_pad_nd_8 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_38, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_9 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_38, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_30 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_8, %constant_pad_nd_9), kwargs = {})
#   %constant_pad_nd_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_59, [0, 0, 1, 0], 0.0), kwargs = {})
#   %add_49 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_30, %constant_pad_nd_10), kwargs = {})
#   %constant_pad_nd_11 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_59, [0, 0, 0, 1], 0.0), kwargs = {})
#   %add_50 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_49, %constant_pad_nd_11), kwargs = {})
#   %view_38 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_2 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_38, -1), kwargs = {})
#   %iota_10 : Tensor "i64[3][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_51 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_10, 1), kwargs = {})
#   %remainder_16 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_51, 3), kwargs = {})
#   %index_16 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_2, [None, None, %remainder_16]), kwargs = {})
#   %add_52 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_10, 2), kwargs = {})
#   %remainder_17 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_52, 3), kwargs = {})
#   %index_17 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_50, [None, None, %remainder_17]), kwargs = {})
#   %mul_60 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_16, %index_17), kwargs = {})
#   %add_53 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_10, 2), kwargs = {})
#   %remainder_18 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_53, 3), kwargs = {})
#   %index_18 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_2, [None, None, %remainder_18]), kwargs = {})
#   %add_54 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_10, 1), kwargs = {})
#   %remainder_19 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_54, 3), kwargs = {})
#   %index_19 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_50, [None, None, %remainder_19]), kwargs = {})
#   %mul_61 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_18, %index_19), kwargs = {})
#   %sub_31 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_60, %mul_61), kwargs = {})
#   %mul_62 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, 0.019700000000000002), kwargs = {})
#   %add_55 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_50, %mul_62), kwargs = {})
#   %mul_63 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %cat_7), kwargs = {})
#   %div_39 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_63, %div_31), kwargs = {})
#   %iota_11 : Tensor "i64[3][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_56 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_11, 1), kwargs = {})
#   %remainder_20 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_56, 3), kwargs = {})
#   %index_20 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_39, [None, None, %remainder_20]), kwargs = {})
#   %add_57 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_11, 2), kwargs = {})
#   %remainder_21 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_57, 3), kwargs = {})
#   %index_21 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_7, [None, None, %remainder_21]), kwargs = {})
#   %mul_66 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_20, %index_21), kwargs = {})
#   %add_58 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_11, 2), kwargs = {})
#   %remainder_22 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_58, 3), kwargs = {})
#   %index_22 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_39, [None, None, %remainder_22]), kwargs = {})
#   %add_59 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_11, 1), kwargs = {})
#   %remainder_23 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_59, 3), kwargs = {})
#   %index_23 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_7, [None, None, %remainder_23]), kwargs = {})
#   %mul_67 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_22, %index_23), kwargs = {})
#   %sub_33 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_66, %mul_67), kwargs = {})
#   %add_60 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %sub_33), kwargs = {})
#   %mul_65 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %div_40 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_11, %mul_65), kwargs = {})
#   %mul_68 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_39, %div_40), kwargs = {})
#   %div_41 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_68, %div_31), kwargs = {})
#   %add_61 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_60, %div_41), kwargs = {})
#   %view_41 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_3 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_41, -1), kwargs = {})
#   %div_33 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_3, %div_31), kwargs = {})
#   return %add_55,%add_61,%div_33
triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_29 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3612672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = (xindex % 45)
    x4 = xindex // 3
    x5 = xindex
    tmp22 = tl.load(in_ptr2 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp23 = tl.load(in_ptr3 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr2 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr3 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp32 = tl.load(in_ptr4 + (3*x2 + (((1 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp35 = tl.load(in_ptr6 + (x4), xmask, eviction_policy='evict_last')
    tmp40 = tl.load(in_ptr5 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr4 + (3*x2 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr4 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr5 + (x5), xmask)
    tmp52 = tl.load(in_ptr7 + (x4), xmask, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr8 + (x5), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 14, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 3*(x1) + 42*x2), tmp4 & xmask, other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.full([1], 0.0, tl.float64)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp6, tmp9, tmp10)
    tmp12 = tl.where(tmp4, tmp5, tmp11)
    tmp13 = (-1) + x1
    tmp14 = tmp13 >= tmp1
    tmp15 = tl.load(in_ptr0 + ((-3) + x3 + 42*x2), tmp14 & xmask, other=0.0)
    tmp16 = tmp12 - tmp15
    tmp17 = tl.load(in_ptr1 + ((-3) + x3 + 42*x2), tmp14 & xmask, other=0.0)
    tmp18 = tmp16 + tmp17
    tmp19 = tl.load(in_ptr1 + (x0 + 3*(x1) + 42*x2), tmp4 & xmask, other=0.0)
    tmp20 = tl.where(tmp4, tmp19, tmp11)
    tmp21 = tmp18 + tmp20
    tmp24 = tmp22 * tmp23
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 - tmp27
    tmp29 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp21 + tmp30
    tmp34 = tmp32 * tmp33
    tmp36 = libdevice.sqrt(tmp35)
    tmp37 = tl.full([1], 50.76142131979695, tl.float64)
    tmp38 = tmp36 * tmp37
    tmp39 = (tmp34 / tmp38)
    tmp41 = tmp39 * tmp40
    tmp43 = tmp42 * tmp40
    tmp44 = (tmp43 / tmp38)
    tmp45 = tmp44 * tmp33
    tmp46 = tmp41 - tmp45
    tmp47 = tmp31 + tmp46
    tmp50 = tmp48 * tmp49
    tmp51 = (tmp50 / tmp38)
    tmp53 = tmp36 * tmp29
    tmp54 = (tmp52 / tmp53)
    tmp55 = tmp51 * tmp54
    tmp56 = (tmp55 / tmp38)
    tmp57 = tmp47 + tmp56
    tmp59 = (tmp58 / tmp38)
    tl.store(in_out_ptr0 + (x5), tmp57, xmask)
    tl.store(out_ptr0 + (x3 + 48*x2), tmp59, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/aa/caafqhy7eptuwgdlnlglcchems5h7h5om7tivfpcc4najzopilai.py
# Topologically Sorted Source Nodes: [zeros_like_8, lengths_1, stretch_1, mul_59, mul_60, truediv_43, add_40, pow_4, omega_2, getitem_61, omega_3], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   add_40 => add_64
#   getitem_61 => slice_46
#   lengths_1 => pow_20
#   mul_59 => mul_71
#   mul_60 => mul_72
#   omega_2 => mul_73
#   omega_3 => cat_18
#   pow_4 => pow_24
#   stretch_1 => div_31
#   truediv_43 => div_43
#   zeros_like_8 => full_default_3
# Graph fragment:
#   %cat_7 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_7]
#   %add_61 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_61]
#   %sum_8 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=sum_8]
#   %arg15_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg19_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg19_1]
#   %full_default_3 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_20 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_8, 0.5), kwargs = {})
#   %div_31 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %mul_71 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_61, 8e-05), kwargs = {})
#   %mul_72 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_71, %div_31), kwargs = {})
#   %div_43 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_72, %arg15_1), kwargs = {})
#   %add_64 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_7, %div_43), kwargs = {})
#   %pow_24 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%arg19_1, %div_31), kwargs = {})
#   %mul_73 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_64, %pow_24), kwargs = {})
#   %slice_46 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_73, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_3, %slice_46], 1), kwargs = {})
#   return %cat_18
triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_30 = async_compile.triton('triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1523712}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_30(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.full([1], 0.0, tl.float64)
    tmp6 = tl.full(tmp5.shape, 0.0, tmp5.dtype)
    tmp7 = tl.where(tmp4, tmp5, tmp6)
    tmp8 = tmp0 >= tmp3
    tmp9 = tl.full([1], 15, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr0 + (3 + x0 + 3*((-1) + x1) + 45*x2), tmp8 & xmask, other=0.0)
    tmp12 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1) + 45*x2), tmp8 & xmask, other=0.0)
    tmp13 = tl.full([1], 8e-05, tl.float64)
    tmp14 = tmp12 * tmp13
    tmp15 = tl.load(in_ptr2 + (1 + 15*x2 + ((-1) + x1)), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = libdevice.sqrt(tmp15)
    tmp17 = tl.full([1], 50.76142131979695, tl.float64)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp14 * tmp18
    tmp20 = tl.load(in_ptr3 + (x0 + 3*x2), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = (tmp19 / tmp20)
    tmp22 = tmp11 + tmp21
    tmp23 = tl.load(in_ptr4 + (x0 + 3*x2), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = libdevice.pow(tmp23, tmp18)
    tmp25 = tmp22 * tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp8, tmp25, tmp26)
    tmp28 = tl.where(tmp4, tmp7, tmp27)
    tl.store(out_ptr0 + (x3), tmp28, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/m5/cm5nycojrooszzjxohrjgl7hb2ziub7rhesbzzp3vdsrxpwpqver.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_31, sub_30, mul_68, activation_2, mul_69, sub_46, sub_45, mul_102, activation_3, mul_103], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   mul => mul
#   mul_102 => mul_120
#   mul_103 => mul_121
#   mul_34 => mul_40
#   mul_68 => mul_80
#   mul_69 => mul_81
#   sub => sub
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_31 => sub_37
#   sub_45 => sub_54
#   sub_46 => sub_55
# Graph fragment:
#   %arg4_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg2_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg1_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sub : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %arg2_1), kwargs = {})
#   %mul : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub), kwargs = {})
#   %add : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %sub_18 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add), kwargs = {})
#   %mul_40 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_40), kwargs = {})
#   %sub_37 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_36 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_35), kwargs = {})
#   %mul_80 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_80), kwargs = {})
#   %mul_81 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %add_70), kwargs = {})
#   %sub_55 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_54 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_70), kwargs = {})
#   %mul_120 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_120), kwargs = {})
#   %mul_121 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_55, %add_105), kwargs = {})
#   return %mul_81,%mul_121
triton_poi_fused_add_mul_sub_31 = async_compile.triton('triton_poi_fused_add_mul_sub_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 16384, 'x': 589824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_31(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 12
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = yindex
    x1 = xindex
    tmp0 = tl.load(in_ptr0 + (y0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (y0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1, 1], 1.0, tl.float64)
    tmp2 = tmp0 - tmp1
    tmp6 = tmp5 - tmp3
    tmp7 = tmp4 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = tmp5 - tmp8
    tmp10 = tmp4 * tmp9
    tmp11 = tmp8 + tmp10
    tmp12 = tmp5 - tmp11
    tmp13 = tmp4 * tmp12
    tmp14 = tmp11 + tmp13
    tmp15 = tmp2 * tmp14
    tmp16 = tmp5 - tmp14
    tmp17 = tmp4 * tmp16
    tmp18 = tmp14 + tmp17
    tmp19 = tmp2 * tmp18
    tl.store(out_ptr0 + (x1 + 12*y0), tmp15, xmask)
    tl.store(out_ptr1 + (x1 + 12*y0), tmp19, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/2d/c2dkzjecwrefs6lvpzel5s3xqpxohzraob3f7m3jmehkjok2rrbg.py
# Topologically Sorted Source Nodes: [expand_4, position_2, expand_8, expand_6, getitem_62, getitem_63, mul_62, moved_3, position_3, getitem_74, getitem_75, mul_71, moved_4, position_4], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_4 => expand_24
#   expand_6 => expand_36
#   expand_8 => expand_43
#   getitem_62 => slice_47
#   getitem_63 => slice_48
#   getitem_74 => slice_56
#   getitem_75 => slice_57
#   moved_3 => add_65
#   moved_4 => add_72
#   mul_62 => mul_74
#   mul_71 => mul_83
#   position_2 => cat_14
#   position_3 => cat_20
#   position_4 => cat_25
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %add_37 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_37]
#   %cat_17 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_17]
#   %expand_24 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %cat_14 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_24, %add_37], 1), kwargs = {})
#   %expand_43 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %expand_36 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %slice_47 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_48 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_17, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_74 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_48, 4e-05), kwargs = {})
#   %add_65 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_47, %mul_74), kwargs = {})
#   %cat_20 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_36, %add_65], 1), kwargs = {})
#   %slice_56 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_20, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_57 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_17, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_83 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_57, 4e-05), kwargs = {})
#   %add_72 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_56, %mul_83), kwargs = {})
#   %cat_25 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_43, %add_72], 1), kwargs = {})
#   return %cat_25
triton_poi_fused_add_cat_expand_mul_slice_32 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1941528}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_32(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 3) % 16)
    x0 = (xindex % 3)
    x2 = xindex // 48
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = 1 + ((-1) + x1)
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp9 >= tmp12
    tmp17 = tl.full([1], 16, tl.int64)
    tmp18 = tmp9 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = 1 + ((-1) + x1)
    tmp21 = tl.full([1], 0, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tl.full([1], 1, tl.int64)
    tmp24 = tmp20 < tmp23
    tmp25 = tmp24 & tmp19
    tmp26 = tl.load(in_ptr0 + (x0), tmp25, eviction_policy='evict_last', other=0.0)
    tmp27 = tmp20 >= tmp23
    tmp28 = tl.full([1], 16, tl.int64)
    tmp29 = tmp20 < tmp28
    tmp30 = tmp27 & tmp19
    tmp31 = tl.load(in_ptr1 + (x0 + 3*((-1) + x1) + 45*x2), tmp30, other=0.0)
    tmp32 = tl.where(tmp24, tmp26, tmp31)
    tmp33 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp19, other=0.0)
    tmp34 = tl.full([1], 4e-05, tl.float64)
    tmp35 = tmp33 * tmp34
    tmp36 = tmp32 + tmp35
    tmp37 = tl.full(tmp36.shape, 0.0, tmp36.dtype)
    tmp38 = tl.where(tmp19, tmp36, tmp37)
    tmp39 = tl.where(tmp13, tmp15, tmp38)
    tmp40 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp6, other=0.0)
    tmp41 = tl.full([1], 4e-05, tl.float64)
    tmp42 = tmp40 * tmp41
    tmp43 = tmp39 + tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp6, tmp43, tmp44)
    tmp46 = tl.where(tmp4, tmp5, tmp45)
    tl.store(out_ptr0 + (x3), tmp46, None)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ul/cultopnien3773ub5yqgkpkczefhxnr3prn44et4xvggto7ewzn3.py
# Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, lengths_2, getitem_91, getitem_92, delta_v_2, mul_88, sum_14], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   delta_v_2 => sub_50
#   edges_2 => sub_40
#   getitem_82 => slice_60
#   getitem_83 => slice_61
#   getitem_91 => slice_66
#   getitem_92 => slice_67
#   lengths_2 => pow_33, pow_34, sum_14
#   mul_88 => mul_104
#   sum_14 => sum_17
# Graph fragment:
#   %cat_25 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_25]
#   %cat_17 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_17]
#   %slice_60 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_25, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_61 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_25, 1, 0, -1), kwargs = {})
#   %sub_40 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_60, %slice_61), kwargs = {})
#   %pow_33 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_40, 2), kwargs = {})
#   %sum_14 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_33, [-1], True), kwargs = {})
#   %pow_34 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_14, 0.5), kwargs = {})
#   %slice_66 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_17, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_67 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_17, 1, 0, -1), kwargs = {})
#   %sub_50 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_66, %slice_67), kwargs = {})
#   %mul_104 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %sub_50), kwargs = {})
#   %sum_17 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_104, [-1], True), kwargs = {})
#   return %pow_34,%sum_17
triton_poi_fused_linalg_vector_norm_mul_slice_sub_sum_33 = async_compile.triton('triton_poi_fused_linalg_vector_norm_mul_slice_sub_sum_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_linalg_vector_norm_mul_slice_sub_sum_33', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 491520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_linalg_vector_norm_mul_slice_sub_sum_33(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 15)
    x1 = xindex // 15
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (4 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (1 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (5 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr0 + (2 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr1 + (3 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr1 + (3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr1 + (4 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr1 + (1 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr1 + (5 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (2 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp3 = tmp2 * tmp2
    tmp6 = tmp4 - tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tmp3 + tmp7
    tmp11 = tmp9 - tmp10
    tmp12 = tmp11 * tmp11
    tmp13 = tmp8 + tmp12
    tmp14 = libdevice.sqrt(tmp13)
    tmp17 = tmp15 - tmp16
    tmp18 = tmp2 * tmp17
    tmp21 = tmp19 - tmp20
    tmp22 = tmp6 * tmp21
    tmp23 = tmp18 + tmp22
    tmp26 = tmp24 - tmp25
    tmp27 = tmp11 * tmp26
    tmp28 = tmp23 + tmp27
    tl.store(out_ptr0 + (x2), tmp14, xmask)
    tl.store(out_ptr1 + (x2), tmp28, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/5k/c5ky4wqq3phmitarbvs7kqojyobtkmpwcqqounjrpxur46fdhokk.py
# Topologically Sorted Source Nodes: [mul_82, neg_17, kappa_5, strain_4, strain_5, getitem_71, getitem_72, add_47, curvature_2, zero_6, getitem_73, kappa_4, sub_40, mul_84, stretch_2, getitem_89, getitem_90, add_55, joint_stretch_2, pow_5, couple_2], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.pow]
# Source node to ATen node mapping:
#   add_47 => add_71
#   add_55 => add_79
#   couple_2 => div_63
#   curvature_2 => mul_82
#   getitem_71 => slice_51, slice_52
#   getitem_72 => slice_53, slice_54
#   getitem_73 => slice_55, unsqueeze_72
#   getitem_89 => slice_64
#   getitem_90 => slice_65
#   joint_stretch_2 => mul_95
#   kappa_4 => cat_23
#   kappa_5 => div_62
#   mul_82 => mul_94
#   mul_84 => mul_96
#   neg_17 => neg_17
#   pow_5 => pow_37
#   strain_4 => view_53
#   strain_5 => clone_10, expand_38, unsqueeze_68, view_54
#   stretch_2 => div_56
#   sub_40 => sub_46
#   zero_6 => full_10
# Graph fragment:
#   %arg14_1 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=arg14_1]
#   %cat_27 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_27]
#   %where_12 : Tensor "f64[1024, 14, 1][14, 1, 14336]cuda:0" = PlaceHolder[target=where_12]
#   %mm_2 : Tensor "f64[3072, 3][3, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %pow_34 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=pow_34]
#   %mul_94 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_27, %where_12), kwargs = {})
#   %neg_17 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_94,), kwargs = {})
#   %div_62 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_17, 0.019700000000000002), kwargs = {})
#   %view_53 : Tensor "f64[1024, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1024, 3, 3]), kwargs = {})
#   %unsqueeze_68 : Tensor "f64[1024, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_53, 2), kwargs = {})
#   %expand_38 : Tensor "f64[1024, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_68, [1024, 3, 5, 3]), kwargs = {})
#   %clone_10 : Tensor "f64[1024, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_38,), kwargs = {memory_format: torch.contiguous_format})
#   %view_54 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_10, [1024, 15, 3]), kwargs = {})
#   %slice_51 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_54, 1, 0, -1), kwargs = {})
#   %slice_52 : Tensor "f64[1024, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_51, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_53 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_54, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_54 : Tensor "f64[1024, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_53, 2, 1, 9223372036854775807), kwargs = {})
#   %add_71 : Tensor "f64[1024, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_52, %slice_54), kwargs = {})
#   %mul_82 : Tensor "f64[1024, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_71, 0.5), kwargs = {})
#   %full_10 : Tensor "f64[1024, 15][15, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_55 : Tensor "f64[1024, 14][15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%full_10, 1, 0, -1), kwargs = {})
#   %unsqueeze_72 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_55, 2), kwargs = {})
#   %cat_23 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%mul_82, %unsqueeze_72], -1), kwargs = {})
#   %sub_46 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_62, %cat_23), kwargs = {})
#   %mul_96 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg14_1, %sub_46), kwargs = {})
#   %div_56 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_34, 0.019700000000000002), kwargs = {})
#   %slice_64 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_56, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_65 : Tensor "f64[1024, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_56, 1, 0, -1), kwargs = {})
#   %add_79 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_64, %slice_65), kwargs = {})
#   %mul_95 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_79, 0.5), kwargs = {})
#   %pow_37 : Tensor "f64[1024, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_95, 3), kwargs = {})
#   %div_63 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_96, %pow_37), kwargs = {})
#   return %div_63
triton_poi_fused__unsafe_view_add_cat_clone_div_expand_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_34 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_clone_div_expand_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_div_expand_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1523712}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_div_expand_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_34(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43008
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x4 = xindex // 3
    x0 = (xindex % 3)
    x1 = ((xindex // 3) % 14)
    x2 = xindex // 42
    tmp0 = tl.load(in_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr1 + (x3), xmask)
    tmp2 = tl.load(in_ptr2 + (x4), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr4 + (1 + x1 + 15*x2), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr4 + (x1 + 15*x2), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 * tmp2
    tmp4 = -tmp3
    tmp5 = tl.full([1], 50.76142131979695, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = x0
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tl.full([1], 2, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.load(in_ptr3 + (1 + 3*(x1 // 5) + 9*x2 + (x0)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tl.load(in_ptr3 + (1 + 3*((1 + x1) // 5) + 9*x2 + (x0)), tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], 0.5, tl.float64)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp11, tmp16, tmp17)
    tmp19 = tmp7 >= tmp10
    tmp20 = tl.full([1], 3, tl.int64)
    tmp21 = tmp7 < tmp20
    tmp22 = tl.full([1], 0.0, tl.float64)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp19, tmp22, tmp23)
    tmp25 = tl.where(tmp11, tmp18, tmp24)
    tmp26 = tmp6 - tmp25
    tmp27 = tmp0 * tmp26
    tmp29 = tmp28 * tmp5
    tmp31 = tmp30 * tmp5
    tmp32 = tmp29 + tmp31
    tmp33 = tl.full([1], 0.5, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 * tmp34
    tmp36 = tmp35 * tmp34
    tmp37 = (tmp27 / tmp36)
    tl.store(out_ptr0 + (x3), tmp37, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/jr/cjrp32io7qg3uq6d763gpiclwrpipdz3thlhipvdhelbnvfe73js.py
# Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, truediv_57], Original ATen: [aten.slice, aten.sub, aten.div]
# Source node to ATen node mapping:
#   edges_2 => sub_40
#   getitem_82 => slice_60
#   getitem_83 => slice_61
#   truediv_57 => div_57
# Graph fragment:
#   %cat_25 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_25]
#   %pow_34 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=pow_34]
#   %slice_60 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_25, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_61 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_25, 1, 0, -1), kwargs = {})
#   %sub_40 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_60, %slice_61), kwargs = {})
#   %div_57 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_40, %pow_34), kwargs = {})
#   return %div_57
triton_poi_fused_div_slice_sub_35 = async_compile.triton('triton_poi_fused_div_slice_sub_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_slice_sub_35', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1474560}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_slice_sub_35(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 45
    x3 = (xindex % 45)
    x4 = xindex // 3
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + x3 + 48*x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x3 + 48*x2), xmask)
    tmp3 = tl.load(in_ptr1 + (x4), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = (tmp2 / tmp3)
    tl.store(out_ptr0 + (x5), tmp4, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/fh/cfh6rcz4sblepuya6buv4yxkmqciwpo33y73epq4hfucywg7yr67.py
# Topologically Sorted Source Nodes: [strain_4, strain_5, zero_6, stretch_2, matmul_19, tangent_2, mul_77, sigma_5, sigma_4, axial_2, sub_36, stress_2], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
# Source node to ATen node mapping:
#   axial_2 => select_14
#   matmul_19 => view_64
#   mul_77 => mul_89
#   sigma_4 => cat_22, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   sigma_5 => sub_41
#   strain_4 => view_53
#   strain_5 => clone_10, expand_38, unsqueeze_68, view_54
#   stress_2 => mul_90
#   stretch_2 => div_56
#   sub_36 => sub_42
#   tangent_2 => squeeze_4
#   zero_6 => full_10
# Graph fragment:
#   %arg13_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %pow_34 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=pow_34]
#   %bmm_16 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_16]
#   %arg12_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %mm_2 : Tensor "f64[3072, 3][3, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %view_53 : Tensor "f64[1024, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1024, 3, 3]), kwargs = {})
#   %unsqueeze_68 : Tensor "f64[1024, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_53, 2), kwargs = {})
#   %expand_38 : Tensor "f64[1024, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_68, [1024, 3, 5, 3]), kwargs = {})
#   %clone_10 : Tensor "f64[1024, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_38,), kwargs = {memory_format: torch.contiguous_format})
#   %view_54 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_10, [1024, 15, 3]), kwargs = {})
#   %full_10 : Tensor "f64[1024, 15][15, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_56 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_34, 0.019700000000000002), kwargs = {})
#   %view_64 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_16, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_64, -1), kwargs = {})
#   %mul_89 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_56, %squeeze_4), kwargs = {})
#   %sub_41 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_89, %arg12_1), kwargs = {})
#   %unsqueeze_69 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_10, 2), kwargs = {})
#   %unsqueeze_70 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_10, 2), kwargs = {})
#   %select_14 : Tensor "f64[1024, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_54, 2, 0), kwargs = {})
#   %unsqueeze_71 : Tensor "f64[1024, 15, 1][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_14, 2), kwargs = {})
#   %cat_22 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_69, %unsqueeze_70, %unsqueeze_71], -1), kwargs = {})
#   %sub_42 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_41, %cat_22), kwargs = {})
#   %mul_90 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg13_1, %sub_42), kwargs = {})
#   return %mul_90
triton_poi_fused__unsafe_view_clone_div_expand_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_36 = async_compile.triton('triton_poi_fused__unsafe_view_clone_div_expand_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_div_expand_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1130520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_div_expand_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_36(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex // 3
    x4 = xindex
    x1 = ((xindex // 3) % 15)
    tmp0 = tl.load(in_ptr0 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x3), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x4), xmask)
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], 50.76142131979695, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp5 = tmp3 * tmp4
    tmp7 = tmp5 - tmp6
    tmp8 = x0
    tmp9 = tl.full([1], 0, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = tl.full([1], 1, tl.int64)
    tmp12 = tmp8 < tmp11
    tmp13 = tl.full([1], 0.0, tl.float64)
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp12, tmp13, tmp14)
    tmp16 = tmp8 >= tmp11
    tmp17 = tl.full([1], 2, tl.int64)
    tmp18 = tmp8 < tmp17
    tmp19 = tmp16 & tmp18
    tmp20 = tl.full([1], 0.0, tl.float64)
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp19, tmp20, tmp21)
    tmp23 = tmp8 >= tmp17
    tmp24 = tl.full([1], 3, tl.int64)
    tmp25 = tmp8 < tmp24
    tmp26 = tl.load(in_ptr4 + (3*(x1 // 5) + 9*x2), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.where(tmp19, tmp22, tmp26)
    tmp28 = tl.where(tmp12, tmp15, tmp27)
    tmp29 = tmp7 - tmp28
    tmp30 = tmp0 * tmp29
    tl.store(out_ptr0 + (x4), tmp30, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/t7/ct76hcufgjxf43oq6pinphs47w3q2yhsuzlkktqt43pl74orq4xr.py
# Topologically Sorted Source Nodes: [stretch_2, pad_14, pad_15, sub_41, pad_16, add_56, pad_17, torques_6, matmul_19, tangent_2, cross_7, mul_86, torques_7, mul_87, momentum_2, cross_8, add_59, mul_89, stretch_rate_2, mul_90, truediv_66, torques_8, matmul_20, squeeze_5, truediv_58], Original ATen: [aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
# Source node to ATen node mapping:
#   add_56 => add_84
#   add_59 => add_95
#   cross_7 => add_86, add_87, add_88, add_89, index_28, index_29, index_30, index_31, iota_17, mul_100, mul_101, remainder_28, remainder_29, remainder_30, remainder_31, sub_49
#   cross_8 => add_91, add_92, add_93, add_94, index_32, index_33, index_34, index_35, iota_18, mul_106, mul_107, remainder_32, remainder_33, remainder_34, remainder_35, sub_51
#   matmul_19 => view_64
#   matmul_20 => view_67
#   momentum_2 => div_64
#   mul_86 => mul_102
#   mul_87 => mul_103
#   mul_89 => mul_105
#   mul_90 => mul_108
#   pad_14 => constant_pad_nd_14
#   pad_15 => constant_pad_nd_15
#   pad_16 => constant_pad_nd_16
#   pad_17 => constant_pad_nd_17
#   squeeze_5 => squeeze_5
#   stretch_2 => div_56
#   stretch_rate_2 => div_65
#   sub_41 => sub_48
#   tangent_2 => squeeze_4
#   torques_6 => add_85
#   torques_7 => add_90
#   torques_8 => add_96
#   truediv_58 => div_58
#   truediv_66 => div_66
# Graph fragment:
#   %div_63 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_63]
#   %mul_99 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_99]
#   %bmm_16 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_16]
#   %mul_90 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_90]
#   %add_90 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_90]
#   %arg15_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %cat_18 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_18]
#   %pow_34 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=pow_34]
#   %sum_17 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=sum_17]
#   %bmm_17 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_17]
#   %div_56 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_34, 0.019700000000000002), kwargs = {})
#   %constant_pad_nd_14 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_63, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_15 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_63, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_48 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_14, %constant_pad_nd_15), kwargs = {})
#   %constant_pad_nd_16 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_99, [0, 0, 1, 0], 0.0), kwargs = {})
#   %add_84 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_48, %constant_pad_nd_16), kwargs = {})
#   %constant_pad_nd_17 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_99, [0, 0, 0, 1], 0.0), kwargs = {})
#   %add_85 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_84, %constant_pad_nd_17), kwargs = {})
#   %view_64 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_16, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_64, -1), kwargs = {})
#   %iota_17 : Tensor "i64[3][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_86 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_17, 1), kwargs = {})
#   %remainder_28 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_86, 3), kwargs = {})
#   %index_28 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_4, [None, None, %remainder_28]), kwargs = {})
#   %add_87 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_17, 2), kwargs = {})
#   %remainder_29 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_87, 3), kwargs = {})
#   %index_29 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_90, [None, None, %remainder_29]), kwargs = {})
#   %mul_100 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_28, %index_29), kwargs = {})
#   %add_88 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_17, 2), kwargs = {})
#   %remainder_30 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_88, 3), kwargs = {})
#   %index_30 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_4, [None, None, %remainder_30]), kwargs = {})
#   %add_89 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_17, 1), kwargs = {})
#   %remainder_31 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_89, 3), kwargs = {})
#   %index_31 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_90, [None, None, %remainder_31]), kwargs = {})
#   %mul_101 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_30, %index_31), kwargs = {})
#   %sub_49 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_100, %mul_101), kwargs = {})
#   %mul_102 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_49, 0.019700000000000002), kwargs = {})
#   %add_90 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_85, %mul_102), kwargs = {})
#   %mul_103 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %cat_18), kwargs = {})
#   %div_64 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_103, %div_56), kwargs = {})
#   %iota_18 : Tensor "i64[3][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_91 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_18, 1), kwargs = {})
#   %remainder_32 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_91, 3), kwargs = {})
#   %index_32 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_64, [None, None, %remainder_32]), kwargs = {})
#   %add_92 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_18, 2), kwargs = {})
#   %remainder_33 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_92, 3), kwargs = {})
#   %index_33 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_18, [None, None, %remainder_33]), kwargs = {})
#   %mul_106 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_32, %index_33), kwargs = {})
#   %add_93 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_18, 2), kwargs = {})
#   %remainder_34 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_93, 3), kwargs = {})
#   %index_34 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_64, [None, None, %remainder_34]), kwargs = {})
#   %add_94 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_18, 1), kwargs = {})
#   %remainder_35 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_94, 3), kwargs = {})
#   %index_35 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_18, [None, None, %remainder_35]), kwargs = {})
#   %mul_107 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_34, %index_35), kwargs = {})
#   %sub_51 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_106, %mul_107), kwargs = {})
#   %add_95 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_90, %sub_51), kwargs = {})
#   %mul_105 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_34, 0.019700000000000002), kwargs = {})
#   %div_65 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_17, %mul_105), kwargs = {})
#   %mul_108 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_64, %div_65), kwargs = {})
#   %div_66 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_108, %div_56), kwargs = {})
#   %add_96 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_95, %div_66), kwargs = {})
#   %view_67 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_17, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_67, -1), kwargs = {})
#   %div_58 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_5, %div_56), kwargs = {})
#   return %add_90,%add_96,%div_58
triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_squeeze_sub_view_37 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_squeeze_sub_view_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_squeeze_sub_view_37', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3612672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_squeeze_sub_view_37(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = (xindex % 45)
    x4 = xindex // 3
    x5 = xindex
    tmp22 = tl.load(in_ptr2 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp23 = tl.load(in_ptr3 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr2 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr3 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp32 = tl.load(in_ptr4 + (3*x2 + (((1 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp35 = tl.load(in_ptr6 + (x4), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr5 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr4 + (3*x2 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr4 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr5 + (x5), xmask)
    tmp51 = tl.load(in_ptr7 + (x4), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr8 + (x5), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 14, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 3*(x1) + 42*x2), tmp4 & xmask, other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.full([1], 0.0, tl.float64)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp6, tmp9, tmp10)
    tmp12 = tl.where(tmp4, tmp5, tmp11)
    tmp13 = (-1) + x1
    tmp14 = tmp13 >= tmp1
    tmp15 = tl.load(in_ptr0 + ((-3) + x3 + 42*x2), tmp14 & xmask, other=0.0)
    tmp16 = tmp12 - tmp15
    tmp17 = tl.load(in_ptr1 + ((-3) + x3 + 42*x2), tmp14 & xmask, other=0.0)
    tmp18 = tmp16 + tmp17
    tmp19 = tl.load(in_ptr1 + (x0 + 3*(x1) + 42*x2), tmp4 & xmask, other=0.0)
    tmp20 = tl.where(tmp4, tmp19, tmp11)
    tmp21 = tmp18 + tmp20
    tmp24 = tmp22 * tmp23
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 - tmp27
    tmp29 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp21 + tmp30
    tmp34 = tmp32 * tmp33
    tmp36 = tl.full([1], 50.76142131979695, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = (tmp34 / tmp37)
    tmp40 = tmp38 * tmp39
    tmp42 = tmp41 * tmp39
    tmp43 = (tmp42 / tmp37)
    tmp44 = tmp43 * tmp33
    tmp45 = tmp40 - tmp44
    tmp46 = tmp31 + tmp45
    tmp49 = tmp47 * tmp48
    tmp50 = (tmp49 / tmp37)
    tmp52 = tmp35 * tmp29
    tmp53 = (tmp51 / tmp52)
    tmp54 = tmp50 * tmp53
    tmp55 = (tmp54 / tmp37)
    tmp56 = tmp46 + tmp55
    tmp58 = (tmp57 / tmp37)
    tl.store(in_out_ptr0 + (x5), tmp56, xmask)
    tl.store(out_ptr0 + (x3 + 48*x2), tmp58, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/47/c47a4tbt4wpj2dwitcnpsez4ebplq4gp76e3bgutmca2ooqmvmrd.py
# Topologically Sorted Source Nodes: [expand_12, expand_10, getitem_97, getitem_98, mul_96, moved_5, position_5, getitem_109, getitem_110, mul_105, moved_6, position_6, getitem_117, getitem_118, edges_3], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat, aten.sub]
# Source node to ATen node mapping:
#   edges_3 => sub_58
#   expand_10 => expand_55
#   expand_12 => expand_62
#   getitem_109 => slice_81
#   getitem_110 => slice_82
#   getitem_117 => slice_85
#   getitem_118 => slice_86
#   getitem_97 => slice_72
#   getitem_98 => slice_73
#   moved_5 => add_100
#   moved_6 => add_107
#   mul_105 => mul_123
#   mul_96 => mul_114
#   position_5 => cat_31
#   position_6 => cat_36
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %cat_25 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_25]
#   %cat_28 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_28]
#   %expand_62 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %expand_55 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %slice_72 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_25, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_73 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_28, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_114 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_73, 4e-05), kwargs = {})
#   %add_100 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_72, %mul_114), kwargs = {})
#   %cat_31 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_55, %add_100], 1), kwargs = {})
#   %slice_81 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_31, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_82 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_28, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_123 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_82, 4e-05), kwargs = {})
#   %add_107 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_81, %mul_123), kwargs = {})
#   %cat_36 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_62, %add_107], 1), kwargs = {})
#   %slice_85 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_36, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_86 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_36, 1, 0, -1), kwargs = {})
#   %sub_58 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_85, %slice_86), kwargs = {})
#   return %sub_58
triton_poi_fused_add_cat_expand_mul_slice_sub_38 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_sub_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_sub_38', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2949144}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_sub_38(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = 1 + (x1)
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp9 >= tmp12
    tmp17 = tl.full([1], 16, tl.int64)
    tmp18 = tmp9 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr1 + (3 + x0 + 3*(x1) + 48*x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr2 + (3 + x0 + 3*(x1) + 48*x2), tmp19 & xmask, other=0.0)
    tmp22 = tl.full([1], 4e-05, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp19, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp15, tmp26)
    tmp28 = tl.load(in_ptr2 + (3 + x0 + 3*(x1) + 48*x2), tmp6 & xmask, other=0.0)
    tmp29 = tl.full([1], 4e-05, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp27 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tl.where(tmp4, tmp5, tmp33)
    tmp35 = x1
    tmp36 = tmp35 >= tmp1
    tmp37 = tmp35 < tmp3
    tmp38 = tl.load(in_ptr0 + (x0), tmp37 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = tmp35 >= tmp3
    tmp40 = tmp35 < tmp7
    tmp41 = 1 + ((-1) + x1)
    tmp42 = tl.full([1], 0, tl.int64)
    tmp43 = tmp41 >= tmp42
    tmp44 = tl.full([1], 1, tl.int64)
    tmp45 = tmp41 < tmp44
    tmp46 = tmp45 & tmp39
    tmp47 = tl.load(in_ptr0 + (x0), tmp46 & xmask, eviction_policy='evict_last', other=0.0)
    tmp48 = tmp41 >= tmp44
    tmp49 = tl.full([1], 16, tl.int64)
    tmp50 = tmp41 < tmp49
    tmp51 = tmp48 & tmp39
    tmp52 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp51 & xmask, other=0.0)
    tmp53 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp51 & xmask, other=0.0)
    tmp54 = tl.full([1], 4e-05, tl.float64)
    tmp55 = tmp53 * tmp54
    tmp56 = tmp52 + tmp55
    tmp57 = tl.full(tmp56.shape, 0.0, tmp56.dtype)
    tmp58 = tl.where(tmp51, tmp56, tmp57)
    tmp59 = tl.where(tmp45, tmp47, tmp58)
    tmp60 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp39 & xmask, other=0.0)
    tmp61 = tl.full([1], 4e-05, tl.float64)
    tmp62 = tmp60 * tmp61
    tmp63 = tmp59 + tmp62
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp39, tmp63, tmp64)
    tmp66 = tl.where(tmp37, tmp38, tmp65)
    tmp67 = tmp34 - tmp66
    tl.store(out_ptr0 + (x3), tmp67, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/bv/cbv23qdh2hapg54g7v3ozcafdxrbkhja25d5upb2yut7kufe7ors.py
# Topologically Sorted Source Nodes: [zeros_like_13, stretch_2, mul_93, mul_94, truediv_68, add_63, pow_6, omega_4, getitem_96, omega_5, lengths_3, stretch_3, truediv_82, mul_121, momentum_3], Original ATen: [aten.zeros_like, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat, aten.linalg_vector_norm]
# Source node to ATen node mapping:
#   add_63 => add_99
#   getitem_96 => slice_71
#   lengths_3 => pow_47, pow_48, sum_20
#   momentum_3 => div_89
#   mul_121 => mul_143
#   mul_93 => mul_111
#   mul_94 => mul_112
#   omega_4 => mul_113
#   omega_5 => cat_29
#   pow_6 => pow_38
#   stretch_2 => div_56
#   stretch_3 => div_81
#   truediv_68 => div_68
#   truediv_82 => div_82
#   zeros_like_13 => full_default_5
# Graph fragment:
#   %sub_58 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_58]
#   %cat_18 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_18]
#   %add_96 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_96]
#   %pow_34 : Tensor "f64[1024, 15, 1][15, 1, 15360]cuda:0" = PlaceHolder[target=pow_34]
#   %arg15_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg19_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg19_1]
#   %cat_29 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_29]
#   %full_default_5 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %div_56 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_34, 0.019700000000000002), kwargs = {})
#   %mul_111 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_96, 8e-05), kwargs = {})
#   %mul_112 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_111, %div_56), kwargs = {})
#   %div_68 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_112, %arg15_1), kwargs = {})
#   %add_99 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_18, %div_68), kwargs = {})
#   %pow_38 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%arg19_1, %div_56), kwargs = {})
#   %mul_113 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_99, %pow_38), kwargs = {})
#   %slice_71 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_113, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_29 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_5, %slice_71], 1), kwargs = {})
#   %pow_47 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_58, 2), kwargs = {})
#   %sum_20 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_47, [-1], True), kwargs = {})
#   %pow_48 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_20, 0.5), kwargs = {})
#   %div_81 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_48, 0.019700000000000002), kwargs = {})
#   %div_82 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_58, %pow_48), kwargs = {})
#   %mul_143 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %cat_29), kwargs = {})
#   %div_89 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_143, %div_81), kwargs = {})
#   return %div_82,%cat_29,%div_89
triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_39 = async_compile.triton('triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_39', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_39', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3366912}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_39(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x4 = xindex
    x1 = xindex // 3
    x2 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x3 = xindex // 45
    tmp0 = tl.load(in_ptr0 + (x4), xmask)
    tmp1 = tl.load(in_ptr0 + (3*x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr4 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp2 = tmp1 * tmp1
    tmp4 = tmp3 * tmp3
    tmp5 = tmp2 + tmp4
    tmp7 = tmp6 * tmp6
    tmp8 = tmp5 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = (tmp0 / tmp9)
    tmp11 = x2
    tmp12 = tl.full([1], 0, tl.int64)
    tmp13 = tmp11 >= tmp12
    tmp14 = tl.full([1], 1, tl.int64)
    tmp15 = tmp11 < tmp14
    tmp16 = tl.full([1], 0.0, tl.float64)
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp15, tmp16, tmp17)
    tmp19 = tmp11 >= tmp14
    tmp20 = tl.full([1], 15, tl.int64)
    tmp21 = tmp11 < tmp20
    tmp22 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, other=0.0)
    tmp23 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, other=0.0)
    tmp24 = tl.full([1], 8e-05, tl.float64)
    tmp25 = tmp23 * tmp24
    tmp26 = tl.load(in_ptr3 + (1 + 15*x3 + ((-1) + x2)), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.full([1], 50.76142131979695, tl.float64)
    tmp28 = tmp26 * tmp27
    tmp29 = tmp25 * tmp28
    tmp30 = tl.load(in_ptr4 + (x0 + 3*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = (tmp29 / tmp30)
    tmp32 = tmp22 + tmp31
    tmp33 = tl.load(in_ptr5 + (x0 + 3*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp34 = libdevice.pow(tmp33, tmp28)
    tmp35 = tmp32 * tmp34
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp19, tmp35, tmp36)
    tmp38 = tl.where(tmp15, tmp18, tmp37)
    tmp40 = tmp39 * tmp38
    tmp41 = tl.full([1], 50.76142131979695, tl.float64)
    tmp42 = tmp9 * tmp41
    tmp43 = (tmp40 / tmp42)
    tl.store(out_ptr0 + (x4), tmp10, xmask)
    tl.store(out_ptr1 + (x4), tmp38, xmask)
    tl.store(out_ptr2 + (x4), tmp43, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/4t/c4txaw2gecjsvevtqdhvb6zyurb24qntrpzub5sntcl3xwg54nbx.py
# Topologically Sorted Source Nodes: [strain_6, strain_7, zero_9, lengths_3, stretch_3, matmul_27, tangent_3, mul_111, sigma_7, sigma_6, axial_3, sub_51, stress_3], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
# Source node to ATen node mapping:
#   axial_3 => select_21
#   lengths_3 => pow_47, pow_48, sum_20
#   matmul_27 => view_90
#   mul_111 => mul_129
#   sigma_6 => cat_33, unsqueeze_103, unsqueeze_104, unsqueeze_105
#   sigma_7 => sub_59
#   strain_6 => view_79
#   strain_7 => clone_15, expand_57, unsqueeze_102, view_80
#   stress_3 => mul_130
#   stretch_3 => div_81
#   sub_51 => sub_60
#   tangent_3 => squeeze_6
#   zero_9 => full_15
# Graph fragment:
#   %sub_58 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_58]
#   %bmm_23 : Tensor "f64[15360, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_23]
#   %arg12_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %mm_3 : Tensor "f64[3072, 3][3, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %arg13_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %sub_60 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_60]
#   %view_79 : Tensor "f64[1024, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [1024, 3, 3]), kwargs = {})
#   %unsqueeze_102 : Tensor "f64[1024, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_79, 2), kwargs = {})
#   %expand_57 : Tensor "f64[1024, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_102, [1024, 3, 5, 3]), kwargs = {})
#   %clone_15 : Tensor "f64[1024, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_57,), kwargs = {memory_format: torch.contiguous_format})
#   %view_80 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_15, [1024, 15, 3]), kwargs = {})
#   %full_15 : Tensor "f64[1024, 15][15, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([1024, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_47 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_58, 2), kwargs = {})
#   %sum_20 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_47, [-1], True), kwargs = {})
#   %pow_48 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_20, 0.5), kwargs = {})
#   %div_81 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_48, 0.019700000000000002), kwargs = {})
#   %view_90 : Tensor "f64[1024, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_23, [1024, 15, 3, 1]), kwargs = {})
#   %squeeze_6 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_90, -1), kwargs = {})
#   %mul_129 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_81, %squeeze_6), kwargs = {})
#   %sub_59 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_129, %arg12_1), kwargs = {})
#   %unsqueeze_103 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_15, 2), kwargs = {})
#   %unsqueeze_104 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_15, 2), kwargs = {})
#   %select_21 : Tensor "f64[1024, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_80, 2, 0), kwargs = {})
#   %unsqueeze_105 : Tensor "f64[1024, 15, 1][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_21, 2), kwargs = {})
#   %cat_33 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_103, %unsqueeze_104, %unsqueeze_105], -1), kwargs = {})
#   %sub_60 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_59, %cat_33), kwargs = {})
#   %mul_130 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg13_1, %sub_60), kwargs = {})
#   return %sub_60,%mul_130
triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40 = async_compile.triton('triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1867800}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex // 3
    x4 = xindex
    x0 = (xindex % 3)
    x1 = ((xindex // 3) % 15)
    x2 = xindex // 45
    tmp0 = tl.load(in_ptr0 + (3*x3), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr0 + (1 + 3*x3), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (2 + 3*x3), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (x4), xmask)
    tmp13 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr4 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp3 = tmp2 * tmp2
    tmp4 = tmp1 + tmp3
    tmp6 = tmp5 * tmp5
    tmp7 = tmp4 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 50.76142131979695, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 - tmp13
    tmp15 = x0
    tmp16 = tl.full([1], 0, tl.int64)
    tmp17 = tmp15 >= tmp16
    tmp18 = tl.full([1], 1, tl.int64)
    tmp19 = tmp15 < tmp18
    tmp20 = tl.full([1], 0.0, tl.float64)
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp19, tmp20, tmp21)
    tmp23 = tmp15 >= tmp18
    tmp24 = tl.full([1], 2, tl.int64)
    tmp25 = tmp15 < tmp24
    tmp26 = tmp23 & tmp25
    tmp27 = tl.full([1], 0.0, tl.float64)
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp26, tmp27, tmp28)
    tmp30 = tmp15 >= tmp24
    tmp31 = tl.full([1], 3, tl.int64)
    tmp32 = tmp15 < tmp31
    tmp33 = tl.load(in_ptr3 + (3*(x1 // 5) + 9*x2), tmp30 & xmask, eviction_policy='evict_last', other=0.0)
    tmp34 = tl.where(tmp26, tmp29, tmp33)
    tmp35 = tl.where(tmp19, tmp22, tmp34)
    tmp36 = tmp14 - tmp35
    tmp38 = tmp37 * tmp36
    tl.store(out_ptr0 + (x4), tmp36, xmask)
    tl.store(out_ptr1 + (x4), tmp38, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/yq/cyqhbdxj7zhlw6q622jzyzuhl6nfqphfodxzrth5flwc76kd4qsv.py
# Topologically Sorted Source Nodes: [expand_12, expand_10, getitem_97, getitem_98, mul_96, moved_5, position_5, getitem_109, getitem_110, mul_105, moved_6, position_6, getitem_132, getitem_133, mul_130, moved_7], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   expand_10 => expand_55
#   expand_12 => expand_62
#   getitem_109 => slice_81
#   getitem_110 => slice_82
#   getitem_132 => slice_97
#   getitem_133 => slice_98
#   getitem_97 => slice_72
#   getitem_98 => slice_73
#   moved_5 => add_100
#   moved_6 => add_107
#   moved_7 => add_135
#   mul_105 => mul_123
#   mul_130 => mul_154
#   mul_96 => mul_114
#   position_5 => cat_31
#   position_6 => cat_36
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %cat_25 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_25]
#   %cat_28 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_28]
#   %cat_39 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_39]
#   %expand_62 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %expand_55 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %slice_72 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_25, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_73 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_28, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_114 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_73, 4e-05), kwargs = {})
#   %add_100 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_72, %mul_114), kwargs = {})
#   %cat_31 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_55, %add_100], 1), kwargs = {})
#   %slice_81 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_31, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_82 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_28, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_123 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_82, 4e-05), kwargs = {})
#   %add_107 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_81, %mul_123), kwargs = {})
#   %cat_36 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_62, %add_107], 1), kwargs = {})
#   %slice_97 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_36, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_98 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_39, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_154 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_98, 4e-05), kwargs = {})
#   %add_135 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_97, %mul_154), kwargs = {})
#   return %add_135
triton_poi_fused_add_cat_expand_mul_slice_41 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_41', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1843224}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_41(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = (xindex % 45)
    x4 = xindex
    tmp35 = tl.load(in_ptr3 + (3 + x3 + 48*x2), xmask)
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = 1 + (x1)
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp9 >= tmp12
    tmp17 = tl.full([1], 16, tl.int64)
    tmp18 = tmp9 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr1 + (3 + x0 + 3*(x1) + 48*x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr2 + (3 + x0 + 3*(x1) + 48*x2), tmp19 & xmask, other=0.0)
    tmp22 = tl.full([1], 4e-05, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp19, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp15, tmp26)
    tmp28 = tl.load(in_ptr2 + (3 + x0 + 3*(x1) + 48*x2), tmp6 & xmask, other=0.0)
    tmp29 = tl.full([1], 4e-05, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp27 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tl.where(tmp4, tmp5, tmp33)
    tmp36 = tl.full([1], 4e-05, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tmp34 + tmp37
    tl.store(out_ptr0 + (x4), tmp38, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/gd/cgdsveqaeyw2wfygdoihnwarwma7ntepy6zun75b5afaiymn4xxb.py
# Topologically Sorted Source Nodes: [expand_16, expand_14, position_7, getitem_144, getitem_145, mul_139, moved_8, position_8, getitem_152, getitem_153, edges_4], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add, aten.sub]
# Source node to ATen node mapping:
#   edges_4 => sub_76
#   expand_14 => expand_74
#   expand_16 => expand_81
#   getitem_144 => slice_106
#   getitem_145 => slice_107
#   getitem_152 => slice_110
#   getitem_153 => slice_111
#   moved_8 => add_142
#   mul_139 => mul_163
#   position_7 => cat_42
#   position_8 => cat_47
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %add_135 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_135]
#   %cat_39 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_39]
#   %expand_81 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %expand_74 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %cat_42 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_74, %add_135], 1), kwargs = {})
#   %slice_106 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_42, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_107 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_39, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_163 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_107, 4e-05), kwargs = {})
#   %add_142 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_106, %mul_163), kwargs = {})
#   %cat_47 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_81, %add_142], 1), kwargs = {})
#   %slice_110 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_47, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_111 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_47, 1, 0, -1), kwargs = {})
#   %sub_76 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_110, %slice_111), kwargs = {})
#   return %sub_76
triton_poi_fused_add_cat_expand_mul_slice_sub_42 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_sub_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_sub_42', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2211864}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_sub_42(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = xindex
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = 1 + (x1)
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp9 >= tmp12
    tmp17 = tl.full([1], 16, tl.int64)
    tmp18 = tmp9 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = tl.load(in_ptr1 + (x0 + 3*(x1) + 45*x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.where(tmp13, tmp15, tmp20)
    tmp22 = tl.load(in_ptr2 + (3 + x0 + 3*(x1) + 48*x2), tmp6 & xmask, other=0.0)
    tmp23 = tl.full([1], 4e-05, tl.float64)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 + tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp6, tmp25, tmp26)
    tmp28 = tl.where(tmp4, tmp5, tmp27)
    tmp29 = x1
    tmp30 = tmp29 >= tmp1
    tmp31 = tmp29 < tmp3
    tmp32 = tl.load(in_ptr0 + (x0), tmp31 & xmask, eviction_policy='evict_last', other=0.0)
    tmp33 = tmp29 >= tmp3
    tmp34 = tmp29 < tmp7
    tmp35 = 1 + ((-1) + x1)
    tmp36 = tl.full([1], 0, tl.int64)
    tmp37 = tmp35 >= tmp36
    tmp38 = tl.full([1], 1, tl.int64)
    tmp39 = tmp35 < tmp38
    tmp40 = tmp39 & tmp33
    tmp41 = tl.load(in_ptr0 + (x0), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tmp35 >= tmp38
    tmp43 = tl.full([1], 16, tl.int64)
    tmp44 = tmp35 < tmp43
    tmp45 = tmp42 & tmp33
    tmp46 = tl.load(in_ptr1 + (x0 + 3*((-1) + x1) + 45*x2), tmp45 & xmask, other=0.0)
    tmp47 = tl.where(tmp39, tmp41, tmp46)
    tmp48 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp33 & xmask, other=0.0)
    tmp49 = tl.full([1], 4e-05, tl.float64)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp47 + tmp50
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp33, tmp51, tmp52)
    tmp54 = tl.where(tmp31, tmp32, tmp53)
    tmp55 = tmp28 - tmp54
    tl.store(out_ptr0 + (x3), tmp55, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/sp/cspigdidmrh45totsa2egxivztlclik3y7szqi52j42dyuzi6ym5.py
# Topologically Sorted Source Nodes: [zeros_like_18, lengths_3, stretch_3, mul_127, mul_128, truediv_93, add_86, pow_8, omega_6, getitem_131, omega_7, lengths_4, stretch_4, truediv_107, mul_155, momentum_4], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   add_86 => add_134
#   getitem_131 => slice_96
#   lengths_3 => pow_47, pow_48, sum_20
#   lengths_4 => pow_61, pow_62, sum_26
#   momentum_4 => div_114
#   mul_127 => mul_151
#   mul_128 => mul_152
#   mul_155 => mul_183
#   omega_6 => mul_153
#   omega_7 => cat_40
#   pow_8 => pow_52
#   stretch_3 => div_81
#   stretch_4 => div_106
#   truediv_107 => div_107
#   truediv_93 => div_93
#   zeros_like_18 => full_default_7
# Graph fragment:
#   %sub_76 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_76]
#   %cat_29 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_29]
#   %add_131 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_131]
#   %sub_58 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_58]
#   %arg15_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg19_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg19_1]
#   %cat_40 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_40]
#   %full_default_7 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_47 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_58, 2), kwargs = {})
#   %sum_20 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_47, [-1], True), kwargs = {})
#   %pow_48 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_20, 0.5), kwargs = {})
#   %div_81 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_48, 0.019700000000000002), kwargs = {})
#   %mul_151 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_131, 8e-05), kwargs = {})
#   %mul_152 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_151, %div_81), kwargs = {})
#   %div_93 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_152, %arg15_1), kwargs = {})
#   %add_134 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_29, %div_93), kwargs = {})
#   %pow_52 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%arg19_1, %div_81), kwargs = {})
#   %mul_153 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_134, %pow_52), kwargs = {})
#   %slice_96 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_153, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_40 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_7, %slice_96], 1), kwargs = {})
#   %pow_61 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_76, 2), kwargs = {})
#   %sum_26 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_61, [-1], True), kwargs = {})
#   %pow_62 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_26, 0.5), kwargs = {})
#   %div_106 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_62, 0.019700000000000002), kwargs = {})
#   %div_107 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_76, %pow_62), kwargs = {})
#   %mul_183 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %cat_40), kwargs = {})
#   %div_114 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_183, %div_106), kwargs = {})
#   return %div_107,%cat_40,%div_114
triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43 = async_compile.triton('triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3366912}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x4 = xindex
    x1 = xindex // 3
    x2 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x3 = xindex // 45
    tmp0 = tl.load(in_ptr0 + (x4), xmask)
    tmp1 = tl.load(in_ptr0 + (3*x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr4 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp2 = tmp1 * tmp1
    tmp4 = tmp3 * tmp3
    tmp5 = tmp2 + tmp4
    tmp7 = tmp6 * tmp6
    tmp8 = tmp5 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = (tmp0 / tmp9)
    tmp11 = x2
    tmp12 = tl.full([1], 0, tl.int64)
    tmp13 = tmp11 >= tmp12
    tmp14 = tl.full([1], 1, tl.int64)
    tmp15 = tmp11 < tmp14
    tmp16 = tl.full([1], 0.0, tl.float64)
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp15, tmp16, tmp17)
    tmp19 = tmp11 >= tmp14
    tmp20 = tl.full([1], 15, tl.int64)
    tmp21 = tmp11 < tmp20
    tmp22 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, other=0.0)
    tmp23 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, other=0.0)
    tmp24 = tl.full([1], 8e-05, tl.float64)
    tmp25 = tmp23 * tmp24
    tmp26 = tl.load(in_ptr3 + (3 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tmp26 * tmp26
    tmp28 = tl.load(in_ptr3 + (4 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp28 * tmp28
    tmp30 = tmp27 + tmp29
    tmp31 = tl.load(in_ptr3 + (5 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp32 = tmp31 * tmp31
    tmp33 = tmp30 + tmp32
    tmp34 = libdevice.sqrt(tmp33)
    tmp35 = tl.full([1], 50.76142131979695, tl.float64)
    tmp36 = tmp34 * tmp35
    tmp37 = tmp25 * tmp36
    tmp38 = tl.load(in_ptr4 + (x0 + 3*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = (tmp37 / tmp38)
    tmp40 = tmp22 + tmp39
    tmp41 = tl.load(in_ptr5 + (x0 + 3*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = libdevice.pow(tmp41, tmp36)
    tmp43 = tmp40 * tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp19, tmp43, tmp44)
    tmp46 = tl.where(tmp15, tmp18, tmp45)
    tmp48 = tmp47 * tmp46
    tmp49 = tl.full([1], 50.76142131979695, tl.float64)
    tmp50 = tmp9 * tmp49
    tmp51 = (tmp48 / tmp50)
    tl.store(out_ptr0 + (x4), tmp10, xmask)
    tl.store(out_ptr1 + (x4), tmp46, xmask)
    tl.store(out_ptr2 + (x4), tmp51, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/w5/cw52zmilvygck2pknjfjda44gqs44j4onpjw56jcecortjzmer7q.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_61, sub_60, mul_136, activation_4, mul_137, sub_76, sub_75, mul_170, activation_5, mul_171], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   activation_4 => add_140
#   activation_5 => add_175
#   mul => mul
#   mul_102 => mul_120
#   mul_136 => mul_160
#   mul_137 => mul_161
#   mul_170 => mul_200
#   mul_171 => mul_201
#   mul_34 => mul_40
#   mul_68 => mul_80
#   sub => sub
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_61 => sub_73
#   sub_75 => sub_90
#   sub_76 => sub_91
# Graph fragment:
#   %arg4_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg2_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg1_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sub : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %arg2_1), kwargs = {})
#   %mul : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub), kwargs = {})
#   %add : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %sub_18 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add), kwargs = {})
#   %mul_40 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_40), kwargs = {})
#   %sub_36 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_35), kwargs = {})
#   %mul_80 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_80), kwargs = {})
#   %sub_54 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_70), kwargs = {})
#   %mul_120 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_120), kwargs = {})
#   %sub_73 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_72 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_105), kwargs = {})
#   %mul_160 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_160), kwargs = {})
#   %mul_161 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_73, %add_140), kwargs = {})
#   %sub_91 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_90 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_140), kwargs = {})
#   %mul_200 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_200), kwargs = {})
#   %mul_201 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_91, %add_175), kwargs = {})
#   return %mul_161,%mul_201
triton_poi_fused_add_mul_sub_44 = async_compile.triton('triton_poi_fused_add_mul_sub_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_44', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 16384, 'x': 589824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_44(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 12
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = yindex
    x1 = xindex
    tmp0 = tl.load(in_ptr0 + (y0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (y0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1, 1], 1.0, tl.float64)
    tmp2 = tmp0 - tmp1
    tmp6 = tmp5 - tmp3
    tmp7 = tmp4 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = tmp5 - tmp8
    tmp10 = tmp4 * tmp9
    tmp11 = tmp8 + tmp10
    tmp12 = tmp5 - tmp11
    tmp13 = tmp4 * tmp12
    tmp14 = tmp11 + tmp13
    tmp15 = tmp5 - tmp14
    tmp16 = tmp4 * tmp15
    tmp17 = tmp14 + tmp16
    tmp18 = tmp5 - tmp17
    tmp19 = tmp4 * tmp18
    tmp20 = tmp17 + tmp19
    tmp21 = tmp2 * tmp20
    tmp22 = tmp5 - tmp20
    tmp23 = tmp4 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = tmp2 * tmp24
    tl.store(out_ptr0 + (x1 + 12*y0), tmp21, xmask)
    tl.store(out_ptr1 + (x1 + 12*y0), tmp25, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/57/c57tptqocby323rl4bjaaldu3dxnvqeybvasiuvmh57bxfra4goq.py
# Topologically Sorted Source Nodes: [expand_16, expand_14, position_7, getitem_144, getitem_145, mul_139, moved_8, position_8, expand_18, getitem_167, getitem_168, mul_164, moved_9, position_9], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_14 => expand_74
#   expand_16 => expand_81
#   expand_18 => expand_93
#   getitem_144 => slice_106
#   getitem_145 => slice_107
#   getitem_167 => slice_122
#   getitem_168 => slice_123
#   moved_8 => add_142
#   moved_9 => add_170
#   mul_139 => mul_163
#   mul_164 => mul_194
#   position_7 => cat_42
#   position_8 => cat_47
#   position_9 => cat_53
# Graph fragment:
#   %arg10_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %add_135 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_135]
#   %cat_39 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_39]
#   %cat_50 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_50]
#   %expand_81 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %expand_74 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %cat_42 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_74, %add_135], 1), kwargs = {})
#   %slice_106 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_42, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_107 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_39, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_163 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_107, 4e-05), kwargs = {})
#   %add_142 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_106, %mul_163), kwargs = {})
#   %cat_47 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_81, %add_142], 1), kwargs = {})
#   %expand_93 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3]), kwargs = {})
#   %slice_122 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_47, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_123 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_50, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_194 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_123, 4e-05), kwargs = {})
#   %add_170 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_122, %mul_194), kwargs = {})
#   %cat_53 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_93, %add_170], 1), kwargs = {})
#   return %cat_53
triton_poi_fused_add_cat_expand_mul_slice_45 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_45', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_45', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1941528}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_45(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 3) % 16)
    x0 = (xindex % 3)
    x2 = xindex // 48
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = 1 + ((-1) + x1)
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0), tmp14, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp9 >= tmp12
    tmp17 = tl.full([1], 16, tl.int64)
    tmp18 = tmp9 < tmp17
    tmp19 = tmp16 & tmp6
    tmp20 = 1 + ((-1) + x1)
    tmp21 = tl.full([1], 0, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tl.full([1], 1, tl.int64)
    tmp24 = tmp20 < tmp23
    tmp25 = tmp24 & tmp19
    tmp26 = tl.load(in_ptr0 + (x0), tmp25, eviction_policy='evict_last', other=0.0)
    tmp27 = tmp20 >= tmp23
    tmp28 = tl.full([1], 16, tl.int64)
    tmp29 = tmp20 < tmp28
    tmp30 = tmp27 & tmp19
    tmp31 = tl.load(in_ptr1 + (x0 + 3*((-1) + x1) + 45*x2), tmp30, other=0.0)
    tmp32 = tl.where(tmp24, tmp26, tmp31)
    tmp33 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp19, other=0.0)
    tmp34 = tl.full([1], 4e-05, tl.float64)
    tmp35 = tmp33 * tmp34
    tmp36 = tmp32 + tmp35
    tmp37 = tl.full(tmp36.shape, 0.0, tmp36.dtype)
    tmp38 = tl.where(tmp19, tmp36, tmp37)
    tmp39 = tl.where(tmp13, tmp15, tmp38)
    tmp40 = tl.load(in_ptr3 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp6, other=0.0)
    tmp41 = tl.full([1], 4e-05, tl.float64)
    tmp42 = tmp40 * tmp41
    tmp43 = tmp39 + tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp6, tmp43, tmp44)
    tmp46 = tl.where(tmp4, tmp5, tmp45)
    tl.store(out_ptr0 + (x3), tmp46, None)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/bn/cbnt2fabgcbdhy6tgtg5qjansn6xwj6xes5xvllbrhaepdgkhpe5.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_91, sub_90, mul_204, activation_6, mul_205], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   activation_4 => add_140
#   activation_5 => add_175
#   activation_6 => add_210
#   mul => mul
#   mul_102 => mul_120
#   mul_136 => mul_160
#   mul_170 => mul_200
#   mul_204 => mul_240
#   mul_205 => mul_241
#   mul_34 => mul_40
#   mul_68 => mul_80
#   sub => sub
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_75 => sub_90
#   sub_90 => sub_108
#   sub_91 => sub_109
# Graph fragment:
#   %arg4_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg2_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg1_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sub : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %arg2_1), kwargs = {})
#   %mul : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub), kwargs = {})
#   %add : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %sub_18 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add), kwargs = {})
#   %mul_40 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_40), kwargs = {})
#   %sub_36 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_35), kwargs = {})
#   %mul_80 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_80), kwargs = {})
#   %sub_54 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_70), kwargs = {})
#   %mul_120 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_120), kwargs = {})
#   %sub_72 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_105), kwargs = {})
#   %mul_160 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_160), kwargs = {})
#   %sub_90 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_140), kwargs = {})
#   %mul_200 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_200), kwargs = {})
#   %sub_109 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_108 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_175), kwargs = {})
#   %mul_240 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_108), kwargs = {})
#   %add_210 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_175, %mul_240), kwargs = {})
#   %mul_241 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_109, %add_210), kwargs = {})
#   return %mul_241
triton_poi_fused_add_mul_sub_46 = async_compile.triton('triton_poi_fused_add_mul_sub_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_46', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 16384, 'x': 393216}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_46(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 12
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = yindex
    x1 = xindex
    tmp0 = tl.load(in_ptr0 + (y0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (y0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1, 1], 1.0, tl.float64)
    tmp2 = tmp0 - tmp1
    tmp6 = tmp5 - tmp3
    tmp7 = tmp4 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = tmp5 - tmp8
    tmp10 = tmp4 * tmp9
    tmp11 = tmp8 + tmp10
    tmp12 = tmp5 - tmp11
    tmp13 = tmp4 * tmp12
    tmp14 = tmp11 + tmp13
    tmp15 = tmp5 - tmp14
    tmp16 = tmp4 * tmp15
    tmp17 = tmp14 + tmp16
    tmp18 = tmp5 - tmp17
    tmp19 = tmp4 * tmp18
    tmp20 = tmp17 + tmp19
    tmp21 = tmp5 - tmp20
    tmp22 = tmp4 * tmp21
    tmp23 = tmp20 + tmp22
    tmp24 = tmp5 - tmp23
    tmp25 = tmp4 * tmp24
    tmp26 = tmp23 + tmp25
    tmp27 = tmp2 * tmp26
    tl.store(out_ptr0 + (x1 + 12*y0), tmp27, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/5l/c5lrl2k5l3e6yszhwnyfnwh7jr3r2oc4eaz3opk34z62htgpxoh4.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_106, sub_105, mul_238, activation_7, mul_239, sub_121, sub_120, mul_272, activation_8, mul_273], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   activation_4 => add_140
#   activation_5 => add_175
#   activation_6 => add_210
#   activation_7 => add_245
#   activation_8 => add_280
#   mul => mul
#   mul_102 => mul_120
#   mul_136 => mul_160
#   mul_170 => mul_200
#   mul_204 => mul_240
#   mul_238 => mul_280
#   mul_239 => mul_281
#   mul_272 => mul_320
#   mul_273 => mul_321
#   mul_34 => mul_40
#   mul_68 => mul_80
#   sub => sub
#   sub_105 => sub_126
#   sub_106 => sub_127
#   sub_120 => sub_144
#   sub_121 => sub_145
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_75 => sub_90
#   sub_90 => sub_108
# Graph fragment:
#   %arg4_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg2_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg1_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %sub : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %arg2_1), kwargs = {})
#   %mul : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub), kwargs = {})
#   %add : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %sub_18 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add), kwargs = {})
#   %mul_40 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_40), kwargs = {})
#   %sub_36 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_35), kwargs = {})
#   %mul_80 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_80), kwargs = {})
#   %sub_54 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_70), kwargs = {})
#   %mul_120 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_120), kwargs = {})
#   %sub_72 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_105), kwargs = {})
#   %mul_160 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_160), kwargs = {})
#   %sub_90 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_140), kwargs = {})
#   %mul_200 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_200), kwargs = {})
#   %sub_108 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_175), kwargs = {})
#   %mul_240 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_108), kwargs = {})
#   %add_210 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_175, %mul_240), kwargs = {})
#   %sub_127 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_126 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_210), kwargs = {})
#   %mul_280 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_126), kwargs = {})
#   %add_245 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_210, %mul_280), kwargs = {})
#   %mul_281 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_127, %add_245), kwargs = {})
#   %sub_145 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_144 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_245), kwargs = {})
#   %mul_320 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_144), kwargs = {})
#   %add_280 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_245, %mul_320), kwargs = {})
#   %mul_321 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_145, %add_280), kwargs = {})
#   return %mul_281,%mul_321
triton_poi_fused_add_mul_sub_47 = async_compile.triton('triton_poi_fused_add_mul_sub_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 16384, 'x': 589824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_47(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 12
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = yindex
    x1 = xindex
    tmp0 = tl.load(in_ptr0 + (y0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (y0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1, 1], 1.0, tl.float64)
    tmp2 = tmp0 - tmp1
    tmp6 = tmp5 - tmp3
    tmp7 = tmp4 * tmp6
    tmp8 = tmp3 + tmp7
    tmp9 = tmp5 - tmp8
    tmp10 = tmp4 * tmp9
    tmp11 = tmp8 + tmp10
    tmp12 = tmp5 - tmp11
    tmp13 = tmp4 * tmp12
    tmp14 = tmp11 + tmp13
    tmp15 = tmp5 - tmp14
    tmp16 = tmp4 * tmp15
    tmp17 = tmp14 + tmp16
    tmp18 = tmp5 - tmp17
    tmp19 = tmp4 * tmp18
    tmp20 = tmp17 + tmp19
    tmp21 = tmp5 - tmp20
    tmp22 = tmp4 * tmp21
    tmp23 = tmp20 + tmp22
    tmp24 = tmp5 - tmp23
    tmp25 = tmp4 * tmp24
    tmp26 = tmp23 + tmp25
    tmp27 = tmp5 - tmp26
    tmp28 = tmp4 * tmp27
    tmp29 = tmp26 + tmp28
    tmp30 = tmp2 * tmp29
    tmp31 = tmp5 - tmp29
    tmp32 = tmp4 * tmp31
    tmp33 = tmp29 + tmp32
    tmp34 = tmp2 * tmp33
    tl.store(out_ptr0 + (x1 + 12*y0), tmp30, xmask)
    tl.store(out_ptr1 + (x1 + 12*y0), tmp34, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/x5/cx5bzi37z3enkadzpfhstsmta477bu66lvivpphbhypsnvymwgck.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, sub_120, mul_272, activation_8, sub_136, sub_135, mul_306, activation_9, mul_307], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   activation_4 => add_140
#   activation_5 => add_175
#   activation_6 => add_210
#   activation_7 => add_245
#   activation_8 => add_280
#   activation_9 => add_315
#   mul => mul
#   mul_102 => mul_120
#   mul_136 => mul_160
#   mul_170 => mul_200
#   mul_204 => mul_240
#   mul_238 => mul_280
#   mul_272 => mul_320
#   mul_306 => mul_360
#   mul_307 => mul_361
#   mul_34 => mul_40
#   mul_68 => mul_80
#   sub => sub
#   sub_105 => sub_126
#   sub_120 => sub_144
#   sub_135 => sub_162
#   sub_136 => sub_163
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_75 => sub_90
#   sub_90 => sub_108
# Graph fragment:
#   %arg1_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %sub_162 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=sub_162]
#   %arg4_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %add_315 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=add_315]
#   %sub : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %arg2_1), kwargs = {})
#   %mul : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub), kwargs = {})
#   %add : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg2_1, %mul), kwargs = {})
#   %sub_18 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add), kwargs = {})
#   %mul_40 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_40), kwargs = {})
#   %sub_36 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_35), kwargs = {})
#   %mul_80 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_80), kwargs = {})
#   %sub_54 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_70), kwargs = {})
#   %mul_120 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_120), kwargs = {})
#   %sub_72 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_105), kwargs = {})
#   %mul_160 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_160), kwargs = {})
#   %sub_90 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_140), kwargs = {})
#   %mul_200 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_200), kwargs = {})
#   %sub_108 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_175), kwargs = {})
#   %mul_240 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_108), kwargs = {})
#   %add_210 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_175, %mul_240), kwargs = {})
#   %sub_126 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_210), kwargs = {})
#   %mul_280 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_126), kwargs = {})
#   %add_245 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_210, %mul_280), kwargs = {})
#   %sub_144 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_245), kwargs = {})
#   %mul_320 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_144), kwargs = {})
#   %add_280 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_245, %mul_320), kwargs = {})
#   %sub_163 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg4_1, 1), kwargs = {})
#   %sub_162 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg1_1, %add_280), kwargs = {})
#   %mul_360 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg3_1, %sub_162), kwargs = {})
#   %add_315 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_280, %mul_360), kwargs = {})
#   %mul_361 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_163, %add_315), kwargs = {})
#   return %sub_162,%add_315,%mul_361
triton_poi_fused_add_mul_sub_48 = async_compile.triton('triton_poi_fused_add_mul_sub_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_48', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 16384, 'x': 589824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_48(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 12
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (y0), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr3 + (y0), None, eviction_policy='evict_last')
    tmp3 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp5 = tmp1 + tmp4
    tmp6 = tmp0 - tmp5
    tmp7 = tmp2 * tmp6
    tmp8 = tmp5 + tmp7
    tmp9 = tmp0 - tmp8
    tmp10 = tmp2 * tmp9
    tmp11 = tmp8 + tmp10
    tmp12 = tmp0 - tmp11
    tmp13 = tmp2 * tmp12
    tmp14 = tmp11 + tmp13
    tmp15 = tmp0 - tmp14
    tmp16 = tmp2 * tmp15
    tmp17 = tmp14 + tmp16
    tmp18 = tmp0 - tmp17
    tmp19 = tmp2 * tmp18
    tmp20 = tmp17 + tmp19
    tmp21 = tmp0 - tmp20
    tmp22 = tmp2 * tmp21
    tmp23 = tmp20 + tmp22
    tmp24 = tmp0 - tmp23
    tmp25 = tmp2 * tmp24
    tmp26 = tmp23 + tmp25
    tmp27 = tmp0 - tmp26
    tmp28 = tmp2 * tmp27
    tmp29 = tmp26 + tmp28
    tmp30 = tmp0 - tmp29
    tmp31 = tmp2 * tmp30
    tmp32 = tmp29 + tmp31
    tmp34 = tl.full([1, 1], 1.0, tl.float64)
    tmp35 = tmp33 - tmp34
    tmp36 = tmp35 * tmp32
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x1 + 12*y0), tmp32, xmask)
    tl.store(out_ptr0 + (x1 + 12*y0), tmp36, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/zy/czyw2ywl3mbffszn6a2rtbwa3eyyppzrvvxcpqar6hcqnn4mfp4u.py
# Topologically Sorted Source Nodes: [add_230], Original ATen: [aten.add]
# Source node to ATen node mapping:
#   add_230 => add_350
# Graph fragment:
#   %arg20_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %add_350 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg20_1, 0.0008), kwargs = {})
#   return %add_350
triton_poi_fused_add_49 = async_compile.triton('triton_poi_fused_add_49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_49', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 24576}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_49(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 0.0008, tl.float64)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1 = args
        args.clear()
        s34 = arg0_1
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf9 = empty_strided_cuda((1024, 14, 9), (126, 9, 1), torch.float64)
            buf0 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, skew, neg, neg_1, neg_2], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf0, 14336, stream=raw_stream0)
            assert_size_stride(arg8_1, (1024, 15, 3), (45, 3, 1))
            arg8_1 = copy_misaligned(arg8_1)
            buf1 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf3 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf2 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf6 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf5 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf7 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf11 = empty_strided_cuda((1024, 14, 1, 1), (14, 1, 14336, 14336), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, square, sum_1, squared, small, clamp_min, angle, zero_1, skew, neg, neg_1, neg_2, truediv_3, sub_3, square_2, truediv_4, add_4, mul_5, sin_1, truediv_5, square_3, mul_6, second], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_1.run(arg8_1, buf1, buf3, buf2, buf6, buf5, buf7, buf11, 14336, stream=raw_stream0)
            buf4 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, skew, neg, neg_1, neg_2], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf4, 14336, stream=raw_stream0)
            buf8 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, skew, neg, neg_1, neg_2], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf8, 14336, stream=raw_stream0)
            del buf0
            del buf1
            del buf2
            del buf3
            del buf4
            del buf5
            del buf6
            del buf7
            del buf8
            buf12 = empty_strided_cuda((14336, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_1, matmul_1], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf9, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf9, (14336, 3, 3), (9, 3, 1), 0), out=buf12)
            buf10 = empty_strided_cuda((1024, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf13 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, identity, square, sum_1, squared, small, truediv, sub_2, square_1, truediv_1, add_3, clamp_min, angle, sin, truediv_2, first, skew_1, mul_7, add_5, matmul_1, mul_8, add_6], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_3.run(buf13, arg8_1, buf9, buf11, buf12, 14336, 9, stream=raw_stream0)
            assert_size_stride(arg9_1, (1024, 15, 3, 3), (135, 9, 3, 1))
            arg9_1 = copy_misaligned(arg9_1)
            buf14 = reinterpret_tensor(buf9, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf9  # reuse
            # Topologically Sorted Source Nodes: [getitem_11, rotated], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(arg9_1, buf14, 129024, stream=raw_stream0)
            del arg9_1
            buf15 = buf12; del buf12  # reuse
            # Topologically Sorted Source Nodes: [matmul_1, mul_8, add_6, rotated, getitem_11], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf13, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf14, (14336, 3, 3), (9, 3, 1), 0), out=buf15)
            assert_size_stride(arg11_1, (3, 3), (3, 1))
            arg11_1 = copy_misaligned(arg11_1)
            buf16 = buf14; del buf14  # reuse
            buf17 = buf13; del buf13  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated, directors, getitem_14, relative, getitem_15, transpose_1], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf15, buf16, buf17, 129024, stream=raw_stream0)
            buf18 = empty_strided_cuda((14336, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated, directors, getitem_14, relative, getitem_15, transpose_1], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf16, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf17, (14336, 3, 3), (9, 3, 1), 0), out=buf18)
            buf19 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative, transpose_2, sub_8, skew_2, getitem_16, vector, getitem_17, getitem_18], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf18, buf19, 43008, stream=raw_stream0)
            buf20 = reinterpret_tensor(buf11, (1024, 14, 1), (14, 1, 14336), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [relative, square_4, squared_1, lt_1, diagonal, sum_2, sub_9, cosine, gt, and_, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, clamp_min_1, sine, atan2, truediv_11, factor], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf19, buf18, buf20, 14336, stream=raw_stream0)
            assert_size_stride(arg4_1, (1024, 1, 1), (1, 1, 1))
            assert_size_stride(arg2_1, (1024, 3, 4), (12, 4, 1))
            assert_size_stride(arg3_1, (1024, 1, 1), (1, 1, 1))
            assert_size_stride(arg1_1, (1024, 3, 4), (12, 4, 1))
            arg4_1 = copy_misaligned(arg4_1)
            arg2_1 = copy_misaligned(arg2_1)
            arg3_1 = copy_misaligned(arg3_1)
            arg1_1 = copy_misaligned(arg1_1)
            buf21 = empty_strided_cuda((1024, 3, 4), (12, 4, 1), torch.float64)
            buf73 = empty_strided_cuda((1024, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub_1, sub, mul, activation, mul_1, sub_16, sub_15, mul_34, activation_1, mul_35], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_8.run(arg4_1, arg2_1, arg3_1, arg1_1, buf21, buf73, 1024, 12, stream=raw_stream0)
            assert_size_stride(arg5_1, (3, 4), (4, 1))
            arg5_1 = copy_misaligned(arg5_1)
            buf22 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub_1, sub, mul, activation, mul_1, strain, getattr_1], Original ATen: [aten.sub, aten.mul, aten.add, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf21, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf22)
            del buf21
            assert_size_stride(arg10_1, (3, ), (1, ))
            assert_size_stride(arg6_1, (1024, 16, 3), (48, 3, 1))
            assert_size_stride(arg7_1, (1024, 16, 3), (48, 3, 1))
            arg10_1 = copy_misaligned(arg10_1)
            arg6_1 = copy_misaligned(arg6_1)
            arg7_1 = copy_misaligned(arg7_1)
            buf23 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand, getitem_4, getitem_5, mul_3, moved, position, getitem_12, getitem_13, edges], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_9.run(arg10_1, arg6_1, arg7_1, buf23, 46080, stream=raw_stream0)
            buf24 = empty_strided_cuda((1024, 14, 1), (14, 1, 14336), torch.float64)
            # Topologically Sorted Source Nodes: [lengths, stretch, getitem_19, getitem_20, add_9, joint_stretch, pow_1], Original ATen: [aten.linalg_vector_norm, aten.div, aten.slice, aten.add, aten.mul, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10.run(buf23, buf24, 14336, stream=raw_stream0)
            assert_size_stride(arg14_1, (1024, 14, 3), (42, 3, 1))
            arg14_1 = copy_misaligned(arg14_1)
            buf25 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_14, neg_3, kappa_1, strain, strain_1, getitem_1, getitem_2, add_1, curvature, zero, getitem_3, kappa, sub_10, mul_16, lengths, stretch, getitem_19, getitem_20, add_9, joint_stretch, pow_1, couple], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11.run(arg14_1, buf19, buf20, buf22, buf24, buf25, 43008, stream=raw_stream0)
            buf26 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_14, neg_3, kappa_1, cross, moment], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf19, buf20, buf25, buf26, 43008, stream=raw_stream0)
            del buf19
            buf27 = empty_strided_cuda((1024, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated, directors], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf15, buf27, 138240, stream=raw_stream0)
            buf28 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [lengths, truediv_7], Original ATen: [aten.linalg_vector_norm, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_14.run(buf23, buf28, 46080, stream=raw_stream0)
            buf29 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated, directors, lengths, matmul_3, truediv_7, unsqueeze], Original ATen: [aten.expand, aten.view, aten.cat, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf27, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf28, (15360, 3, 1), (3, 1, 0), 0), out=buf29)
            assert_size_stride(arg12_1, (3, ), (1, ))
            assert_size_stride(arg15_1, (1024, 1, 3), (3, 3, 1))
            assert_size_stride(arg13_1, (1024, 1, 3), (3, 3, 1))
            arg12_1 = copy_misaligned(arg12_1)
            arg15_1 = copy_misaligned(arg15_1)
            arg13_1 = copy_misaligned(arg13_1)
            buf30 = buf28; del buf28  # reuse
            buf32 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            buf75 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain, strain_1, zero, lengths, stretch, matmul_3, tangent, mul_9, sigma_1, sigma, axial, sub_6, stress, mul_19, momentum], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_15.run(buf23, buf29, arg12_1, buf22, arg15_1, arg8_1, arg13_1, buf30, buf32, buf75, 46080, stream=raw_stream0)
            buf33 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_21, getitem_22, delta_v, mul_20, sum_4], Original ATen: [aten.slice, aten.sub, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_sub_sum_16.run(buf23, arg7_1, buf33, 15360, stream=raw_stream0)
            buf76 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stress, transpose, matmul_4, unsqueeze_1], Original ATen: [aten.mul, aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf27, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf75, (15360, 3, 1), (3, 1, 0), 0), out=buf76)
            buf31 = buf75; del buf75  # reuse
            buf34 = buf31; del buf31  # reuse
            buf79 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            buf77 = reinterpret_tensor(buf79, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths, stretch, pad_2, pad_3, sub_11, pad_4, add_10, pad_5, torques, matmul_3, tangent, cross_1, stress, mul_18, torques_1, cross_2, add_13, mul_21, stretch_rate, mul_22, truediv_16, torques_2, matmul_4, squeeze_1, truediv_8], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17.run(buf34, buf25, buf26, buf29, arg13_1, buf30, buf32, arg8_1, buf33, buf23, buf76, buf77, 46080, stream=raw_stream0)
            del buf29
            del buf30
            del buf32
            assert_size_stride(arg19_1, (1024, 1, 3), (3, 3, 1))
            arg19_1 = copy_misaligned(arg19_1)
            buf35 = reinterpret_tensor(buf76, (1024, 15, 3), (45, 3, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [zeros_like_3, lengths, stretch, mul_25, mul_26, truediv_18, add_17, pow_2, omega, getitem_26, omega_1], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_18.run(arg8_1, buf34, buf23, arg15_1, arg19_1, buf35, 46080, stream=raw_stream0)
            del arg8_1
            del buf23
            buf45 = reinterpret_tensor(buf15, (1024, 14, 9), (126, 9, 1), 0); del buf15  # reuse
            buf36 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_41, mul_38, unbind_2, zero_4, skew_5, neg_7, neg_8, neg_9], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf36, 14336, stream=raw_stream0)
            buf37 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf39 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf38 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf42 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf58 = reinterpret_tensor(buf18, (1024, 14, 9), (126, 9, 1), 0); del buf18  # reuse
            buf54 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf56 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf41 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf43 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf47 = reinterpret_tensor(buf20, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf20  # reuse
            buf60 = reinterpret_tensor(buf24, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf24  # reuse
            buf50 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf52 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf51 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf55 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, getitem_41, mul_38, unbind_2, square_10, sum_6, squared_3, small_2, clamp_min_3, angle_2, zero_4, skew_5, neg_7, neg_8, neg_9, truediv_28, sub_18, square_12, truediv_29, add_27, mul_39, sin_5, truediv_30, square_13, mul_40, second_2, square_6, sum_5, squared_2, small_1, clamp_min_2, angle_1, zero_2, skew_3, neg_4, neg_5, neg_6, truediv_22, sub_14, square_8, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf35, buf37, buf39, buf38, buf42, buf54, buf56, buf41, buf43, buf47, buf60, buf50, buf52, buf51, buf55, 14336, stream=raw_stream0)
            buf40 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_41, mul_38, unbind_2, zero_4, skew_5, neg_7, neg_8, neg_9], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf40, 14336, stream=raw_stream0)
            buf44 = reinterpret_tensor(buf45, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_41, mul_38, unbind_2, zero_4, skew_5, neg_7, neg_8, neg_9], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf44, 14336, stream=raw_stream0)
            del buf36
            del buf37
            del buf38
            del buf39
            del buf40
            del buf41
            del buf42
            del buf43
            del buf44
            buf48 = reinterpret_tensor(buf17, (14336, 3, 3), (9, 3, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [skew_6, matmul_9], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf45, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf45, (14336, 3, 3), (9, 3, 1), 0), out=buf48)
            buf49 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, zero_2, skew_3, neg_4, neg_5, neg_6], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf49, 14336, stream=raw_stream0)
            buf53 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, zero_2, skew_3, neg_4, neg_5, neg_6], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf53, 14336, stream=raw_stream0)
            buf57 = reinterpret_tensor(buf58, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, zero_2, skew_3, neg_4, neg_5, neg_6], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf57, 14336, stream=raw_stream0)
            del buf49
            del buf50
            del buf51
            del buf52
            del buf53
            del buf54
            del buf55
            del buf56
            del buf57
            buf61 = reinterpret_tensor(buf16, (14336, 3, 3), (9, 3, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [skew_4, matmul_6], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf58, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf58, (14336, 3, 3), (9, 3, 1), 0), out=buf61)
            buf46 = empty_strided_cuda((1024, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf65 = buf46; del buf46  # reuse
            buf59 = empty_strided_cuda((1024, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf62 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, getitem_41, mul_38, identity_2, square_10, sum_6, squared_3, small_2, truediv_25, sub_17, square_11, truediv_26, add_26, clamp_min_3, angle_2, sin_4, truediv_27, first_2, skew_6, mul_41, add_28, matmul_9, mul_42, add_29, identity_1, square_6, sum_5, squared_2, small_1, truediv_19, sub_13, square_7, truediv_20, add_19, clamp_min_2, angle_1, sin_2, truediv_21, first_1, skew_4, mul_32, add_21, matmul_6, mul_33, add_22], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf65, buf62, buf35, buf45, buf47, buf48, buf58, buf60, buf61, 14336, 9, stream=raw_stream0)
            buf63 = reinterpret_tensor(buf61, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf61  # reuse
            # Topologically Sorted Source Nodes: [getitem_34, rotated_1], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf27, buf63, 129024, stream=raw_stream0)
            buf64 = reinterpret_tensor(buf58, (14336, 3, 3), (9, 3, 1), 0); del buf58  # reuse
            # Topologically Sorted Source Nodes: [matmul_6, mul_33, add_22, rotated_1, getitem_34], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf62, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf63, (14336, 3, 3), (9, 3, 1), 0), out=buf64)
            buf66 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [expand_3, rotated_1, directors_1, getitem_46, rotated_2], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf64, buf66, 129024, stream=raw_stream0)
            buf67 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [matmul_9, mul_42, add_29, rotated_2, expand_3, rotated_1, directors_1, getitem_46], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf65, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf66, (14336, 3, 3), (9, 3, 1), 0), out=buf67)
            buf68 = buf66; del buf66  # reuse
            buf69 = buf65; del buf65  # reuse
            # Topologically Sorted Source Nodes: [expand_5, rotated_2, directors_2, getitem_49, relative_1, getitem_50, transpose_4], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf67, buf68, buf69, 129024, stream=raw_stream0)
            buf70 = reinterpret_tensor(buf62, (14336, 3, 3), (9, 3, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [expand_5, rotated_2, directors_2, getitem_49, relative_1, getitem_50, transpose_4], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf68, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf69, (14336, 3, 3), (9, 3, 1), 0), out=buf70)
            buf71 = buf26; del buf26  # reuse
            # Topologically Sorted Source Nodes: [relative_1, transpose_5, sub_23, skew_7, getitem_51, vector_1, getitem_52, getitem_53], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf70, buf71, 43008, stream=raw_stream0)
            buf72 = reinterpret_tensor(buf60, (1024, 14, 1), (14, 1, 14336), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [relative_1, square_14, squared_4, lt_4, diagonal_1, sum_7, sub_24, cosine_1, gt_1, and__1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, clamp_min_4, sine_1, atan2_1, truediv_36, factor_1], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf71, buf70, buf72, 14336, stream=raw_stream0)
            buf74 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_16, sub_15, mul_34, activation_1, mul_35, strain_2, getattr_2], Original ATen: [aten.sub, aten.mul, aten.add, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf73, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf74)
            buf78 = reinterpret_tensor(buf79, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths, stretch, matmul_4, squeeze_1, truediv_8, pad], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf78, 3072, stream=raw_stream0)
            assert_size_stride(arg16_1, (1024, 16, 1), (16, 1, 1))
            assert_size_stride(arg17_1, (3, ), (1, ))
            assert_size_stride(arg18_1, (1024, 1, 1), (1, 1, 1))
            arg16_1 = copy_misaligned(arg16_1)
            arg17_1 = copy_misaligned(arg17_1)
            arg18_1 = copy_misaligned(arg18_1)
            buf80 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_2, pad_1, forces, truediv_17, add_15, mul_23, add_16, velocity, getitem_24, velocity_1], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(arg7_1, buf79, buf77, arg16_1, arg17_1, arg18_1, buf80, 49152, stream=raw_stream0)
            del buf77
            del buf78
            buf81 = buf34; del buf34  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_4, getitem_5, mul_3, moved, position, expand_2, getitem_27, getitem_28, mul_28, moved_1, position_1, getitem_39, getitem_40, mul_37, moved_2], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_24.run(arg10_1, arg6_1, arg7_1, buf80, buf81, 46080, stream=raw_stream0)
            del arg6_1
            del arg7_1
            buf82 = buf33; del buf33  # reuse
            buf90 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [expand_4, position_2, getitem_47, getitem_48, edges_1, lengths_1, getitem_56, getitem_57, delta_v_1, mul_54, sum_9], Original ATen: [aten.expand, aten.cat, aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_linalg_vector_norm_mul_slice_sub_sum_25.run(arg10_1, buf81, buf80, buf82, buf90, 15360, stream=raw_stream0)
            buf83 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [mul_48, neg_10, kappa_3, strain_2, strain_3, getitem_36, getitem_37, add_24, curvature_1, zero_3, getitem_38, kappa_2, sub_25, mul_50, lengths_1, stretch_1, getitem_54, getitem_55, add_32, joint_stretch_1, pow_3, couple_1], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_26.run(arg14_1, buf71, buf72, buf74, buf82, buf83, 43008, stream=raw_stream0)
            buf84 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_48, neg_10, kappa_3, cross_3, moment_1], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf71, buf72, buf83, buf84, 43008, stream=raw_stream0)
            del buf71
            buf85 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [expand_5, rotated_2, directors_2], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf67, buf85, 138240, stream=raw_stream0)
            buf86 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_4, position_2, getitem_47, getitem_48, edges_1, lengths_1, truediv_32], Original ATen: [aten.expand, aten.cat, aten.slice, aten.sub, aten.linalg_vector_norm, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_expand_linalg_vector_norm_slice_sub_27.run(arg10_1, buf81, buf82, buf86, 46080, stream=raw_stream0)
            buf87 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_5, rotated_2, directors_2, expand_4, position_2, getitem_47, getitem_48, edges_1, lengths_1, matmul_11, truediv_32, unsqueeze_2], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.sub, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf85, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf86, (15360, 3, 1), (3, 1, 0), 0), out=buf87)
            buf88 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [strain_2, strain_3, zero_3, lengths_1, stretch_1, matmul_11, tangent_1, mul_43, sigma_3, sigma_2, axial_1, sub_21, stress_1], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_28.run(arg13_1, buf82, buf87, arg12_1, buf74, buf88, 46080, stream=raw_stream0)
            del buf74
            buf132 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [transpose_3, matmul_12, unsqueeze_3], Original ATen: [aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf85, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf88, (15360, 3, 1), (3, 1, 1), 0), out=buf132)
            buf89 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            buf91 = buf89; del buf89  # reuse
            buf135 = buf79; del buf79  # reuse
            buf133 = reinterpret_tensor(buf135, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths_1, stretch_1, pad_8, pad_9, sub_26, pad_10, add_33, pad_11, torques_3, matmul_11, tangent_1, cross_4, mul_52, torques_4, mul_53, momentum_1, cross_5, add_36, mul_55, stretch_rate_1, mul_56, truediv_41, torques_5, matmul_12, squeeze_3, truediv_33], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_29.run(buf91, buf83, buf84, buf87, buf88, arg15_1, buf35, buf82, buf90, buf132, buf133, 46080, stream=raw_stream0)
            del buf132
            del buf83
            del buf87
            buf92 = buf88; del buf88  # reuse
            # Topologically Sorted Source Nodes: [zeros_like_8, lengths_1, stretch_1, mul_59, mul_60, truediv_43, add_40, pow_4, omega_2, getitem_61, omega_3], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_30.run(buf35, buf91, buf82, arg15_1, arg19_1, buf92, 46080, stream=raw_stream0)
            del buf35
            del buf91
            buf102 = reinterpret_tensor(buf67, (1024, 14, 9), (126, 9, 1), 0); del buf67  # reuse
            buf93 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_76, mul_72, unbind_4, zero_7, skew_10, neg_14, neg_15, neg_16], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf93, 14336, stream=raw_stream0)
            buf94 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf96 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf95 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf99 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf115 = reinterpret_tensor(buf70, (1024, 14, 9), (126, 9, 1), 0); del buf70  # reuse
            buf111 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf113 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf98 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf100 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf104 = reinterpret_tensor(buf72, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf72  # reuse
            buf117 = buf47; del buf47  # reuse
            buf107 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf109 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf108 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf112 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_64, mul_63, unbind_3, getitem_76, mul_72, unbind_4, square_20, sum_11, squared_6, small_4, clamp_min_6, angle_4, zero_7, skew_10, neg_14, neg_15, neg_16, truediv_53, sub_33, square_22, truediv_54, add_50, mul_73, sin_9, truediv_55, square_23, mul_74, second_4, square_16, sum_10, squared_5, small_3, clamp_min_5, angle_3, zero_5, skew_8, neg_11, neg_12, neg_13, truediv_47, sub_29, square_18, truediv_48, add_43, mul_64, sin_7, truediv_49, square_19, mul_65, second_3], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf92, buf94, buf96, buf95, buf99, buf111, buf113, buf98, buf100, buf104, buf117, buf107, buf109, buf108, buf112, 14336, stream=raw_stream0)
            buf97 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_76, mul_72, unbind_4, zero_7, skew_10, neg_14, neg_15, neg_16], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf97, 14336, stream=raw_stream0)
            buf101 = reinterpret_tensor(buf102, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_76, mul_72, unbind_4, zero_7, skew_10, neg_14, neg_15, neg_16], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf101, 14336, stream=raw_stream0)
            del buf100
            del buf101
            del buf93
            del buf94
            del buf95
            del buf96
            del buf97
            del buf98
            del buf99
            buf105 = reinterpret_tensor(buf69, (14336, 3, 3), (9, 3, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [skew_11, matmul_17], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf102, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf102, (14336, 3, 3), (9, 3, 1), 0), out=buf105)
            buf106 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_64, mul_63, unbind_3, zero_5, skew_8, neg_11, neg_12, neg_13], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf106, 14336, stream=raw_stream0)
            buf110 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_64, mul_63, unbind_3, zero_5, skew_8, neg_11, neg_12, neg_13], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf110, 14336, stream=raw_stream0)
            buf114 = reinterpret_tensor(buf115, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_64, mul_63, unbind_3, zero_5, skew_8, neg_11, neg_12, neg_13], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf114, 14336, stream=raw_stream0)
            del buf106
            del buf107
            del buf108
            del buf109
            del buf110
            del buf111
            del buf112
            del buf113
            del buf114
            buf118 = reinterpret_tensor(buf68, (14336, 3, 3), (9, 3, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [skew_9, matmul_14], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf115, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf115, (14336, 3, 3), (9, 3, 1), 0), out=buf118)
            buf103 = reinterpret_tensor(buf48, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf48  # reuse
            buf122 = buf103; del buf103  # reuse
            buf116 = reinterpret_tensor(buf45, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf45  # reuse
            buf119 = buf116; del buf116  # reuse
            # Topologically Sorted Source Nodes: [getitem_64, mul_63, getitem_76, mul_72, identity_4, square_20, sum_11, squared_6, small_4, truediv_50, sub_32, square_21, truediv_51, add_49, clamp_min_6, angle_4, sin_8, truediv_52, first_4, skew_11, mul_75, add_51, matmul_17, mul_76, add_52, identity_3, square_16, sum_10, squared_5, small_3, truediv_44, sub_28, square_17, truediv_45, add_42, clamp_min_5, angle_3, sin_6, truediv_46, first_3, skew_9, mul_66, add_44, matmul_14, mul_67, add_45], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf122, buf119, buf92, buf102, buf104, buf105, buf115, buf117, buf118, 14336, 9, stream=raw_stream0)
            buf120 = reinterpret_tensor(buf118, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf118  # reuse
            # Topologically Sorted Source Nodes: [getitem_69, rotated_3], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf85, buf120, 129024, stream=raw_stream0)
            buf121 = reinterpret_tensor(buf115, (14336, 3, 3), (9, 3, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [matmul_14, mul_67, add_45, rotated_3, getitem_69], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf119, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf120, (14336, 3, 3), (9, 3, 1), 0), out=buf121)
            buf123 = buf120; del buf120  # reuse
            # Topologically Sorted Source Nodes: [expand_7, rotated_3, directors_3, getitem_81, rotated_4], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf121, buf123, 129024, stream=raw_stream0)
            buf124 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [matmul_17, mul_76, add_52, rotated_4, expand_7, rotated_3, directors_3, getitem_81], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf122, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf123, (14336, 3, 3), (9, 3, 1), 0), out=buf124)
            buf125 = buf123; del buf123  # reuse
            buf126 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [expand_9, rotated_4, directors_4, getitem_84, relative_2, getitem_85, transpose_7], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf124, buf125, buf126, 129024, stream=raw_stream0)
            buf127 = reinterpret_tensor(buf119, (14336, 3, 3), (9, 3, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [expand_9, rotated_4, directors_4, getitem_84, relative_2, getitem_85, transpose_7], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf125, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf126, (14336, 3, 3), (9, 3, 1), 0), out=buf127)
            buf128 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [relative_2, transpose_8, sub_38, skew_12, getitem_86, vector_2, getitem_87, getitem_88], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf127, buf128, 43008, stream=raw_stream0)
            buf129 = reinterpret_tensor(buf117, (1024, 14, 1), (14, 1, 14336), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [relative_2, square_24, squared_7, lt_7, diagonal_2, sum_12, sub_39, cosine_2, gt_2, and__2, truediv_59, add_53, square_25, mul_81, truediv_60, add_54, clamp_min_7, sine_2, atan2_2, truediv_61, factor_2], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf128, buf127, buf129, 14336, stream=raw_stream0)
            buf130 = buf73; del buf73  # reuse
            buf186 = empty_strided_cuda((1024, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_31, sub_30, mul_68, activation_2, mul_69, sub_46, sub_45, mul_102, activation_3, mul_103], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_31.run(arg4_1, arg2_1, arg3_1, arg1_1, buf130, buf186, 1024, 12, stream=raw_stream0)
            buf131 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_31, sub_30, mul_68, activation_2, mul_69, strain_4, getattr_3], Original ATen: [aten.sub, aten.mul, aten.add, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf130, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf131)
            del buf130
            buf134 = reinterpret_tensor(buf135, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths_1, stretch_1, matmul_12, squeeze_3, truediv_33, pad_6], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf134, 3072, stream=raw_stream0)
            buf136 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_7, pad_7, forces_1, truediv_42, add_38, mul_57, add_39, velocity_2, getitem_59, velocity_3], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf80, buf135, buf133, arg16_1, arg17_1, arg18_1, buf136, 49152, stream=raw_stream0)
            del buf133
            del buf134
            buf137 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [expand_4, position_2, expand_8, expand_6, getitem_62, getitem_63, mul_62, moved_3, position_3, getitem_74, getitem_75, mul_71, moved_4, position_4], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_32.run(arg10_1, buf81, buf136, buf137, 49152, stream=raw_stream0)
            buf138 = buf82; del buf82  # reuse
            buf146 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, lengths_2, getitem_91, getitem_92, delta_v_2, mul_88, sum_14], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_mul_slice_sub_sum_33.run(buf137, buf136, buf138, buf146, 15360, stream=raw_stream0)
            buf139 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_82, neg_17, kappa_5, strain_4, strain_5, getitem_71, getitem_72, add_47, curvature_2, zero_6, getitem_73, kappa_4, sub_40, mul_84, stretch_2, getitem_89, getitem_90, add_55, joint_stretch_2, pow_5, couple_2], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_34.run(arg14_1, buf128, buf129, buf131, buf138, buf139, 43008, stream=raw_stream0)
            buf140 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_82, neg_17, kappa_5, cross_6, moment_2], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf128, buf129, buf139, buf140, 43008, stream=raw_stream0)
            del buf128
            buf141 = buf85; del buf85  # reuse
            # Topologically Sorted Source Nodes: [expand_9, rotated_4, directors_4], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf124, buf141, 138240, stream=raw_stream0)
            buf142 = buf81; del buf81  # reuse
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, truediv_57], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_35.run(buf137, buf138, buf142, 46080, stream=raw_stream0)
            buf143 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_9, rotated_4, directors_4, getitem_82, getitem_83, edges_2, matmul_19, truediv_57, unsqueeze_4], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf141, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf142, (15360, 3, 1), (3, 1, 0), 0), out=buf143)
            buf144 = buf142; del buf142  # reuse
            # Topologically Sorted Source Nodes: [strain_4, strain_5, zero_6, stretch_2, matmul_19, tangent_2, mul_77, sigma_5, sigma_4, axial_2, sub_36, stress_2], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_36.run(arg13_1, buf138, buf143, arg12_1, buf131, buf144, 46080, stream=raw_stream0)
            del buf131
            buf188 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [transpose_6, matmul_20, unsqueeze_5], Original ATen: [aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf141, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf144, (15360, 3, 1), (3, 1, 1), 0), out=buf188)
            buf145 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            buf147 = buf145; del buf145  # reuse
            buf191 = buf135; del buf135  # reuse
            buf189 = reinterpret_tensor(buf191, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [stretch_2, pad_14, pad_15, sub_41, pad_16, add_56, pad_17, torques_6, matmul_19, tangent_2, cross_7, mul_86, torques_7, mul_87, momentum_2, cross_8, add_59, mul_89, stretch_rate_2, mul_90, truediv_66, torques_8, matmul_20, squeeze_5, truediv_58], Original ATen: [aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_squeeze_sub_view_37.run(buf147, buf139, buf140, buf143, buf144, arg15_1, buf92, buf138, buf146, buf188, buf189, 46080, stream=raw_stream0)
            del buf139
            del buf140
            del buf146
            buf190 = reinterpret_tensor(buf191, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [stretch_2, matmul_20, squeeze_5, truediv_58, pad_12], Original ATen: [aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf190, 3072, stream=raw_stream0)
            buf192 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_12, pad_13, forces_2, truediv_67, add_61, mul_91, add_62, velocity_4, getitem_94, velocity_5], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf136, buf191, buf189, arg16_1, arg17_1, arg18_1, buf192, 49152, stream=raw_stream0)
            del buf136
            del buf189
            del buf190
            del buf191
            buf193 = reinterpret_tensor(buf188, (1024, 15, 3), (45, 3, 1), 0); del buf188  # reuse
            # Topologically Sorted Source Nodes: [expand_12, expand_10, getitem_97, getitem_98, mul_96, moved_5, position_5, getitem_109, getitem_110, mul_105, moved_6, position_6, getitem_117, getitem_118, edges_3], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_38.run(arg10_1, buf137, buf192, buf193, 46080, stream=raw_stream0)
            buf198 = buf144; del buf144  # reuse
            buf148 = reinterpret_tensor(buf143, (1024, 15, 3), (45, 3, 1), 0); del buf143  # reuse
            buf202 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_13, stretch_2, mul_93, mul_94, truediv_68, add_63, pow_6, omega_4, getitem_96, omega_5, lengths_3, stretch_3, truediv_82, mul_121, momentum_3], Original ATen: [aten.zeros_like, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_39.run(buf193, buf92, buf147, buf138, arg15_1, arg19_1, buf198, buf148, buf202, 46080, stream=raw_stream0)
            del buf138
            del buf147
            del buf92
            buf158 = reinterpret_tensor(buf124, (1024, 14, 9), (126, 9, 1), 0); del buf124  # reuse
            buf149 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_111, mul_106, unbind_6, zero_10, skew_15, neg_21, neg_22, neg_23], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf149, 14336, stream=raw_stream0)
            buf150 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf152 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf151 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf155 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf171 = reinterpret_tensor(buf127, (1024, 14, 9), (126, 9, 1), 0); del buf127  # reuse
            buf167 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf169 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf154 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf156 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf160 = reinterpret_tensor(buf129, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf129  # reuse
            buf173 = buf104; del buf104  # reuse
            buf163 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf165 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf164 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf168 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_99, mul_97, unbind_5, getitem_111, mul_106, unbind_6, square_30, sum_16, squared_9, small_6, clamp_min_9, angle_6, zero_10, skew_15, neg_21, neg_22, neg_23, truediv_78, sub_48, square_32, truediv_79, add_73, mul_107, sin_13, truediv_80, square_33, mul_108, second_6, square_26, sum_15, squared_8, small_5, clamp_min_8, angle_5, zero_8, skew_13, neg_18, neg_19, neg_20, truediv_72, sub_44, square_28, truediv_73, add_66, mul_98, sin_11, truediv_74, square_29, mul_99, second_5], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf148, buf150, buf152, buf151, buf155, buf167, buf169, buf154, buf156, buf160, buf173, buf163, buf165, buf164, buf168, 14336, stream=raw_stream0)
            buf153 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_111, mul_106, unbind_6, zero_10, skew_15, neg_21, neg_22, neg_23], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf153, 14336, stream=raw_stream0)
            buf157 = reinterpret_tensor(buf158, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_111, mul_106, unbind_6, zero_10, skew_15, neg_21, neg_22, neg_23], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf157, 14336, stream=raw_stream0)
            del buf149
            del buf150
            del buf151
            del buf152
            del buf153
            del buf154
            del buf155
            del buf156
            del buf157
            buf161 = reinterpret_tensor(buf126, (14336, 3, 3), (9, 3, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [skew_16, matmul_25], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf158, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf158, (14336, 3, 3), (9, 3, 1), 0), out=buf161)
            buf162 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_99, mul_97, unbind_5, zero_8, skew_13, neg_18, neg_19, neg_20], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf162, 14336, stream=raw_stream0)
            buf166 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_99, mul_97, unbind_5, zero_8, skew_13, neg_18, neg_19, neg_20], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf166, 14336, stream=raw_stream0)
            buf170 = reinterpret_tensor(buf171, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_99, mul_97, unbind_5, zero_8, skew_13, neg_18, neg_19, neg_20], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf170, 14336, stream=raw_stream0)
            del buf162
            del buf163
            del buf164
            del buf165
            del buf166
            del buf167
            del buf168
            del buf169
            del buf170
            buf174 = reinterpret_tensor(buf125, (14336, 3, 3), (9, 3, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [skew_14, matmul_22], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf171, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf171, (14336, 3, 3), (9, 3, 1), 0), out=buf174)
            buf159 = reinterpret_tensor(buf105, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf105  # reuse
            buf178 = buf159; del buf159  # reuse
            buf172 = reinterpret_tensor(buf102, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf102  # reuse
            buf175 = buf172; del buf172  # reuse
            # Topologically Sorted Source Nodes: [getitem_99, mul_97, getitem_111, mul_106, identity_6, square_30, sum_16, squared_9, small_6, truediv_75, sub_47, square_31, truediv_76, add_72, clamp_min_9, angle_6, sin_12, truediv_77, first_6, skew_16, mul_109, add_74, matmul_25, mul_110, add_75, identity_5, square_26, sum_15, squared_8, small_5, truediv_69, sub_43, square_27, truediv_70, add_65, clamp_min_8, angle_5, sin_10, truediv_71, first_5, skew_14, mul_100, add_67, matmul_22, mul_101, add_68], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf178, buf175, buf148, buf158, buf160, buf161, buf171, buf173, buf174, 14336, 9, stream=raw_stream0)
            del buf158
            buf176 = reinterpret_tensor(buf174, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf174  # reuse
            # Topologically Sorted Source Nodes: [getitem_104, rotated_5], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf141, buf176, 129024, stream=raw_stream0)
            buf177 = reinterpret_tensor(buf171, (14336, 3, 3), (9, 3, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [matmul_22, mul_101, add_68, rotated_5, getitem_104], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf175, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf176, (14336, 3, 3), (9, 3, 1), 0), out=buf177)
            buf179 = buf176; del buf176  # reuse
            # Topologically Sorted Source Nodes: [expand_11, rotated_5, directors_5, getitem_116, rotated_6], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf177, buf179, 129024, stream=raw_stream0)
            buf180 = buf177; del buf177  # reuse
            # Topologically Sorted Source Nodes: [matmul_25, mul_110, add_75, rotated_6, expand_11, rotated_5, directors_5, getitem_116], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf178, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf179, (14336, 3, 3), (9, 3, 1), 0), out=buf180)
            buf181 = buf179; del buf179  # reuse
            buf182 = buf178; del buf178  # reuse
            # Topologically Sorted Source Nodes: [expand_13, rotated_6, directors_6, getitem_119, relative_3, getitem_120, transpose_10], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf180, buf181, buf182, 129024, stream=raw_stream0)
            buf183 = reinterpret_tensor(buf175, (14336, 3, 3), (9, 3, 1), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [expand_13, rotated_6, directors_6, getitem_119, relative_3, getitem_120, transpose_10], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf181, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf182, (14336, 3, 3), (9, 3, 1), 0), out=buf183)
            buf184 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_3, transpose_11, sub_53, skew_17, getitem_121, vector_3, getitem_122, getitem_123], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf183, buf184, 43008, stream=raw_stream0)
            buf185 = reinterpret_tensor(buf173, (1024, 14, 1), (14, 1, 14336), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [relative_3, square_34, squared_10, lt_10, diagonal_3, sum_17, sub_54, cosine_3, gt_3, and__3, truediv_84, add_76, square_35, mul_115, truediv_85, add_77, clamp_min_10, sine_3, atan2_3, truediv_86, factor_3], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf184, buf183, buf185, 14336, stream=raw_stream0)
            buf187 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_46, sub_45, mul_102, activation_3, mul_103, strain_6, getattr_4], Original ATen: [aten.sub, aten.mul, aten.add, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf186, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf187)
            buf194 = reinterpret_tensor(buf160, (1024, 14, 1), (14, 1, 14336), 0); del buf160  # reuse
            # Topologically Sorted Source Nodes: [lengths_3, stretch_3, getitem_124, getitem_125, add_78, joint_stretch_3, pow_7], Original ATen: [aten.linalg_vector_norm, aten.div, aten.slice, aten.add, aten.mul, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10.run(buf193, buf194, 14336, stream=raw_stream0)
            buf195 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_116, neg_24, kappa_7, strain_6, strain_7, getitem_106, getitem_107, add_70, curvature_3, zero_9, getitem_108, kappa_6, sub_55, mul_118, lengths_3, stretch_3, getitem_124, getitem_125, add_78, joint_stretch_3, pow_7, couple_3], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11.run(arg14_1, buf184, buf185, buf187, buf194, buf195, 43008, stream=raw_stream0)
            buf196 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_116, neg_24, kappa_7, cross_9, moment_3], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf184, buf185, buf195, buf196, 43008, stream=raw_stream0)
            del buf184
            buf197 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [expand_13, rotated_6, directors_6], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf180, buf197, 138240, stream=raw_stream0)
            buf199 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_13, rotated_6, directors_6, lengths_3, matmul_27, truediv_82, unsqueeze_6], Original ATen: [aten.expand, aten.view, aten.cat, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf197, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf198, (15360, 3, 1), (3, 1, 0), 0), out=buf199)
            buf200 = buf198; del buf198  # reuse
            buf245 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain_6, strain_7, zero_9, lengths_3, stretch_3, matmul_27, tangent_3, mul_111, sigma_7, sigma_6, axial_3, sub_51, stress_3], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40.run(buf193, buf199, arg12_1, buf187, arg13_1, buf200, buf245, 46080, stream=raw_stream0)
            del buf187
            buf203 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_126, getitem_127, delta_v_3, mul_122, sum_19], Original ATen: [aten.slice, aten.sub, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_sub_sum_16.run(buf193, buf192, buf203, 15360, stream=raw_stream0)
            buf246 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stress_3, transpose_9, matmul_28, unsqueeze_7], Original ATen: [aten.mul, aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf197, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf245, (15360, 3, 1), (3, 1, 0), 0), out=buf246)
            buf201 = buf245; del buf245  # reuse
            buf204 = buf201; del buf201  # reuse
            buf249 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            buf247 = reinterpret_tensor(buf249, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths_3, stretch_3, pad_20, pad_21, sub_56, pad_22, add_79, pad_23, torques_9, matmul_27, tangent_3, cross_10, stress_3, mul_120, torques_10, cross_11, add_82, mul_123, stretch_rate_3, mul_124, truediv_91, torques_11, matmul_28, squeeze_7, truediv_83], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17.run(buf204, buf195, buf196, buf199, arg13_1, buf200, buf202, buf148, buf203, buf193, buf246, buf247, 46080, stream=raw_stream0)
            del buf195
            del buf196
            del buf203
            buf248 = reinterpret_tensor(buf249, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths_3, stretch_3, matmul_28, squeeze_7, truediv_83, pad_18], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf248, 3072, stream=raw_stream0)
            buf250 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_17, pad_19, forces_3, truediv_92, add_84, mul_125, add_85, velocity_6, getitem_129, velocity_7], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf192, buf249, buf247, arg16_1, arg17_1, arg18_1, buf250, 49152, stream=raw_stream0)
            del buf247
            del buf248
            del buf249
            buf251 = reinterpret_tensor(buf246, (1024, 15, 3), (45, 3, 1), 0); del buf246  # reuse
            # Topologically Sorted Source Nodes: [expand_12, expand_10, getitem_97, getitem_98, mul_96, moved_5, position_5, getitem_109, getitem_110, mul_105, moved_6, position_6, getitem_132, getitem_133, mul_130, moved_7], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_41.run(arg10_1, buf137, buf192, buf250, buf251, 46080, stream=raw_stream0)
            del buf137
            del buf192
            buf252 = buf202; del buf202  # reuse
            # Topologically Sorted Source Nodes: [expand_16, expand_14, position_7, getitem_144, getitem_145, mul_139, moved_8, position_8, getitem_152, getitem_153, edges_4], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_42.run(arg10_1, buf251, buf250, buf252, 46080, stream=raw_stream0)
            buf257 = buf200; del buf200  # reuse
            buf205 = reinterpret_tensor(buf199, (1024, 15, 3), (45, 3, 1), 0); del buf199  # reuse
            buf261 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_18, lengths_3, stretch_3, mul_127, mul_128, truediv_93, add_86, pow_8, omega_6, getitem_131, omega_7, lengths_4, stretch_4, truediv_107, mul_155, momentum_4], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43.run(buf252, buf148, buf204, buf193, arg15_1, arg19_1, buf257, buf205, buf261, 46080, stream=raw_stream0)
            del buf148
            del buf193
            del buf204
            buf215 = reinterpret_tensor(buf180, (1024, 14, 9), (126, 9, 1), 0); del buf180  # reuse
            buf206 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_146, mul_140, unbind_8, zero_13, skew_20, neg_28, neg_29, neg_30], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf206, 14336, stream=raw_stream0)
            buf207 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf209 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf208 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf212 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf228 = reinterpret_tensor(buf183, (1024, 14, 9), (126, 9, 1), 0); del buf183  # reuse
            buf224 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf226 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf211 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf213 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf217 = reinterpret_tensor(buf185, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf185  # reuse
            buf230 = reinterpret_tensor(buf194, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf194  # reuse
            buf220 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf222 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf221 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf225 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_134, mul_131, unbind_7, getitem_146, mul_140, unbind_8, square_40, sum_21, squared_12, small_8, clamp_min_12, angle_8, zero_13, skew_20, neg_28, neg_29, neg_30, truediv_103, sub_63, square_42, truediv_104, add_96, mul_141, sin_17, truediv_105, square_43, mul_142, second_8, square_36, sum_20, squared_11, small_7, clamp_min_11, angle_7, zero_11, skew_18, neg_25, neg_26, neg_27, truediv_97, sub_59, square_38, truediv_98, add_89, mul_132, sin_15, truediv_99, square_39, mul_133, second_7], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf205, buf207, buf209, buf208, buf212, buf224, buf226, buf211, buf213, buf217, buf230, buf220, buf222, buf221, buf225, 14336, stream=raw_stream0)
            buf210 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_146, mul_140, unbind_8, zero_13, skew_20, neg_28, neg_29, neg_30], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf210, 14336, stream=raw_stream0)
            buf214 = reinterpret_tensor(buf215, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_146, mul_140, unbind_8, zero_13, skew_20, neg_28, neg_29, neg_30], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf214, 14336, stream=raw_stream0)
            del buf206
            del buf207
            del buf208
            del buf209
            del buf210
            del buf211
            del buf212
            del buf213
            del buf214
            buf218 = reinterpret_tensor(buf182, (14336, 3, 3), (9, 3, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [skew_21, matmul_33], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf215, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf215, (14336, 3, 3), (9, 3, 1), 0), out=buf218)
            buf219 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_134, mul_131, unbind_7, zero_11, skew_18, neg_25, neg_26, neg_27], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf219, 14336, stream=raw_stream0)
            buf223 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_134, mul_131, unbind_7, zero_11, skew_18, neg_25, neg_26, neg_27], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf223, 14336, stream=raw_stream0)
            buf227 = reinterpret_tensor(buf228, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_134, mul_131, unbind_7, zero_11, skew_18, neg_25, neg_26, neg_27], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf227, 14336, stream=raw_stream0)
            del buf219
            del buf220
            del buf221
            del buf222
            del buf223
            del buf224
            del buf225
            del buf226
            del buf227
            buf231 = reinterpret_tensor(buf181, (14336, 3, 3), (9, 3, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [skew_19, matmul_30], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf228, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf228, (14336, 3, 3), (9, 3, 1), 0), out=buf231)
            buf216 = reinterpret_tensor(buf161, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf161  # reuse
            buf235 = buf216; del buf216  # reuse
            buf229 = empty_strided_cuda((1024, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf232 = buf229; del buf229  # reuse
            # Topologically Sorted Source Nodes: [getitem_134, mul_131, getitem_146, mul_140, identity_8, square_40, sum_21, squared_12, small_8, truediv_100, sub_62, square_41, truediv_101, add_95, clamp_min_12, angle_8, sin_16, truediv_102, first_8, skew_21, mul_143, add_97, matmul_33, mul_144, add_98, identity_7, square_36, sum_20, squared_11, small_7, truediv_94, sub_58, square_37, truediv_95, add_88, clamp_min_11, angle_7, sin_14, truediv_96, first_7, skew_19, mul_134, add_90, matmul_30, mul_135, add_91], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf235, buf232, buf205, buf215, buf217, buf218, buf228, buf230, buf231, 14336, 9, stream=raw_stream0)
            del buf215
            buf233 = reinterpret_tensor(buf231, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [getitem_139, rotated_7], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf197, buf233, 129024, stream=raw_stream0)
            buf234 = reinterpret_tensor(buf228, (14336, 3, 3), (9, 3, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [matmul_30, mul_135, add_91, rotated_7, getitem_139], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf232, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf233, (14336, 3, 3), (9, 3, 1), 0), out=buf234)
            buf236 = buf233; del buf233  # reuse
            # Topologically Sorted Source Nodes: [expand_15, rotated_7, directors_7, getitem_151, rotated_8], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf234, buf236, 129024, stream=raw_stream0)
            buf237 = buf234; del buf234  # reuse
            # Topologically Sorted Source Nodes: [matmul_33, mul_144, add_98, rotated_8, expand_15, rotated_7, directors_7, getitem_151], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf235, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf236, (14336, 3, 3), (9, 3, 1), 0), out=buf237)
            buf238 = buf236; del buf236  # reuse
            buf239 = buf235; del buf235  # reuse
            # Topologically Sorted Source Nodes: [expand_17, rotated_8, directors_8, getitem_154, relative_4, getitem_155, transpose_13], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf237, buf238, buf239, 129024, stream=raw_stream0)
            buf240 = reinterpret_tensor(buf232, (14336, 3, 3), (9, 3, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [expand_17, rotated_8, directors_8, getitem_154, relative_4, getitem_155, transpose_13], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf238, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf239, (14336, 3, 3), (9, 3, 1), 0), out=buf240)
            buf241 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_4, transpose_14, sub_68, skew_22, getitem_156, vector_4, getitem_157, getitem_158], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf240, buf241, 43008, stream=raw_stream0)
            buf242 = reinterpret_tensor(buf230, (1024, 14, 1), (14, 1, 14336), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [relative_4, square_44, squared_13, lt_13, diagonal_4, sum_22, sub_69, cosine_4, gt_4, and__4, truediv_109, add_99, square_45, mul_149, truediv_110, add_100, clamp_min_13, sine_4, atan2_4, truediv_111, factor_4], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf241, buf240, buf242, 14336, stream=raw_stream0)
            buf243 = buf186; del buf186  # reuse
            buf302 = empty_strided_cuda((1024, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_61, sub_60, mul_136, activation_4, mul_137, sub_76, sub_75, mul_170, activation_5, mul_171], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_44.run(arg4_1, arg2_1, arg3_1, arg1_1, buf243, buf302, 1024, 12, stream=raw_stream0)
            buf244 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_61, sub_60, mul_136, activation_4, mul_137, strain_8, getattr_5], Original ATen: [aten.sub, aten.mul, aten.add, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf243, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf244)
            del buf243
            buf253 = reinterpret_tensor(buf217, (1024, 14, 1), (14, 1, 14336), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [lengths_4, stretch_4, getitem_159, getitem_160, add_101, joint_stretch_4, pow_9], Original ATen: [aten.linalg_vector_norm, aten.div, aten.slice, aten.add, aten.mul, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10.run(buf252, buf253, 14336, stream=raw_stream0)
            buf254 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_150, neg_31, kappa_9, strain_8, strain_9, getitem_141, getitem_142, add_93, curvature_4, zero_12, getitem_143, kappa_8, sub_70, mul_152, lengths_4, stretch_4, getitem_159, getitem_160, add_101, joint_stretch_4, pow_9, couple_4], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11.run(arg14_1, buf241, buf242, buf244, buf253, buf254, 43008, stream=raw_stream0)
            buf255 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_150, neg_31, kappa_9, cross_12, moment_4], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf241, buf242, buf254, buf255, 43008, stream=raw_stream0)
            del buf241
            buf256 = buf197; del buf197  # reuse
            # Topologically Sorted Source Nodes: [expand_17, rotated_8, directors_8], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf237, buf256, 138240, stream=raw_stream0)
            buf258 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_17, rotated_8, directors_8, lengths_4, matmul_35, truediv_107, unsqueeze_8], Original ATen: [aten.expand, aten.view, aten.cat, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf256, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf257, (15360, 3, 1), (3, 1, 0), 0), out=buf258)
            buf259 = buf257; del buf257  # reuse
            buf304 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain_8, strain_9, zero_12, lengths_4, stretch_4, matmul_35, tangent_4, mul_145, sigma_9, sigma_8, axial_4, sub_66, stress_4], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40.run(buf252, buf258, arg12_1, buf244, arg13_1, buf259, buf304, 46080, stream=raw_stream0)
            del buf244
            buf262 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_161, getitem_162, delta_v_4, mul_156, sum_24], Original ATen: [aten.slice, aten.sub, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_sub_sum_16.run(buf252, buf250, buf262, 15360, stream=raw_stream0)
            buf305 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stress_4, transpose_12, matmul_36, unsqueeze_9], Original ATen: [aten.mul, aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf256, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf304, (15360, 3, 1), (3, 1, 0), 0), out=buf305)
            buf260 = buf304; del buf304  # reuse
            buf263 = buf260; del buf260  # reuse
            buf308 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            buf306 = reinterpret_tensor(buf308, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths_4, stretch_4, pad_26, pad_27, sub_71, pad_28, add_102, pad_29, torques_12, matmul_35, tangent_4, cross_13, stress_4, mul_154, torques_13, cross_14, add_105, mul_157, stretch_rate_4, mul_158, truediv_116, torques_14, matmul_36, squeeze_9, truediv_108], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17.run(buf263, buf254, buf255, buf258, arg13_1, buf259, buf261, buf205, buf262, buf252, buf305, buf306, 46080, stream=raw_stream0)
            del buf254
            del buf255
            del buf258
            del buf262
            buf307 = reinterpret_tensor(buf308, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths_4, stretch_4, matmul_36, squeeze_9, truediv_108, pad_24], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf307, 3072, stream=raw_stream0)
            buf309 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_22, pad_25, forces_4, truediv_117, add_107, mul_159, add_108, velocity_8, getitem_164, velocity_9], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf250, buf308, buf306, arg16_1, arg17_1, arg18_1, buf309, 49152, stream=raw_stream0)
            del buf306
            del buf307
            buf310 = buf308; del buf308  # reuse
            # Topologically Sorted Source Nodes: [expand_16, expand_14, position_7, getitem_144, getitem_145, mul_139, moved_8, position_8, expand_18, getitem_167, getitem_168, mul_164, moved_9, position_9], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_45.run(arg10_1, buf251, buf250, buf309, buf310, 49152, stream=raw_stream0)
            del buf250
            buf311 = buf251; del buf251  # reuse
            # Topologically Sorted Source Nodes: [expand_20, getitem_179, getitem_180, mul_173, moved_10, position_10, getitem_187, getitem_188, edges_5], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_9.run(arg10_1, buf310, buf309, buf311, 46080, stream=raw_stream0)
            buf316 = reinterpret_tensor(buf305, (1024, 15, 3), (45, 3, 1), 0); del buf305  # reuse
            buf264 = buf261; del buf261  # reuse
            buf320 = buf259; del buf259  # reuse
            # Topologically Sorted Source Nodes: [zeros_like_23, lengths_4, stretch_4, mul_161, mul_162, truediv_118, add_109, pow_10, omega_8, getitem_166, omega_9, lengths_5, stretch_5, truediv_132, mul_189, momentum_5], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43.run(buf311, buf205, buf263, buf252, arg15_1, arg19_1, buf316, buf264, buf320, 46080, stream=raw_stream0)
            del buf205
            del buf252
            del buf263
            buf274 = reinterpret_tensor(buf237, (1024, 14, 9), (126, 9, 1), 0); del buf237  # reuse
            buf265 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_181, mul_174, unbind_10, zero_16, skew_25, neg_35, neg_36, neg_37], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf265, 14336, stream=raw_stream0)
            buf266 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf268 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf267 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf271 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf287 = reinterpret_tensor(buf240, (1024, 14, 9), (126, 9, 1), 0); del buf240  # reuse
            buf283 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf285 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf270 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf272 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf276 = reinterpret_tensor(buf242, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf242  # reuse
            buf289 = reinterpret_tensor(buf253, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf253  # reuse
            buf279 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf281 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf280 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf284 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_169, mul_165, unbind_9, getitem_181, mul_174, unbind_10, square_50, sum_26, squared_15, small_10, clamp_min_15, angle_10, zero_16, skew_25, neg_35, neg_36, neg_37, truediv_128, sub_78, square_52, truediv_129, add_119, mul_175, sin_21, truediv_130, square_53, mul_176, second_10, square_46, sum_25, squared_14, small_9, clamp_min_14, angle_9, zero_14, skew_23, neg_32, neg_33, neg_34, truediv_122, sub_74, square_48, truediv_123, add_112, mul_166, sin_19, truediv_124, square_49, mul_167, second_9], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf264, buf266, buf268, buf267, buf271, buf283, buf285, buf270, buf272, buf276, buf289, buf279, buf281, buf280, buf284, 14336, stream=raw_stream0)
            buf269 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_181, mul_174, unbind_10, zero_16, skew_25, neg_35, neg_36, neg_37], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf269, 14336, stream=raw_stream0)
            buf273 = reinterpret_tensor(buf274, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_181, mul_174, unbind_10, zero_16, skew_25, neg_35, neg_36, neg_37], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf273, 14336, stream=raw_stream0)
            del buf265
            del buf266
            del buf267
            del buf268
            del buf269
            del buf270
            del buf271
            del buf272
            del buf273
            buf277 = reinterpret_tensor(buf239, (14336, 3, 3), (9, 3, 1), 0); del buf239  # reuse
            # Topologically Sorted Source Nodes: [skew_26, matmul_41], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf274, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf274, (14336, 3, 3), (9, 3, 1), 0), out=buf277)
            buf278 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_169, mul_165, unbind_9, zero_14, skew_23, neg_32, neg_33, neg_34], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf278, 14336, stream=raw_stream0)
            buf282 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_169, mul_165, unbind_9, zero_14, skew_23, neg_32, neg_33, neg_34], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf282, 14336, stream=raw_stream0)
            buf286 = reinterpret_tensor(buf287, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_169, mul_165, unbind_9, zero_14, skew_23, neg_32, neg_33, neg_34], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf286, 14336, stream=raw_stream0)
            del buf278
            del buf279
            del buf280
            del buf281
            del buf282
            del buf283
            del buf284
            del buf285
            del buf286
            buf290 = reinterpret_tensor(buf238, (14336, 3, 3), (9, 3, 1), 0); del buf238  # reuse
            # Topologically Sorted Source Nodes: [skew_24, matmul_38], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf287, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf287, (14336, 3, 3), (9, 3, 1), 0), out=buf290)
            buf275 = reinterpret_tensor(buf218, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf218  # reuse
            buf294 = buf275; del buf275  # reuse
            buf288 = empty_strided_cuda((1024, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf291 = buf288; del buf288  # reuse
            # Topologically Sorted Source Nodes: [getitem_169, mul_165, getitem_181, mul_174, identity_10, square_50, sum_26, squared_15, small_10, truediv_125, sub_77, square_51, truediv_126, add_118, clamp_min_15, angle_10, sin_20, truediv_127, first_10, skew_26, mul_177, add_120, matmul_41, mul_178, add_121, identity_9, square_46, sum_25, squared_14, small_9, truediv_119, sub_73, square_47, truediv_120, add_111, clamp_min_14, angle_9, sin_18, truediv_121, first_9, skew_24, mul_168, add_113, matmul_38, mul_169, add_114], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf294, buf291, buf264, buf274, buf276, buf277, buf287, buf289, buf290, 14336, 9, stream=raw_stream0)
            del buf274
            buf292 = reinterpret_tensor(buf290, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf290  # reuse
            # Topologically Sorted Source Nodes: [getitem_174, rotated_9], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf256, buf292, 129024, stream=raw_stream0)
            buf293 = reinterpret_tensor(buf287, (14336, 3, 3), (9, 3, 1), 0); del buf287  # reuse
            # Topologically Sorted Source Nodes: [matmul_38, mul_169, add_114, rotated_9, getitem_174], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf291, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf292, (14336, 3, 3), (9, 3, 1), 0), out=buf293)
            buf295 = buf292; del buf292  # reuse
            # Topologically Sorted Source Nodes: [expand_19, rotated_9, directors_9, getitem_186, rotated_10], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf293, buf295, 129024, stream=raw_stream0)
            buf296 = buf293; del buf293  # reuse
            # Topologically Sorted Source Nodes: [matmul_41, mul_178, add_121, rotated_10, expand_19, rotated_9, directors_9, getitem_186], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf294, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf295, (14336, 3, 3), (9, 3, 1), 0), out=buf296)
            buf297 = buf295; del buf295  # reuse
            buf298 = buf294; del buf294  # reuse
            # Topologically Sorted Source Nodes: [expand_21, rotated_10, directors_10, getitem_189, relative_5, getitem_190, transpose_16], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf296, buf297, buf298, 129024, stream=raw_stream0)
            buf299 = reinterpret_tensor(buf291, (14336, 3, 3), (9, 3, 1), 0); del buf291  # reuse
            # Topologically Sorted Source Nodes: [expand_21, rotated_10, directors_10, getitem_189, relative_5, getitem_190, transpose_16], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf297, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf298, (14336, 3, 3), (9, 3, 1), 0), out=buf299)
            buf300 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_5, transpose_17, sub_83, skew_27, getitem_191, vector_5, getitem_192, getitem_193], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf299, buf300, 43008, stream=raw_stream0)
            buf301 = reinterpret_tensor(buf289, (1024, 14, 1), (14, 1, 14336), 0); del buf289  # reuse
            # Topologically Sorted Source Nodes: [relative_5, square_54, squared_16, lt_16, diagonal_5, sum_27, sub_84, cosine_5, gt_5, and__5, truediv_134, add_122, square_55, mul_183, truediv_135, add_123, clamp_min_16, sine_5, atan2_5, truediv_136, factor_5], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf300, buf299, buf301, 14336, stream=raw_stream0)
            buf303 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_76, sub_75, mul_170, activation_5, mul_171, strain_10, getattr_6], Original ATen: [aten.sub, aten.mul, aten.add, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf302, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf303)
            buf312 = reinterpret_tensor(buf276, (1024, 14, 1), (14, 1, 14336), 0); del buf276  # reuse
            # Topologically Sorted Source Nodes: [lengths_5, stretch_5, getitem_194, getitem_195, add_124, joint_stretch_5, pow_11], Original ATen: [aten.linalg_vector_norm, aten.div, aten.slice, aten.add, aten.mul, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10.run(buf311, buf312, 14336, stream=raw_stream0)
            buf313 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_184, neg_38, kappa_11, strain_10, strain_11, getitem_176, getitem_177, add_116, curvature_5, zero_15, getitem_178, kappa_10, sub_85, mul_186, lengths_5, stretch_5, getitem_194, getitem_195, add_124, joint_stretch_5, pow_11, couple_5], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11.run(arg14_1, buf300, buf301, buf303, buf312, buf313, 43008, stream=raw_stream0)
            buf314 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_184, neg_38, kappa_11, cross_15, moment_5], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf300, buf301, buf313, buf314, 43008, stream=raw_stream0)
            del buf300
            buf315 = buf256; del buf256  # reuse
            # Topologically Sorted Source Nodes: [expand_21, rotated_10, directors_10], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf296, buf315, 138240, stream=raw_stream0)
            buf317 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_21, rotated_10, directors_10, lengths_5, matmul_43, truediv_132, unsqueeze_10], Original ATen: [aten.expand, aten.view, aten.cat, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf315, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf316, (15360, 3, 1), (3, 1, 0), 0), out=buf317)
            buf318 = buf316; del buf316  # reuse
            buf363 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain_10, strain_11, zero_15, lengths_5, stretch_5, matmul_43, tangent_5, mul_179, sigma_11, sigma_10, axial_5, sub_81, stress_5], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40.run(buf311, buf317, arg12_1, buf303, arg13_1, buf318, buf363, 46080, stream=raw_stream0)
            buf321 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_196, getitem_197, delta_v_5, mul_190, sum_29], Original ATen: [aten.slice, aten.sub, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_sub_sum_16.run(buf311, buf309, buf321, 15360, stream=raw_stream0)
            buf364 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stress_5, transpose_15, matmul_44, unsqueeze_11], Original ATen: [aten.mul, aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf315, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf363, (15360, 3, 1), (3, 1, 0), 0), out=buf364)
            buf319 = buf363; del buf363  # reuse
            buf322 = buf319; del buf319  # reuse
            buf367 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            buf365 = reinterpret_tensor(buf367, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths_5, stretch_5, pad_32, pad_33, sub_86, pad_34, add_125, pad_35, torques_15, matmul_43, tangent_5, cross_16, stress_5, mul_188, torques_16, cross_17, add_128, mul_191, stretch_rate_5, mul_192, truediv_141, torques_17, matmul_44, squeeze_11, truediv_133], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17.run(buf322, buf313, buf314, buf317, arg13_1, buf318, buf320, buf264, buf321, buf311, buf364, buf365, 46080, stream=raw_stream0)
            del buf313
            del buf317
            del buf318
            del buf320
            buf323 = reinterpret_tensor(buf364, (1024, 15, 3), (45, 3, 1), 0); del buf364  # reuse
            # Topologically Sorted Source Nodes: [zeros_like_28, lengths_5, stretch_5, mul_195, mul_196, truediv_143, add_132, pow_12, omega_10, getitem_201, omega_11], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_18.run(buf264, buf322, buf311, arg15_1, arg19_1, buf323, 46080, stream=raw_stream0)
            del buf264
            del buf311
            del buf322
            buf333 = reinterpret_tensor(buf296, (1024, 14, 9), (126, 9, 1), 0); del buf296  # reuse
            buf324 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_216, mul_208, unbind_12, zero_19, skew_30, neg_42, neg_43, neg_44], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf324, 14336, stream=raw_stream0)
            buf325 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf327 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf326 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf330 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf346 = reinterpret_tensor(buf299, (1024, 14, 9), (126, 9, 1), 0); del buf299  # reuse
            buf342 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf344 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf329 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf331 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf335 = reinterpret_tensor(buf301, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf301  # reuse
            buf348 = reinterpret_tensor(buf312, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf312  # reuse
            buf338 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf340 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf339 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf343 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_204, mul_199, unbind_11, getitem_216, mul_208, unbind_12, square_60, sum_31, squared_18, small_12, clamp_min_18, angle_12, zero_19, skew_30, neg_42, neg_43, neg_44, truediv_153, sub_93, square_62, truediv_154, add_142, mul_209, sin_25, truediv_155, square_63, mul_210, second_12, square_56, sum_30, squared_17, small_11, clamp_min_17, angle_11, zero_17, skew_28, neg_39, neg_40, neg_41, truediv_147, sub_89, square_58, truediv_148, add_135, mul_200, sin_23, truediv_149, square_59, mul_201, second_11], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf323, buf325, buf327, buf326, buf330, buf342, buf344, buf329, buf331, buf335, buf348, buf338, buf340, buf339, buf343, 14336, stream=raw_stream0)
            buf328 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_216, mul_208, unbind_12, zero_19, skew_30, neg_42, neg_43, neg_44], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf328, 14336, stream=raw_stream0)
            buf332 = reinterpret_tensor(buf333, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_216, mul_208, unbind_12, zero_19, skew_30, neg_42, neg_43, neg_44], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf332, 14336, stream=raw_stream0)
            del buf324
            del buf325
            del buf326
            del buf327
            del buf328
            del buf329
            del buf330
            del buf331
            del buf332
            buf336 = reinterpret_tensor(buf298, (14336, 3, 3), (9, 3, 1), 0); del buf298  # reuse
            # Topologically Sorted Source Nodes: [skew_31, matmul_49], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf333, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf333, (14336, 3, 3), (9, 3, 1), 0), out=buf336)
            buf337 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_204, mul_199, unbind_11, zero_17, skew_28, neg_39, neg_40, neg_41], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf337, 14336, stream=raw_stream0)
            buf341 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_204, mul_199, unbind_11, zero_17, skew_28, neg_39, neg_40, neg_41], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf341, 14336, stream=raw_stream0)
            buf345 = reinterpret_tensor(buf346, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_204, mul_199, unbind_11, zero_17, skew_28, neg_39, neg_40, neg_41], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf345, 14336, stream=raw_stream0)
            del buf337
            del buf338
            del buf339
            del buf340
            del buf341
            del buf342
            del buf343
            del buf344
            del buf345
            buf349 = reinterpret_tensor(buf297, (14336, 3, 3), (9, 3, 1), 0); del buf297  # reuse
            # Topologically Sorted Source Nodes: [skew_29, matmul_46], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf346, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf346, (14336, 3, 3), (9, 3, 1), 0), out=buf349)
            buf334 = reinterpret_tensor(buf277, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf277  # reuse
            buf353 = buf334; del buf334  # reuse
            buf347 = empty_strided_cuda((1024, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf350 = buf347; del buf347  # reuse
            # Topologically Sorted Source Nodes: [getitem_204, mul_199, getitem_216, mul_208, identity_12, square_60, sum_31, squared_18, small_12, truediv_150, sub_92, square_61, truediv_151, add_141, clamp_min_18, angle_12, sin_24, truediv_152, first_12, skew_31, mul_211, add_143, matmul_49, mul_212, add_144, identity_11, square_56, sum_30, squared_17, small_11, truediv_144, sub_88, square_57, truediv_145, add_134, clamp_min_17, angle_11, sin_22, truediv_146, first_11, skew_29, mul_202, add_136, matmul_46, mul_203, add_137], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf353, buf350, buf323, buf333, buf335, buf336, buf346, buf348, buf349, 14336, 9, stream=raw_stream0)
            buf351 = reinterpret_tensor(buf349, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf349  # reuse
            # Topologically Sorted Source Nodes: [getitem_209, rotated_11], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf315, buf351, 129024, stream=raw_stream0)
            buf352 = reinterpret_tensor(buf346, (14336, 3, 3), (9, 3, 1), 0); del buf346  # reuse
            # Topologically Sorted Source Nodes: [matmul_46, mul_203, add_137, rotated_11, getitem_209], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf350, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf351, (14336, 3, 3), (9, 3, 1), 0), out=buf352)
            buf354 = buf351; del buf351  # reuse
            # Topologically Sorted Source Nodes: [expand_23, rotated_11, directors_11, getitem_221, rotated_12], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf352, buf354, 129024, stream=raw_stream0)
            buf355 = buf352; del buf352  # reuse
            # Topologically Sorted Source Nodes: [matmul_49, mul_212, add_144, rotated_12, expand_23, rotated_11, directors_11, getitem_221], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf353, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf354, (14336, 3, 3), (9, 3, 1), 0), out=buf355)
            buf356 = buf354; del buf354  # reuse
            buf357 = buf353; del buf353  # reuse
            # Topologically Sorted Source Nodes: [expand_25, rotated_12, directors_12, getitem_224, relative_6, getitem_225, transpose_19], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf355, buf356, buf357, 129024, stream=raw_stream0)
            buf358 = reinterpret_tensor(buf350, (14336, 3, 3), (9, 3, 1), 0); del buf350  # reuse
            # Topologically Sorted Source Nodes: [expand_25, rotated_12, directors_12, getitem_224, relative_6, getitem_225, transpose_19], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf356, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf357, (14336, 3, 3), (9, 3, 1), 0), out=buf358)
            buf359 = buf314; del buf314  # reuse
            # Topologically Sorted Source Nodes: [relative_6, transpose_20, sub_98, skew_32, getitem_226, vector_6, getitem_227, getitem_228], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf358, buf359, 43008, stream=raw_stream0)
            buf360 = reinterpret_tensor(buf348, (1024, 14, 1), (14, 1, 14336), 0); del buf348  # reuse
            # Topologically Sorted Source Nodes: [relative_6, square_64, squared_19, lt_19, diagonal_6, sum_32, sub_99, cosine_6, gt_6, and__6, truediv_159, add_145, square_65, mul_217, truediv_160, add_146, clamp_min_19, sine_6, atan2_6, truediv_161, factor_6], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf359, buf358, buf360, 14336, stream=raw_stream0)
            buf361 = buf302; del buf302  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_91, sub_90, mul_204, activation_6, mul_205], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_46.run(arg4_1, arg2_1, arg3_1, arg1_1, buf361, 1024, 12, stream=raw_stream0)
            buf362 = buf303; del buf303  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_91, sub_90, mul_204, activation_6, mul_205, strain_12, getattr_7], Original ATen: [aten.sub, aten.mul, aten.add, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf361, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf362)
            buf366 = reinterpret_tensor(buf367, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths_5, stretch_5, matmul_44, squeeze_11, truediv_133, pad_30], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf366, 3072, stream=raw_stream0)
            buf368 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_27, pad_31, forces_5, truediv_142, add_130, mul_193, add_131, velocity_10, getitem_199, velocity_11], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf309, buf367, buf365, arg16_1, arg17_1, arg18_1, buf368, 49152, stream=raw_stream0)
            del buf365
            del buf366
            del buf367
            buf369 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_20, getitem_179, getitem_180, mul_173, moved_10, position_10, expand_22, getitem_202, getitem_203, mul_198, moved_11, position_11, getitem_214, getitem_215, mul_207, moved_12], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_24.run(arg10_1, buf310, buf309, buf368, buf369, 46080, stream=raw_stream0)
            del buf309
            buf370 = buf321; del buf321  # reuse
            buf378 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [expand_24, position_12, getitem_222, getitem_223, edges_6, lengths_6, getitem_231, getitem_232, delta_v_6, mul_224, sum_34], Original ATen: [aten.expand, aten.cat, aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_linalg_vector_norm_mul_slice_sub_sum_25.run(arg10_1, buf369, buf368, buf370, buf378, 15360, stream=raw_stream0)
            buf371 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_218, neg_45, kappa_13, strain_12, strain_13, getitem_211, getitem_212, add_139, curvature_6, zero_18, getitem_213, kappa_12, sub_100, mul_220, lengths_6, stretch_6, getitem_229, getitem_230, add_147, joint_stretch_6, pow_13, couple_6], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_26.run(arg14_1, buf359, buf360, buf362, buf370, buf371, 43008, stream=raw_stream0)
            buf372 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_218, neg_45, kappa_13, cross_18, moment_6], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf359, buf360, buf371, buf372, 43008, stream=raw_stream0)
            del buf359
            buf373 = buf315; del buf315  # reuse
            # Topologically Sorted Source Nodes: [expand_25, rotated_12, directors_12], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf355, buf373, 138240, stream=raw_stream0)
            buf374 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_24, position_12, getitem_222, getitem_223, edges_6, lengths_6, truediv_157], Original ATen: [aten.expand, aten.cat, aten.slice, aten.sub, aten.linalg_vector_norm, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_expand_linalg_vector_norm_slice_sub_27.run(arg10_1, buf369, buf370, buf374, 46080, stream=raw_stream0)
            buf375 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_25, rotated_12, directors_12, expand_24, position_12, getitem_222, getitem_223, edges_6, lengths_6, matmul_51, truediv_157, unsqueeze_12], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.sub, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf373, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf374, (15360, 3, 1), (3, 1, 0), 0), out=buf375)
            buf376 = buf374; del buf374  # reuse
            # Topologically Sorted Source Nodes: [strain_12, strain_13, zero_18, lengths_6, stretch_6, matmul_51, tangent_6, mul_213, sigma_13, sigma_12, axial_6, sub_96, stress_6], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_28.run(arg13_1, buf370, buf375, arg12_1, buf362, buf376, 46080, stream=raw_stream0)
            del buf362
            buf420 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [transpose_18, matmul_52, unsqueeze_13], Original ATen: [aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf373, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf376, (15360, 3, 1), (3, 1, 1), 0), out=buf420)
            buf377 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            buf379 = buf377; del buf377  # reuse
            buf423 = buf310; del buf310  # reuse
            buf421 = reinterpret_tensor(buf423, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths_6, stretch_6, pad_38, pad_39, sub_101, pad_40, add_148, pad_41, torques_18, matmul_51, tangent_6, cross_19, mul_222, torques_19, mul_223, momentum_6, cross_20, add_151, mul_225, stretch_rate_6, mul_226, truediv_166, torques_20, matmul_52, squeeze_13, truediv_158], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_29.run(buf379, buf371, buf372, buf375, buf376, arg15_1, buf323, buf370, buf378, buf420, buf421, 46080, stream=raw_stream0)
            del buf371
            del buf375
            del buf376
            buf380 = reinterpret_tensor(buf420, (1024, 15, 3), (45, 3, 1), 0); del buf420  # reuse
            # Topologically Sorted Source Nodes: [zeros_like_33, lengths_6, stretch_6, mul_229, mul_230, truediv_168, add_155, pow_14, omega_12, getitem_236, omega_13], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_30.run(buf323, buf379, buf370, arg15_1, arg19_1, buf380, 46080, stream=raw_stream0)
            del buf323
            del buf379
            buf390 = reinterpret_tensor(buf355, (1024, 14, 9), (126, 9, 1), 0); del buf355  # reuse
            buf381 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_251, mul_242, unbind_14, zero_22, skew_35, neg_49, neg_50, neg_51], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf381, 14336, stream=raw_stream0)
            buf382 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf384 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf383 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf387 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf403 = reinterpret_tensor(buf358, (1024, 14, 9), (126, 9, 1), 0); del buf358  # reuse
            buf399 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf401 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf386 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf388 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf392 = reinterpret_tensor(buf360, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf360  # reuse
            buf405 = buf335; del buf335  # reuse
            buf395 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf397 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf396 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf400 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_239, mul_233, unbind_13, getitem_251, mul_242, unbind_14, square_70, sum_36, squared_21, small_14, clamp_min_21, angle_14, zero_22, skew_35, neg_49, neg_50, neg_51, truediv_178, sub_108, square_72, truediv_179, add_165, mul_243, sin_29, truediv_180, square_73, mul_244, second_14, square_66, sum_35, squared_20, small_13, clamp_min_20, angle_13, zero_20, skew_33, neg_46, neg_47, neg_48, truediv_172, sub_104, square_68, truediv_173, add_158, mul_234, sin_27, truediv_174, square_69, mul_235, second_13], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf380, buf382, buf384, buf383, buf387, buf399, buf401, buf386, buf388, buf392, buf405, buf395, buf397, buf396, buf400, 14336, stream=raw_stream0)
            buf385 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_251, mul_242, unbind_14, zero_22, skew_35, neg_49, neg_50, neg_51], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf385, 14336, stream=raw_stream0)
            buf389 = reinterpret_tensor(buf390, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_251, mul_242, unbind_14, zero_22, skew_35, neg_49, neg_50, neg_51], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf389, 14336, stream=raw_stream0)
            del buf381
            del buf382
            del buf383
            del buf384
            del buf385
            del buf386
            del buf387
            del buf388
            del buf389
            buf393 = reinterpret_tensor(buf357, (14336, 3, 3), (9, 3, 1), 0); del buf357  # reuse
            # Topologically Sorted Source Nodes: [skew_36, matmul_57], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf390, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf390, (14336, 3, 3), (9, 3, 1), 0), out=buf393)
            buf394 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_239, mul_233, unbind_13, zero_20, skew_33, neg_46, neg_47, neg_48], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf394, 14336, stream=raw_stream0)
            buf398 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_239, mul_233, unbind_13, zero_20, skew_33, neg_46, neg_47, neg_48], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf398, 14336, stream=raw_stream0)
            buf402 = reinterpret_tensor(buf403, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_239, mul_233, unbind_13, zero_20, skew_33, neg_46, neg_47, neg_48], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf402, 14336, stream=raw_stream0)
            del buf394
            del buf395
            del buf396
            del buf397
            del buf398
            del buf399
            del buf400
            del buf401
            del buf402
            buf406 = reinterpret_tensor(buf356, (14336, 3, 3), (9, 3, 1), 0); del buf356  # reuse
            # Topologically Sorted Source Nodes: [skew_34, matmul_54], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf403, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf403, (14336, 3, 3), (9, 3, 1), 0), out=buf406)
            buf391 = reinterpret_tensor(buf336, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf336  # reuse
            buf410 = buf391; del buf391  # reuse
            buf404 = reinterpret_tensor(buf333, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf333  # reuse
            buf407 = buf404; del buf404  # reuse
            # Topologically Sorted Source Nodes: [getitem_239, mul_233, getitem_251, mul_242, identity_14, square_70, sum_36, squared_21, small_14, truediv_175, sub_107, square_71, truediv_176, add_164, clamp_min_21, angle_14, sin_28, truediv_177, first_14, skew_36, mul_245, add_166, matmul_57, mul_246, add_167, identity_13, square_66, sum_35, squared_20, small_13, truediv_169, sub_103, square_67, truediv_170, add_157, clamp_min_20, angle_13, sin_26, truediv_171, first_13, skew_34, mul_236, add_159, matmul_54, mul_237, add_160], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf410, buf407, buf380, buf390, buf392, buf393, buf403, buf405, buf406, 14336, 9, stream=raw_stream0)
            buf408 = reinterpret_tensor(buf406, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf406  # reuse
            # Topologically Sorted Source Nodes: [getitem_244, rotated_13], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf373, buf408, 129024, stream=raw_stream0)
            buf409 = reinterpret_tensor(buf403, (14336, 3, 3), (9, 3, 1), 0); del buf403  # reuse
            # Topologically Sorted Source Nodes: [matmul_54, mul_237, add_160, rotated_13, getitem_244], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf407, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf408, (14336, 3, 3), (9, 3, 1), 0), out=buf409)
            buf411 = buf408; del buf408  # reuse
            # Topologically Sorted Source Nodes: [expand_27, rotated_13, directors_13, getitem_256, rotated_14], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf409, buf411, 129024, stream=raw_stream0)
            buf412 = buf409; del buf409  # reuse
            # Topologically Sorted Source Nodes: [matmul_57, mul_246, add_167, rotated_14, expand_27, rotated_13, directors_13, getitem_256], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf410, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf411, (14336, 3, 3), (9, 3, 1), 0), out=buf412)
            buf413 = buf411; del buf411  # reuse
            buf414 = buf410; del buf410  # reuse
            # Topologically Sorted Source Nodes: [expand_29, rotated_14, directors_14, getitem_259, relative_7, getitem_260, transpose_22], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf412, buf413, buf414, 129024, stream=raw_stream0)
            buf415 = reinterpret_tensor(buf407, (14336, 3, 3), (9, 3, 1), 0); del buf407  # reuse
            # Topologically Sorted Source Nodes: [expand_29, rotated_14, directors_14, getitem_259, relative_7, getitem_260, transpose_22], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf413, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf414, (14336, 3, 3), (9, 3, 1), 0), out=buf415)
            buf416 = buf372; del buf372  # reuse
            # Topologically Sorted Source Nodes: [relative_7, transpose_23, sub_113, skew_37, getitem_261, vector_7, getitem_262, getitem_263], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf415, buf416, 43008, stream=raw_stream0)
            buf417 = reinterpret_tensor(buf405, (1024, 14, 1), (14, 1, 14336), 0); del buf405  # reuse
            # Topologically Sorted Source Nodes: [relative_7, square_74, squared_22, lt_22, diagonal_7, sum_37, sub_114, cosine_7, gt_7, and__7, truediv_184, add_168, square_75, mul_251, truediv_185, add_169, clamp_min_22, sine_7, atan2_7, truediv_186, factor_7], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf416, buf415, buf417, 14336, stream=raw_stream0)
            buf418 = buf361; del buf361  # reuse
            buf474 = empty_strided_cuda((1024, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_106, sub_105, mul_238, activation_7, mul_239, sub_121, sub_120, mul_272, activation_8, mul_273], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_47.run(arg4_1, arg2_1, arg3_1, arg1_1, buf418, buf474, 1024, 12, stream=raw_stream0)
            buf419 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain_14, getattr_8], Original ATen: [aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf418, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf419)
            del buf418
            buf422 = reinterpret_tensor(buf423, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths_6, stretch_6, matmul_52, squeeze_13, truediv_158, pad_36], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf422, 3072, stream=raw_stream0)
            buf424 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_32, pad_37, forces_6, truediv_167, add_153, mul_227, add_154, velocity_12, getitem_234, velocity_13], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf368, buf423, buf421, arg16_1, arg17_1, arg18_1, buf424, 49152, stream=raw_stream0)
            del buf421
            del buf422
            buf425 = buf423; del buf423  # reuse
            # Topologically Sorted Source Nodes: [expand_24, position_12, expand_28, expand_26, getitem_237, getitem_238, mul_232, moved_13, position_13, getitem_249, getitem_250, mul_241, moved_14, position_14], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_32.run(arg10_1, buf369, buf424, buf425, 49152, stream=raw_stream0)
            buf426 = buf370; del buf370  # reuse
            buf434 = buf378; del buf378  # reuse
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, lengths_7, getitem_266, getitem_267, delta_v_7, mul_258, sum_39], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_vector_norm_mul_slice_sub_sum_33.run(buf425, buf424, buf426, buf434, 15360, stream=raw_stream0)
            buf427 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_252, neg_52, kappa_15, strain_14, strain_15, getitem_246, getitem_247, add_162, curvature_7, zero_21, getitem_248, kappa_14, sub_115, mul_254, stretch_7, getitem_264, getitem_265, add_170, joint_stretch_7, pow_15, couple_7], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_34.run(arg14_1, buf416, buf417, buf419, buf426, buf427, 43008, stream=raw_stream0)
            buf428 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_252, neg_52, kappa_15, cross_21, moment_7], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf416, buf417, buf427, buf428, 43008, stream=raw_stream0)
            del buf416
            buf429 = buf373; del buf373  # reuse
            # Topologically Sorted Source Nodes: [expand_29, rotated_14, directors_14], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf412, buf429, 138240, stream=raw_stream0)
            buf430 = buf369; del buf369  # reuse
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, truediv_182], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_35.run(buf425, buf426, buf430, 46080, stream=raw_stream0)
            buf431 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_29, rotated_14, directors_14, getitem_257, getitem_258, edges_7, matmul_59, truediv_182, unsqueeze_14], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf429, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf430, (15360, 3, 1), (3, 1, 0), 0), out=buf431)
            buf432 = buf430; del buf430  # reuse
            # Topologically Sorted Source Nodes: [strain_14, strain_15, zero_21, stretch_7, matmul_59, tangent_7, mul_247, sigma_15, sigma_14, axial_7, sub_111, stress_7], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_36.run(arg13_1, buf426, buf431, arg12_1, buf419, buf432, 46080, stream=raw_stream0)
            del buf419
            buf476 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [transpose_21, matmul_60, unsqueeze_15], Original ATen: [aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf429, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf432, (15360, 3, 1), (3, 1, 1), 0), out=buf476)
            buf433 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            buf435 = buf433; del buf433  # reuse
            buf479 = buf368; del buf368  # reuse
            buf477 = reinterpret_tensor(buf479, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [stretch_7, pad_44, pad_45, sub_116, pad_46, add_171, pad_47, torques_21, matmul_59, tangent_7, cross_22, mul_256, torques_22, mul_257, momentum_7, cross_23, add_174, mul_259, stretch_rate_7, mul_260, truediv_191, torques_23, matmul_60, squeeze_15, truediv_183], Original ATen: [aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_squeeze_sub_view_37.run(buf435, buf427, buf428, buf431, buf432, arg15_1, buf380, buf426, buf434, buf476, buf477, 46080, stream=raw_stream0)
            del buf427
            del buf428
            del buf434
            buf478 = reinterpret_tensor(buf479, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [stretch_7, matmul_60, squeeze_15, truediv_183, pad_42], Original ATen: [aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf478, 3072, stream=raw_stream0)
            buf480 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_37, pad_43, forces_7, truediv_192, add_176, mul_261, add_177, velocity_14, getitem_269, velocity_15], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf424, buf479, buf477, arg16_1, arg17_1, arg18_1, buf480, 49152, stream=raw_stream0)
            del buf424
            del buf477
            del buf478
            del buf479
            buf481 = reinterpret_tensor(buf476, (1024, 15, 3), (45, 3, 1), 0); del buf476  # reuse
            # Topologically Sorted Source Nodes: [expand_32, expand_30, getitem_272, getitem_273, mul_266, moved_15, position_15, getitem_284, getitem_285, mul_275, moved_16, position_16, getitem_292, getitem_293, edges_8], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_38.run(arg10_1, buf425, buf480, buf481, 46080, stream=raw_stream0)
            buf486 = buf432; del buf432  # reuse
            buf436 = reinterpret_tensor(buf431, (1024, 15, 3), (45, 3, 1), 0); del buf431  # reuse
            buf490 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_38, stretch_7, mul_263, mul_264, truediv_193, add_178, pow_16, omega_14, getitem_271, omega_15, lengths_8, stretch_8, truediv_207, mul_291, momentum_8], Original ATen: [aten.zeros_like, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_39.run(buf481, buf380, buf435, buf426, arg15_1, arg19_1, buf486, buf436, buf490, 46080, stream=raw_stream0)
            del buf380
            del buf426
            del buf435
            buf446 = reinterpret_tensor(buf412, (1024, 14, 9), (126, 9, 1), 0); del buf412  # reuse
            buf437 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_286, mul_276, unbind_16, zero_25, skew_40, neg_56, neg_57, neg_58], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf437, 14336, stream=raw_stream0)
            buf438 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf440 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf439 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf443 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf459 = reinterpret_tensor(buf415, (1024, 14, 9), (126, 9, 1), 0); del buf415  # reuse
            buf455 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf457 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf442 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf444 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf448 = reinterpret_tensor(buf417, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf417  # reuse
            buf461 = buf392; del buf392  # reuse
            buf451 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf453 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf452 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf456 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_274, mul_267, unbind_15, getitem_286, mul_276, unbind_16, square_80, sum_41, squared_24, small_16, clamp_min_24, angle_16, zero_25, skew_40, neg_56, neg_57, neg_58, truediv_203, sub_123, square_82, truediv_204, add_188, mul_277, sin_33, truediv_205, square_83, mul_278, second_16, square_76, sum_40, squared_23, small_15, clamp_min_23, angle_15, zero_23, skew_38, neg_53, neg_54, neg_55, truediv_197, sub_119, square_78, truediv_198, add_181, mul_268, sin_31, truediv_199, square_79, mul_269, second_15], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf436, buf438, buf440, buf439, buf443, buf455, buf457, buf442, buf444, buf448, buf461, buf451, buf453, buf452, buf456, 14336, stream=raw_stream0)
            buf441 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_286, mul_276, unbind_16, zero_25, skew_40, neg_56, neg_57, neg_58], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf441, 14336, stream=raw_stream0)
            buf445 = reinterpret_tensor(buf446, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_286, mul_276, unbind_16, zero_25, skew_40, neg_56, neg_57, neg_58], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf445, 14336, stream=raw_stream0)
            del buf437
            del buf438
            del buf439
            del buf440
            del buf441
            del buf442
            del buf443
            del buf444
            del buf445
            buf449 = reinterpret_tensor(buf414, (14336, 3, 3), (9, 3, 1), 0); del buf414  # reuse
            # Topologically Sorted Source Nodes: [skew_41, matmul_65], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf446, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf446, (14336, 3, 3), (9, 3, 1), 0), out=buf449)
            buf450 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_274, mul_267, unbind_15, zero_23, skew_38, neg_53, neg_54, neg_55], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf450, 14336, stream=raw_stream0)
            buf454 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_274, mul_267, unbind_15, zero_23, skew_38, neg_53, neg_54, neg_55], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf454, 14336, stream=raw_stream0)
            buf458 = reinterpret_tensor(buf459, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_274, mul_267, unbind_15, zero_23, skew_38, neg_53, neg_54, neg_55], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf458, 14336, stream=raw_stream0)
            del buf450
            del buf451
            del buf452
            del buf453
            del buf454
            del buf455
            del buf456
            del buf457
            del buf458
            buf462 = reinterpret_tensor(buf413, (14336, 3, 3), (9, 3, 1), 0); del buf413  # reuse
            # Topologically Sorted Source Nodes: [skew_39, matmul_62], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf459, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf459, (14336, 3, 3), (9, 3, 1), 0), out=buf462)
            buf447 = reinterpret_tensor(buf393, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf393  # reuse
            buf466 = buf447; del buf447  # reuse
            buf460 = reinterpret_tensor(buf390, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf390  # reuse
            buf463 = buf460; del buf460  # reuse
            # Topologically Sorted Source Nodes: [getitem_274, mul_267, getitem_286, mul_276, identity_16, square_80, sum_41, squared_24, small_16, truediv_200, sub_122, square_81, truediv_201, add_187, clamp_min_24, angle_16, sin_32, truediv_202, first_16, skew_41, mul_279, add_189, matmul_65, mul_280, add_190, identity_15, square_76, sum_40, squared_23, small_15, truediv_194, sub_118, square_77, truediv_195, add_180, clamp_min_23, angle_15, sin_30, truediv_196, first_15, skew_39, mul_270, add_182, matmul_62, mul_271, add_183], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf466, buf463, buf436, buf446, buf448, buf449, buf459, buf461, buf462, 14336, 9, stream=raw_stream0)
            del buf446
            buf464 = reinterpret_tensor(buf462, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf462  # reuse
            # Topologically Sorted Source Nodes: [getitem_279, rotated_15], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf429, buf464, 129024, stream=raw_stream0)
            buf465 = reinterpret_tensor(buf459, (14336, 3, 3), (9, 3, 1), 0); del buf459  # reuse
            # Topologically Sorted Source Nodes: [matmul_62, mul_271, add_183, rotated_15, getitem_279], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf463, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf464, (14336, 3, 3), (9, 3, 1), 0), out=buf465)
            buf467 = buf464; del buf464  # reuse
            # Topologically Sorted Source Nodes: [expand_31, rotated_15, directors_15, getitem_291, rotated_16], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf465, buf467, 129024, stream=raw_stream0)
            buf468 = buf465; del buf465  # reuse
            # Topologically Sorted Source Nodes: [matmul_65, mul_280, add_190, rotated_16, expand_31, rotated_15, directors_15, getitem_291], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf466, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf467, (14336, 3, 3), (9, 3, 1), 0), out=buf468)
            buf469 = buf467; del buf467  # reuse
            buf470 = buf466; del buf466  # reuse
            # Topologically Sorted Source Nodes: [expand_33, rotated_16, directors_16, getitem_294, relative_8, getitem_295, transpose_25], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf468, buf469, buf470, 129024, stream=raw_stream0)
            buf471 = reinterpret_tensor(buf463, (14336, 3, 3), (9, 3, 1), 0); del buf463  # reuse
            # Topologically Sorted Source Nodes: [expand_33, rotated_16, directors_16, getitem_294, relative_8, getitem_295, transpose_25], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf469, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf470, (14336, 3, 3), (9, 3, 1), 0), out=buf471)
            buf472 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_8, transpose_26, sub_128, skew_42, getitem_296, vector_8, getitem_297, getitem_298], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf471, buf472, 43008, stream=raw_stream0)
            buf473 = reinterpret_tensor(buf461, (1024, 14, 1), (14, 1, 14336), 0); del buf461  # reuse
            # Topologically Sorted Source Nodes: [relative_8, square_84, squared_25, lt_25, diagonal_8, sum_42, sub_129, cosine_8, gt_8, and__8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, clamp_min_25, sine_8, atan2_8, truediv_211, factor_8], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf472, buf471, buf473, 14336, stream=raw_stream0)
            buf475 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain_16, getattr_9], Original ATen: [aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf474, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf475)
            buf482 = reinterpret_tensor(buf448, (1024, 14, 1), (14, 1, 14336), 0); del buf448  # reuse
            # Topologically Sorted Source Nodes: [lengths_8, stretch_8, getitem_299, getitem_300, add_193, joint_stretch_8, pow_17], Original ATen: [aten.linalg_vector_norm, aten.div, aten.slice, aten.add, aten.mul, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10.run(buf481, buf482, 14336, stream=raw_stream0)
            buf483 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_286, neg_59, kappa_17, strain_16, strain_17, getitem_281, getitem_282, add_185, curvature_8, zero_24, getitem_283, kappa_16, sub_130, mul_288, lengths_8, stretch_8, getitem_299, getitem_300, add_193, joint_stretch_8, pow_17, couple_8], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11.run(arg14_1, buf472, buf473, buf475, buf482, buf483, 43008, stream=raw_stream0)
            buf484 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_286, neg_59, kappa_17, cross_24, moment_8], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf472, buf473, buf483, buf484, 43008, stream=raw_stream0)
            del buf472
            buf485 = buf429; del buf429  # reuse
            # Topologically Sorted Source Nodes: [expand_33, rotated_16, directors_16], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf468, buf485, 138240, stream=raw_stream0)
            buf487 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_33, rotated_16, directors_16, lengths_8, matmul_67, truediv_207, unsqueeze_16], Original ATen: [aten.expand, aten.view, aten.cat, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf485, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf486, (15360, 3, 1), (3, 1, 0), 0), out=buf487)
            buf488 = buf486; del buf486  # reuse
            buf535 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain_16, strain_17, zero_24, lengths_8, stretch_8, matmul_67, tangent_8, mul_281, sigma_17, sigma_16, axial_8, sub_126, stress_8], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40.run(buf481, buf487, arg12_1, buf475, arg13_1, buf488, buf535, 46080, stream=raw_stream0)
            del buf475
            buf491 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_301, getitem_302, delta_v_8, mul_292, sum_44], Original ATen: [aten.slice, aten.sub, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_sub_sum_16.run(buf481, buf480, buf491, 15360, stream=raw_stream0)
            buf536 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stress_8, transpose_24, matmul_68, unsqueeze_17], Original ATen: [aten.mul, aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf485, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf535, (15360, 3, 1), (3, 1, 0), 0), out=buf536)
            buf489 = buf535; del buf535  # reuse
            buf492 = buf489; del buf489  # reuse
            buf539 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            buf537 = reinterpret_tensor(buf539, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths_8, stretch_8, pad_50, pad_51, sub_131, pad_52, add_194, pad_53, torques_24, matmul_67, tangent_8, cross_25, stress_8, mul_290, torques_25, cross_26, add_197, mul_293, stretch_rate_8, mul_294, truediv_216, torques_26, matmul_68, squeeze_17, truediv_208], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17.run(buf492, buf483, buf484, buf487, arg13_1, buf488, buf490, buf436, buf491, buf481, buf536, buf537, 46080, stream=raw_stream0)
            del buf483
            del buf484
            del buf491
            buf538 = reinterpret_tensor(buf539, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths_8, stretch_8, matmul_68, squeeze_17, truediv_208, pad_48], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf538, 3072, stream=raw_stream0)
            buf540 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_42, pad_49, forces_8, truediv_217, add_199, mul_295, add_200, velocity_16, getitem_304, velocity_17], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf480, buf539, buf537, arg16_1, arg17_1, arg18_1, buf540, 49152, stream=raw_stream0)
            del buf537
            del buf538
            del buf539
            buf541 = reinterpret_tensor(buf536, (1024, 15, 3), (45, 3, 1), 0); del buf536  # reuse
            # Topologically Sorted Source Nodes: [expand_32, expand_30, getitem_272, getitem_273, mul_266, moved_15, position_15, getitem_284, getitem_285, mul_275, moved_16, position_16, getitem_307, getitem_308, mul_300, moved_17], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_41.run(arg10_1, buf425, buf480, buf540, buf541, 46080, stream=raw_stream0)
            del buf425
            del buf480
            buf542 = buf490; del buf490  # reuse
            # Topologically Sorted Source Nodes: [expand_36, expand_34, position_17, getitem_319, getitem_320, mul_309, moved_18, position_18, getitem_327, getitem_328, edges_9], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_42.run(arg10_1, buf541, buf540, buf542, 46080, stream=raw_stream0)
            buf547 = buf488; del buf488  # reuse
            buf493 = reinterpret_tensor(buf487, (1024, 15, 3), (45, 3, 1), 0); del buf487  # reuse
            buf551 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_43, lengths_8, stretch_8, mul_297, mul_298, truediv_218, add_201, pow_18, omega_16, getitem_306, omega_17, lengths_9, stretch_9, truediv_232, mul_325, momentum_9], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43.run(buf542, buf436, buf492, buf481, arg15_1, arg19_1, buf547, buf493, buf551, 46080, stream=raw_stream0)
            del buf436
            del buf481
            del buf492
            buf503 = reinterpret_tensor(buf468, (1024, 14, 9), (126, 9, 1), 0); del buf468  # reuse
            buf494 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_321, mul_310, unbind_18, zero_28, skew_45, neg_63, neg_64, neg_65], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf494, 14336, stream=raw_stream0)
            buf495 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf497 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf496 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf500 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf516 = reinterpret_tensor(buf471, (1024, 14, 9), (126, 9, 1), 0); del buf471  # reuse
            buf512 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf514 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf499 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf501 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf505 = reinterpret_tensor(buf473, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf473  # reuse
            buf518 = reinterpret_tensor(buf482, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf482  # reuse
            buf508 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf510 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf509 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf513 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 6)  # alias
            # Topologically Sorted Source Nodes: [getitem_309, mul_301, unbind_17, getitem_321, mul_310, unbind_18, square_90, sum_46, squared_27, small_18, clamp_min_27, angle_18, zero_28, skew_45, neg_63, neg_64, neg_65, truediv_228, sub_138, square_92, truediv_229, add_211, mul_311, sin_37, truediv_230, square_93, mul_312, second_18, square_86, sum_45, squared_26, small_17, clamp_min_26, angle_17, zero_26, skew_43, neg_60, neg_61, neg_62, truediv_222, sub_134, square_88, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_19.run(buf493, buf495, buf497, buf496, buf500, buf512, buf514, buf499, buf501, buf505, buf518, buf508, buf510, buf509, buf513, 14336, stream=raw_stream0)
            buf498 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_321, mul_310, unbind_18, zero_28, skew_45, neg_63, neg_64, neg_65], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf498, 14336, stream=raw_stream0)
            buf502 = reinterpret_tensor(buf503, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_321, mul_310, unbind_18, zero_28, skew_45, neg_63, neg_64, neg_65], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf502, 14336, stream=raw_stream0)
            del buf494
            del buf495
            del buf496
            del buf497
            del buf498
            del buf499
            del buf500
            del buf501
            del buf502
            buf506 = reinterpret_tensor(buf470, (14336, 3, 3), (9, 3, 1), 0); del buf470  # reuse
            # Topologically Sorted Source Nodes: [skew_46, matmul_73], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf503, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf503, (14336, 3, 3), (9, 3, 1), 0), out=buf506)
            buf507 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_309, mul_301, unbind_17, zero_26, skew_43, neg_60, neg_61, neg_62], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf507, 14336, stream=raw_stream0)
            buf511 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_309, mul_301, unbind_17, zero_26, skew_43, neg_60, neg_61, neg_62], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf511, 14336, stream=raw_stream0)
            buf515 = reinterpret_tensor(buf516, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_309, mul_301, unbind_17, zero_26, skew_43, neg_60, neg_61, neg_62], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf515, 14336, stream=raw_stream0)
            del buf507
            del buf508
            del buf509
            del buf510
            del buf511
            del buf512
            del buf513
            del buf514
            del buf515
            buf519 = reinterpret_tensor(buf469, (14336, 3, 3), (9, 3, 1), 0); del buf469  # reuse
            # Topologically Sorted Source Nodes: [skew_44, matmul_70], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf516, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf516, (14336, 3, 3), (9, 3, 1), 0), out=buf519)
            buf504 = reinterpret_tensor(buf449, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf449  # reuse
            buf523 = buf504; del buf504  # reuse
            buf517 = empty_strided_cuda((1024, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf520 = buf517; del buf517  # reuse
            # Topologically Sorted Source Nodes: [getitem_309, mul_301, getitem_321, mul_310, identity_18, square_90, sum_46, squared_27, small_18, truediv_225, sub_137, square_91, truediv_226, add_210, clamp_min_27, angle_18, sin_36, truediv_227, first_18, skew_46, mul_313, add_212, matmul_73, mul_314, add_213, identity_17, square_86, sum_45, squared_26, small_17, truediv_219, sub_133, square_87, truediv_220, add_203, clamp_min_26, angle_17, sin_34, truediv_221, first_17, skew_44, mul_304, add_205, matmul_70, mul_305, add_206], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20.run(buf523, buf520, buf493, buf503, buf505, buf506, buf516, buf518, buf519, 14336, 9, stream=raw_stream0)
            del buf503
            del buf506
            buf521 = reinterpret_tensor(buf519, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf519  # reuse
            # Topologically Sorted Source Nodes: [getitem_314, rotated_17], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf485, buf521, 129024, stream=raw_stream0)
            buf522 = reinterpret_tensor(buf516, (14336, 3, 3), (9, 3, 1), 0); del buf516  # reuse
            # Topologically Sorted Source Nodes: [matmul_70, mul_305, add_206, rotated_17, getitem_314], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf520, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf521, (14336, 3, 3), (9, 3, 1), 0), out=buf522)
            buf524 = buf521; del buf521  # reuse
            # Topologically Sorted Source Nodes: [expand_35, rotated_17, directors_17, getitem_326, rotated_18], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_view_21.run(arg11_1, buf522, buf524, 129024, stream=raw_stream0)
            buf525 = buf522; del buf522  # reuse
            # Topologically Sorted Source Nodes: [matmul_73, mul_314, add_213, rotated_18, expand_35, rotated_17, directors_17, getitem_326], Original ATen: [aten.view, aten.mul, aten.add, aten.expand, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf523, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf524, (14336, 3, 3), (9, 3, 1), 0), out=buf525)
            buf526 = buf524; del buf524  # reuse
            buf527 = buf523; del buf523  # reuse
            # Topologically Sorted Source Nodes: [expand_37, rotated_18, directors_18, getitem_329, relative_9, getitem_330, transpose_28], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg11_1, buf525, buf526, buf527, 129024, stream=raw_stream0)
            buf528 = reinterpret_tensor(buf520, (14336, 3, 3), (9, 3, 1), 0); del buf520  # reuse
            # Topologically Sorted Source Nodes: [expand_37, rotated_18, directors_18, getitem_329, relative_9, getitem_330, transpose_28], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf526, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf527, (14336, 3, 3), (9, 3, 1), 0), out=buf528)
            del buf526
            buf529 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_9, transpose_29, sub_143, skew_47, getitem_331, vector_9, getitem_332, getitem_333], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf528, buf529, 43008, stream=raw_stream0)
            buf530 = reinterpret_tensor(buf518, (1024, 14, 1), (14, 1, 14336), 0); del buf518  # reuse
            # Topologically Sorted Source Nodes: [relative_9, square_94, squared_28, lt_28, diagonal_9, sum_47, sub_144, cosine_9, gt_9, and__9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, clamp_min_28, sine_9, atan2_9, truediv_236, factor_9], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf529, buf528, buf530, 14336, stream=raw_stream0)
            buf531 = buf474; del buf474  # reuse
            buf532 = buf531; del buf531  # reuse
            buf533 = empty_strided_cuda((1024, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, sub_120, mul_272, activation_8, sub_136, sub_135, mul_306, activation_9, mul_307], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_48.run(buf532, arg1_1, arg2_1, arg3_1, arg4_1, buf533, 1024, 12, stream=raw_stream0)
            del arg1_1
            del arg2_1
            del arg3_1
            del arg4_1
            buf534 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub_136, mul_307, strain_18, getattr_10], Original ATen: [aten.sub, aten.mul, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf533, (3072, 4), (4, 1), 0), reinterpret_tensor(arg5_1, (4, 3), (1, 4), 0), out=buf534)
            del arg5_1
            del buf533
            buf543 = reinterpret_tensor(buf505, (1024, 14, 1), (14, 1, 14336), 0); del buf505  # reuse
            # Topologically Sorted Source Nodes: [lengths_9, stretch_9, getitem_334, getitem_335, add_216, joint_stretch_9, pow_19], Original ATen: [aten.linalg_vector_norm, aten.div, aten.slice, aten.add, aten.mul, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10.run(buf542, buf543, 14336, stream=raw_stream0)
            buf544 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_320, neg_66, kappa_19, strain_18, strain_19, getitem_316, getitem_317, add_208, curvature_9, zero_27, getitem_318, kappa_18, sub_145, mul_322, lengths_9, stretch_9, getitem_334, getitem_335, add_216, joint_stretch_9, pow_19, couple_9], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11.run(arg14_1, buf529, buf530, buf534, buf543, buf544, 43008, stream=raw_stream0)
            del arg14_1
            del buf543
            buf545 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_320, neg_66, kappa_19, cross_27, moment_9], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf529, buf530, buf544, buf545, 43008, stream=raw_stream0)
            del buf529
            buf546 = buf485; del buf485  # reuse
            # Topologically Sorted Source Nodes: [expand_37, rotated_18, directors_18], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf525, buf546, 138240, stream=raw_stream0)
            buf548 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_37, rotated_18, directors_18, lengths_9, matmul_75, truediv_232, unsqueeze_18], Original ATen: [aten.expand, aten.view, aten.cat, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf546, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf547, (15360, 3, 1), (3, 1, 0), 0), out=buf548)
            buf549 = buf547; del buf547  # reuse
            buf555 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain_18, strain_19, zero_27, lengths_9, stretch_9, matmul_75, tangent_9, mul_315, sigma_19, sigma_18, axial_9, sub_141, stress_9], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_40.run(buf542, buf548, arg12_1, buf534, arg13_1, buf549, buf555, 46080, stream=raw_stream0)
            del arg12_1
            del buf534
            buf552 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_336, getitem_337, delta_v_9, mul_326, sum_49], Original ATen: [aten.slice, aten.sub, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_sub_sum_16.run(buf542, buf540, buf552, 15360, stream=raw_stream0)
            buf556 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stress_9, transpose_27, matmul_76, unsqueeze_19], Original ATen: [aten.mul, aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf546, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf555, (15360, 3, 1), (3, 1, 0), 0), out=buf556)
            buf550 = buf555; del buf555  # reuse
            buf553 = buf550; del buf550  # reuse
            buf559 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            buf557 = reinterpret_tensor(buf559, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths_9, stretch_9, pad_56, pad_57, sub_146, pad_58, add_217, pad_59, torques_27, matmul_75, tangent_9, cross_28, stress_9, mul_324, torques_28, cross_29, add_220, mul_327, stretch_rate_9, mul_328, truediv_241, torques_29, matmul_76, squeeze_19, truediv_233], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17.run(buf553, buf544, buf545, buf548, arg13_1, buf549, buf551, buf493, buf552, buf542, buf556, buf557, 46080, stream=raw_stream0)
            del arg13_1
            del buf544
            del buf545
            del buf548
            del buf549
            del buf551
            del buf552
            buf554 = reinterpret_tensor(buf556, (1024, 15, 3), (45, 3, 1), 0); del buf556  # reuse
            # Topologically Sorted Source Nodes: [zeros_like_48, lengths_9, stretch_9, mul_331, mul_332, truediv_243, add_224, pow_20, omega_18, getitem_341, omega_19], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_18.run(buf493, buf553, buf542, arg15_1, arg19_1, buf554, 46080, stream=raw_stream0)
            del arg15_1
            del arg19_1
            del buf493
            del buf542
            del buf553
            buf558 = reinterpret_tensor(buf559, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths_9, stretch_9, matmul_76, squeeze_19, truediv_233, pad_54], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_22.run(buf558, 3072, stream=raw_stream0)
            buf560 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_47, pad_55, forces_9, truediv_242, add_222, mul_329, add_223, velocity_18, getitem_339, velocity_19], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_23.run(buf540, buf559, buf557, arg16_1, arg17_1, arg18_1, buf560, 49152, stream=raw_stream0)
            del arg16_1
            del arg17_1
            del arg18_1
            del buf557
            del buf558
            buf561 = buf559; del buf559  # reuse
            # Topologically Sorted Source Nodes: [expand_36, expand_34, position_17, getitem_319, getitem_320, mul_309, moved_18, position_18, expand_38, getitem_342, getitem_343, mul_334, moved_19, position_19], Original ATen: [aten.expand, aten.cat, aten.slice, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_45.run(arg10_1, buf541, buf540, buf560, buf561, 49152, stream=raw_stream0)
            del arg10_1
            del buf540
            del buf541
            buf571 = reinterpret_tensor(buf525, (1024, 14, 9), (126, 9, 1), 0); del buf525  # reuse
            buf562 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_344, mul_335, unbind_19, zero_29, skew_48, neg_67, neg_68, neg_69], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf562, 14336, stream=raw_stream0)
            buf563 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf565 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf564 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf568 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf567 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf569 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf573 = reinterpret_tensor(buf530, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf530  # reuse
            # Topologically Sorted Source Nodes: [getitem_344, mul_335, unbind_19, square_96, sum_50, squared_29, small_19, clamp_min_29, angle_19, zero_29, skew_48, neg_67, neg_68, neg_69, truediv_247, sub_149, square_98, truediv_248, add_227, mul_336, sin_39, truediv_249, square_99, mul_337, second_19], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_1.run(buf554, buf563, buf565, buf564, buf568, buf567, buf569, buf573, 14336, stream=raw_stream0)
            buf566 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_344, mul_335, unbind_19, zero_29, skew_48, neg_67, neg_68, neg_69], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf566, 14336, stream=raw_stream0)
            buf570 = reinterpret_tensor(buf571, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_344, mul_335, unbind_19, zero_29, skew_48, neg_67, neg_68, neg_69], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf570, 14336, stream=raw_stream0)
            del buf562
            del buf563
            del buf564
            del buf565
            del buf566
            del buf567
            del buf568
            del buf569
            del buf570
            buf574 = buf528; del buf528  # reuse
            # Topologically Sorted Source Nodes: [skew_49, matmul_78], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf571, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf571, (14336, 3, 3), (9, 3, 1), 0), out=buf574)
            buf572 = buf527; del buf527  # reuse
            buf575 = buf572; del buf572  # reuse
            # Topologically Sorted Source Nodes: [getitem_344, mul_335, identity_19, square_96, sum_50, squared_29, small_19, truediv_244, sub_148, square_97, truediv_245, add_226, clamp_min_29, angle_19, sin_38, truediv_246, first_19, skew_49, mul_338, add_228, matmul_78, mul_339, add_229], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_3.run(buf575, buf554, buf571, buf573, buf574, 14336, 9, stream=raw_stream0)
            del buf573
            buf576 = reinterpret_tensor(buf574, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf574  # reuse
            # Topologically Sorted Source Nodes: [getitem_349, rotated_19], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf546, buf576, 129024, stream=raw_stream0)
            buf577 = reinterpret_tensor(buf571, (14336, 3, 3), (9, 3, 1), 0); del buf571  # reuse
            # Topologically Sorted Source Nodes: [matmul_78, mul_339, add_229, rotated_19, getitem_349], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf575, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf576, (14336, 3, 3), (9, 3, 1), 0), out=buf577)
            del buf575
            del buf576
            buf578 = buf546; del buf546  # reuse
            # Topologically Sorted Source Nodes: [expand_39, rotated_19, directors_19], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg11_1, buf577, buf578, 138240, stream=raw_stream0)
            del arg11_1
            del buf577
            assert_size_stride(arg20_1, (1024, ), (1, ))
            arg20_1 = copy_misaligned(arg20_1)
            buf579 = empty_strided_cuda((1024, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [add_230], Original ATen: [aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_49.run(arg20_1, buf579, 1024, stream=raw_stream0)
            del arg20_1
        return (buf561, buf578, buf560, buf554, buf532, buf579, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = 10
    arg1_1 = rand_strided((1024, 3, 4), (12, 4, 1), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((1024, 3, 4), (12, 4, 1), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((1024, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((1024, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((3, 4), (4, 1), device='cuda:0', dtype=torch.float64)
    arg6_1 = rand_strided((1024, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float64)
    arg7_1 = rand_strided((1024, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float64)
    arg8_1 = rand_strided((1024, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float64)
    arg9_1 = rand_strided((1024, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg10_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg11_1 = rand_strided((3, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg13_1 = rand_strided((1024, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    arg14_1 = rand_strided((1024, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float64)
    arg15_1 = rand_strided((1024, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    arg16_1 = rand_strided((1024, 16, 1), (16, 1, 1), device='cuda:0', dtype=torch.float64)
    arg17_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg18_1 = rand_strided((1024, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    arg19_1 = rand_strided((1024, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    arg20_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
