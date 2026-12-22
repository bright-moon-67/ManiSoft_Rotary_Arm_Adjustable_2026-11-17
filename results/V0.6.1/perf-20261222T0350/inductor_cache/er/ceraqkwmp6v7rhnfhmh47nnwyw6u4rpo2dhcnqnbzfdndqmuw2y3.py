# AOT ID: ['17_inference']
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
#   %slice_8 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg7_1, 1, 1, 9223372036854775807), kwargs = {})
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
#   %arg7_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %slice_8 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg7_1, 1, 1, 9223372036854775807), kwargs = {})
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
#   %slice_8 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg7_1, 1, 1, 9223372036854775807), kwargs = {})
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
#   %arg7_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %cat_2 : Tensor "f64[1024, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_2]
#   %add_5 : Tensor "f64[1024, 14, 3, 3][126, 9, 3, 1]cuda:0" = PlaceHolder[target=add_5]
#   %where_1 : Tensor "f64[1024, 14, 1, 1][14, 1, 14336, 14336]cuda:0" = PlaceHolder[target=where_1]
#   %bmm : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm]
#   %slice_8 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg7_1, 1, 1, 9223372036854775807), kwargs = {})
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
#   %arg8_1 : Tensor "f64[1024, 15, 3, 3][135, 9, 3, 1]cuda:0" = PlaceHolder[target=arg8_1]
#   %slice_9 : Tensor "f64[1024, 14, 3, 3][135, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg8_1, 1, 1, 9223372036854775807), kwargs = {})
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
#   %arg10_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg10_1]
#   %bmm_1 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %expand_6 : Tensor "f64[1024, 1, 3, 3][0, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3, 3]), kwargs = {})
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/n2/cn2xgv6kgzah4ols3xenfrqelndcnrvycwjg3gdctdlwkudow3y5.py
# Topologically Sorted Source Nodes: [sub_1, sub, mul, activation, mul_1], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   mul => mul
#   mul_1 => mul_1
#   sub => sub
#   sub_1 => sub_1
# Graph fragment:
#   %arg1_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg2_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg0_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg3_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %add : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=add]
#   %sub_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg3_1, 1), kwargs = {})
#   %sub : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
#   %mul : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg2_1, %sub), kwargs = {})
#   %add : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg1_1, %mul), kwargs = {})
#   %mul_1 : Tensor "f64[1024, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add), kwargs = {})
#   return %add,%mul_1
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
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (y0), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (y0), None, eviction_policy='evict_last')
    tmp3 = tmp2 - tmp0
    tmp4 = tmp1 * tmp3
    tmp5 = tmp0 + tmp4
    tmp7 = tl.full([1, 1], 1.0, tl.float64)
    tmp8 = tmp6 - tmp7
    tmp9 = tmp8 * tmp5
    tl.store(out_ptr0 + (x1 + 12*y0), tmp5, xmask)
    tl.store(out_ptr1 + (x1 + 12*y0), tmp9, xmask)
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
#   %arg9_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg5_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %expand_5 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg9_1, [1024, 1, 3]), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg5_1, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg6_1, 1, 1, 9223372036854775807), kwargs = {})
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
#   %arg13_1 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=arg13_1]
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
#   %mul_16 : Tensor "f64[1024, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg13_1, %sub_10), kwargs = {})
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
#   %arg10_1 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=arg10_1]
#   %bmm_1 : Tensor "f64[14336, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %expand_6 : Tensor "f64[1024, 1, 3, 3][0, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg10_1, [1024, 1, 3, 3]), kwargs = {})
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
#   %arg11_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %mm : Tensor "f64[3072, 3][3, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg14_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg7_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg12_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg12_1]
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
#   %sub_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_9, %arg11_1), kwargs = {})
#   %unsqueeze_1 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full, 2), kwargs = {})
#   %unsqueeze_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full, 2), kwargs = {})
#   %select : Tensor "f64[1024, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_2, 2, 0), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1024, 15, 1][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select, 2), kwargs = {})
#   %cat : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_1, %unsqueeze_2, %unsqueeze_3], -1), kwargs = {})
#   %sub_6 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_5, %cat), kwargs = {})
#   %mul_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg12_1, %sub_6), kwargs = {})
#   %mul_23 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg14_1, %arg7_1), kwargs = {})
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
#   %arg6_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %slice_16 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg6_1, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_17 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg6_1, 1, 0, -1), kwargs = {})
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
#   %arg12_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg12_1]
#   %sub_6 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_6]
#   %add_20 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_20]
#   %div_14 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_14]
#   %arg7_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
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
#   %mul_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg12_1, %sub_6), kwargs = {})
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
#   %index_9 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg7_1, [None, None, %remainder_9]), kwargs = {})
#   %mul_26 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_8, %index_9), kwargs = {})
#   %add_23 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 2), kwargs = {})
#   %remainder_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_23, 3), kwargs = {})
#   %index_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_14, [None, None, %remainder_10]), kwargs = {})
#   %add_24 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 1), kwargs = {})
#   %remainder_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_24, 3), kwargs = {})
#   %index_11 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg7_1, [None, None, %remainder_11]), kwargs = {})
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
#   %arg7_1 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %add_26 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_26]
#   %sub_4 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %arg14_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg18_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=arg18_1]
#   %full_default_1 : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %pow_5 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_6 : Tensor "f64[1024, 15, 1][15, 1, 1]cuda:0"[num_users=8] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %mul_31 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_26, 8e-05), kwargs = {})
#   %mul_32 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, %div_6), kwargs = {})
#   %div_18 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_32, %arg14_1), kwargs = {})
#   %add_29 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg7_1, %div_18), kwargs = {})
#   %pow_10 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%arg18_1, %div_6), kwargs = {})
#   %mul_33 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %pow_10), kwargs = {})
#   %slice_21 : Tensor "f64[1024, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_33, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default_1, %slice_21], 1), kwargs = {})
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/6j/c6jkrqsvso5ldsj6ou5evonomzuomtstsvthicjc4yqbcajyj44w.py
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
#   return %buf40
triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_19 = async_compile.triton('triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_19', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 49152}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_19(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (x0 + 48*x1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/gq/cgqqbbob3c6jmlzyttgp7xnf2p6ra325skpfzv4z462osu7krhiw.py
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
#   %arg6_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %constant_pad_nd : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=constant_pad_nd]
#   %div_8 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0" = PlaceHolder[target=div_8]
#   %arg15_1 : Tensor "f64[1024, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg16_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f64[1024, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg17_1]
#   %full_default : Tensor "f64[1024, 1, 3][3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1024, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %constant_pad_nd_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_8, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_7 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd, %constant_pad_nd_1), kwargs = {})
#   %div_17 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_7, %arg15_1), kwargs = {})
#   %add_27 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_17, %arg16_1), kwargs = {})
#   %mul_29 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_27, 8e-05), kwargs = {})
#   %add_28 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg6_1, %mul_29), kwargs = {})
#   %mul_30 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_28, %arg17_1), kwargs = {})
#   %slice_19 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_30, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_19], 1), kwargs = {})
#   return %cat_6
triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_20 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_20', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1941528}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/cl/ccltshpafn5h3xbfnpwmk7t7vci4gtobjo674lnosvpbgsnngn4y.py
# Topologically Sorted Source Nodes: [expand, getitem_4, getitem_5, mul_3, moved, position, expand_2, getitem_27, getitem_28, mul_28, moved_1, position_1], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   expand => expand_5
#   expand_2 => expand_17
#   getitem_27 => slice_22
#   getitem_28 => slice_23
#   getitem_4 => slice_6
#   getitem_5 => slice_7
#   moved => add_2
#   moved_1 => add_30
#   mul_28 => mul_34
#   mul_3 => mul_3
#   position => cat_3
#   position_1 => cat_9
# Graph fragment:
#   %arg9_1 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg5_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %cat_6 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_6]
#   %expand_5 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg9_1, [1024, 1, 3]), kwargs = {})
#   %slice_6 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg5_1, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_7 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg6_1, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_3 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_7, 4e-05), kwargs = {})
#   %add_2 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_6, %mul_3), kwargs = {})
#   %cat_3 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_2], 1), kwargs = {})
#   %expand_17 : Tensor "f64[1024, 1, 3][0, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg9_1, [1024, 1, 3]), kwargs = {})
#   %slice_22 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_23 : Tensor "f64[1024, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_34 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_23, 4e-05), kwargs = {})
#   %add_30 : Tensor "f64[1024, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_22, %mul_34), kwargs = {})
#   %cat_9 : Tensor "f64[1024, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_17, %add_30], 1), kwargs = {})
#   return %cat_9
triton_poi_fused_add_cat_expand_mul_slice_21 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_21', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1966104}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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
    tmp20 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp19, other=0.0)
    tmp21 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp19, other=0.0)
    tmp22 = tl.full([1], 4e-05, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp19, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp15, tmp26)
    tmp28 = tl.load(in_ptr3 + (3 + x0 + 3*((-1) + x1) + 48*x2), tmp6, other=0.0)
    tmp29 = tl.full([1], 4e-05, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp27 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tl.where(tmp4, tmp5, tmp33)
    tl.store(out_ptr0 + (x3), tmp34, None)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/as/casv4sx6rvhfpevypf7ifx66sei5pdfsiulog4vthmxmrhkpijqe.py
# Topologically Sorted Source Nodes: [add_23], Original ATen: [aten.add]
# Source node to ATen node mapping:
#   add_23 => add_35
# Graph fragment:
#   %arg19_1 : Tensor "f64[1024][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %add_35 : Tensor "f64[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg19_1, 8e-05), kwargs = {})
#   return %add_35
triton_poi_fused_add_22 = async_compile.triton('triton_poi_fused_add_22', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 24576}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_22(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.full([1], 8e-05, tl.float64)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1 = args
        args.clear()
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf9 = empty_strided_cuda((1024, 14, 9), (126, 9, 1), torch.float64)
            buf0 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, skew, neg, neg_1, neg_2], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf0, 14336, stream=raw_stream0)
            assert_size_stride(arg7_1, (1024, 15, 3), (45, 3, 1))
            arg7_1 = copy_misaligned(arg7_1)
            buf1 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf3 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf2 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf6 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf5 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf7 = reinterpret_tensor(buf9, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf11 = empty_strided_cuda((1024, 14, 1, 1), (14, 1, 14336, 14336), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, square, sum_1, squared, small, clamp_min, angle, zero_1, skew, neg, neg_1, neg_2, truediv_3, sub_3, square_2, truediv_4, add_4, mul_5, sin_1, truediv_5, square_3, mul_6, second], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_1.run(arg7_1, buf1, buf3, buf2, buf6, buf5, buf7, buf11, 14336, stream=raw_stream0)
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
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_3.run(buf13, arg7_1, buf9, buf11, buf12, 14336, 9, stream=raw_stream0)
            assert_size_stride(arg8_1, (1024, 15, 3, 3), (135, 9, 3, 1))
            arg8_1 = copy_misaligned(arg8_1)
            buf14 = reinterpret_tensor(buf9, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf9  # reuse
            # Topologically Sorted Source Nodes: [getitem_11, rotated], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(arg8_1, buf14, 129024, stream=raw_stream0)
            del arg8_1
            buf15 = buf12; del buf12  # reuse
            # Topologically Sorted Source Nodes: [matmul_1, mul_8, add_6, rotated, getitem_11], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf13, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf14, (14336, 3, 3), (9, 3, 1), 0), out=buf15)
            assert_size_stride(arg10_1, (3, 3), (3, 1))
            arg10_1 = copy_misaligned(arg10_1)
            buf16 = buf14; del buf14  # reuse
            buf17 = buf13; del buf13  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated, directors, getitem_14, relative, getitem_15, transpose_1], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten.transpose]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_clone_expand_slice_transpose_view_5.run(arg10_1, buf15, buf16, buf17, 129024, stream=raw_stream0)
            buf18 = empty_strided_cuda((14336, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated, directors, getitem_14, relative, getitem_15, transpose_1], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf16, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf17, (14336, 3, 3), (9, 3, 1), 0), out=buf18)
            del buf16
            del buf17
            buf19 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative, transpose_2, sub_8, skew_2, getitem_16, vector, getitem_17, getitem_18], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_6.run(buf18, buf19, 43008, stream=raw_stream0)
            buf20 = reinterpret_tensor(buf11, (1024, 14, 1), (14, 1, 14336), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [relative, square_4, squared_1, lt_1, diagonal, sum_2, sub_9, cosine, gt, and_, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, clamp_min_1, sine, atan2, truediv_11, factor], Original ATen: [aten.view, aten.pow, aten.sum, aten.lt, aten.diagonal, aten.sub, aten.mul, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.clamp_min, aten.sqrt, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_7.run(buf19, buf18, buf20, 14336, stream=raw_stream0)
            del buf18
            assert_size_stride(arg1_1, (1024, 3, 4), (12, 4, 1))
            assert_size_stride(arg2_1, (1024, 1, 1), (1, 1, 1))
            assert_size_stride(arg0_1, (1024, 3, 4), (12, 4, 1))
            assert_size_stride(arg3_1, (1024, 1, 1), (1, 1, 1))
            arg1_1 = copy_misaligned(arg1_1)
            arg2_1 = copy_misaligned(arg2_1)
            arg0_1 = copy_misaligned(arg0_1)
            arg3_1 = copy_misaligned(arg3_1)
            buf21 = empty_strided_cuda((1024, 3, 4), (12, 4, 1), torch.float64)
            buf22 = empty_strided_cuda((1024, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub_1, sub, mul, activation, mul_1], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_8.run(arg1_1, arg2_1, arg0_1, arg3_1, buf21, buf22, 1024, 12, stream=raw_stream0)
            del arg0_1
            del arg1_1
            del arg2_1
            del arg3_1
            assert_size_stride(arg4_1, (3, 4), (4, 1))
            arg4_1 = copy_misaligned(arg4_1)
            buf23 = empty_strided_cuda((3072, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub_1, mul_1, strain, getattr_1], Original ATen: [aten.sub, aten.mul, aten.view, aten.permute, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf22, (3072, 4), (4, 1), 0), reinterpret_tensor(arg4_1, (4, 3), (1, 4), 0), out=buf23)
            del arg4_1
            del buf22
            assert_size_stride(arg9_1, (3, ), (1, ))
            assert_size_stride(arg5_1, (1024, 16, 3), (48, 3, 1))
            assert_size_stride(arg6_1, (1024, 16, 3), (48, 3, 1))
            arg9_1 = copy_misaligned(arg9_1)
            arg5_1 = copy_misaligned(arg5_1)
            arg6_1 = copy_misaligned(arg6_1)
            buf24 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand, getitem_4, getitem_5, mul_3, moved, position, getitem_12, getitem_13, edges], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_9.run(arg9_1, arg5_1, arg6_1, buf24, 46080, stream=raw_stream0)
            buf25 = empty_strided_cuda((1024, 14, 1), (14, 1, 14336), torch.float64)
            # Topologically Sorted Source Nodes: [lengths, stretch, getitem_19, getitem_20, add_9, joint_stretch, pow_1], Original ATen: [aten.linalg_vector_norm, aten.div, aten.slice, aten.add, aten.mul, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_linalg_vector_norm_mul_pow_slice_10.run(buf24, buf25, 14336, stream=raw_stream0)
            assert_size_stride(arg13_1, (1024, 14, 3), (42, 3, 1))
            arg13_1 = copy_misaligned(arg13_1)
            buf26 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_14, neg_3, kappa_1, strain, strain_1, getitem_1, getitem_2, add_1, curvature, zero, getitem_3, kappa, sub_10, mul_16, lengths, stretch, getitem_19, getitem_20, add_9, joint_stretch, pow_1, couple], Original ATen: [aten.mul, aten.neg, aten.div, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.zeros_like, aten.cat, aten.sub, aten.linalg_vector_norm, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_div_expand_linalg_vector_norm_mul_neg_pow_slice_sub_unsqueeze_view_zeros_like_11.run(arg13_1, buf19, buf20, buf23, buf25, buf26, 43008, stream=raw_stream0)
            del arg13_1
            del buf25
            buf27 = empty_strided_cuda((1024, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_14, neg_3, kappa_1, cross, moment], Original ATen: [aten.mul, aten.neg, aten.div, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_cross_mul_neg_12.run(buf19, buf20, buf26, buf27, 43008, stream=raw_stream0)
            del buf19
            buf28 = empty_strided_cuda((1024, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated, directors], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg10_1, buf15, buf28, 138240, stream=raw_stream0)
            buf29 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [lengths, truediv_7], Original ATen: [aten.linalg_vector_norm, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_14.run(buf24, buf29, 46080, stream=raw_stream0)
            buf30 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated, directors, lengths, matmul_3, truediv_7, unsqueeze], Original ATen: [aten.expand, aten.view, aten.cat, aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf28, (15360, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf29, (15360, 3, 1), (3, 1, 0), 0), out=buf30)
            assert_size_stride(arg11_1, (3, ), (1, ))
            assert_size_stride(arg14_1, (1024, 1, 3), (3, 3, 1))
            assert_size_stride(arg12_1, (1024, 1, 3), (3, 3, 1))
            arg11_1 = copy_misaligned(arg11_1)
            arg14_1 = copy_misaligned(arg14_1)
            arg12_1 = copy_misaligned(arg12_1)
            buf31 = buf29; del buf29  # reuse
            buf33 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            buf37 = empty_strided_cuda((1024, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [strain, strain_1, zero, lengths, stretch, matmul_3, tangent, mul_9, sigma_1, sigma, axial, sub_6, stress, mul_19, momentum], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.squeeze, aten.mul, aten.sub, aten.stack, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_div_expand_linalg_vector_norm_mul_select_squeeze_stack_sub_unsqueeze_view_zeros_like_15.run(buf24, buf30, arg11_1, buf23, arg14_1, arg7_1, arg12_1, buf31, buf33, buf37, 46080, stream=raw_stream0)
            del arg11_1
            del buf23
            buf34 = empty_strided_cuda((1024, 15, 1), (15, 1, 15360), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_21, getitem_22, delta_v, mul_20, sum_4], Original ATen: [aten.slice, aten.sub, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_sub_sum_16.run(buf24, arg6_1, buf34, 15360, stream=raw_stream0)
            buf38 = empty_strided_cuda((15360, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stress, transpose, matmul_4, unsqueeze_1], Original ATen: [aten.mul, aten.transpose, aten.view, aten.unsqueeze, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf28, (15360, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf37, (15360, 3, 1), (3, 1, 0), 0), out=buf38)
            buf32 = buf37; del buf37  # reuse
            buf35 = buf32; del buf32  # reuse
            buf41 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            buf39 = reinterpret_tensor(buf41, (1024, 15, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [lengths, stretch, pad_2, pad_3, sub_11, pad_4, add_10, pad_5, torques, matmul_3, tangent, cross_1, stress, mul_18, torques_1, cross_2, add_13, mul_21, stretch_rate, mul_22, truediv_16, torques_2, matmul_4, squeeze_1, truediv_8], Original ATen: [aten.linalg_vector_norm, aten.div, aten.constant_pad_nd, aten.sub, aten.add, aten.view, aten.squeeze, aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_17.run(buf35, buf26, buf27, buf30, arg12_1, buf31, buf33, arg7_1, buf34, buf24, buf38, buf39, 46080, stream=raw_stream0)
            del arg12_1
            del buf26
            del buf27
            del buf30
            del buf31
            del buf33
            del buf34
            assert_size_stride(arg18_1, (1024, 1, 3), (3, 3, 1))
            arg18_1 = copy_misaligned(arg18_1)
            buf36 = reinterpret_tensor(buf38, (1024, 15, 3), (45, 3, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [zeros_like_3, lengths, stretch, mul_25, mul_26, truediv_18, add_17, pow_2, omega, getitem_26, omega_1], Original ATen: [aten.zeros_like, aten.linalg_vector_norm, aten.div, aten.mul, aten.add, aten.pow, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_18.run(arg7_1, buf35, buf24, arg14_1, arg18_1, buf36, 46080, stream=raw_stream0)
            del arg14_1
            del arg18_1
            del arg7_1
            del buf24
            del buf35
            buf40 = reinterpret_tensor(buf41, (1024, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [lengths, stretch, matmul_4, squeeze_1, truediv_8, pad], Original ATen: [aten.linalg_vector_norm, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_div_linalg_vector_norm_squeeze_view_19.run(buf40, 3072, stream=raw_stream0)
            assert_size_stride(arg15_1, (1024, 16, 1), (16, 1, 1))
            assert_size_stride(arg16_1, (3, ), (1, ))
            assert_size_stride(arg17_1, (1024, 1, 1), (1, 1, 1))
            arg15_1 = copy_misaligned(arg15_1)
            arg16_1 = copy_misaligned(arg16_1)
            arg17_1 = copy_misaligned(arg17_1)
            buf42 = empty_strided_cuda((1024, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [zeros_like_2, pad_1, forces, truediv_17, add_15, mul_23, add_16, velocity, getitem_24, velocity_1], Original ATen: [aten.zeros_like, aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_20.run(arg6_1, buf41, buf39, arg15_1, arg16_1, arg17_1, buf42, 49152, stream=raw_stream0)
            del arg15_1
            del arg16_1
            del arg17_1
            del buf39
            del buf40
            buf43 = buf41; del buf41  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_4, getitem_5, mul_3, moved, position, expand_2, getitem_27, getitem_28, mul_28, moved_1, position_1], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_21.run(arg9_1, arg5_1, arg6_1, buf42, buf43, 49152, stream=raw_stream0)
            del arg5_1
            del arg6_1
            del arg9_1
            buf53 = reinterpret_tensor(buf15, (1024, 14, 9), (126, 9, 1), 0); del buf15  # reuse
            buf44 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, zero_2, skew_3, neg_4, neg_5, neg_6], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_0.run(buf44, 14336, stream=raw_stream0)
            buf45 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 1)  # alias
            buf47 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 3)  # alias
            buf46 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 2)  # alias
            buf50 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 6)  # alias
            buf49 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 5)  # alias
            buf51 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 7)  # alias
            buf55 = reinterpret_tensor(buf20, (1024, 14, 1, 1), (14, 1, 14336, 14336), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, square_6, sum_5, squared_2, small_1, clamp_min_2, angle_1, zero_2, skew_3, neg_4, neg_5, neg_6, truediv_22, sub_14, square_8, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.clamp_min, aten.sqrt, aten.zeros_like, aten.stack, aten.neg, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_1.run(buf36, buf45, buf47, buf46, buf50, buf49, buf51, buf55, 14336, stream=raw_stream0)
            buf48 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, zero_2, skew_3, neg_4, neg_5, neg_6], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf48, 14336, stream=raw_stream0)
            buf52 = reinterpret_tensor(buf53, (1024, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, unbind_1, zero_2, skew_3, neg_4, neg_5, neg_6], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.stack, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_2.run(buf52, 14336, stream=raw_stream0)
            del buf44
            del buf45
            del buf46
            del buf47
            del buf48
            del buf49
            del buf50
            del buf51
            del buf52
            buf56 = empty_strided_cuda((14336, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_4, matmul_6], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf53, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf53, (14336, 3, 3), (9, 3, 1), 0), out=buf56)
            buf54 = empty_strided_cuda((1024, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf57 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [getitem_29, mul_29, identity_1, square_6, sum_5, squared_2, small_1, truediv_19, sub_13, square_7, truediv_20, add_19, clamp_min_2, angle_1, sin_2, truediv_21, first_1, skew_4, mul_32, add_21, matmul_6, mul_33, add_22], Original ATen: [aten.slice, aten.mul, aten.eye, aten.pow, aten.sum, aten.unsqueeze, aten.lt, aten.div, aten.rsub, aten.add, aten.clamp_min, aten.sqrt, aten.sin, aten.where, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_3.run(buf57, buf36, buf53, buf55, buf56, 14336, 9, stream=raw_stream0)
            del buf55
            buf58 = reinterpret_tensor(buf56, (1024, 14, 3, 3), (126, 9, 3, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [getitem_34, rotated_1], Original ATen: [aten.slice, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_slice_4.run(buf28, buf58, 129024, stream=raw_stream0)
            buf59 = reinterpret_tensor(buf53, (14336, 3, 3), (9, 3, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [matmul_6, mul_33, add_22, rotated_1, getitem_34], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.clone, aten._unsafe_view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf57, (14336, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf58, (14336, 3, 3), (9, 3, 1), 0), out=buf59)
            del buf57
            del buf58
            buf60 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [expand_3, rotated_1, directors_1], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_13.run(arg10_1, buf59, buf60, 138240, stream=raw_stream0)
            del arg10_1
            del buf59
            assert_size_stride(arg19_1, (1024, ), (1, ))
            arg19_1 = copy_misaligned(arg19_1)
            buf61 = empty_strided_cuda((1024, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [add_23], Original ATen: [aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_22.run(arg19_1, buf61, 1024, stream=raw_stream0)
            del arg19_1
        return (buf43, buf60, buf42, buf36, buf21, buf61, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((1024, 3, 4), (12, 4, 1), device='cuda:0', dtype=torch.float64)
    arg1_1 = rand_strided((1024, 3, 4), (12, 4, 1), device='cuda:0', dtype=torch.float64)
    arg2_1 = rand_strided((1024, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    arg3_1 = rand_strided((1024, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((3, 4), (4, 1), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((1024, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float64)
    arg6_1 = rand_strided((1024, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float64)
    arg7_1 = rand_strided((1024, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float64)
    arg8_1 = rand_strided((1024, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float64)
    arg9_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg10_1 = rand_strided((3, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    arg11_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg12_1 = rand_strided((1024, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    arg13_1 = rand_strided((1024, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float64)
    arg14_1 = rand_strided((1024, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    arg15_1 = rand_strided((1024, 16, 1), (16, 1, 1), device='cuda:0', dtype=torch.float64)
    arg16_1 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    arg17_1 = rand_strided((1024, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    arg18_1 = rand_strided((1024, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    arg19_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float64)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
