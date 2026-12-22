# AOT ID: ['21_forward']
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/fb/cfba5pz3n3gzyq23prdfn5ojllbqlirjplwrogtqpwpezwx2h2ng.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, mul_1], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   mul => mul
#   mul_1 => mul_1
#   sub => sub
#   sub_1 => sub_1
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %mul_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add), kwargs = {})
#   return %mul_1
triton_poi_fused_add_mul_sub_0 = async_compile.triton('triton_poi_fused_add_mul_sub_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp3 * tmp10
    tl.store(out_ptr0 + (x0), tmp11, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/pz/cpz5dbal7xknmwwhho2jl2fbxfpdd2tidtlorqlxa56xnaut3h4q.py
# Topologically Sorted Source Nodes: [strain, strain_1, axial, zero, sigma], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select, aten.zeros_like, aten.stack]
# Source node to ATen node mapping:
#   axial => select
#   sigma => cat, unsqueeze_1, unsqueeze_3
#   strain => view_1
#   strain_1 => clone, expand, unsqueeze, view_2
#   zero => full
# Graph fragment:
#   %view_1 : Tensor "f64[1, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 3, 3]), kwargs = {})
#   %unsqueeze : Tensor "f64[1, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %expand : Tensor "f64[1, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [1, 3, 5, 3]), kwargs = {})
#   %clone : Tensor "f64[1, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 15, 3]), kwargs = {})
#   %select : Tensor "f64[1, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_2, 2, 0), kwargs = {})
#   %full : Tensor "f64[1, 15][15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_1 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1, 15, 1][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select, 2), kwargs = {})
#   %cat : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_1, %unsqueeze_1, %unsqueeze_3], -1), kwargs = {})
#   return %buf2
triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1 = async_compile.triton('triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (3*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/cw/ccwdgd5bupeyj2kxfl65ck3cmss7jjum5ljs3jjfcgwnxkkbt5yi.py
# Topologically Sorted Source Nodes: [strain, strain_1, axial, zero, sigma], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select, aten.zeros_like, aten.stack]
# Source node to ATen node mapping:
#   axial => select
#   sigma => cat, unsqueeze_1, unsqueeze_3
#   strain => view_1
#   strain_1 => clone, expand, unsqueeze, view_2
#   zero => full
# Graph fragment:
#   %view_1 : Tensor "f64[1, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 3, 3]), kwargs = {})
#   %unsqueeze : Tensor "f64[1, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %expand : Tensor "f64[1, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [1, 3, 5, 3]), kwargs = {})
#   %clone : Tensor "f64[1, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 15, 3]), kwargs = {})
#   %select : Tensor "f64[1, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_2, 2, 0), kwargs = {})
#   %full : Tensor "f64[1, 15][15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_1 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1, 15, 1][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select, 2), kwargs = {})
#   %cat : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_1, %unsqueeze_1, %unsqueeze_3], -1), kwargs = {})
#   return %buf3
triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2 = async_compile.triton('triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (3*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/hd/chdc4yaronneguwnffclbkodovsgun7onrfxypfyx6y4slnnjpy7.py
# Topologically Sorted Source Nodes: [strain, strain_1, axial, zero, sigma], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select, aten.zeros_like, aten.stack]
# Source node to ATen node mapping:
#   axial => select
#   sigma => cat, unsqueeze_1, unsqueeze_3
#   strain => view_1
#   strain_1 => clone, expand, unsqueeze, view_2
#   zero => full
# Graph fragment:
#   %mm : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=mm]
#   %view_1 : Tensor "f64[1, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 3, 3]), kwargs = {})
#   %unsqueeze : Tensor "f64[1, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %expand : Tensor "f64[1, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [1, 3, 5, 3]), kwargs = {})
#   %clone : Tensor "f64[1, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 15, 3]), kwargs = {})
#   %select : Tensor "f64[1, 15][45, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%view_2, 2, 0), kwargs = {})
#   %full : Tensor "f64[1, 15][15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_1 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full, 2), kwargs = {})
#   %unsqueeze_3 : Tensor "f64[1, 15, 1][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select, 2), kwargs = {})
#   %cat : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_1, %unsqueeze_1, %unsqueeze_3], -1), kwargs = {})
#   return %buf4
triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3 = async_compile.triton('triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 72}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*(x0 // 5)), xmask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (3*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/c6/cc6pw7fxlt3f7wmxgfdbpvgfrmqqwff36vofplfwj4ymgvy2tx4g.py
# Topologically Sorted Source Nodes: [strain, strain_1, getitem_1, getitem_2, add_1, curvature], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
# Source node to ATen node mapping:
#   add_1 => add_1
#   curvature => mul_2
#   getitem_1 => slice_1, slice_2
#   getitem_2 => slice_3, slice_4
#   strain => view_1
#   strain_1 => clone, expand, unsqueeze, view_2
# Graph fragment:
#   %mm : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=mm]
#   %view_1 : Tensor "f64[1, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 3, 3]), kwargs = {})
#   %unsqueeze : Tensor "f64[1, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %expand : Tensor "f64[1, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [1, 3, 5, 3]), kwargs = {})
#   %clone : Tensor "f64[1, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 15, 3]), kwargs = {})
#   %slice_1 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_2, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "f64[1, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_1, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_3 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_2, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_4 : Tensor "f64[1, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 1, 9223372036854775807), kwargs = {})
#   %add_1 : Tensor "f64[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_2, %slice_4), kwargs = {})
#   %mul_2 : Tensor "f64[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.5), kwargs = {})
#   return %mul_2
triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 592}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 28
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2)
    x1 = xindex // 2
    tmp0 = tl.load(in_ptr0 + (1 + x0 + 3*(x1 // 5)), xmask)
    tmp1 = tl.load(in_ptr0 + (1 + x0 + 3*((1 + x1) // 5)), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.5, tl.float64)
    tmp4 = tmp2 * tmp3
    tl.store(out_ptr0 + (x0 + 3*x1), tmp4, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/nn/cnn26bhwpcaphsho7z34ceuvoroa7ua7lk3x7z7ah3o32e45rtlj.py
# Topologically Sorted Source Nodes: [strain, strain_1, zero, getitem_1, getitem_2, add_1, curvature, getitem_3, kappa], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.slice, aten.add, aten.mul, aten.cat]
# Source node to ATen node mapping:
#   add_1 => add_1
#   curvature => mul_2
#   getitem_1 => slice_1, slice_2
#   getitem_2 => slice_3, slice_4
#   getitem_3 => slice_5, unsqueeze_4
#   kappa => cat_1
#   strain => view_1
#   strain_1 => clone, expand, unsqueeze, view_2
#   zero => full
# Graph fragment:
#   %view_1 : Tensor "f64[1, 3, 3][9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 3, 3]), kwargs = {})
#   %unsqueeze : Tensor "f64[1, 3, 1, 3][9, 3, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_1, 2), kwargs = {})
#   %expand : Tensor "f64[1, 3, 5, 3][9, 3, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze, [1, 3, 5, 3]), kwargs = {})
#   %clone : Tensor "f64[1, 3, 5, 3][45, 15, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   %view_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 15, 3]), kwargs = {})
#   %full : Tensor "f64[1, 15][15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.full.default](args = ([1, 15], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_1 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_2, 1, 0, -1), kwargs = {})
#   %slice_2 : Tensor "f64[1, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_1, 2, 1, 9223372036854775807), kwargs = {})
#   %slice_3 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%view_2, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_4 : Tensor "f64[1, 14, 2][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_3, 2, 1, 9223372036854775807), kwargs = {})
#   %add_1 : Tensor "f64[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_2, %slice_4), kwargs = {})
#   %mul_2 : Tensor "f64[1, 14, 2][28, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.5), kwargs = {})
#   %slice_5 : Tensor "f64[1, 14][15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%full, 1, 0, -1), kwargs = {})
#   %unsqueeze_4 : Tensor "f64[1, 14, 1][15, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%slice_5, 2), kwargs = {})
#   %cat_1 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%mul_2, %unsqueeze_4], -1), kwargs = {})
#   return %buf7
triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5 = async_compile.triton('triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (3*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/gr/cgrkwemwsx744gqk2vl24myfl4rrqllfaepz4hur24x53q5urqdj.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4], Original ATen: [aten.slice, aten.mul]
# Source node to ATen node mapping:
#   getitem_6 => slice_8
#   mul_4 => mul_5
# Graph fragment:
#   %primals_9 : Tensor "f64[1, 15, 3][s92, 3, 1]cuda:0" = PlaceHolder[target=primals_9]
#   %slice_8 : Tensor "f64[1, 14, 3][s92, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_9, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
#   return %mul_5
triton_poi_fused_mul_slice_6 = async_compile.triton('triton_poi_fused_mul_slice_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_slice_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_slice_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + x0), xmask)
    tmp1 = tl.full([1], -4e-05, tl.float64)
    tmp2 = tmp0 * tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/4z/c4zzhbdfhlbh7b2wiswlf4cdu3vyjuudxvksjqbspsjd46jhor2d.py
# Topologically Sorted Source Nodes: [unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.unbind, aten.zeros_like, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8
#   unbind => unbind
#   zero_1 => full_1
# Graph fragment:
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_5, -1), kwargs = {})
#   %full_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_2,), kwargs = {})
#   %neg_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem,), kwargs = {})
#   %neg_2 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_1,), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=11] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 2), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 2), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 2), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 2), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_5, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_5], -1), kwargs = {})
#   return %buf10
triton_poi_fused_neg_stack_unbind_zeros_like_7 = async_compile.triton('triton_poi_fused_neg_stack_unbind_zeros_like_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_neg_stack_unbind_zeros_like_7', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_stack_unbind_zeros_like_7(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (9*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/kv/ckvmto4lpiaoaqnbg4o3bjhrrs2fb4ui4aprmktadchvegyx2xy2.py
# Topologically Sorted Source Nodes: [unbind, zero_1, neg, neg_1, neg_2, skew, square, sum_1, squared, small], Original ATen: [aten.unbind, aten.zeros_like, aten.neg, aten.stack, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
# Source node to ATen node mapping:
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8
#   small => lt
#   square => pow_1
#   squared => unsqueeze_14, unsqueeze_15
#   sum_1 => sum_1
#   unbind => unbind
#   zero_1 => full_1
# Graph fragment:
#   %mul_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_5]
#   %sum_1 : Tensor "f64[1, 14][14, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_5, -1), kwargs = {})
#   %full_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_2,), kwargs = {})
#   %neg_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem,), kwargs = {})
#   %neg_2 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_1,), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=11] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 2), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 2), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 2), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 2), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_5, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_5], -1), kwargs = {})
#   %pow_1 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_5, 2), kwargs = {})
#   %sum_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1]), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, 2), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, 3), kwargs = {})
#   %lt : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   return %buf11,%buf13,%buf12,%buf16,%buf15,%buf17,%sum_1,%lt
triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8 = async_compile.triton('triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 8, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 252}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = -tmp0
    tmp3 = -tmp2
    tmp5 = -tmp4
    tmp6 = tmp4 * tmp4
    tmp7 = tmp2 * tmp2
    tmp8 = tmp6 + tmp7
    tmp9 = tmp0 * tmp0
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 1e-06, tl.float64)
    tmp12 = tmp10 < tmp11
    tl.store(out_ptr0 + (9*x0), tmp1, xmask)
    tl.store(out_ptr1 + (9*x0), tmp0, xmask)
    tl.store(out_ptr2 + (9*x0), tmp2, xmask)
    tl.store(out_ptr3 + (9*x0), tmp3, xmask)
    tl.store(out_ptr4 + (9*x0), tmp5, xmask)
    tl.store(out_ptr5 + (9*x0), tmp4, xmask)
    tl.store(out_ptr6 + (x0), tmp10, xmask)
    tl.store(out_ptr7 + (x0), tmp12, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/t4/ct4kf62fxlo63mjri6capikjwbkcu2x2f6gwz62ajmuh7vxpkilr.py
# Topologically Sorted Source Nodes: [unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.unbind, aten.zeros_like, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8
#   unbind => unbind
#   zero_1 => full_1
# Graph fragment:
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_5, -1), kwargs = {})
#   %full_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %neg : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_2,), kwargs = {})
#   %neg_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem,), kwargs = {})
#   %neg_2 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_1,), kwargs = {})
#   %unsqueeze_5 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=11] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %unsqueeze_6 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 2), kwargs = {})
#   %unsqueeze_7 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_1, 2), kwargs = {})
#   %unsqueeze_8 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 2), kwargs = {})
#   %unsqueeze_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 2), kwargs = {})
#   %unsqueeze_11 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_2, 2), kwargs = {})
#   %unsqueeze_12 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 2), kwargs = {})
#   %cat_2 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_5, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_5], -1), kwargs = {})
#   return %buf14
triton_poi_fused_neg_stack_unbind_zeros_like_9 = async_compile.triton('triton_poi_fused_neg_stack_unbind_zeros_like_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_neg_stack_unbind_zeros_like_9', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_neg_stack_unbind_zeros_like_9(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (9*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/2j/c2jf4s75qhbipibnoheeguzjzqrn6sflm6nijfg2ntprpuao72a5.py
# Topologically Sorted Source Nodes: [skew_1, square, sum_1, squared, clamp_min, angle, truediv, sub_2, square_1, truediv_1, add_3, sin, truediv_2, first, truediv_3, sub_3, truediv_4, add_4, mul_5, sin_1, truediv_5, square_3, mul_6, second, identity, mul_7, add_5, matmul_1, mul_8, add_6], Original ATen: [aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul, aten.eye]
# Source node to ATen node mapping:
#   add_3 => add_3
#   add_4 => add_4
#   add_5 => add_5
#   add_6 => add_6
#   angle => sqrt
#   clamp_min => clamp_min
#   first => where
#   identity => convert_element_type, eq, iota, unsqueeze_16
#   matmul_1 => view_6
#   mul_5 => mul_6
#   mul_6 => mul_7
#   mul_7 => mul_8
#   mul_8 => mul_9
#   second => where_1
#   sin => sin
#   sin_1 => sin_1
#   skew_1 => view_3
#   square => pow_1
#   square_1 => pow_2
#   square_3 => pow_4
#   squared => unsqueeze_14, unsqueeze_15
#   sub_2 => sub_2
#   sub_3 => sub_3
#   sum_1 => sum_1
#   truediv => div
#   truediv_1 => div_1
#   truediv_2 => div_2
#   truediv_3 => div_3
#   truediv_4 => div_4
#   truediv_5 => div_5
# Graph fragment:
#   %lt : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=lt]
#   %sum_1 : Tensor "f64[1, 14][14, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %cat_2 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_2]
#   %bmm : Tensor "f64[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm]
#   %view_3 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_2, [1, 14, 3, 3]), kwargs = {})
#   %pow_1 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_5, 2), kwargs = {})
#   %sum_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1]), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, 2), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, 3), kwargs = {})
#   %clamp_min : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %sqrt : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min,), kwargs = {})
#   %div : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_15, 6), kwargs = {})
#   %sub_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div), kwargs = {})
#   %pow_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_15, 2), kwargs = {})
#   %div_1 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_2, 120), kwargs = {})
#   %add_3 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_2, %div_1), kwargs = {})
#   %sin : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt,), kwargs = {})
#   %div_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin, %sqrt), kwargs = {})
#   %where : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %add_3, %div_2), kwargs = {})
#   %div_3 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_15, 24), kwargs = {})
#   %sub_3 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.5, %div_3), kwargs = {})
#   %div_4 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_2, 720), kwargs = {})
#   %add_4 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_3, %div_4), kwargs = {})
#   %mul_6 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt, 0.5), kwargs = {})
#   %sin_1 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_6,), kwargs = {})
#   %div_5 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_1, %sqrt), kwargs = {})
#   %pow_4 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_5, 2), kwargs = {})
#   %mul_7 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_4, 2), kwargs = {})
#   %where_1 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %add_4, %mul_7), kwargs = {})
#   %iota : Tensor "u8[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_16 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %eq : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_16, %iota), kwargs = {})
#   %convert_element_type : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=11] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float64), kwargs = {})
#   %mul_8 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %view_3), kwargs = {})
#   %add_5 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, %mul_8), kwargs = {})
#   %view_6 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1, 14, 3, 3]), kwargs = {})
#   %mul_9 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %view_6), kwargs = {})
#   %add_6 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %mul_9), kwargs = {})
#   return %expand_3
triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10 = async_compile.triton('triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 126, 'x': 4032}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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
    tmp6 = tl.load(in_ptr0 + (y0), ymask, eviction_policy='evict_last').to(tl.int1)
    tmp7 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr2 + (x3 + 9*y0), xmask & ymask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr3 + (x3 + 9*y0), xmask & ymask, eviction_policy='evict_last')
    tmp0 = x2
    tmp1 = tmp0.to(tl.int16).to(tl.uint8)
    tmp2 = x1
    tmp3 = tmp2.to(tl.int16).to(tl.uint8)
    tmp4 = tmp1 == tmp3
    tmp5 = tmp4.to(tl.float64)
    tmp8 = tl.full([1, 1], 0.16666666666666666, tl.float64)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.full([1, 1], 1.0, tl.float64)
    tmp11 = tmp10 - tmp9
    tmp12 = tmp7 * tmp7
    tmp13 = tl.full([1, 1], 0.008333333333333333, tl.float64)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp11 + tmp14
    tmp16 = tl.full([1, 1], 1e-06, tl.float64)
    tmp17 = triton_helpers.maximum(tmp7, tmp16)
    tmp18 = libdevice.sqrt(tmp17)
    tmp19 = libdevice.sin(tmp18)
    tmp20 = (tmp19 / tmp18)
    tmp21 = tl.where(tmp6, tmp15, tmp20)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp5 + tmp23
    tmp25 = tl.full([1, 1], 0.041666666666666664, tl.float64)
    tmp26 = tmp7 * tmp25
    tmp27 = tl.full([1, 1], 0.5, tl.float64)
    tmp28 = tmp27 - tmp26
    tmp29 = tl.full([1, 1], 0.001388888888888889, tl.float64)
    tmp30 = tmp12 * tmp29
    tmp31 = tmp28 + tmp30
    tmp32 = tmp18 * tmp27
    tmp33 = libdevice.sin(tmp32)
    tmp34 = (tmp33 / tmp18)
    tmp35 = tmp34 * tmp34
    tmp36 = tl.full([1, 1], 2.0, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tl.where(tmp6, tmp31, tmp37)
    tmp40 = tmp38 * tmp39
    tmp41 = tmp24 + tmp40
    tl.store(out_ptr0 + (x3 + 9*y0), tmp41, xmask & ymask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/2g/c2gabnmv3wgnb5ben7ku3rd4jxtskgr6jj2fzyq4kxflg5vzdajb.py
# Topologically Sorted Source Nodes: [getitem_4, getitem_5, mul_3, moved, expand, position], Original ATen: [aten.slice, aten.mul, aten.add, aten.expand, aten.cat]
# Source node to ATen node mapping:
#   expand => expand_5
#   getitem_4 => slice_6
#   getitem_5 => slice_7
#   moved => add_2
#   mul_3 => mul_3
#   position => cat_3
# Graph fragment:
#   %primals_11 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_11]
#   %primals_6 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_6]
#   %primals_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %slice_6 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_7 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_3 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_7, 4e-05), kwargs = {})
#   %add_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_6, %mul_3), kwargs = {})
#   %expand_5 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.expand.default](args = (%primals_11, [1, 1, 3]), kwargs = {})
#   %cat_3 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_2], 1), kwargs = {})
#   return %cat_3
triton_poi_fused_add_cat_expand_mul_slice_11 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_11', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1560}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_11(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1)), tmp6 & xmask, other=0.0)
    tmp10 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1)), tmp6 & xmask, other=0.0)
    tmp11 = tl.full([1], 4e-05, tl.float64)
    tmp12 = tmp10 * tmp11
    tmp13 = tmp9 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp6, tmp13, tmp14)
    tmp16 = tl.where(tmp4, tmp5, tmp15)
    tl.store(out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/lb/clbsmxankap5k25zzok5hixqdnpnslsx7d4fkogupcocgbhykmyk.py
# Topologically Sorted Source Nodes: [rotated, expand_1, directors], Original ATen: [aten.view, aten.expand, aten.cat]
# Source node to ATen node mapping:
#   directors => cat_4
#   expand_1 => expand_6
#   rotated => view_9
# Graph fragment:
#   %primals_12 : Tensor "f64[3, 3][3, 1]cuda:0" = PlaceHolder[target=primals_12]
#   %bmm_1 : Tensor "f64[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_9 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1, 14, 3, 3]), kwargs = {})
#   %expand_6 : Tensor "f64[1, 1, 3, 3][9, 9, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.expand.default](args = (%primals_12, [1, 1, 3, 3]), kwargs = {})
#   %cat_4 : Tensor "f64[1, 15, 3, 3][135, 9, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_6, %view_9], 1), kwargs = {})
#   return %expand_7
triton_poi_fused_cat_expand_view_12 = async_compile.triton('triton_poi_fused_cat_expand_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_expand_view_12', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3240}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_view_12(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 135
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 9
    x0 = (xindex % 9)
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + 9*((-1) + x1)), tmp6 & xmask, other=0.0)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tl.store(out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/fj/cfjwg6rn3mb2zcaubsic5etuaw35gutjzrmuddtmj2fs4in7jxjx.py
# Topologically Sorted Source Nodes: [getitem_5, getitem_22, delta_v], Original ATen: [aten.slice, aten.sub]
# Source node to ATen node mapping:
#   delta_v => sub_14
#   getitem_22 => slice_17
#   getitem_5 => slice_7
# Graph fragment:
#   %primals_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %slice_7 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_7, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_17 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_7, 1, 0, -1), kwargs = {})
#   %sub_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_7, %slice_17), kwargs = {})
#   return %sub_14
triton_poi_fused_slice_sub_13 = async_compile.triton('triton_poi_fused_slice_sub_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_slice_sub_13', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_slice_sub_13(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 - tmp1
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/lo/clolfgiwrjzqxbhb6wefbirvnyrl5btlaxq2avtdt2r4r2o7i7kn.py
# Topologically Sorted Source Nodes: [getitem_12, getitem_13, edges, lengths, mul_20, sum_4, mul_21, stretch_rate], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
# Source node to ATen node mapping:
#   edges => sub_4
#   getitem_12 => slice_10
#   getitem_13 => slice_11
#   lengths => pow_5, pow_6, sum_2
#   mul_20 => mul_25
#   mul_21 => mul_26
#   stretch_rate => div_15
#   sum_4 => sum_5
# Graph fragment:
#   %cat_3 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %sub_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_14]
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_6]
#   %sum_5 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_5]
#   %mul_26 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_26]
#   %slice_10 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_11 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 0, -1), kwargs = {})
#   %sub_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_10, %slice_11), kwargs = {})
#   %pow_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %mul_25 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %sub_14), kwargs = {})
#   %sum_5 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_25, [-1], True), kwargs = {})
#   %mul_26 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %div_15 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_5, %mul_26), kwargs = {})
#   return %pow_6,%sum_5,%mul_26,%div_15
triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14 = async_compile.triton('triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 720}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14(in_out_ptr0, in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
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
    tmp15 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp3 = tmp2 * tmp2
    tmp6 = tmp4 - tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tmp3 + tmp7
    tmp11 = tmp9 - tmp10
    tmp12 = tmp11 * tmp11
    tmp13 = tmp8 + tmp12
    tmp14 = libdevice.sqrt(tmp13)
    tmp16 = tmp2 * tmp15
    tmp18 = tmp6 * tmp17
    tmp19 = tmp16 + tmp18
    tmp21 = tmp11 * tmp20
    tmp22 = tmp19 + tmp21
    tmp23 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp24 = tmp14 * tmp23
    tmp25 = (tmp22 / tmp24)
    tl.store(out_ptr0 + (x0), tmp14, xmask)
    tl.store(out_ptr1 + (x0), tmp24, xmask)
    tl.store(in_out_ptr0 + (x0), tmp25, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/oq/coqxuqcq4acvraxbrrzd53ivx6n5gud5jqc2mdmvbu6ge5purygp.py
# Topologically Sorted Source Nodes: [getitem_12, getitem_13, edges, truediv_7], Original ATen: [aten.slice, aten.sub, aten.div]
# Source node to ATen node mapping:
#   edges => sub_4
#   getitem_12 => slice_10
#   getitem_13 => slice_11
#   truediv_7 => div_7
# Graph fragment:
#   %cat_3 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_6]
#   %slice_10 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_11 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 0, -1), kwargs = {})
#   %sub_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_10, %slice_11), kwargs = {})
#   %div_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_4, %pow_6), kwargs = {})
#   return %div_7
triton_poi_fused_div_slice_sub_15 = async_compile.triton('triton_poi_fused_div_slice_sub_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_slice_sub_15', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_slice_sub_15(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (3 + x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = (tmp2 / tmp3)
    tl.store(out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/x5/cx5ijqdx2qac6xeb62tyh7uwmy7zxw7w4rp3h7x5pif3x2jxgenv.py
# Topologically Sorted Source Nodes: [stretch, matmul_3, tangent, mul_9, sigma_1, sub_6, stress], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
# Source node to ATen node mapping:
#   matmul_3 => view_12
#   mul_9 => mul_10
#   sigma_1 => sub_5
#   stress => mul_11
#   stretch => div_6
#   sub_6 => sub_6
#   tangent => squeeze
# Graph fragment:
#   %primals_14 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_6]
#   %bmm_2 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %primals_13 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_13]
#   %cat : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat]
#   %div_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %view_12 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1, 15, 3, 1]), kwargs = {})
#   %squeeze : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_12, -1), kwargs = {})
#   %mul_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_6, %squeeze), kwargs = {})
#   %sub_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_10, %primals_13), kwargs = {})
#   %sub_6 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_5, %cat), kwargs = {})
#   %mul_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_14, %sub_6), kwargs = {})
#   return %mul_11
triton_poi_fused_div_mul_squeeze_sub_view_16 = async_compile.triton('triton_poi_fused_div_mul_squeeze_sub_view_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_mul_squeeze_sub_view_16', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1488}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_mul_squeeze_sub_view_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x2), xmask)
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr4 + (x2), xmask)
    tmp2 = tl.full([1], 50.76142131979695, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp5 = tmp3 * tmp4
    tmp7 = tmp5 - tmp6
    tmp9 = tmp7 - tmp8
    tmp10 = tmp0 * tmp9
    tl.store(out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ms/cmswp7ersgublcdvzj6one4hw6vud6f7xg4mktcncdtii7eqhsxi.py
# Topologically Sorted Source Nodes: [relative, transpose_2, sub_8, skew_2, getitem_16, getitem_17, getitem_18, vector], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
# Source node to ATen node mapping:
#   getitem_16 => select_1, select_2
#   getitem_17 => select_3, select_4
#   getitem_18 => select_5, select_6
#   relative => view_18
#   skew_2 => mul_12
#   sub_8 => sub_8
#   transpose_2 => permute_3
#   vector => cat_5, unsqueeze_19, unsqueeze_20, unsqueeze_21
# Graph fragment:
#   %bmm_4 : Tensor "f64[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %view_18 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1, 14, 3, 3]), kwargs = {})
#   %permute_3 : Tensor "f64[1, 14, 3, 3][126, 9, 1, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_18, [0, 1, 3, 2]), kwargs = {})
#   %sub_8 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_18, %permute_3), kwargs = {})
#   %mul_12 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, 0.5), kwargs = {})
#   %select_1 : Tensor "f64[1, 14, 3][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%mul_12, 2, 2), kwargs = {})
#   %select_2 : Tensor "f64[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_1, 2, 1), kwargs = {})
#   %select_3 : Tensor "f64[1, 14, 3][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%mul_12, 2, 0), kwargs = {})
#   %select_4 : Tensor "f64[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_3, 2, 2), kwargs = {})
#   %select_5 : Tensor "f64[1, 14, 3][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%mul_12, 2, 1), kwargs = {})
#   %select_6 : Tensor "f64[1, 14][126, 9]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%select_5, 2, 0), kwargs = {})
#   %unsqueeze_19 : Tensor "f64[1, 14, 1][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_2, 2), kwargs = {})
#   %unsqueeze_20 : Tensor "f64[1, 14, 1][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_4, 2), kwargs = {})
#   %unsqueeze_21 : Tensor "f64[1, 14, 1][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%select_6, 2), kwargs = {})
#   %cat_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_19, %unsqueeze_20, %unsqueeze_21], -1), kwargs = {})
#   return %cat_5
triton_poi_fused_mul_select_stack_sub_transpose_view_17 = async_compile.triton('triton_poi_fused_mul_select_stack_sub_transpose_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_select_stack_sub_transpose_view_17', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_select_stack_sub_transpose_view_17(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/5j/c5jhnbxxialmnxoaf2n4wtzplxopcbwwfd3pq4e5ibb4zpburbye.py
# Topologically Sorted Source Nodes: [relative, diagonal, sum_2, sub_9, cosine, square_4, squared_1, clamp_min_1, sine, lt_1, gt, and_, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, atan2, truediv_11, factor], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
# Source node to ATen node mapping:
#   add_7 => add_7
#   add_8 => add_8
#   and_ => bitwise_and
#   atan2 => atan2
#   clamp_min_1 => clamp_min_1
#   cosine => mul_13
#   diagonal => diagonal
#   factor => where_2
#   gt => gt
#   lt_1 => lt_1
#   mul_13 => mul_14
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
#   %bmm_4 : Tensor "f64[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %cat_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %mul_13 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0" = PlaceHolder[target=mul_13]
#   %bitwise_and : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0" = PlaceHolder[target=bitwise_and]
#   %view_18 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1, 14, 3, 3]), kwargs = {})
#   %diagonal : Tensor "f64[1, 14, 3][126, 9, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.diagonal.default](args = (%view_18, 0, -2, -1), kwargs = {})
#   %sum_3 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%diagonal, [-1], True), kwargs = {})
#   %sub_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_3, 1), kwargs = {})
#   %mul_13 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, 0.5), kwargs = {})
#   %pow_7 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_5, 2), kwargs = {})
#   %sum_4 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_7, [-1], True), kwargs = {})
#   %clamp_min_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_4, 2.2250738585072014e-308), kwargs = {})
#   %sqrt_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_1,), kwargs = {})
#   %lt_1 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%sum_4, 1e-06), kwargs = {})
#   %gt : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%mul_13, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt_1, %gt), kwargs = {})
#   %div_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_4, 6), kwargs = {})
#   %add_7 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_9, 1), kwargs = {})
#   %pow_8 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 2), kwargs = {})
#   %mul_14 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_8, 3), kwargs = {})
#   %div_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_14, 40), kwargs = {})
#   %add_8 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %div_10), kwargs = {})
#   %atan2 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_1, %mul_13), kwargs = {})
#   %div_11 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2, %sqrt_1), kwargs = {})
#   %where_2 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and, %add_8, %div_11), kwargs = {})
#   return %mul_13,%bitwise_and,%where_2
triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18 = async_compile.triton('triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*i1', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 476}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (9*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (4 + 9*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (8 + 9*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp5 = tl.full([1], 1.0, tl.float64)
    tmp6 = tmp4 - tmp5
    tmp7 = tl.full([1], 0.5, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp10 = tmp9 * tmp9
    tmp12 = tmp11 * tmp11
    tmp13 = tmp10 + tmp12
    tmp15 = tmp14 * tmp14
    tmp16 = tmp13 + tmp15
    tmp17 = tl.full([1], 1e-06, tl.float64)
    tmp18 = tmp16 < tmp17
    tmp19 = tl.full([1], 0.0, tl.float64)
    tmp20 = tmp8 > tmp19
    tmp21 = tmp18 & tmp20
    tmp22 = tl.full([1], 0.16666666666666666, tl.float64)
    tmp23 = tmp16 * tmp22
    tmp24 = tmp23 + tmp5
    tmp25 = tmp16 * tmp16
    tmp26 = tl.full([1], 3.0, tl.float64)
    tmp27 = tmp25 * tmp26
    tmp28 = tl.full([1], 0.025, tl.float64)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp24 + tmp29
    tmp31 = tl.full([1], 2.2250738585072014e-308, tl.float64)
    tmp32 = triton_helpers.maximum(tmp16, tmp31)
    tmp33 = libdevice.sqrt(tmp32)
    tmp34 = libdevice.atan2(tmp33, tmp8)
    tmp35 = (tmp34 / tmp33)
    tmp36 = tl.where(tmp21, tmp30, tmp35)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
    tl.store(out_ptr1 + (x0), tmp21, xmask)
    tl.store(out_ptr2 + (x0), tmp36, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ch/cchnxbksz4qes7id7bmvirreux5ulrim37opsluiwsaeu6el5ipp.py
# Topologically Sorted Source Nodes: [stretch, square_4, squared_1, clamp_min_1, sine, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, atan2, truediv_11, factor, mul_14, neg_3, kappa_1, getitem_19, getitem_20, add_9, joint_stretch, sub_10, mul_16, pow_1, couple], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
# Source node to ATen node mapping:
#   add_7 => add_7
#   add_8 => add_8
#   add_9 => add_9
#   atan2 => atan2
#   clamp_min_1 => clamp_min_1
#   couple => div_13
#   factor => where_2
#   getitem_19 => slice_14
#   getitem_20 => slice_15
#   joint_stretch => mul_16
#   kappa_1 => div_12
#   mul_13 => mul_14
#   mul_14 => mul_15
#   mul_16 => mul_17
#   neg_3 => neg_3
#   pow_1 => pow_9
#   sine => sqrt_1
#   square_4 => pow_7
#   square_5 => pow_8
#   squared_1 => sum_4
#   stretch => div_6
#   sub_10 => sub_10
#   truediv_10 => div_10
#   truediv_11 => div_11
#   truediv_9 => div_9
# Graph fragment:
#   %primals_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %cat_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %where_2 : Tensor "f64[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=where_2]
#   %cat_1 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_1]
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_6]
#   %div_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %pow_7 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_5, 2), kwargs = {})
#   %sum_4 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_7, [-1], True), kwargs = {})
#   %clamp_min_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_4, 2.2250738585072014e-308), kwargs = {})
#   %sqrt_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_1,), kwargs = {})
#   %div_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_4, 6), kwargs = {})
#   %add_7 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_9, 1), kwargs = {})
#   %pow_8 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 2), kwargs = {})
#   %mul_14 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_8, 3), kwargs = {})
#   %div_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_14, 40), kwargs = {})
#   %add_8 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %div_10), kwargs = {})
#   %atan2 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_1, %mul_13), kwargs = {})
#   %div_11 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2, %sqrt_1), kwargs = {})
#   %where_2 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and, %add_8, %div_11), kwargs = {})
#   %mul_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_5, %where_2), kwargs = {})
#   %neg_3 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_15,), kwargs = {})
#   %div_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_3, 0.019700000000000002), kwargs = {})
#   %slice_14 : Tensor "f64[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_15 : Tensor "f64[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 0, -1), kwargs = {})
#   %add_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_14, %slice_15), kwargs = {})
#   %mul_16 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, 0.5), kwargs = {})
#   %sub_10 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_12, %cat_1), kwargs = {})
#   %mul_17 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_15, %sub_10), kwargs = {})
#   %pow_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_16, 3), kwargs = {})
#   %div_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_17, %pow_9), kwargs = {})
#   return %div_13
triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19 = async_compile.triton('triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x2), xmask)
    tmp10 = tl.load(in_ptr4 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 * tmp2
    tmp4 = -tmp3
    tmp5 = tl.full([1], 50.76142131979695, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 - tmp7
    tmp9 = tmp0 * tmp8
    tmp11 = tmp10 * tmp5
    tmp13 = tmp12 * tmp5
    tmp14 = tmp11 + tmp13
    tmp15 = tl.full([1], 0.5, tl.float64)
    tmp16 = tmp14 * tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tmp17 * tmp16
    tmp19 = (tmp9 / tmp18)
    tl.store(out_ptr0 + (x2), tmp19, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/yo/cyoqfopjawanw7gs577dc55pmpvvq4gzjufrvup4givlfrg4ajke.py
# Topologically Sorted Source Nodes: [square_4, squared_1, clamp_min_1, sine, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, atan2, truediv_11, factor, mul_14, neg_3, kappa_1, cross, moment], Original ATen: [aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.linalg_cross]
# Source node to ATen node mapping:
#   add_7 => add_7
#   add_8 => add_8
#   atan2 => atan2
#   clamp_min_1 => clamp_min_1
#   cross => add_10, add_11, index, index_1, index_2, index_3, iota_2, mul_18, mul_19, remainder, remainder_1, sub_11
#   factor => where_2
#   kappa_1 => div_12
#   moment => mul_20
#   mul_13 => mul_14
#   mul_14 => mul_15
#   neg_3 => neg_3
#   sine => sqrt_1
#   square_4 => pow_7
#   square_5 => pow_8
#   squared_1 => sum_4
#   truediv_10 => div_10
#   truediv_11 => div_11
#   truediv_9 => div_9
# Graph fragment:
#   %cat_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %where_2 : Tensor "f64[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=where_2]
#   %div_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_13]
#   %pow_7 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_5, 2), kwargs = {})
#   %sum_4 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_7, [-1], True), kwargs = {})
#   %clamp_min_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_4, 2.2250738585072014e-308), kwargs = {})
#   %sqrt_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_1,), kwargs = {})
#   %div_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_4, 6), kwargs = {})
#   %add_7 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_9, 1), kwargs = {})
#   %pow_8 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 2), kwargs = {})
#   %mul_14 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_8, 3), kwargs = {})
#   %div_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_14, 40), kwargs = {})
#   %add_8 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %div_10), kwargs = {})
#   %atan2 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_1, %mul_13), kwargs = {})
#   %div_11 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2, %sqrt_1), kwargs = {})
#   %where_2 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and, %add_8, %div_11), kwargs = {})
#   %mul_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_5, %where_2), kwargs = {})
#   %neg_3 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_15,), kwargs = {})
#   %div_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_3, 0.019700000000000002), kwargs = {})
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %index : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_12, [None, None, %remainder]), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %index_1 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_13, [None, None, %remainder_1]), kwargs = {})
#   %mul_18 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index, %index_1), kwargs = {})
#   %index_2 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_12, [None, None, %remainder_1]), kwargs = {})
#   %index_3 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_13, [None, None, %remainder]), kwargs = {})
#   %mul_19 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_2, %index_3), kwargs = {})
#   %sub_11 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_18, %mul_19), kwargs = {})
#   %mul_20 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, 0.009850000000000001), kwargs = {})
#   return %mul_20
triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_20 = async_compile.triton('triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_20', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_20(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/fc/cfcqaj66cd572hw47zv6gfd3gqarwgyj62tvsoiykgz57jyn5mwd.py
# Topologically Sorted Source Nodes: [stretch, mul_19, momentum, mul_22, truediv_16, div_723], Original ATen: [aten.div, aten.mul]
# Source node to ATen node mapping:
#   div_723 => div_723
#   momentum => div_14
#   mul_19 => mul_24
#   mul_22 => mul_29
#   stretch => div_6
#   truediv_16 => div_16
# Graph fragment:
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %primals_9 : Tensor "f64[1, 15, 3][s92, 3, 1]cuda:0" = PlaceHolder[target=primals_9]
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_6]
#   %div_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_14]
#   %div_15 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_15]
#   %div_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %mul_24 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_16, %primals_9), kwargs = {})
#   %div_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_24, %div_6), kwargs = {})
#   %mul_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_14, %div_15), kwargs = {})
#   %div_16 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_29, %div_6), kwargs = {})
#   %div_723 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_16, %div_6), kwargs = {})
#   return %div_14,%div_723
triton_poi_fused_div_mul_21 = async_compile.triton('triton_poi_fused_div_mul_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_mul_21', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_mul_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp4 = tl.full([1], 50.76142131979695, tl.float64)
    tmp5 = tmp3 * tmp4
    tmp6 = (tmp2 / tmp5)
    tmp8 = tmp6 * tmp7
    tmp9 = (tmp8 / tmp5)
    tmp10 = (tmp9 / tmp5)
    tl.store(out_ptr0 + (x2), tmp6, xmask)
    tl.store(out_ptr1 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/7s/c7si7v6rf467pgckhxp3zvsqn6krf6gek2iwomwl7fvl456rve6h.py
# Topologically Sorted Source Nodes: [stretch, matmul_3, tangent, matmul_4, squeeze_1, truediv_8, cross, pad_2, pad_3, sub_11, pad_4, add_10, pad_5, torques, cross_1, mul_18, torques_1, cross_2, add_13, mul_22, truediv_16, torques_2, mul_25, mul_26, truediv_18, add_17, pow_2], Original ATen: [aten.div, aten.view, aten.squeeze, aten.linalg_cross, aten.constant_pad_nd, aten.sub, aten.add, aten.mul, aten.pow]
# Source node to ATen node mapping:
#   add_10 => add_14
#   add_13 => add_25
#   add_17 => add_29
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   cross_1 => index_4, index_5, index_6, index_7, mul_21, mul_22, sub_13
#   cross_2 => index_10, index_11, index_8, index_9, mul_27, mul_28, sub_15
#   matmul_3 => view_12
#   matmul_4 => view_15
#   mul_18 => mul_23
#   mul_22 => mul_29
#   mul_25 => mul_32
#   mul_26 => mul_33
#   pad_2 => constant_pad_nd_2
#   pad_3 => constant_pad_nd_3
#   pad_4 => constant_pad_nd_4
#   pad_5 => constant_pad_nd_5
#   pow_2 => pow_10
#   squeeze_1 => squeeze_1
#   stretch => div_6
#   sub_11 => sub_12
#   tangent => squeeze
#   torques => add_15
#   torques_1 => add_20
#   torques_2 => add_26
#   truediv_16 => div_16
#   truediv_18 => div_18
#   truediv_8 => div_8
# Graph fragment:
#   %bmm_3 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_3]
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_6]
#   %bmm_2 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %mul_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_11]
#   %div_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_13]
#   %mul_20 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_20]
#   %index_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_4]
#   %index_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_5]
#   %index_6 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_6]
#   %index_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_7]
#   %div_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_14]
#   %primals_9 : Tensor "f64[1, 15, 3][s92, 3, 1]cuda:0" = PlaceHolder[target=primals_9]
#   %add_20 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_20]
#   %index_8 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_8]
#   %index_9 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_9]
#   %index_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_10]
#   %index_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_11]
#   %div_15 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_15]
#   %mul_32 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_32]
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %primals_20 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_20]
#   %div_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %view_12 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1, 15, 3, 1]), kwargs = {})
#   %squeeze : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_12, -1), kwargs = {})
#   %view_15 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_1 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_15, -1), kwargs = {})
#   %div_8 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_1, %div_6), kwargs = {})
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %constant_pad_nd_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_13, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_3 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_13, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_12 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_2, %constant_pad_nd_3), kwargs = {})
#   %constant_pad_nd_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_20, [0, 0, 1, 0], 0.0), kwargs = {})
#   %add_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_12, %constant_pad_nd_4), kwargs = {})
#   %constant_pad_nd_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_20, [0, 0, 0, 1], 0.0), kwargs = {})
#   %add_15 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %constant_pad_nd_5), kwargs = {})
#   %index_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze, [None, None, %remainder]), kwargs = {})
#   %index_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_11, [None, None, %remainder_1]), kwargs = {})
#   %mul_21 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_4, %index_5), kwargs = {})
#   %index_6 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze, [None, None, %remainder_1]), kwargs = {})
#   %index_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_11, [None, None, %remainder]), kwargs = {})
#   %mul_22 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_6, %index_7), kwargs = {})
#   %sub_13 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_21, %mul_22), kwargs = {})
#   %mul_23 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, 0.019700000000000002), kwargs = {})
#   %add_20 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %mul_23), kwargs = {})
#   %index_8 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_14, [None, None, %remainder]), kwargs = {})
#   %index_9 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%primals_9, [None, None, %remainder_1]), kwargs = {})
#   %mul_27 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_8, %index_9), kwargs = {})
#   %index_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_14, [None, None, %remainder_1]), kwargs = {})
#   %index_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%primals_9, [None, None, %remainder]), kwargs = {})
#   %mul_28 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_10, %index_11), kwargs = {})
#   %sub_15 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_27, %mul_28), kwargs = {})
#   %add_25 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_20, %sub_15), kwargs = {})
#   %mul_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_14, %div_15), kwargs = {})
#   %div_16 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_29, %div_6), kwargs = {})
#   %add_26 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_25, %div_16), kwargs = {})
#   %mul_32 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_26, 8e-05), kwargs = {})
#   %mul_33 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, %div_6), kwargs = {})
#   %div_18 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_33, %primals_16), kwargs = {})
#   %add_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_9, %div_18), kwargs = {})
#   %pow_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%primals_20, %div_6), kwargs = {})
#   return %div_8,%index_4,%index_5,%index_6,%index_7,%add_20,%index_8,%index_9,%index_10,%index_11,%mul_32,%add_29,%pow_10
triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_pow_squeeze_sub_view_22 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_pow_squeeze_sub_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_pow_squeeze_sub_view_22', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 19, 'num_store': 12, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 11112}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_pow_squeeze_sub_view_22(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr1 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp6 = tl.load(in_ptr2 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp37 = tl.load(in_ptr5 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp38 = tl.load(in_ptr6 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr5 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp40 = tl.load(in_ptr6 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp45 = tl.load(in_ptr5 + (x2), xmask)
    tmp46 = tl.load(in_ptr7 + (x1), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr6 + (x2), xmask)
    tmp54 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], 50.76142131979695, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = (tmp0 / tmp3)
    tmp9 = x1
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 14, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tl.load(in_ptr3 + (x0 + 3*(x1)), tmp13 & xmask, other=0.0)
    tmp15 = tmp9 >= tmp12
    tmp16 = tl.full([1], 15, tl.int64)
    tmp17 = tmp9 < tmp16
    tmp18 = tl.full([1], 0.0, tl.float64)
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp15, tmp18, tmp19)
    tmp21 = tl.where(tmp13, tmp14, tmp20)
    tmp22 = (-1) + x1
    tmp23 = tmp22 >= tmp10
    tmp24 = tl.load(in_ptr3 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp25 = tmp21 - tmp24
    tmp26 = tl.load(in_ptr4 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp27 = tmp25 + tmp26
    tmp28 = tl.load(in_ptr4 + (x0 + 3*(x1)), tmp13 & xmask, other=0.0)
    tmp29 = tl.where(tmp13, tmp28, tmp20)
    tmp30 = tmp27 + tmp29
    tmp31 = tmp5 * tmp6
    tmp32 = tmp7 * tmp8
    tmp33 = tmp31 - tmp32
    tmp34 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp35 = tmp33 * tmp34
    tmp36 = tmp30 + tmp35
    tmp41 = tmp37 * tmp38
    tmp42 = tmp39 * tmp40
    tmp43 = tmp41 - tmp42
    tmp44 = tmp36 + tmp43
    tmp47 = tmp45 * tmp46
    tmp48 = (tmp47 / tmp3)
    tmp49 = tmp44 + tmp48
    tmp50 = tl.full([1], 8e-05, tl.float64)
    tmp51 = tmp49 * tmp50
    tmp53 = tmp51 * tmp3
    tmp55 = (tmp53 / tmp54)
    tmp56 = tmp52 + tmp55
    tmp58 = libdevice.pow(tmp57, tmp3)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
    tl.store(out_ptr0 + (x2), tmp5, xmask)
    tl.store(out_ptr1 + (x2), tmp6, xmask)
    tl.store(out_ptr2 + (x2), tmp7, xmask)
    tl.store(out_ptr3 + (x2), tmp8, xmask)
    tl.store(out_ptr4 + (x2), tmp37, xmask)
    tl.store(out_ptr5 + (x2), tmp38, xmask)
    tl.store(out_ptr6 + (x2), tmp39, xmask)
    tl.store(out_ptr7 + (x2), tmp40, xmask)
    tl.store(in_out_ptr1 + (x2), tmp51, xmask)
    tl.store(out_ptr8 + (x2), tmp56, xmask)
    tl.store(out_ptr9 + (x2), tmp58, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/v3/cv3vozpbsm2p6hjhlydfuugxu34v7tdjsctsu4gvoaqkdd32jamr.py
# Topologically Sorted Source Nodes: [zeros_like_2], Original ATen: [aten.zeros_like]
# Source node to ATen node mapping:
#   zeros_like_2 => full_default
# Graph fragment:
#   %full_default : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.full.default](args = ([1, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %full_default
triton_poi_fused_zeros_like_23 = async_compile.triton('triton_poi_fused_zeros_like_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_zeros_like_23', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 18}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_zeros_like_23(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/rk/crk7bl7y47cfy326kieas2yho334k27k3ql4bz6l3onbu4nurzd3.py
# Topologically Sorted Source Nodes: [pad, pad_1, forces, truediv_17, add_15, mul_23, add_16, velocity, zeros_like_2, getitem_24, velocity_1], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.zeros_like, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   add_15 => add_27
#   add_16 => add_28
#   forces => sub_7
#   getitem_24 => slice_19
#   mul_23 => mul_30
#   pad => constant_pad_nd
#   pad_1 => constant_pad_nd_1
#   truediv_17 => div_17
#   velocity => mul_31
#   velocity_1 => cat_6
#   zeros_like_2 => full_default
# Graph fragment:
#   %primals_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %div_8 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_8]
#   %primals_17 : Tensor "f64[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_17]
#   %primals_18 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_19 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_19]
#   %constant_pad_nd : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_8, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_1 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_8, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd, %constant_pad_nd_1), kwargs = {})
#   %div_17 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_7, %primals_17), kwargs = {})
#   %add_27 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_17, %primals_18), kwargs = {})
#   %mul_30 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_27, 8e-05), kwargs = {})
#   %add_28 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_7, %mul_30), kwargs = {})
#   %mul_31 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_28, %primals_19), kwargs = {})
#   %full_default : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.full.default](args = ([1, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_19 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_31, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_6 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_19], 1), kwargs = {})
#   return %buf58
triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_24 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_24', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1464}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_24(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (3 + x2), xmask)
    tmp18 = tl.load(in_ptr2 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr4 + (0))
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK])
    tmp1 = 1 + x1
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], 15, tl.int64)
    tmp5 = tmp1 < tmp4
    tmp6 = tl.load(in_ptr1 + (x0 + 3*(1 + x1)), tmp5 & xmask, other=0.0)
    tmp7 = tmp1 >= tmp4
    tmp8 = tl.full([1], 16, tl.int64)
    tmp9 = tmp1 < tmp8
    tmp10 = tl.full([1], 0.0, tl.float64)
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp7, tmp10, tmp11)
    tmp13 = tl.where(tmp5, tmp6, tmp12)
    tmp14 = x1
    tmp15 = tmp14 >= tmp2
    tmp16 = tl.load(in_ptr1 + (x2), tmp15 & xmask, other=0.0)
    tmp17 = tmp13 - tmp16
    tmp19 = (tmp17 / tmp18)
    tmp21 = tmp19 + tmp20
    tmp22 = tl.full([1], 8e-05, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp0 + tmp23
    tmp27 = tmp24 * tmp26
    tl.store(out_ptr0 + (x2), tmp27, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/na/cnawfvb6xc2t3su645jnfdz7xbbwhpwsfclycvjblsenof5nms7b.py
# Topologically Sorted Source Nodes: [omega, getitem_26, omega_1, getitem_29, mul_29], Original ATen: [aten.mul, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   getitem_26 => slice_21
#   getitem_29 => slice_24
#   mul_29 => mul_36
#   omega => mul_34
#   omega_1 => cat_7
# Graph fragment:
#   %add_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_29]
#   %pow_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_10]
#   %mul_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %pow_10), kwargs = {})
#   %slice_21 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_34, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_21], 1), kwargs = {})
#   %slice_24 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_36 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_24, -4e-05), kwargs = {})
#   return %mul_36
triton_poi_fused_cat_mul_slice_25 = async_compile.triton('triton_poi_fused_cat_mul_slice_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_mul_slice_25', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1344}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_mul_slice_25(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = 1 + x1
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
    tmp11 = tl.load(in_ptr0 + (3 + x0 + 3*(x1)), tmp8 & xmask, other=0.0)
    tmp12 = tl.load(in_ptr1 + (3 + x0 + 3*(x1)), tmp8 & xmask, other=0.0)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.where(tmp4, tmp7, tmp15)
    tmp17 = tl.full([1], -4e-05, tl.float64)
    tmp18 = tmp16 * tmp17
    tl.store(out_ptr0 + (x2), tmp18, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/43/c43ixfxuqnbv4gkacjwrtccwozgsjabl2gepmi4gzzzmsywm24de.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, mul_35], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   mul => mul
#   mul_34 => mul_41
#   mul_35 => mul_42
#   sub => sub
#   sub_1 => sub_1
#   sub_15 => sub_18
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %mul_42 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_35), kwargs = {})
#   return %mul_42
triton_poi_fused_add_mul_sub_26 = async_compile.triton('triton_poi_fused_add_mul_sub_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_26', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_26(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp7 - tmp10
    tmp12 = tmp6 * tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tmp3 * tmp13
    tl.store(out_ptr0 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/bf/cbf27drxc56dormmk2qj4i34rbl7d4l6xz722gzda7i3r3zkx4xi.py
# Topologically Sorted Source Nodes: [expand, getitem_12, getitem_28, mul_28, moved_1, position_1, getitem_39, moved_2, position_2], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   expand => expand_5
#   getitem_12 => slice_10
#   getitem_28 => slice_23
#   getitem_39 => slice_31
#   moved_1 => add_30
#   moved_2 => add_37
#   mul_28 => mul_35
#   position_1 => cat_9
#   position_2 => cat_14
# Graph fragment:
#   %primals_11 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_11]
#   %cat_3 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %cat_6 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_6]
#   %expand_5 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.expand.default](args = (%primals_11, [1, 1, 3]), kwargs = {})
#   %slice_10 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_23 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_35 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_23, 4e-05), kwargs = {})
#   %add_30 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_10, %mul_35), kwargs = {})
#   %cat_9 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_30], 1), kwargs = {})
#   %slice_31 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_9, 1, 1, 9223372036854775807), kwargs = {})
#   %add_37 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_31, %mul_35), kwargs = {})
#   %cat_14 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_37], 1), kwargs = {})
#   return %cat_14
triton_poi_fused_add_cat_expand_mul_slice_27 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_27', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1944}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_27(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = 1 + ((-1) + x1)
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
    tmp20 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1)), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1)), tmp19 & xmask, other=0.0)
    tmp22 = tl.full([1], 4e-05, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp19, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp15, tmp26)
    tmp28 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1)), tmp6 & xmask, other=0.0)
    tmp29 = tl.full([1], 4e-05, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp27 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tl.where(tmp4, tmp5, tmp33)
    tl.store(out_ptr0 + (x2), tmp34, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/zw/czw7p2n3st637shtsntqd66lkycwwoqcyub77d3vsnso2cri77hu.py
# Topologically Sorted Source Nodes: [cross, square_14, squared_4, clamp_min_4, sine_1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1, mul_48, neg_10, kappa_3, cross_3, moment_1], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
# Source node to ATen node mapping:
#   add_30 => add_42
#   add_31 => add_43
#   atan2_1 => atan2_1
#   clamp_min_4 => clamp_min_4
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   cross_3 => index_12, index_13, index_14, index_15, mul_58, mul_59, sub_29
#   factor_1 => where_7
#   kappa_3 => div_37
#   moment_1 => mul_60
#   mul_47 => mul_54
#   mul_48 => mul_55
#   neg_10 => neg_10
#   sine_1 => sqrt_4
#   square_14 => pow_21
#   square_15 => pow_22
#   squared_4 => sum_10
#   truediv_34 => div_34
#   truediv_35 => div_35
#   truediv_36 => div_36
# Graph fragment:
#   %cat_16 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_16]
#   %where_7 : Tensor "f64[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=where_7]
#   %div_38 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_38]
#   %index_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_12]
#   %index_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_13]
#   %index_14 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_14]
#   %index_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_15]
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %pow_21 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_16, 2), kwargs = {})
#   %sum_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_21, [-1], True), kwargs = {})
#   %clamp_min_4 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_10, 2.2250738585072014e-308), kwargs = {})
#   %sqrt_4 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_4,), kwargs = {})
#   %div_34 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_10, 6), kwargs = {})
#   %add_42 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_34, 1), kwargs = {})
#   %pow_22 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_10, 2), kwargs = {})
#   %mul_54 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_22, 3), kwargs = {})
#   %div_35 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_54, 40), kwargs = {})
#   %add_43 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_42, %div_35), kwargs = {})
#   %atan2_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_4, %mul_53), kwargs = {})
#   %div_36 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2_1, %sqrt_4), kwargs = {})
#   %where_7 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_1, %add_43, %div_36), kwargs = {})
#   %mul_55 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_16, %where_7), kwargs = {})
#   %neg_10 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_55,), kwargs = {})
#   %div_37 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_10, 0.019700000000000002), kwargs = {})
#   %index_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_37, [None, None, %remainder]), kwargs = {})
#   %index_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_38, [None, None, %remainder_1]), kwargs = {})
#   %mul_58 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_12, %index_13), kwargs = {})
#   %index_14 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_37, [None, None, %remainder_1]), kwargs = {})
#   %index_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_38, [None, None, %remainder]), kwargs = {})
#   %mul_59 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_14, %index_15), kwargs = {})
#   %sub_29 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_58, %mul_59), kwargs = {})
#   %mul_60 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, 0.009850000000000001), kwargs = {})
#   return %index_12,%index_13,%index_14,%index_15,%mul_60
triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28 = async_compile.triton('triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3360}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr2 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr2 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp2 = tmp0 * tmp1
    tmp3 = -tmp2
    tmp4 = tl.full([1], 50.76142131979695, tl.float64)
    tmp5 = tmp3 * tmp4
    tmp8 = tmp7 * tmp1
    tmp9 = -tmp8
    tmp10 = tmp9 * tmp4
    tmp12 = tmp5 * tmp6
    tmp13 = tmp10 * tmp11
    tmp14 = tmp12 - tmp13
    tmp15 = tl.full([1], 0.009850000000000001, tl.float64)
    tmp16 = tmp14 * tmp15
    tl.store(out_ptr0 + (x2), tmp5, xmask)
    tl.store(out_ptr1 + (x2), tmp6, xmask)
    tl.store(out_ptr2 + (x2), tmp10, xmask)
    tl.store(out_ptr3 + (x2), tmp11, xmask)
    tl.store(out_ptr4 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ts/ctswvmfvyj4sen2uzswidikhu3kusent4vx6ugohvlyrqfqlbxzl.py
# Topologically Sorted Source Nodes: [cross_3, moment_1, pad_11], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   cross_3 => mul_58, mul_59, sub_29
#   moment_1 => mul_60
#   pad_11 => constant_pad_nd_11
# Graph fragment:
#   %mul_58 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_12, %index_13), kwargs = {})
#   %mul_59 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_14, %index_15), kwargs = {})
#   %sub_29 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_58, %mul_59), kwargs = {})
#   %mul_60 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, 0.009850000000000001), kwargs = {})
#   %constant_pad_nd_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_60, [0, 0, 0, 1], 0.0), kwargs = {})
#   return %buf106
triton_poi_fused_constant_pad_nd_linalg_cross_mul_29 = async_compile.triton('triton_poi_fused_constant_pad_nd_linalg_cross_mul_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_linalg_cross_mul_29', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 18}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_linalg_cross_mul_29(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/k3/ck3psgwn3w6ojhj2zfzmgf767xux3pcnnwno4kcyo4tu4fqhabpg.py
# Topologically Sorted Source Nodes: [omega, getitem_26, omega_1, stretch_1, mul_53, momentum_1, mul_56, truediv_41, div_672], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
# Source node to ATen node mapping:
#   div_672 => div_672
#   getitem_26 => slice_21
#   momentum_1 => div_39
#   mul_53 => mul_64
#   mul_56 => mul_69
#   omega => mul_34
#   omega_1 => cat_7
#   stretch_1 => div_31
#   truediv_41 => div_41
# Graph fragment:
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %add_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_29]
#   %pow_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_10]
#   %pow_20 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_20]
#   %div_39 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_39]
#   %div_40 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_40]
#   %mul_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %pow_10), kwargs = {})
#   %slice_21 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_34, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_21], 1), kwargs = {})
#   %div_31 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %mul_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_16, %cat_7), kwargs = {})
#   %div_39 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_64, %div_31), kwargs = {})
#   %mul_69 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_39, %div_40), kwargs = {})
#   %div_41 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_69, %div_31), kwargs = {})
#   %div_672 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_41, %div_31), kwargs = {})
#   return %div_39,%div_672
triton_poi_fused_cat_div_mul_slice_30 = async_compile.triton('triton_poi_fused_cat_div_mul_slice_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_div_mul_slice_30', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2184}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_div_mul_slice_30(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = x1
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp1 < tmp4
    tmp6 = tl.full([1], 0.0, tl.float64)
    tmp7 = tl.full(tmp6.shape, 0.0, tmp6.dtype)
    tmp8 = tl.where(tmp5, tmp6, tmp7)
    tmp9 = tmp1 >= tmp4
    tmp10 = tl.full([1], 15, tl.int64)
    tmp11 = tmp1 < tmp10
    tmp12 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1)), tmp9 & xmask, other=0.0)
    tmp13 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1)), tmp9 & xmask, other=0.0)
    tmp14 = tmp12 * tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp9, tmp14, tmp15)
    tmp17 = tl.where(tmp5, tmp8, tmp16)
    tmp18 = tmp0 * tmp17
    tmp20 = tl.full([1], 50.76142131979695, tl.float64)
    tmp21 = tmp19 * tmp20
    tmp22 = (tmp18 / tmp21)
    tmp24 = tmp22 * tmp23
    tmp25 = (tmp24 / tmp21)
    tmp26 = (tmp25 / tmp21)
    tl.store(out_ptr0 + (x2), tmp22, xmask)
    tl.store(out_ptr1 + (x2), tmp26, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/7z/c7z4nktakiq4rz42g7jedv74m3eqkakrk2f6qwsnfbqzuieb3hbo.py
# Topologically Sorted Source Nodes: [cross, omega, getitem_26, omega_1, stretch_1, matmul_11, tangent_1, matmul_12, squeeze_3, truediv_33, cross_3, moment_1, pad_8, pad_9, sub_26, pad_10, add_33, torques_3, cross_4, mul_52, torques_4, cross_5, add_36, mul_56, truediv_41, torques_5, mul_59, mul_60, truediv_43, add_40, pow_4], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
# Source node to ATen node mapping:
#   add_33 => add_49
#   add_36 => add_60
#   add_40 => add_64
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   cross_3 => mul_58, mul_59, sub_29
#   cross_4 => index_16, index_17, index_18, index_19, mul_61, mul_62, sub_31
#   cross_5 => index_20, index_21, index_22, index_23, mul_67, mul_68, sub_33
#   getitem_26 => slice_21
#   matmul_11 => view_38
#   matmul_12 => view_41
#   moment_1 => mul_60
#   mul_52 => mul_63
#   mul_56 => mul_69
#   mul_59 => mul_72
#   mul_60 => mul_73
#   omega => mul_34
#   omega_1 => cat_7
#   pad_10 => constant_pad_nd_10
#   pad_8 => constant_pad_nd_8
#   pad_9 => constant_pad_nd_9
#   pow_4 => pow_24
#   squeeze_3 => squeeze_3
#   stretch_1 => div_31
#   sub_26 => sub_30
#   tangent_1 => squeeze_2
#   torques_3 => add_50
#   torques_4 => add_55
#   torques_5 => add_61
#   truediv_33 => div_33
#   truediv_41 => div_41
#   truediv_43 => div_43
# Graph fragment:
#   %bmm_10 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_10]
#   %pow_20 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_20]
#   %div_38 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_38]
#   %index_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_12]
#   %index_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_13]
#   %index_14 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_14]
#   %index_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_15]
#   %constant_pad_nd_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_11]
#   %bmm_9 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %mul_51 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_51]
#   %div_39 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_39]
#   %add_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_29]
#   %pow_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_10]
#   %add_50 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_50]
#   %index_16 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_16]
#   %index_17 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_17]
#   %index_18 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_18]
#   %index_19 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_19]
#   %index_20 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_20]
#   %index_21 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_21]
#   %index_22 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_22]
#   %index_23 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_23]
#   %add_60 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_60]
#   %div_40 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_40]
#   %mul_72 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_72]
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %primals_20 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_20]
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %mul_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %pow_10), kwargs = {})
#   %slice_21 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_34, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_21], 1), kwargs = {})
#   %div_31 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %view_38 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_38, -1), kwargs = {})
#   %view_41 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_3 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_41, -1), kwargs = {})
#   %div_33 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_3, %div_31), kwargs = {})
#   %mul_58 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_12, %index_13), kwargs = {})
#   %mul_59 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_14, %index_15), kwargs = {})
#   %sub_29 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_58, %mul_59), kwargs = {})
#   %mul_60 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, 0.009850000000000001), kwargs = {})
#   %constant_pad_nd_8 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_38, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_9 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_38, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_30 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_8, %constant_pad_nd_9), kwargs = {})
#   %constant_pad_nd_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_60, [0, 0, 1, 0], 0.0), kwargs = {})
#   %add_49 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_30, %constant_pad_nd_10), kwargs = {})
#   %add_50 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_49, %constant_pad_nd_11), kwargs = {})
#   %index_16 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_2, [None, None, %remainder]), kwargs = {})
#   %index_17 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_51, [None, None, %remainder_1]), kwargs = {})
#   %mul_61 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_16, %index_17), kwargs = {})
#   %index_18 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_2, [None, None, %remainder_1]), kwargs = {})
#   %index_19 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_51, [None, None, %remainder]), kwargs = {})
#   %mul_62 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_18, %index_19), kwargs = {})
#   %sub_31 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_61, %mul_62), kwargs = {})
#   %mul_63 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, 0.019700000000000002), kwargs = {})
#   %add_55 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_50, %mul_63), kwargs = {})
#   %index_20 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_39, [None, None, %remainder]), kwargs = {})
#   %index_21 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_7, [None, None, %remainder_1]), kwargs = {})
#   %mul_67 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_20, %index_21), kwargs = {})
#   %index_22 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_39, [None, None, %remainder_1]), kwargs = {})
#   %index_23 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_7, [None, None, %remainder]), kwargs = {})
#   %mul_68 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_22, %index_23), kwargs = {})
#   %sub_33 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_67, %mul_68), kwargs = {})
#   %add_60 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %sub_33), kwargs = {})
#   %mul_69 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_39, %div_40), kwargs = {})
#   %div_41 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_69, %div_31), kwargs = {})
#   %add_61 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_60, %div_41), kwargs = {})
#   %mul_72 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_61, 8e-05), kwargs = {})
#   %mul_73 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, %div_31), kwargs = {})
#   %div_43 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_73, %primals_16), kwargs = {})
#   %add_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_7, %div_43), kwargs = {})
#   %pow_24 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%primals_20, %div_31), kwargs = {})
#   return %div_33,%add_50,%index_16,%index_17,%index_18,%index_19,%index_20,%index_21,%index_22,%index_23,%add_60,%mul_72,%add_64,%pow_24
triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 25, 'num_store': 12, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 12168}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr6 + (x2), xmask)
    tmp36 = tl.load(in_ptr7 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp37 = tl.load(in_ptr8 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr7 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr8 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp40 = tl.load(in_ptr9 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp53 = tl.load(in_ptr9 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp70 = tl.load(in_ptr9 + (x2), xmask)
    tmp71 = tl.load(in_ptr12 + (x1), xmask, eviction_policy='evict_last')
    tmp84 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    tmp87 = tl.load(in_ptr14 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], 50.76142131979695, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = (tmp0 / tmp3)
    tmp5 = x1
    tmp6 = tl.full([1], 0, tl.int64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tl.full([1], 14, tl.int64)
    tmp9 = tmp5 < tmp8
    tmp10 = tl.load(in_ptr1 + (x0 + 3*(x1)), tmp9 & xmask, other=0.0)
    tmp11 = tmp5 >= tmp8
    tmp12 = tl.full([1], 15, tl.int64)
    tmp13 = tmp5 < tmp12
    tmp14 = tl.full([1], 0.0, tl.float64)
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp11, tmp14, tmp15)
    tmp17 = tl.where(tmp9, tmp10, tmp16)
    tmp18 = (-1) + x1
    tmp19 = tmp18 >= tmp6
    tmp20 = tl.load(in_ptr1 + ((-3) + x2), tmp19 & xmask, other=0.0)
    tmp21 = tmp17 - tmp20
    tmp22 = tl.load(in_ptr2 + ((-3) + x2), tmp19 & xmask, other=0.0)
    tmp23 = tl.load(in_ptr3 + ((-3) + x2), tmp19 & xmask, other=0.0)
    tmp24 = tmp22 * tmp23
    tmp25 = tl.load(in_ptr4 + ((-3) + x2), tmp19 & xmask, other=0.0)
    tmp26 = tl.load(in_ptr5 + ((-3) + x2), tmp19 & xmask, other=0.0)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 - tmp27
    tmp29 = tl.full([1], 0.009850000000000001, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp19, tmp30, tmp31)
    tmp33 = tmp21 + tmp32
    tmp35 = tmp33 + tmp34
    tmp41 = tl.full([1], 1, tl.int64)
    tmp42 = tmp5 < tmp41
    tmp43 = tl.full([1], 0.0, tl.float64)
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp42, tmp43, tmp44)
    tmp46 = tmp5 >= tmp41
    tmp47 = tl.load(in_ptr10 + (3 + 3*((-1) + x1) + (((2 + x0) % 3))), tmp46 & xmask, eviction_policy='evict_last', other=0.0)
    tmp48 = tl.load(in_ptr11 + (3 + 3*((-1) + x1) + (((2 + x0) % 3))), tmp46 & xmask, eviction_policy='evict_last', other=0.0)
    tmp49 = tmp47 * tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp46, tmp49, tmp50)
    tmp52 = tl.where(tmp42, tmp45, tmp51)
    tmp54 = tl.load(in_ptr10 + (3 + 3*((-1) + x1) + (((1 + x0) % 3))), tmp46 & xmask, other=0.0)
    tmp55 = tl.load(in_ptr11 + (3 + 3*((-1) + x1) + (((1 + x0) % 3))), tmp46 & xmask, other=0.0)
    tmp56 = tmp54 * tmp55
    tmp57 = tl.full(tmp56.shape, 0.0, tmp56.dtype)
    tmp58 = tl.where(tmp46, tmp56, tmp57)
    tmp59 = tl.where(tmp42, tmp45, tmp58)
    tmp60 = tmp36 * tmp37
    tmp61 = tmp38 * tmp39
    tmp62 = tmp60 - tmp61
    tmp63 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp64 = tmp62 * tmp63
    tmp65 = tmp35 + tmp64
    tmp66 = tmp40 * tmp52
    tmp67 = tmp53 * tmp59
    tmp68 = tmp66 - tmp67
    tmp69 = tmp65 + tmp68
    tmp72 = tmp70 * tmp71
    tmp73 = (tmp72 / tmp3)
    tmp74 = tmp69 + tmp73
    tmp75 = tl.full([1], 8e-05, tl.float64)
    tmp76 = tmp74 * tmp75
    tmp77 = tl.load(in_ptr10 + (3 + x0 + 3*((-1) + x1)), tmp46 & xmask, other=0.0)
    tmp78 = tl.load(in_ptr11 + (3 + x0 + 3*((-1) + x1)), tmp46 & xmask, other=0.0)
    tmp79 = tmp77 * tmp78
    tmp80 = tl.full(tmp79.shape, 0.0, tmp79.dtype)
    tmp81 = tl.where(tmp46, tmp79, tmp80)
    tmp82 = tl.where(tmp42, tmp45, tmp81)
    tmp83 = tmp76 * tmp3
    tmp85 = (tmp83 / tmp84)
    tmp86 = tmp82 + tmp85
    tmp88 = libdevice.pow(tmp87, tmp3)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
    tl.store(out_ptr0 + (x2), tmp36, xmask)
    tl.store(out_ptr1 + (x2), tmp37, xmask)
    tl.store(out_ptr2 + (x2), tmp38, xmask)
    tl.store(out_ptr3 + (x2), tmp39, xmask)
    tl.store(out_ptr4 + (x2), tmp40, xmask)
    tl.store(out_ptr5 + (x2), tmp52, xmask)
    tl.store(out_ptr6 + (x2), tmp53, xmask)
    tl.store(out_ptr7 + (x2), tmp59, xmask)
    tl.store(in_out_ptr1 + (x2), tmp76, xmask)
    tl.store(out_ptr8 + (x2), tmp86, xmask)
    tl.store(out_ptr9 + (x2), tmp88, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/po/cpo5iqwu2ji42sph46klr4sqrfk4uejcku2dul2ftmtiib4wxrms.py
# Topologically Sorted Source Nodes: [pad_6, pad_7, forces_1, truediv_42, add_38, mul_57, add_39, velocity_2, getitem_59, velocity_3], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   add_38 => add_62
#   add_39 => add_63
#   forces_1 => sub_25
#   getitem_59 => slice_44
#   mul_57 => mul_70
#   pad_6 => constant_pad_nd_6
#   pad_7 => constant_pad_nd_7
#   truediv_42 => div_42
#   velocity_2 => mul_71
#   velocity_3 => cat_17
# Graph fragment:
#   %cat_6 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_6]
#   %div_33 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_33]
#   %primals_17 : Tensor "f64[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_17]
#   %primals_18 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_19 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_19]
#   %constant_pad_nd_6 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_33, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_33, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_25 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_6, %constant_pad_nd_7), kwargs = {})
#   %div_42 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_25, %primals_17), kwargs = {})
#   %add_62 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_42, %primals_18), kwargs = {})
#   %mul_70 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_62, 8e-05), kwargs = {})
#   %add_63 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_6, %mul_70), kwargs = {})
#   %mul_71 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_63, %primals_19), kwargs = {})
#   %slice_44 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_71, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_17 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_44], 1), kwargs = {})
#   return %cat_17
triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1512}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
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
    tmp11 = tl.load(in_ptr0 + (3 + x0 + 3*((-1) + x1)), tmp8 & xmask, other=0.0)
    tmp12 = 1 + ((-1) + x1)
    tmp13 = tl.full([1], 0, tl.int64)
    tmp14 = tmp12 >= tmp13
    tmp15 = tl.full([1], 15, tl.int64)
    tmp16 = tmp12 < tmp15
    tmp17 = tmp16 & tmp8
    tmp18 = tl.load(in_ptr1 + (x0 + 3*(1 + ((-1) + x1))), tmp17 & xmask, other=0.0)
    tmp19 = tmp12 >= tmp15
    tmp20 = tl.full([1], 16, tl.int64)
    tmp21 = tmp12 < tmp20
    tmp22 = tmp19 & tmp8
    tmp23 = tl.full([1], 0.0, tl.float64)
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp22, tmp23, tmp24)
    tmp26 = tl.where(tmp16, tmp18, tmp25)
    tmp27 = (-1) + x1
    tmp28 = tmp27 >= tmp13
    tmp29 = tmp28 & tmp8
    tmp30 = tl.load(in_ptr1 + (x0 + 3*((-1) + x1)), tmp29 & xmask, other=0.0)
    tmp31 = tmp26 - tmp30
    tmp32 = tl.load(in_ptr2 + (1 + ((-1) + x1)), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp33 = (tmp31 / tmp32)
    tmp34 = tl.load(in_ptr3 + (x0), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp35 = tmp33 + tmp34
    tmp36 = tl.full([1], 8e-05, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tmp11 + tmp37
    tmp39 = tl.load(in_ptr4 + (0))
    tmp40 = tl.broadcast_to(tmp39, [XBLOCK])
    tmp41 = tl.where(tmp8, tmp40, 0.0)
    tmp42 = tmp38 * tmp41
    tmp43 = tl.full(tmp42.shape, 0.0, tmp42.dtype)
    tmp44 = tl.where(tmp8, tmp42, tmp43)
    tmp45 = tl.where(tmp4, tmp7, tmp44)
    tl.store(out_ptr0 + (x2), tmp45, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/s5/cs5dwubxwy37gmat7ptjgic5bmcxrnovmyn3sufwihq6h7osg5o4.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, mul_69], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   mul => mul
#   mul_34 => mul_41
#   mul_68 => mul_81
#   mul_69 => mul_82
#   sub => sub
#   sub_1 => sub_1
#   sub_15 => sub_18
#   sub_30 => sub_36
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %sub_36 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_35), kwargs = {})
#   %mul_81 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_81), kwargs = {})
#   %mul_82 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_70), kwargs = {})
#   return %mul_82
triton_poi_fused_add_mul_sub_33 = async_compile.triton('triton_poi_fused_add_mul_sub_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_33', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_33(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp7 - tmp10
    tmp12 = tmp6 * tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tmp7 - tmp13
    tmp15 = tmp6 * tmp14
    tmp16 = tmp13 + tmp15
    tmp17 = tmp3 * tmp16
    tl.store(out_ptr0 + (x0), tmp17, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/un/cun457qbd7tmzfktapvl45dhz43ckhg36fz64xsq7mrkuelrfyjg.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, mul_103], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   mul => mul
#   mul_102 => mul_121
#   mul_103 => mul_122
#   mul_34 => mul_41
#   mul_68 => mul_81
#   sub => sub
#   sub_1 => sub_1
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %sub_36 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_35), kwargs = {})
#   %mul_81 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_81), kwargs = {})
#   %sub_54 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_70), kwargs = {})
#   %mul_121 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_121), kwargs = {})
#   %mul_122 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_105), kwargs = {})
#   return %mul_122
triton_poi_fused_add_mul_sub_34 = async_compile.triton('triton_poi_fused_add_mul_sub_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_34', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_34(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp7 - tmp10
    tmp12 = tmp6 * tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tmp7 - tmp13
    tmp15 = tmp6 * tmp14
    tmp16 = tmp13 + tmp15
    tmp17 = tmp7 - tmp16
    tmp18 = tmp6 * tmp17
    tmp19 = tmp16 + tmp18
    tmp20 = tmp3 * tmp19
    tl.store(out_ptr0 + (x0), tmp20, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/66/c66psrhefubkxchvpg3wqeykwfpah2brxzlz25rsnkgzutgkrdnx.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, mul_137], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   activation_4 => add_140
#   mul => mul
#   mul_102 => mul_121
#   mul_136 => mul_161
#   mul_137 => mul_162
#   mul_34 => mul_41
#   mul_68 => mul_81
#   sub => sub
#   sub_1 => sub_1
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %sub_36 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_35), kwargs = {})
#   %mul_81 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_81), kwargs = {})
#   %sub_54 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_70), kwargs = {})
#   %mul_121 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_121), kwargs = {})
#   %sub_72 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_105), kwargs = {})
#   %mul_161 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_161), kwargs = {})
#   %mul_162 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_140), kwargs = {})
#   return %mul_162
triton_poi_fused_add_mul_sub_35 = async_compile.triton('triton_poi_fused_add_mul_sub_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_35', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_35(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp7 - tmp10
    tmp12 = tmp6 * tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tmp7 - tmp13
    tmp15 = tmp6 * tmp14
    tmp16 = tmp13 + tmp15
    tmp17 = tmp7 - tmp16
    tmp18 = tmp6 * tmp17
    tmp19 = tmp16 + tmp18
    tmp20 = tmp7 - tmp19
    tmp21 = tmp6 * tmp20
    tmp22 = tmp19 + tmp21
    tmp23 = tmp3 * tmp22
    tl.store(out_ptr0 + (x0), tmp23, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/bl/cblgabf6opdxksiapn5npilmjx7stogwwf4qotmp4kzuhjolc4ig.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, mul_171], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   activation_4 => add_140
#   activation_5 => add_175
#   mul => mul
#   mul_102 => mul_121
#   mul_136 => mul_161
#   mul_170 => mul_201
#   mul_171 => mul_202
#   mul_34 => mul_41
#   mul_68 => mul_81
#   sub => sub
#   sub_1 => sub_1
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_75 => sub_90
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %sub_36 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_35), kwargs = {})
#   %mul_81 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_81), kwargs = {})
#   %sub_54 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_70), kwargs = {})
#   %mul_121 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_121), kwargs = {})
#   %sub_72 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_105), kwargs = {})
#   %mul_161 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_161), kwargs = {})
#   %sub_90 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_140), kwargs = {})
#   %mul_201 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_201), kwargs = {})
#   %mul_202 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_175), kwargs = {})
#   return %mul_202
triton_poi_fused_add_mul_sub_36 = async_compile.triton('triton_poi_fused_add_mul_sub_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_36', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_36(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp7 - tmp10
    tmp12 = tmp6 * tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tmp7 - tmp13
    tmp15 = tmp6 * tmp14
    tmp16 = tmp13 + tmp15
    tmp17 = tmp7 - tmp16
    tmp18 = tmp6 * tmp17
    tmp19 = tmp16 + tmp18
    tmp20 = tmp7 - tmp19
    tmp21 = tmp6 * tmp20
    tmp22 = tmp19 + tmp21
    tmp23 = tmp7 - tmp22
    tmp24 = tmp6 * tmp23
    tmp25 = tmp22 + tmp24
    tmp26 = tmp3 * tmp25
    tl.store(out_ptr0 + (x0), tmp26, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ts/cts7h3z36uzn3dryelpuuqakxyorgh3muu4nhm4te7nid2kdal5o.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, mul_205], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   activation_4 => add_140
#   activation_5 => add_175
#   activation_6 => add_210
#   mul => mul
#   mul_102 => mul_121
#   mul_136 => mul_161
#   mul_170 => mul_201
#   mul_204 => mul_241
#   mul_205 => mul_242
#   mul_34 => mul_41
#   mul_68 => mul_81
#   sub => sub
#   sub_1 => sub_1
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_75 => sub_90
#   sub_90 => sub_108
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %sub_36 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_35), kwargs = {})
#   %mul_81 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_81), kwargs = {})
#   %sub_54 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_70), kwargs = {})
#   %mul_121 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_121), kwargs = {})
#   %sub_72 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_105), kwargs = {})
#   %mul_161 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_161), kwargs = {})
#   %sub_90 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_140), kwargs = {})
#   %mul_201 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_201), kwargs = {})
#   %sub_108 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_175), kwargs = {})
#   %mul_241 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_108), kwargs = {})
#   %add_210 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_175, %mul_241), kwargs = {})
#   %mul_242 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_210), kwargs = {})
#   return %mul_242
triton_poi_fused_add_mul_sub_37 = async_compile.triton('triton_poi_fused_add_mul_sub_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_37', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_37(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp7 - tmp10
    tmp12 = tmp6 * tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tmp7 - tmp13
    tmp15 = tmp6 * tmp14
    tmp16 = tmp13 + tmp15
    tmp17 = tmp7 - tmp16
    tmp18 = tmp6 * tmp17
    tmp19 = tmp16 + tmp18
    tmp20 = tmp7 - tmp19
    tmp21 = tmp6 * tmp20
    tmp22 = tmp19 + tmp21
    tmp23 = tmp7 - tmp22
    tmp24 = tmp6 * tmp23
    tmp25 = tmp22 + tmp24
    tmp26 = tmp7 - tmp25
    tmp27 = tmp6 * tmp26
    tmp28 = tmp25 + tmp27
    tmp29 = tmp3 * tmp28
    tl.store(out_ptr0 + (x0), tmp29, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/76/c76lrxvjnvpgxr2bcnms4nydiipwaxn3itpvkhfg3wlmlt6ee3j7.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, mul_239], Original ATen: [aten.sub, aten.mul, aten.add]
# Source node to ATen node mapping:
#   activation => add
#   activation_1 => add_35
#   activation_2 => add_70
#   activation_3 => add_105
#   activation_4 => add_140
#   activation_5 => add_175
#   activation_6 => add_210
#   activation_7 => add_245
#   mul => mul
#   mul_102 => mul_121
#   mul_136 => mul_161
#   mul_170 => mul_201
#   mul_204 => mul_241
#   mul_238 => mul_281
#   mul_239 => mul_282
#   mul_34 => mul_41
#   mul_68 => mul_81
#   sub => sub
#   sub_1 => sub_1
#   sub_105 => sub_126
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_75 => sub_90
#   sub_90 => sub_108
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %sub_36 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_35), kwargs = {})
#   %mul_81 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_81), kwargs = {})
#   %sub_54 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_70), kwargs = {})
#   %mul_121 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_121), kwargs = {})
#   %sub_72 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_105), kwargs = {})
#   %mul_161 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_161), kwargs = {})
#   %sub_90 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_140), kwargs = {})
#   %mul_201 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_201), kwargs = {})
#   %sub_108 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_175), kwargs = {})
#   %mul_241 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_108), kwargs = {})
#   %add_210 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_175, %mul_241), kwargs = {})
#   %sub_126 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_210), kwargs = {})
#   %mul_281 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_126), kwargs = {})
#   %add_245 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_210, %mul_281), kwargs = {})
#   %mul_282 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_245), kwargs = {})
#   return %mul_282
triton_poi_fused_add_mul_sub_38 = async_compile.triton('triton_poi_fused_add_mul_sub_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_38', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_38(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp7 - tmp10
    tmp12 = tmp6 * tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tmp7 - tmp13
    tmp15 = tmp6 * tmp14
    tmp16 = tmp13 + tmp15
    tmp17 = tmp7 - tmp16
    tmp18 = tmp6 * tmp17
    tmp19 = tmp16 + tmp18
    tmp20 = tmp7 - tmp19
    tmp21 = tmp6 * tmp20
    tmp22 = tmp19 + tmp21
    tmp23 = tmp7 - tmp22
    tmp24 = tmp6 * tmp23
    tmp25 = tmp22 + tmp24
    tmp26 = tmp7 - tmp25
    tmp27 = tmp6 * tmp26
    tmp28 = tmp25 + tmp27
    tmp29 = tmp7 - tmp28
    tmp30 = tmp6 * tmp29
    tmp31 = tmp28 + tmp30
    tmp32 = tmp3 * tmp31
    tl.store(out_ptr0 + (x0), tmp32, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/xt/cxtmx3qj4zpqk6nscooo2h7mbxn23hxfnbfg3zud4qu4ym72njro.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, sub_120, mul_272, activation_8, mul_273], Original ATen: [aten.sub, aten.mul, aten.add]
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
#   mul_102 => mul_121
#   mul_136 => mul_161
#   mul_170 => mul_201
#   mul_204 => mul_241
#   mul_238 => mul_281
#   mul_272 => mul_321
#   mul_273 => mul_322
#   mul_34 => mul_41
#   mul_68 => mul_81
#   sub => sub
#   sub_1 => sub_1
#   sub_105 => sub_126
#   sub_120 => sub_144
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_75 => sub_90
#   sub_90 => sub_108
# Graph fragment:
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %sub_36 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_35), kwargs = {})
#   %mul_81 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_81), kwargs = {})
#   %sub_54 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_70), kwargs = {})
#   %mul_121 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_121), kwargs = {})
#   %sub_72 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_105), kwargs = {})
#   %mul_161 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_161), kwargs = {})
#   %sub_90 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_140), kwargs = {})
#   %mul_201 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_201), kwargs = {})
#   %sub_108 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_175), kwargs = {})
#   %mul_241 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_108), kwargs = {})
#   %add_210 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_175, %mul_241), kwargs = {})
#   %sub_126 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_210), kwargs = {})
#   %mul_281 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_126), kwargs = {})
#   %add_245 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_210, %mul_281), kwargs = {})
#   %sub_144 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_245), kwargs = {})
#   %mul_321 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_144), kwargs = {})
#   %add_280 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_245, %mul_321), kwargs = {})
#   %mul_322 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_280), kwargs = {})
#   return %mul_322
triton_poi_fused_add_mul_sub_39 = async_compile.triton('triton_poi_fused_add_mul_sub_39', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_39', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_39(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp4 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.load(in_ptr3 + (x0), xmask)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 - tmp2
    tmp8 = tmp7 - tmp4
    tmp9 = tmp6 * tmp8
    tmp10 = tmp4 + tmp9
    tmp11 = tmp7 - tmp10
    tmp12 = tmp6 * tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tmp7 - tmp13
    tmp15 = tmp6 * tmp14
    tmp16 = tmp13 + tmp15
    tmp17 = tmp7 - tmp16
    tmp18 = tmp6 * tmp17
    tmp19 = tmp16 + tmp18
    tmp20 = tmp7 - tmp19
    tmp21 = tmp6 * tmp20
    tmp22 = tmp19 + tmp21
    tmp23 = tmp7 - tmp22
    tmp24 = tmp6 * tmp23
    tmp25 = tmp22 + tmp24
    tmp26 = tmp7 - tmp25
    tmp27 = tmp6 * tmp26
    tmp28 = tmp25 + tmp27
    tmp29 = tmp7 - tmp28
    tmp30 = tmp6 * tmp29
    tmp31 = tmp28 + tmp30
    tmp32 = tmp7 - tmp31
    tmp33 = tmp6 * tmp32
    tmp34 = tmp31 + tmp33
    tmp35 = tmp3 * tmp34
    tl.store(out_ptr0 + (x0), tmp35, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/6w/c6wfiplfwjwqi6cgdcsodvlu57zpmwx4h7mbbjexs5wahaabjtk7.py
# Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, sub_120, mul_272, activation_8, sub_135, mul_306, activation_9, mul_307], Original ATen: [aten.sub, aten.mul, aten.add]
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
#   mul_102 => mul_121
#   mul_136 => mul_161
#   mul_170 => mul_201
#   mul_204 => mul_241
#   mul_238 => mul_281
#   mul_272 => mul_321
#   mul_306 => mul_361
#   mul_307 => mul_362
#   mul_34 => mul_41
#   mul_68 => mul_81
#   sub => sub
#   sub_1 => sub_1
#   sub_105 => sub_126
#   sub_120 => sub_144
#   sub_135 => sub_162
#   sub_15 => sub_18
#   sub_30 => sub_36
#   sub_45 => sub_54
#   sub_60 => sub_72
#   sub_75 => sub_90
#   sub_90 => sub_108
# Graph fragment:
#   %primals_1 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_2 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %sub_162 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=sub_162]
#   %primals_4 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %add_315 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0" = PlaceHolder[target=add_315]
#   %sub : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %primals_2), kwargs = {})
#   %mul : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub), kwargs = {})
#   %add : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_2, %mul), kwargs = {})
#   %sub_1 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0"[num_users=10] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_4, 1), kwargs = {})
#   %sub_18 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add), kwargs = {})
#   %mul_41 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_18), kwargs = {})
#   %add_35 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_41), kwargs = {})
#   %sub_36 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_35), kwargs = {})
#   %mul_81 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_36), kwargs = {})
#   %add_70 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %mul_81), kwargs = {})
#   %sub_54 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_70), kwargs = {})
#   %mul_121 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_54), kwargs = {})
#   %add_105 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_121), kwargs = {})
#   %sub_72 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_105), kwargs = {})
#   %mul_161 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_72), kwargs = {})
#   %add_140 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_161), kwargs = {})
#   %sub_90 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_140), kwargs = {})
#   %mul_201 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_90), kwargs = {})
#   %add_175 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_201), kwargs = {})
#   %sub_108 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_175), kwargs = {})
#   %mul_241 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_108), kwargs = {})
#   %add_210 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_175, %mul_241), kwargs = {})
#   %sub_126 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_210), kwargs = {})
#   %mul_281 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_126), kwargs = {})
#   %add_245 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_210, %mul_281), kwargs = {})
#   %sub_144 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_245), kwargs = {})
#   %mul_321 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_144), kwargs = {})
#   %add_280 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_245, %mul_321), kwargs = {})
#   %sub_162 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%primals_1, %add_280), kwargs = {})
#   %mul_361 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_3, %sub_162), kwargs = {})
#   %add_315 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_280, %mul_361), kwargs = {})
#   %mul_362 : Tensor "f64[1, 3, 4][12, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %add_315), kwargs = {})
#   return %sub_162,%add_315,%mul_362
triton_poi_fused_add_mul_sub_40 = async_compile.triton('triton_poi_fused_add_mul_sub_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_40', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 576}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_40(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp2 = tl.load(in_ptr2 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp34 = tl.load(in_ptr3 + (0))
    tmp35 = tl.broadcast_to(tmp34, [XBLOCK])
    tmp4 = tmp0 - tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp1 + tmp5
    tmp7 = tmp0 - tmp6
    tmp8 = tmp3 * tmp7
    tmp9 = tmp6 + tmp8
    tmp10 = tmp0 - tmp9
    tmp11 = tmp3 * tmp10
    tmp12 = tmp9 + tmp11
    tmp13 = tmp0 - tmp12
    tmp14 = tmp3 * tmp13
    tmp15 = tmp12 + tmp14
    tmp16 = tmp0 - tmp15
    tmp17 = tmp3 * tmp16
    tmp18 = tmp15 + tmp17
    tmp19 = tmp0 - tmp18
    tmp20 = tmp3 * tmp19
    tmp21 = tmp18 + tmp20
    tmp22 = tmp0 - tmp21
    tmp23 = tmp3 * tmp22
    tmp24 = tmp21 + tmp23
    tmp25 = tmp0 - tmp24
    tmp26 = tmp3 * tmp25
    tmp27 = tmp24 + tmp26
    tmp28 = tmp0 - tmp27
    tmp29 = tmp3 * tmp28
    tmp30 = tmp27 + tmp29
    tmp31 = tmp0 - tmp30
    tmp32 = tmp3 * tmp31
    tmp33 = tmp30 + tmp32
    tmp36 = tl.full([1], 1.0, tl.float64)
    tmp37 = tmp35 - tmp36
    tmp38 = tmp37 * tmp33
    tl.store(in_out_ptr0 + (x0), tmp33, xmask)
    tl.store(out_ptr0 + (x0), tmp38, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/mo/cmoczkavqp45vinvwru3x7cp6v4bdsii27qytcfq63mlv6uj4jt7.py
# Topologically Sorted Source Nodes: [omega_16, getitem_306, omega_17, stretch_9, matmul_76, squeeze_19, truediv_233, mul_325, momentum_9], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze]
# Source node to ATen node mapping:
#   getitem_306 => slice_221
#   matmul_76 => view_249
#   momentum_9 => div_239
#   mul_325 => mul_384
#   omega_16 => mul_354
#   omega_17 => cat_95
#   squeeze_19 => squeeze_19
#   stretch_9 => div_231
#   truediv_233 => div_233
# Graph fragment:
#   %bmm_66 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_66]
#   %pow_132 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %add_309 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_309]
#   %pow_122 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_122]
#   %mul_354 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_309, %pow_122), kwargs = {})
#   %slice_221 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_354, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_95 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_221], 1), kwargs = {})
#   %div_231 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %view_249 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_66, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_19 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_249, -1), kwargs = {})
#   %div_233 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_19, %div_231), kwargs = {})
#   %mul_384 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_16, %cat_95), kwargs = {})
#   %div_239 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_384, %div_231), kwargs = {})
#   return %div_233,%div_239
triton_poi_fused_cat_div_mul_slice_squeeze_view_41 = async_compile.triton('triton_poi_fused_cat_div_mul_slice_squeeze_view_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_div_mul_slice_squeeze_view_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2544}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_div_mul_slice_squeeze_view_41(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], 50.76142131979695, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = (tmp0 / tmp3)
    tmp6 = x1
    tmp7 = tl.full([1], 0, tl.int64)
    tmp8 = tmp6 >= tmp7
    tmp9 = tl.full([1], 1, tl.int64)
    tmp10 = tmp6 < tmp9
    tmp11 = tl.full([1], 0.0, tl.float64)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp10, tmp11, tmp12)
    tmp14 = tmp6 >= tmp9
    tmp15 = tl.full([1], 15, tl.int64)
    tmp16 = tmp6 < tmp15
    tmp17 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1)), tmp14 & xmask, other=0.0)
    tmp18 = tl.load(in_ptr3 + (3 + x0 + 3*((-1) + x1)), tmp14 & xmask, other=0.0)
    tmp19 = tmp17 * tmp18
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp14, tmp19, tmp20)
    tmp22 = tl.where(tmp10, tmp13, tmp21)
    tmp23 = tmp5 * tmp22
    tmp24 = (tmp23 / tmp3)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
    tl.store(out_ptr0 + (x2), tmp24, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/64/c64oo2evxu5gikskpwqvdu4hvxtpsl3sx7ws22nycp5yndhyci6r.py
# Topologically Sorted Source Nodes: [cross, omega_16, getitem_306, omega_17, stretch_9, matmul_75, tangent_9, cross_27, moment_9, pad_56, pad_57, sub_146, pad_58, add_217, torques_27, cross_28, mul_324, torques_28, cross_29, add_220, mul_328, truediv_241, torques_29, mul_331, mul_332, truediv_243, add_224, pow_20, div_264], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
# Source node to ATen node mapping:
#   add_217 => add_329
#   add_220 => add_340
#   add_224 => add_344
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   cross_27 => mul_378, mul_379, sub_173
#   cross_28 => index_112, index_113, index_114, index_115, mul_381, mul_382, sub_175
#   cross_29 => index_116, index_117, index_118, index_119, mul_387, mul_388, sub_177
#   div_264 => div_264
#   getitem_306 => slice_221
#   matmul_75 => view_246
#   moment_9 => mul_380
#   mul_324 => mul_383
#   mul_328 => mul_389
#   mul_331 => mul_392
#   mul_332 => mul_393
#   omega_16 => mul_354
#   omega_17 => cat_95
#   pad_56 => constant_pad_nd_56
#   pad_57 => constant_pad_nd_57
#   pad_58 => constant_pad_nd_58
#   pow_20 => pow_136
#   stretch_9 => div_231
#   sub_146 => sub_174
#   tangent_9 => squeeze_18
#   torques_27 => add_330
#   torques_28 => add_335
#   torques_29 => add_341
#   truediv_241 => div_241
#   truediv_243 => div_243
# Graph fragment:
#   %div_238 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_238]
#   %index_108 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_108]
#   %index_109 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_109]
#   %index_110 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_110]
#   %index_111 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_111]
#   %constant_pad_nd_59 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_59]
#   %bmm_65 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_65]
#   %mul_371 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_371]
#   %div_239 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_239]
#   %add_309 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_309]
#   %pow_122 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_122]
#   %add_330 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_330]
#   %index_112 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_112]
#   %index_113 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_113]
#   %index_114 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_114]
#   %index_115 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_115]
#   %index_116 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_116]
#   %index_117 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_117]
#   %index_118 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_118]
#   %index_119 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_119]
#   %add_340 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_340]
#   %div_240 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_240]
#   %pow_132 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_132]
#   %mul_392 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_392]
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %primals_20 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_20]
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %mul_354 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_309, %pow_122), kwargs = {})
#   %slice_221 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_354, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_95 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_221], 1), kwargs = {})
#   %div_231 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_132, 0.019700000000000002), kwargs = {})
#   %view_246 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_65, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_18 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_246, -1), kwargs = {})
#   %mul_378 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_108, %index_109), kwargs = {})
#   %mul_379 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_110, %index_111), kwargs = {})
#   %sub_173 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_378, %mul_379), kwargs = {})
#   %mul_380 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_173, 0.009850000000000001), kwargs = {})
#   %constant_pad_nd_56 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_238, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_57 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_238, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_174 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_56, %constant_pad_nd_57), kwargs = {})
#   %constant_pad_nd_58 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_380, [0, 0, 1, 0], 0.0), kwargs = {})
#   %add_329 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_174, %constant_pad_nd_58), kwargs = {})
#   %add_330 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_329, %constant_pad_nd_59), kwargs = {})
#   %index_112 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_18, [None, None, %remainder]), kwargs = {})
#   %index_113 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_371, [None, None, %remainder_1]), kwargs = {})
#   %mul_381 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_112, %index_113), kwargs = {})
#   %index_114 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_18, [None, None, %remainder_1]), kwargs = {})
#   %index_115 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_371, [None, None, %remainder]), kwargs = {})
#   %mul_382 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_114, %index_115), kwargs = {})
#   %sub_175 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_381, %mul_382), kwargs = {})
#   %mul_383 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_175, 0.019700000000000002), kwargs = {})
#   %add_335 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_330, %mul_383), kwargs = {})
#   %index_116 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_239, [None, None, %remainder]), kwargs = {})
#   %index_117 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_95, [None, None, %remainder_1]), kwargs = {})
#   %mul_387 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_116, %index_117), kwargs = {})
#   %index_118 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_239, [None, None, %remainder_1]), kwargs = {})
#   %index_119 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_95, [None, None, %remainder]), kwargs = {})
#   %mul_388 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_118, %index_119), kwargs = {})
#   %sub_177 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_387, %mul_388), kwargs = {})
#   %add_340 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_335, %sub_177), kwargs = {})
#   %mul_389 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_239, %div_240), kwargs = {})
#   %div_241 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_389, %div_231), kwargs = {})
#   %add_341 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_340, %div_241), kwargs = {})
#   %mul_392 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_341, 8e-05), kwargs = {})
#   %mul_393 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_392, %div_231), kwargs = {})
#   %div_243 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_393, %primals_16), kwargs = {})
#   %add_344 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_95, %div_243), kwargs = {})
#   %pow_136 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%primals_20, %div_231), kwargs = {})
#   %div_264 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_241, %div_231), kwargs = {})
#   return %add_330,%index_112,%index_113,%index_114,%index_115,%index_116,%index_117,%index_118,%index_119,%add_340,%mul_392,%div_264,%add_344,%pow_136
triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_42 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'out_ptr10': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 24, 'num_store': 12, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 11808}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_42(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, out_ptr10, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp29 = tl.load(in_ptr5 + (x2), xmask)
    tmp31 = tl.load(in_ptr6 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp32 = tl.load(in_ptr7 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr6 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr7 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp35 = tl.load(in_ptr8 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp48 = tl.load(in_ptr8 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr8 + (x2), xmask)
    tmp66 = tl.load(in_ptr11 + (x1), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr12 + (x1), xmask, eviction_policy='evict_last')
    tmp83 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
    tmp86 = tl.load(in_ptr14 + (x0), xmask, eviction_policy='evict_last')
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 14, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 3*(x1)), tmp4 & xmask, other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.full([1], 0.0, tl.float64)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp6, tmp9, tmp10)
    tmp12 = tl.where(tmp4, tmp5, tmp11)
    tmp13 = (-1) + x1
    tmp14 = tmp13 >= tmp1
    tmp15 = tl.load(in_ptr0 + ((-3) + x2), tmp14 & xmask, other=0.0)
    tmp16 = tmp12 - tmp15
    tmp17 = tl.load(in_ptr1 + ((-3) + x2), tmp14 & xmask, other=0.0)
    tmp18 = tl.load(in_ptr2 + ((-3) + x2), tmp14 & xmask, other=0.0)
    tmp19 = tmp17 * tmp18
    tmp20 = tl.load(in_ptr3 + ((-3) + x2), tmp14 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr4 + ((-3) + x2), tmp14 & xmask, other=0.0)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp19 - tmp22
    tmp24 = tl.full([1], 0.009850000000000001, tl.float64)
    tmp25 = tmp23 * tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp14, tmp25, tmp26)
    tmp28 = tmp16 + tmp27
    tmp30 = tmp28 + tmp29
    tmp36 = tl.full([1], 1, tl.int64)
    tmp37 = tmp0 < tmp36
    tmp38 = tl.full([1], 0.0, tl.float64)
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp37, tmp38, tmp39)
    tmp41 = tmp0 >= tmp36
    tmp42 = tl.load(in_ptr9 + (3 + 3*((-1) + x1) + (((2 + x0) % 3))), tmp41 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tl.load(in_ptr10 + (3 + 3*((-1) + x1) + (((2 + x0) % 3))), tmp41 & xmask, eviction_policy='evict_last', other=0.0)
    tmp44 = tmp42 * tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp41, tmp44, tmp45)
    tmp47 = tl.where(tmp37, tmp40, tmp46)
    tmp49 = tl.load(in_ptr9 + (3 + 3*((-1) + x1) + (((1 + x0) % 3))), tmp41 & xmask, other=0.0)
    tmp50 = tl.load(in_ptr10 + (3 + 3*((-1) + x1) + (((1 + x0) % 3))), tmp41 & xmask, other=0.0)
    tmp51 = tmp49 * tmp50
    tmp52 = tl.full(tmp51.shape, 0.0, tmp51.dtype)
    tmp53 = tl.where(tmp41, tmp51, tmp52)
    tmp54 = tl.where(tmp37, tmp40, tmp53)
    tmp55 = tmp31 * tmp32
    tmp56 = tmp33 * tmp34
    tmp57 = tmp55 - tmp56
    tmp58 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp59 = tmp57 * tmp58
    tmp60 = tmp30 + tmp59
    tmp61 = tmp35 * tmp47
    tmp62 = tmp48 * tmp54
    tmp63 = tmp61 - tmp62
    tmp64 = tmp60 + tmp63
    tmp67 = tmp65 * tmp66
    tmp69 = tl.full([1], 50.76142131979695, tl.float64)
    tmp70 = tmp68 * tmp69
    tmp71 = (tmp67 / tmp70)
    tmp72 = tmp64 + tmp71
    tmp73 = tl.full([1], 8e-05, tl.float64)
    tmp74 = tmp72 * tmp73
    tmp75 = (tmp71 / tmp70)
    tmp76 = tl.load(in_ptr9 + (3 + x0 + 3*((-1) + x1)), tmp41 & xmask, other=0.0)
    tmp77 = tl.load(in_ptr10 + (3 + x0 + 3*((-1) + x1)), tmp41 & xmask, other=0.0)
    tmp78 = tmp76 * tmp77
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp41, tmp78, tmp79)
    tmp81 = tl.where(tmp37, tmp40, tmp80)
    tmp82 = tmp74 * tmp70
    tmp84 = (tmp82 / tmp83)
    tmp85 = tmp81 + tmp84
    tmp87 = libdevice.pow(tmp86, tmp70)
    tl.store(out_ptr0 + (x2), tmp31, xmask)
    tl.store(out_ptr1 + (x2), tmp32, xmask)
    tl.store(out_ptr2 + (x2), tmp33, xmask)
    tl.store(out_ptr3 + (x2), tmp34, xmask)
    tl.store(out_ptr4 + (x2), tmp35, xmask)
    tl.store(out_ptr5 + (x2), tmp47, xmask)
    tl.store(out_ptr6 + (x2), tmp48, xmask)
    tl.store(out_ptr7 + (x2), tmp54, xmask)
    tl.store(in_out_ptr0 + (x2), tmp74, xmask)
    tl.store(out_ptr8 + (x2), tmp75, xmask)
    tl.store(out_ptr9 + (x2), tmp85, xmask)
    tl.store(out_ptr10 + (x2), tmp87, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/qx/cqxfhkyjqt6tdgbb6t5gm5asyojnnsgup7tvkhrd2crv66nfhhmm.py
# Topologically Sorted Source Nodes: [omega_18, getitem_341, omega_19], Original ATen: [aten.mul, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   getitem_341 => slice_246
#   omega_18 => mul_394
#   omega_19 => cat_106
# Graph fragment:
#   %add_344 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_344]
#   %pow_136 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_136]
#   %mul_394 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_344, %pow_136), kwargs = {})
#   %slice_246 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_394, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_106 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_246], 1), kwargs = {})
#   return %cat_106
triton_poi_fused_cat_mul_slice_43 = async_compile.triton('triton_poi_fused_cat_mul_slice_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_mul_slice_43', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_mul_slice_43(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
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
    tmp11 = tl.load(in_ptr0 + (3 + x0 + 3*((-1) + x1)), tmp8 & xmask, other=0.0)
    tmp12 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1)), tmp8 & xmask, other=0.0)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.where(tmp4, tmp7, tmp15)
    tl.store(out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/no/cnol4m44whwrlg6i6ya7ujecdthme54o4sm3pjit2yylx6zvlh6k.py
# Topologically Sorted Source Nodes: [add_230], Original ATen: [aten.add]
# Source node to ATen node mapping:
#   add_230 => add_350
# Graph fragment:
#   %primals_21 : Tensor "f64[1][1]cuda:0" = PlaceHolder[target=primals_21]
#   %add_350 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_21, 0.0008), kwargs = {})
#   return %add_350
triton_poi_fused_add_44 = async_compile.triton('triton_poi_fused_add_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_44', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_44(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.full([1], 0.0008, tl.float64)
    tmp3 = tmp1 + tmp2
    tl.store(out_ptr0 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp3, None)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21 = args
        args.clear()
        s92 = primals_8
        assert_size_stride(primals_4, (1, 1, 1), (1, 1, 1))
        assert_size_stride(primals_2, (1, 3, 4), (12, 4, 1))
        assert_size_stride(primals_3, (1, 1, 1), (1, 1, 1))
        assert_size_stride(primals_1, (1, 3, 4), (12, 4, 1))
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            primals_4 = copy_misaligned(primals_4)
            primals_2 = copy_misaligned(primals_2)
            primals_3 = copy_misaligned(primals_3)
            primals_1 = copy_misaligned(primals_1)
            buf0 = empty_strided_cuda((1, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, mul_1], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_0.run(primals_4, primals_2, primals_3, primals_1, buf0, 12, stream=raw_stream0)
            assert_size_stride(primals_5, (3, 4), (4, 1))
            primals_5 = copy_misaligned(primals_5)
            buf1 = empty_strided_cuda((3, 3), (3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, mul_1, getattr_1, strain], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf0, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf1)
            buf5 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf2 = reinterpret_tensor(buf5, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain, strain_1, axial, zero, sigma], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select, aten.zeros_like, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf2, 15, stream=raw_stream0)
            buf3 = reinterpret_tensor(buf5, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [strain, strain_1, axial, zero, sigma], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select, aten.zeros_like, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf3, 15, stream=raw_stream0)
            buf4 = reinterpret_tensor(buf5, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [strain, strain_1, axial, zero, sigma], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select, aten.zeros_like, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf1, buf4, 15, stream=raw_stream0)
            buf8 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf6 = reinterpret_tensor(buf8, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain, strain_1, getitem_1, getitem_2, add_1, curvature], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf1, buf6, 28, stream=raw_stream0)
            del buf2
            del buf3
            del buf4
            buf7 = reinterpret_tensor(buf8, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [strain, strain_1, zero, getitem_1, getitem_2, add_1, curvature, getitem_3, kappa], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.zeros_like, aten.slice, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf7, 14, stream=raw_stream0)
            assert_size_stride(primals_9, (1, 15, 3), (s92, 3, 1))
            primals_9 = copy_misaligned(primals_9)
            buf9 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_6, mul_4], Original ATen: [aten.slice, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_6.run(primals_9, buf9, 42, stream=raw_stream0)
            del buf6
            del buf7
            buf19 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf10 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.unbind, aten.zeros_like, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf10, 14, stream=raw_stream0)
            buf11 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf13 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf12 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf16 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf15 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf17 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf20 = empty_strided_cuda((1, 14), (14, 1), torch.float64)
            buf21 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [unbind, zero_1, neg, neg_1, neg_2, skew, square, sum_1, squared, small], Original ATen: [aten.unbind, aten.zeros_like, aten.neg, aten.stack, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf9, buf11, buf13, buf12, buf16, buf15, buf17, buf20, buf21, 14, stream=raw_stream0)
            buf14 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.unbind, aten.zeros_like, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf14, 14, stream=raw_stream0)
            buf18 = reinterpret_tensor(buf19, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.unbind, aten.zeros_like, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf18, 14, stream=raw_stream0)
            buf22 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_1, matmul_1], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf19, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf19, (14, 3, 3), (9, 3, 1), 0), out=buf22)
            buf23 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_1, square, sum_1, squared, clamp_min, angle, truediv, sub_2, square_1, truediv_1, add_3, sin, truediv_2, first, truediv_3, sub_3, truediv_4, add_4, mul_5, sin_1, truediv_5, square_3, mul_6, second, identity, mul_7, add_5, matmul_1, mul_8, add_6], Original ATen: [aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul, aten.eye]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf21, buf20, buf19, buf22, buf23, 14, 9, stream=raw_stream0)
            assert_size_stride(primals_10, (1, 15, 3, 3), (135, 9, 3, 1))
            primals_10 = copy_misaligned(primals_10)
            buf24 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_11, rotated], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf23, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(primals_10, (14, 3, 3), (9, 3, 1), 9), out=buf24)
            assert_size_stride(primals_11, (3, ), (1, ))
            assert_size_stride(primals_6, (1, 16, 3), (48, 3, 1))
            assert_size_stride(primals_7, (1, 16, 3), (48, 3, 1))
            primals_11 = copy_misaligned(primals_11)
            primals_6 = copy_misaligned(primals_6)
            primals_7 = copy_misaligned(primals_7)
            buf25 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_4, getitem_5, mul_3, moved, expand, position], Original ATen: [aten.slice, aten.mul, aten.add, aten.expand, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_11.run(primals_11, primals_6, primals_7, buf25, 48, stream=raw_stream0)
            del primals_6
            assert_size_stride(primals_12, (3, 3), (3, 1))
            primals_12 = copy_misaligned(primals_12)
            buf26 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [rotated, expand_1, directors], Original ATen: [aten.view, aten.expand, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf24, buf26, 135, stream=raw_stream0)
            del buf24
            buf46 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_5, getitem_22, delta_v], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(primals_7, buf46, 45, stream=raw_stream0)
            buf27 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf47 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf48 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf49 = reinterpret_tensor(buf47, (1, 15, 1), (15, 1, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [getitem_12, getitem_13, edges, lengths, mul_20, sum_4, mul_21, stretch_rate], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf49, buf25, buf46, buf27, buf48, 15, stream=raw_stream0)
            buf28 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_12, getitem_13, edges, truediv_7], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf25, buf27, buf28, 45, stream=raw_stream0)
            buf29 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_12, getitem_13, edges, truediv_7, unsqueeze, matmul_3], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf26, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf28, (15, 3, 1), (3, 1, 0), 0), out=buf29)
            assert_size_stride(primals_14, (1, 1, 3), (3, 3, 1))
            assert_size_stride(primals_13, (3, ), (1, ))
            primals_14 = copy_misaligned(primals_14)
            primals_13 = copy_misaligned(primals_13)
            buf30 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [stretch, matmul_3, tangent, mul_9, sigma_1, sub_6, stress], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf27, buf29, primals_13, buf5, buf30, 45, stream=raw_stream0)
            buf31 = reinterpret_tensor(buf5, (15, 3, 1), (3, 1, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [transpose, unsqueeze_1, matmul_4], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf26, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf30, (15, 3, 1), (3, 1, 1), 0), out=buf31)
            buf33 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_14, getitem_15, transpose_1, relative], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf26, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf26, (14, 3, 3), (9, 1, 3), 0), out=buf33)
            buf34 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative, transpose_2, sub_8, skew_2, getitem_16, getitem_17, getitem_18, vector], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf33, buf34, 42, stream=raw_stream0)
            buf35 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf36 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf37 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative, diagonal, sum_2, sub_9, cosine, square_4, squared_1, clamp_min_1, sine, lt_1, gt, and_, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, atan2, truediv_11, factor], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf33, buf34, buf35, buf36, buf37, 14, stream=raw_stream0)
            del buf33
            assert_size_stride(primals_15, (1, 14, 3), (42, 3, 1))
            primals_15 = copy_misaligned(primals_15)
            buf38 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch, square_4, squared_1, clamp_min_1, sine, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, atan2, truediv_11, factor, mul_14, neg_3, kappa_1, getitem_19, getitem_20, add_9, joint_stretch, sub_10, mul_16, pow_1, couple], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf34, buf37, buf8, buf27, buf38, 42, stream=raw_stream0)
            buf39 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [square_4, squared_1, clamp_min_1, sine, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, atan2, truediv_11, factor, mul_14, neg_3, kappa_1, cross, moment], Original ATen: [aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.linalg_cross]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_20.run(buf34, buf37, buf38, buf39, 42, stream=raw_stream0)
            assert_size_stride(primals_16, (1, 1, 3), (3, 3, 1))
            primals_16 = copy_misaligned(primals_16)
            buf45 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf694 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch, mul_19, momentum, mul_22, truediv_16, div_723], Original ATen: [aten.div, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_21.run(primals_16, primals_9, buf27, buf49, buf45, buf694, 45, stream=raw_stream0)
            assert_size_stride(primals_20, (1, 1, 3), (3, 3, 1))
            primals_20 = copy_misaligned(primals_20)
            buf32 = reinterpret_tensor(buf31, (1, 15, 3), (45, 3, 1), 0); del buf31  # reuse
            buf40 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf41 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf42 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf43 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf44 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf50 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf51 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf52 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf53 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf54 = buf44; del buf44  # reuse
            buf55 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf56 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch, matmul_3, tangent, matmul_4, squeeze_1, truediv_8, cross, pad_2, pad_3, sub_11, pad_4, add_10, pad_5, torques, cross_1, mul_18, torques_1, cross_2, add_13, mul_22, truediv_16, torques_2, mul_25, mul_26, truediv_18, add_17, pow_2], Original ATen: [aten.div, aten.view, aten.squeeze, aten.linalg_cross, aten.constant_pad_nd, aten.sub, aten.add, aten.mul, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_pow_squeeze_sub_view_22.run(buf32, buf54, buf27, buf29, buf30, buf38, buf39, buf45, primals_9, buf49, primals_16, primals_20, buf40, buf41, buf42, buf43, buf50, buf51, buf52, buf53, buf55, buf56, 45, stream=raw_stream0)
            del primals_9
            buf59 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            buf57 = reinterpret_tensor(buf59, (1, 1, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zeros_like_2], Original ATen: [aten.zeros_like]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_zeros_like_23.run(buf57, 3, stream=raw_stream0)
            assert_size_stride(primals_17, (1, 16, 1), (16, 1, 1))
            assert_size_stride(primals_18, (3, ), (1, ))
            assert_size_stride(primals_19, (1, 1, 1), (1, 1, 1))
            primals_17 = copy_misaligned(primals_17)
            primals_18 = copy_misaligned(primals_18)
            primals_19 = copy_misaligned(primals_19)
            buf58 = reinterpret_tensor(buf59, (1, 15, 3), (48, 3, 1), 3)  # alias
            # Topologically Sorted Source Nodes: [pad, pad_1, forces, truediv_17, add_15, mul_23, add_16, velocity, zeros_like_2, getitem_24, velocity_1], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.zeros_like, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_24.run(primals_7, buf32, primals_17, primals_18, primals_19, buf58, 45, stream=raw_stream0)
            del primals_7
            buf60 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [omega, getitem_26, omega_1, getitem_29, mul_29], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf55, buf56, buf60, 42, stream=raw_stream0)
            del buf57
            del buf58
            buf70 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf61 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf61, 14, stream=raw_stream0)
            buf62 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf64 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf63 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf67 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf66 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf68 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf71 = reinterpret_tensor(buf37, (1, 14), (14, 1), 0); del buf37  # reuse
            buf72 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3, square_6, sum_5, squared_2, small_1], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf60, buf62, buf64, buf63, buf67, buf66, buf68, buf71, buf72, 14, stream=raw_stream0)
            buf65 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf65, 14, stream=raw_stream0)
            buf69 = reinterpret_tensor(buf70, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf69, 14, stream=raw_stream0)
            buf73 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_4, matmul_6], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf70, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf70, (14, 3, 3), (9, 3, 1), 0), out=buf73)
            buf74 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_4, square_6, sum_5, squared_2, clamp_min_2, angle_1, truediv_19, sub_13, square_7, truediv_20, add_19, sin_2, truediv_21, first_1, truediv_22, sub_14, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1, mul_32, add_21, matmul_6, mul_33, add_22], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf72, buf71, buf70, buf73, buf74, 14, 9, stream=raw_stream0)
            buf75 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_14, relative, rotated_1], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf74, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf26, (14, 3, 3), (9, 3, 1), 9), out=buf75)
            buf76 = buf0; del buf0  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, mul_35], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_26.run(primals_4, primals_2, primals_3, primals_1, buf76, 12, stream=raw_stream0)
            buf77 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, mul_35, strain_2], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf76, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf77)
            buf81 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf78 = reinterpret_tensor(buf81, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_2, strain_3, axial_1, sigma_2], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf78, 15, stream=raw_stream0)
            buf79 = reinterpret_tensor(buf81, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_2, strain_3, axial_1, sigma_2], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf79, 15, stream=raw_stream0)
            buf80 = reinterpret_tensor(buf81, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_2, strain_3, axial_1, sigma_2], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf77, buf80, 15, stream=raw_stream0)
            buf84 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf82 = reinterpret_tensor(buf84, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_2, strain_3, getitem_36, getitem_37, add_24, curvature_1], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf77, buf82, 28, stream=raw_stream0)
            del buf78
            del buf79
            del buf80
            buf83 = reinterpret_tensor(buf84, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_2, strain_3, getitem_36, getitem_37, add_24, curvature_1, kappa_2], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf83, 14, stream=raw_stream0)
            buf85 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_1, directors_1], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf75, buf85, 135, stream=raw_stream0)
            del buf82
            del buf83
            buf86 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_1, directors_1, getitem_46, rotated_2], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf74, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf85, (14, 3, 3), (9, 3, 1), 9), out=buf86)
            buf87 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand, getitem_12, getitem_28, mul_28, moved_1, position_1, getitem_39, moved_2, position_2], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf25, buf59, buf87, 48, stream=raw_stream0)
            buf88 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_2, directors_2], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf86, buf88, 135, stream=raw_stream0)
            del buf86
            buf114 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_28, getitem_57, delta_v_1], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf59, buf114, 45, stream=raw_stream0)
            buf89 = buf27; del buf27  # reuse
            buf115 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf116 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf117 = reinterpret_tensor(buf115, (1, 15, 1), (15, 1, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, lengths_1, mul_54, sum_9, mul_55, stretch_rate_1], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf117, buf87, buf114, buf89, buf116, 15, stream=raw_stream0)
            buf90 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, truediv_32], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf87, buf89, buf90, 45, stream=raw_stream0)
            buf91 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, truediv_32, unsqueeze_2, matmul_11], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf88, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf90, (15, 3, 1), (3, 1, 0), 0), out=buf91)
            buf92 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [stretch_1, matmul_11, tangent_1, mul_43, sigma_3, sub_21, stress_1], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf89, buf91, primals_13, buf81, buf92, 45, stream=raw_stream0)
            buf93 = reinterpret_tensor(buf81, (15, 3, 1), (3, 1, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, unsqueeze_3, matmul_12], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf88, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf92, (15, 3, 1), (3, 1, 1), 0), out=buf93)
            buf95 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_49, getitem_50, transpose_4, relative_1], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf88, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf88, (14, 3, 3), (9, 1, 3), 0), out=buf95)
            buf96 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_1, transpose_5, sub_23, skew_7, getitem_51, getitem_52, getitem_53, vector_1], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf95, buf96, 42, stream=raw_stream0)
            buf97 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf98 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf99 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_1, diagonal_1, sum_7, sub_24, cosine_1, square_14, squared_4, clamp_min_4, sine_1, lt_4, gt_1, and__1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf95, buf96, buf97, buf98, buf99, 14, stream=raw_stream0)
            del buf95
            buf100 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_1, square_14, squared_4, clamp_min_4, sine_1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1, mul_48, neg_10, kappa_3, getitem_54, getitem_55, add_32, joint_stretch_1, sub_25, mul_50, pow_3, couple_1], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf96, buf99, buf84, buf89, buf100, 42, stream=raw_stream0)
            buf101 = buf84; del buf84  # reuse
            buf102 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf103 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf104 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf107 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf105 = reinterpret_tensor(buf107, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_14, squared_4, clamp_min_4, sine_1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1, mul_48, neg_10, kappa_3, cross_3, moment_1], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf96, buf99, buf100, buf101, buf102, buf103, buf104, buf105, 42, stream=raw_stream0)
            buf106 = reinterpret_tensor(buf107, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_3, moment_1, pad_11], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf106, 3, stream=raw_stream0)
            buf113 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf693 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega, getitem_26, omega_1, stretch_1, mul_53, momentum_1, mul_56, truediv_41, div_672], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_30.run(primals_16, buf55, buf56, buf89, buf117, buf113, buf693, 45, stream=raw_stream0)
            del buf105
            del buf106
            buf94 = reinterpret_tensor(buf93, (1, 15, 3), (45, 3, 1), 0); del buf93  # reuse
            buf108 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf109 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf110 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf111 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf112 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf118 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf119 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf120 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf121 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf122 = buf108; del buf108  # reuse
            buf123 = buf122; del buf122  # reuse
            buf124 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf125 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega, getitem_26, omega_1, stretch_1, matmul_11, tangent_1, matmul_12, squeeze_3, truediv_33, cross_3, moment_1, pad_8, pad_9, sub_26, pad_10, add_33, torques_3, cross_4, mul_52, torques_4, cross_5, add_36, mul_56, truediv_41, torques_5, mul_59, mul_60, truediv_43, add_40, pow_4], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31.run(buf94, buf123, buf89, buf100, buf101, buf102, buf103, buf104, buf107, buf91, buf92, buf113, buf55, buf56, buf117, primals_16, primals_20, buf109, buf110, buf111, buf112, buf118, buf119, buf120, buf121, buf124, buf125, 45, stream=raw_stream0)
            buf126 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_6, pad_7, forces_1, truediv_42, add_38, mul_57, add_39, velocity_2, getitem_59, velocity_3], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf59, buf94, primals_17, primals_18, primals_19, buf126, 48, stream=raw_stream0)
            buf127 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_2, getitem_61, omega_3, getitem_64, mul_63], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf124, buf125, buf127, 42, stream=raw_stream0)
            buf137 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf128 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_3, neg_11, neg_12, neg_13, skew_8], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf128, 14, stream=raw_stream0)
            buf129 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf131 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf130 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf134 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf133 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf135 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf138 = reinterpret_tensor(buf99, (1, 14), (14, 1), 0); del buf99  # reuse
            buf139 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_3, neg_11, neg_12, neg_13, skew_8, square_16, sum_10, squared_5, small_3], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf127, buf129, buf131, buf130, buf134, buf133, buf135, buf138, buf139, 14, stream=raw_stream0)
            buf132 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_3, neg_11, neg_12, neg_13, skew_8], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf132, 14, stream=raw_stream0)
            buf136 = reinterpret_tensor(buf137, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_3, neg_11, neg_12, neg_13, skew_8], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf136, 14, stream=raw_stream0)
            buf140 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_9, matmul_14], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf137, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf137, (14, 3, 3), (9, 3, 1), 0), out=buf140)
            buf141 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_9, square_16, sum_10, squared_5, clamp_min_5, angle_3, truediv_44, sub_28, square_17, truediv_45, add_42, sin_6, truediv_46, first_3, truediv_47, sub_29, truediv_48, add_43, mul_64, sin_7, truediv_49, square_19, mul_65, second_3, mul_66, add_44, matmul_14, mul_67, add_45], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf139, buf138, buf137, buf140, buf141, 14, 9, stream=raw_stream0)
            buf142 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_49, relative_1, rotated_3], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf141, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf88, (14, 3, 3), (9, 3, 1), 9), out=buf142)
            buf143 = buf76; del buf76  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, mul_69], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_33.run(primals_4, primals_2, primals_3, primals_1, buf143, 12, stream=raw_stream0)
            buf144 = buf77; del buf77  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, mul_69, strain_4], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf143, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf144)
            buf148 = buf107; del buf107  # reuse
            buf145 = reinterpret_tensor(buf148, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_4, strain_5, axial_2, sigma_4], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf145, 15, stream=raw_stream0)
            buf146 = reinterpret_tensor(buf148, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_4, strain_5, axial_2, sigma_4], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf146, 15, stream=raw_stream0)
            buf147 = reinterpret_tensor(buf148, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_4, strain_5, axial_2, sigma_4], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf144, buf147, 15, stream=raw_stream0)
            buf151 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf149 = reinterpret_tensor(buf151, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_4, strain_5, getitem_71, getitem_72, add_47, curvature_2], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf144, buf149, 28, stream=raw_stream0)
            del buf145
            del buf146
            del buf147
            buf150 = reinterpret_tensor(buf151, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_4, strain_5, getitem_71, getitem_72, add_47, curvature_2, kappa_4], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf150, 14, stream=raw_stream0)
            buf152 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_3, directors_3], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf142, buf152, 135, stream=raw_stream0)
            del buf149
            del buf150
            buf153 = buf142; del buf142  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_3, directors_3, getitem_81, rotated_4], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf141, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf152, (14, 3, 3), (9, 3, 1), 9), out=buf153)
            buf154 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_47, getitem_63, mul_62, moved_3, position_3, getitem_74, moved_4, position_4], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf87, buf126, buf154, 48, stream=raw_stream0)
            buf155 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_4, directors_4], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf153, buf155, 135, stream=raw_stream0)
            del buf153
            buf181 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_63, getitem_92, delta_v_2], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf126, buf181, 45, stream=raw_stream0)
            buf156 = buf89; del buf89  # reuse
            buf182 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf183 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf184 = reinterpret_tensor(buf182, (1, 15, 1), (15, 1, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, lengths_2, mul_88, sum_14, mul_89, stretch_rate_2], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf184, buf154, buf181, buf156, buf183, 15, stream=raw_stream0)
            buf157 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, truediv_57], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf154, buf156, buf157, 45, stream=raw_stream0)
            buf158 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, truediv_57, unsqueeze_4, matmul_19], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf155, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf157, (15, 3, 1), (3, 1, 0), 0), out=buf158)
            buf159 = buf157; del buf157  # reuse
            # Topologically Sorted Source Nodes: [stretch_2, matmul_19, tangent_2, mul_77, sigma_5, sub_36, stress_2], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf156, buf158, primals_13, buf148, buf159, 45, stream=raw_stream0)
            buf160 = reinterpret_tensor(buf148, (15, 3, 1), (3, 1, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [transpose_6, unsqueeze_5, matmul_20], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf155, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf159, (15, 3, 1), (3, 1, 1), 0), out=buf160)
            buf162 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_84, getitem_85, transpose_7, relative_2], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf155, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf155, (14, 3, 3), (9, 1, 3), 0), out=buf162)
            buf163 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_2, transpose_8, sub_38, skew_12, getitem_86, getitem_87, getitem_88, vector_2], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf162, buf163, 42, stream=raw_stream0)
            buf164 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf165 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf166 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_2, diagonal_2, sum_12, sub_39, cosine_2, square_24, squared_7, clamp_min_7, sine_2, lt_7, gt_2, and__2, truediv_59, add_53, square_25, mul_81, truediv_60, add_54, atan2_2, truediv_61, factor_2], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf162, buf163, buf164, buf165, buf166, 14, stream=raw_stream0)
            del buf162
            buf167 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_2, square_24, squared_7, clamp_min_7, sine_2, truediv_59, add_53, square_25, mul_81, truediv_60, add_54, atan2_2, truediv_61, factor_2, mul_82, neg_17, kappa_5, getitem_89, getitem_90, add_55, joint_stretch_2, sub_40, mul_84, pow_5, couple_2], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf163, buf166, buf151, buf156, buf167, 42, stream=raw_stream0)
            buf168 = buf151; del buf151  # reuse
            buf169 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf170 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf171 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf174 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf172 = reinterpret_tensor(buf174, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_24, squared_7, clamp_min_7, sine_2, truediv_59, add_53, square_25, mul_81, truediv_60, add_54, atan2_2, truediv_61, factor_2, mul_82, neg_17, kappa_5, cross_6, moment_2], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf163, buf166, buf167, buf168, buf169, buf170, buf171, buf172, 42, stream=raw_stream0)
            buf173 = reinterpret_tensor(buf174, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_6, moment_2, pad_17], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf173, 3, stream=raw_stream0)
            buf180 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf692 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_2, getitem_61, omega_3, stretch_2, mul_87, momentum_2, mul_90, truediv_66, div_621], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_30.run(primals_16, buf124, buf125, buf156, buf184, buf180, buf692, 45, stream=raw_stream0)
            del buf172
            del buf173
            buf161 = reinterpret_tensor(buf160, (1, 15, 3), (45, 3, 1), 0); del buf160  # reuse
            buf175 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf176 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf177 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf178 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf179 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf185 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf186 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf187 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf188 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf189 = buf175; del buf175  # reuse
            buf190 = buf189; del buf189  # reuse
            buf191 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf192 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_2, getitem_61, omega_3, stretch_2, matmul_19, tangent_2, matmul_20, squeeze_5, truediv_58, cross_6, moment_2, pad_14, pad_15, sub_41, pad_16, add_56, torques_6, cross_7, mul_86, torques_7, cross_8, add_59, mul_90, truediv_66, torques_8, mul_93, mul_94, truediv_68, add_63, pow_6], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31.run(buf161, buf190, buf156, buf167, buf168, buf169, buf170, buf171, buf174, buf158, buf159, buf180, buf124, buf125, buf184, primals_16, primals_20, buf176, buf177, buf178, buf179, buf185, buf186, buf187, buf188, buf191, buf192, 45, stream=raw_stream0)
            buf193 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_12, pad_13, forces_2, truediv_67, add_61, mul_91, add_62, velocity_4, getitem_94, velocity_5], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf126, buf161, primals_17, primals_18, primals_19, buf193, 48, stream=raw_stream0)
            buf194 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_4, getitem_96, omega_5, getitem_99, mul_97], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf191, buf192, buf194, 42, stream=raw_stream0)
            buf204 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf195 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_5, neg_18, neg_19, neg_20, skew_13], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf195, 14, stream=raw_stream0)
            buf196 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf198 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf197 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf201 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf200 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf202 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf205 = reinterpret_tensor(buf166, (1, 14), (14, 1), 0); del buf166  # reuse
            buf206 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_5, neg_18, neg_19, neg_20, skew_13, square_26, sum_15, squared_8, small_5], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf194, buf196, buf198, buf197, buf201, buf200, buf202, buf205, buf206, 14, stream=raw_stream0)
            buf199 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_5, neg_18, neg_19, neg_20, skew_13], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf199, 14, stream=raw_stream0)
            buf203 = reinterpret_tensor(buf204, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_5, neg_18, neg_19, neg_20, skew_13], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf203, 14, stream=raw_stream0)
            buf207 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_14, matmul_22], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf204, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf204, (14, 3, 3), (9, 3, 1), 0), out=buf207)
            buf208 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_14, square_26, sum_15, squared_8, clamp_min_8, angle_5, truediv_69, sub_43, square_27, truediv_70, add_65, sin_10, truediv_71, first_5, truediv_72, sub_44, truediv_73, add_66, mul_98, sin_11, truediv_74, square_29, mul_99, second_5, mul_100, add_67, matmul_22, mul_101, add_68], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf206, buf205, buf204, buf207, buf208, 14, 9, stream=raw_stream0)
            buf209 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_84, relative_2, rotated_5], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf208, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf155, (14, 3, 3), (9, 3, 1), 9), out=buf209)
            buf210 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, mul_103], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_34.run(primals_4, primals_2, primals_3, primals_1, buf210, 12, stream=raw_stream0)
            buf211 = buf144; del buf144  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, mul_103, strain_6], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf210, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf211)
            buf215 = buf174; del buf174  # reuse
            buf212 = reinterpret_tensor(buf215, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_6, strain_7, axial_3, sigma_6], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf212, 15, stream=raw_stream0)
            buf213 = reinterpret_tensor(buf215, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_6, strain_7, axial_3, sigma_6], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf213, 15, stream=raw_stream0)
            buf214 = reinterpret_tensor(buf215, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_6, strain_7, axial_3, sigma_6], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf211, buf214, 15, stream=raw_stream0)
            buf218 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf216 = reinterpret_tensor(buf218, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_6, strain_7, getitem_106, getitem_107, add_70, curvature_3], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf211, buf216, 28, stream=raw_stream0)
            del buf212
            del buf213
            del buf214
            buf217 = reinterpret_tensor(buf218, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_6, strain_7, getitem_106, getitem_107, add_70, curvature_3, kappa_6], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf217, 14, stream=raw_stream0)
            buf219 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_5, directors_5], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf209, buf219, 135, stream=raw_stream0)
            del buf216
            del buf217
            buf220 = buf209; del buf209  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_5, directors_5, getitem_116, rotated_6], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf208, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf219, (14, 3, 3), (9, 3, 1), 9), out=buf220)
            buf221 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_82, getitem_98, mul_96, moved_5, position_5, getitem_109, moved_6, position_6], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf154, buf193, buf221, 48, stream=raw_stream0)
            buf222 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_6, directors_6], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf220, buf222, 135, stream=raw_stream0)
            del buf220
            buf248 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_98, getitem_127, delta_v_3], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf193, buf248, 45, stream=raw_stream0)
            buf223 = buf156; del buf156  # reuse
            buf249 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf250 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf251 = reinterpret_tensor(buf249, (1, 15, 1), (15, 1, 1), 0); del buf249  # reuse
            # Topologically Sorted Source Nodes: [getitem_117, getitem_118, edges_3, lengths_3, mul_122, sum_19, mul_123, stretch_rate_3], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf251, buf221, buf248, buf223, buf250, 15, stream=raw_stream0)
            buf224 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_117, getitem_118, edges_3, truediv_82], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf221, buf223, buf224, 45, stream=raw_stream0)
            buf225 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_117, getitem_118, edges_3, truediv_82, unsqueeze_6, matmul_27], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf222, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf224, (15, 3, 1), (3, 1, 0), 0), out=buf225)
            buf226 = buf224; del buf224  # reuse
            # Topologically Sorted Source Nodes: [stretch_3, matmul_27, tangent_3, mul_111, sigma_7, sub_51, stress_3], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf223, buf225, primals_13, buf215, buf226, 45, stream=raw_stream0)
            buf227 = reinterpret_tensor(buf215, (15, 3, 1), (3, 1, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [transpose_9, unsqueeze_7, matmul_28], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf222, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf226, (15, 3, 1), (3, 1, 1), 0), out=buf227)
            buf229 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_119, getitem_120, transpose_10, relative_3], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf222, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf222, (14, 3, 3), (9, 1, 3), 0), out=buf229)
            buf230 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_3, transpose_11, sub_53, skew_17, getitem_121, getitem_122, getitem_123, vector_3], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf229, buf230, 42, stream=raw_stream0)
            buf231 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf232 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf233 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_3, diagonal_3, sum_17, sub_54, cosine_3, square_34, squared_10, clamp_min_10, sine_3, lt_10, gt_3, and__3, truediv_84, add_76, square_35, mul_115, truediv_85, add_77, atan2_3, truediv_86, factor_3], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf229, buf230, buf231, buf232, buf233, 14, stream=raw_stream0)
            del buf229
            buf234 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_3, square_34, squared_10, clamp_min_10, sine_3, truediv_84, add_76, square_35, mul_115, truediv_85, add_77, atan2_3, truediv_86, factor_3, mul_116, neg_24, kappa_7, getitem_124, getitem_125, add_78, joint_stretch_3, sub_55, mul_118, pow_7, couple_3], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf230, buf233, buf218, buf223, buf234, 42, stream=raw_stream0)
            buf235 = buf218; del buf218  # reuse
            buf236 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf237 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf238 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf241 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf239 = reinterpret_tensor(buf241, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_34, squared_10, clamp_min_10, sine_3, truediv_84, add_76, square_35, mul_115, truediv_85, add_77, atan2_3, truediv_86, factor_3, mul_116, neg_24, kappa_7, cross_9, moment_3], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf230, buf233, buf234, buf235, buf236, buf237, buf238, buf239, 42, stream=raw_stream0)
            buf240 = reinterpret_tensor(buf241, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_9, moment_3, pad_23], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf240, 3, stream=raw_stream0)
            buf247 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf691 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_4, getitem_96, omega_5, stretch_3, mul_121, momentum_3, mul_124, truediv_91, div_570], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_30.run(primals_16, buf191, buf192, buf223, buf251, buf247, buf691, 45, stream=raw_stream0)
            del buf239
            del buf240
            buf228 = reinterpret_tensor(buf227, (1, 15, 3), (45, 3, 1), 0); del buf227  # reuse
            buf242 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf243 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf244 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf245 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf246 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf252 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf253 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf254 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf255 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf256 = buf242; del buf242  # reuse
            buf257 = buf256; del buf256  # reuse
            buf258 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf259 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_4, getitem_96, omega_5, stretch_3, matmul_27, tangent_3, matmul_28, squeeze_7, truediv_83, cross_9, moment_3, pad_20, pad_21, sub_56, pad_22, add_79, torques_9, cross_10, mul_120, torques_10, cross_11, add_82, mul_124, truediv_91, torques_11, mul_127, mul_128, truediv_93, add_86, pow_8], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31.run(buf228, buf257, buf223, buf234, buf235, buf236, buf237, buf238, buf241, buf225, buf226, buf247, buf191, buf192, buf251, primals_16, primals_20, buf243, buf244, buf245, buf246, buf252, buf253, buf254, buf255, buf258, buf259, 45, stream=raw_stream0)
            buf260 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_18, pad_19, forces_3, truediv_92, add_84, mul_125, add_85, velocity_6, getitem_129, velocity_7], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf193, buf228, primals_17, primals_18, primals_19, buf260, 48, stream=raw_stream0)
            buf261 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_6, getitem_131, omega_7, getitem_134, mul_131], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf258, buf259, buf261, 42, stream=raw_stream0)
            buf271 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf262 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_7, neg_25, neg_26, neg_27, skew_18], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf262, 14, stream=raw_stream0)
            buf263 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf265 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf264 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf268 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf267 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf269 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf272 = reinterpret_tensor(buf233, (1, 14), (14, 1), 0); del buf233  # reuse
            buf273 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_7, neg_25, neg_26, neg_27, skew_18, square_36, sum_20, squared_11, small_7], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf261, buf263, buf265, buf264, buf268, buf267, buf269, buf272, buf273, 14, stream=raw_stream0)
            buf266 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_7, neg_25, neg_26, neg_27, skew_18], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf266, 14, stream=raw_stream0)
            buf270 = reinterpret_tensor(buf271, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_7, neg_25, neg_26, neg_27, skew_18], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf270, 14, stream=raw_stream0)
            buf274 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_19, matmul_30], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf271, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf271, (14, 3, 3), (9, 3, 1), 0), out=buf274)
            buf275 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_19, square_36, sum_20, squared_11, clamp_min_11, angle_7, truediv_94, sub_58, square_37, truediv_95, add_88, sin_14, truediv_96, first_7, truediv_97, sub_59, truediv_98, add_89, mul_132, sin_15, truediv_99, square_39, mul_133, second_7, mul_134, add_90, matmul_30, mul_135, add_91], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf273, buf272, buf271, buf274, buf275, 14, 9, stream=raw_stream0)
            buf276 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_119, relative_3, rotated_7], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf275, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf222, (14, 3, 3), (9, 3, 1), 9), out=buf276)
            buf277 = buf210; del buf210  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, mul_137], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_35.run(primals_4, primals_2, primals_3, primals_1, buf277, 12, stream=raw_stream0)
            buf278 = buf211; del buf211  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, mul_137, strain_8], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf277, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf278)
            buf282 = buf241; del buf241  # reuse
            buf279 = reinterpret_tensor(buf282, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_8, strain_9, axial_4, sigma_8], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf279, 15, stream=raw_stream0)
            buf280 = reinterpret_tensor(buf282, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_8, strain_9, axial_4, sigma_8], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf280, 15, stream=raw_stream0)
            buf281 = reinterpret_tensor(buf282, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_8, strain_9, axial_4, sigma_8], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf278, buf281, 15, stream=raw_stream0)
            buf285 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf283 = reinterpret_tensor(buf285, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_8, strain_9, getitem_141, getitem_142, add_93, curvature_4], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf278, buf283, 28, stream=raw_stream0)
            del buf279
            del buf280
            del buf281
            buf284 = reinterpret_tensor(buf285, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_8, strain_9, getitem_141, getitem_142, add_93, curvature_4, kappa_8], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf284, 14, stream=raw_stream0)
            buf286 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_7, directors_7], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf276, buf286, 135, stream=raw_stream0)
            del buf283
            del buf284
            buf287 = buf276; del buf276  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_7, directors_7, getitem_151, rotated_8], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf275, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf286, (14, 3, 3), (9, 3, 1), 9), out=buf287)
            buf288 = buf193; del buf193  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_117, getitem_133, mul_130, moved_7, position_7, getitem_144, moved_8, position_8], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf221, buf260, buf288, 48, stream=raw_stream0)
            buf289 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_8, directors_8], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf287, buf289, 135, stream=raw_stream0)
            del buf287
            buf315 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_133, getitem_162, delta_v_4], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf260, buf315, 45, stream=raw_stream0)
            buf290 = buf223; del buf223  # reuse
            buf316 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf317 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf318 = reinterpret_tensor(buf316, (1, 15, 1), (15, 1, 1), 0); del buf316  # reuse
            # Topologically Sorted Source Nodes: [getitem_152, getitem_153, edges_4, lengths_4, mul_156, sum_24, mul_157, stretch_rate_4], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf318, buf288, buf315, buf290, buf317, 15, stream=raw_stream0)
            buf291 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_152, getitem_153, edges_4, truediv_107], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf288, buf290, buf291, 45, stream=raw_stream0)
            buf292 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_152, getitem_153, edges_4, truediv_107, unsqueeze_8, matmul_35], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf289, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf291, (15, 3, 1), (3, 1, 0), 0), out=buf292)
            buf293 = buf291; del buf291  # reuse
            # Topologically Sorted Source Nodes: [stretch_4, matmul_35, tangent_4, mul_145, sigma_9, sub_66, stress_4], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf290, buf292, primals_13, buf282, buf293, 45, stream=raw_stream0)
            buf294 = reinterpret_tensor(buf282, (15, 3, 1), (3, 1, 1), 0); del buf282  # reuse
            # Topologically Sorted Source Nodes: [transpose_12, unsqueeze_9, matmul_36], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf289, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf293, (15, 3, 1), (3, 1, 1), 0), out=buf294)
            buf296 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_154, getitem_155, transpose_13, relative_4], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf289, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf289, (14, 3, 3), (9, 1, 3), 0), out=buf296)
            buf297 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_4, transpose_14, sub_68, skew_22, getitem_156, getitem_157, getitem_158, vector_4], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf296, buf297, 42, stream=raw_stream0)
            buf298 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf299 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf300 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_4, diagonal_4, sum_22, sub_69, cosine_4, square_44, squared_13, clamp_min_13, sine_4, lt_13, gt_4, and__4, truediv_109, add_99, square_45, mul_149, truediv_110, add_100, atan2_4, truediv_111, factor_4], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf296, buf297, buf298, buf299, buf300, 14, stream=raw_stream0)
            del buf296
            buf301 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_4, square_44, squared_13, clamp_min_13, sine_4, truediv_109, add_99, square_45, mul_149, truediv_110, add_100, atan2_4, truediv_111, factor_4, mul_150, neg_31, kappa_9, getitem_159, getitem_160, add_101, joint_stretch_4, sub_70, mul_152, pow_9, couple_4], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf297, buf300, buf285, buf290, buf301, 42, stream=raw_stream0)
            buf302 = buf285; del buf285  # reuse
            buf303 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf304 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf305 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf308 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf306 = reinterpret_tensor(buf308, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_44, squared_13, clamp_min_13, sine_4, truediv_109, add_99, square_45, mul_149, truediv_110, add_100, atan2_4, truediv_111, factor_4, mul_150, neg_31, kappa_9, cross_12, moment_4], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf297, buf300, buf301, buf302, buf303, buf304, buf305, buf306, 42, stream=raw_stream0)
            buf307 = reinterpret_tensor(buf308, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_12, moment_4, pad_29], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf307, 3, stream=raw_stream0)
            buf314 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf690 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_6, getitem_131, omega_7, stretch_4, mul_155, momentum_4, mul_158, truediv_116, div_519], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_30.run(primals_16, buf258, buf259, buf290, buf318, buf314, buf690, 45, stream=raw_stream0)
            del buf306
            del buf307
            buf295 = reinterpret_tensor(buf294, (1, 15, 3), (45, 3, 1), 0); del buf294  # reuse
            buf309 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf310 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf311 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf312 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf313 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf319 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf320 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf321 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf322 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf323 = buf309; del buf309  # reuse
            buf324 = buf323; del buf323  # reuse
            buf325 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf326 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_6, getitem_131, omega_7, stretch_4, matmul_35, tangent_4, matmul_36, squeeze_9, truediv_108, cross_12, moment_4, pad_26, pad_27, sub_71, pad_28, add_102, torques_12, cross_13, mul_154, torques_13, cross_14, add_105, mul_158, truediv_116, torques_14, mul_161, mul_162, truediv_118, add_109, pow_10], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31.run(buf295, buf324, buf290, buf301, buf302, buf303, buf304, buf305, buf308, buf292, buf293, buf314, buf258, buf259, buf318, primals_16, primals_20, buf310, buf311, buf312, buf313, buf319, buf320, buf321, buf322, buf325, buf326, 45, stream=raw_stream0)
            buf327 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_24, pad_25, forces_4, truediv_117, add_107, mul_159, add_108, velocity_8, getitem_164, velocity_9], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf260, buf295, primals_17, primals_18, primals_19, buf327, 48, stream=raw_stream0)
            buf328 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_8, getitem_166, omega_9, getitem_169, mul_165], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf325, buf326, buf328, 42, stream=raw_stream0)
            buf338 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf329 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_9, neg_32, neg_33, neg_34, skew_23], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf329, 14, stream=raw_stream0)
            buf330 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf332 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf331 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf335 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf334 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf336 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf339 = reinterpret_tensor(buf300, (1, 14), (14, 1), 0); del buf300  # reuse
            buf340 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_9, neg_32, neg_33, neg_34, skew_23, square_46, sum_25, squared_14, small_9], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf328, buf330, buf332, buf331, buf335, buf334, buf336, buf339, buf340, 14, stream=raw_stream0)
            buf333 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_9, neg_32, neg_33, neg_34, skew_23], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf333, 14, stream=raw_stream0)
            buf337 = reinterpret_tensor(buf338, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_9, neg_32, neg_33, neg_34, skew_23], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf337, 14, stream=raw_stream0)
            buf341 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_24, matmul_38], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf338, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf338, (14, 3, 3), (9, 3, 1), 0), out=buf341)
            buf342 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_24, square_46, sum_25, squared_14, clamp_min_14, angle_9, truediv_119, sub_73, square_47, truediv_120, add_111, sin_18, truediv_121, first_9, truediv_122, sub_74, truediv_123, add_112, mul_166, sin_19, truediv_124, square_49, mul_167, second_9, mul_168, add_113, matmul_38, mul_169, add_114], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf340, buf339, buf338, buf341, buf342, 14, 9, stream=raw_stream0)
            buf343 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_154, relative_4, rotated_9], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf342, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf289, (14, 3, 3), (9, 3, 1), 9), out=buf343)
            buf344 = buf277; del buf277  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, mul_171], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_36.run(primals_4, primals_2, primals_3, primals_1, buf344, 12, stream=raw_stream0)
            buf345 = buf278; del buf278  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, mul_171, strain_10], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf344, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf345)
            buf349 = buf308; del buf308  # reuse
            buf346 = reinterpret_tensor(buf349, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_10, strain_11, axial_5, sigma_10], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf346, 15, stream=raw_stream0)
            buf347 = reinterpret_tensor(buf349, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_10, strain_11, axial_5, sigma_10], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf347, 15, stream=raw_stream0)
            buf348 = reinterpret_tensor(buf349, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_10, strain_11, axial_5, sigma_10], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf345, buf348, 15, stream=raw_stream0)
            buf352 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf350 = reinterpret_tensor(buf352, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_10, strain_11, getitem_176, getitem_177, add_116, curvature_5], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf345, buf350, 28, stream=raw_stream0)
            del buf346
            del buf347
            del buf348
            buf351 = reinterpret_tensor(buf352, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_10, strain_11, getitem_176, getitem_177, add_116, curvature_5, kappa_10], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf351, 14, stream=raw_stream0)
            buf353 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_9, directors_9], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf343, buf353, 135, stream=raw_stream0)
            del buf350
            del buf351
            buf354 = buf343; del buf343  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_9, directors_9, getitem_186, rotated_10], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf342, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf353, (14, 3, 3), (9, 3, 1), 9), out=buf354)
            buf355 = buf260; del buf260  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_152, getitem_168, mul_164, moved_9, position_9, getitem_179, moved_10, position_10], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf288, buf327, buf355, 48, stream=raw_stream0)
            buf356 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_10, directors_10], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf354, buf356, 135, stream=raw_stream0)
            del buf354
            buf382 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_168, getitem_197, delta_v_5], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf327, buf382, 45, stream=raw_stream0)
            buf357 = buf290; del buf290  # reuse
            buf383 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf384 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf385 = reinterpret_tensor(buf383, (1, 15, 1), (15, 1, 1), 0); del buf383  # reuse
            # Topologically Sorted Source Nodes: [getitem_187, getitem_188, edges_5, lengths_5, mul_190, sum_29, mul_191, stretch_rate_5], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf385, buf355, buf382, buf357, buf384, 15, stream=raw_stream0)
            buf358 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_187, getitem_188, edges_5, truediv_132], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf355, buf357, buf358, 45, stream=raw_stream0)
            buf359 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_187, getitem_188, edges_5, truediv_132, unsqueeze_10, matmul_43], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf356, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf358, (15, 3, 1), (3, 1, 0), 0), out=buf359)
            buf360 = buf358; del buf358  # reuse
            # Topologically Sorted Source Nodes: [stretch_5, matmul_43, tangent_5, mul_179, sigma_11, sub_81, stress_5], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf357, buf359, primals_13, buf349, buf360, 45, stream=raw_stream0)
            buf361 = reinterpret_tensor(buf349, (15, 3, 1), (3, 1, 1), 0); del buf349  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, unsqueeze_11, matmul_44], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf356, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf360, (15, 3, 1), (3, 1, 1), 0), out=buf361)
            buf363 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_189, getitem_190, transpose_16, relative_5], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf356, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf356, (14, 3, 3), (9, 1, 3), 0), out=buf363)
            buf364 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_5, transpose_17, sub_83, skew_27, getitem_191, getitem_192, getitem_193, vector_5], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf363, buf364, 42, stream=raw_stream0)
            buf365 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf366 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf367 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_5, diagonal_5, sum_27, sub_84, cosine_5, square_54, squared_16, clamp_min_16, sine_5, lt_16, gt_5, and__5, truediv_134, add_122, square_55, mul_183, truediv_135, add_123, atan2_5, truediv_136, factor_5], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf363, buf364, buf365, buf366, buf367, 14, stream=raw_stream0)
            del buf363
            buf368 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_5, square_54, squared_16, clamp_min_16, sine_5, truediv_134, add_122, square_55, mul_183, truediv_135, add_123, atan2_5, truediv_136, factor_5, mul_184, neg_38, kappa_11, getitem_194, getitem_195, add_124, joint_stretch_5, sub_85, mul_186, pow_11, couple_5], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf364, buf367, buf352, buf357, buf368, 42, stream=raw_stream0)
            buf369 = buf352; del buf352  # reuse
            buf370 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf371 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf372 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf375 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf373 = reinterpret_tensor(buf375, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_54, squared_16, clamp_min_16, sine_5, truediv_134, add_122, square_55, mul_183, truediv_135, add_123, atan2_5, truediv_136, factor_5, mul_184, neg_38, kappa_11, cross_15, moment_5], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf364, buf367, buf368, buf369, buf370, buf371, buf372, buf373, 42, stream=raw_stream0)
            buf374 = reinterpret_tensor(buf375, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_15, moment_5, pad_35], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf374, 3, stream=raw_stream0)
            buf381 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf689 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_8, getitem_166, omega_9, stretch_5, mul_189, momentum_5, mul_192, truediv_141, div_468], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_30.run(primals_16, buf325, buf326, buf357, buf385, buf381, buf689, 45, stream=raw_stream0)
            del buf373
            del buf374
            buf362 = reinterpret_tensor(buf361, (1, 15, 3), (45, 3, 1), 0); del buf361  # reuse
            buf376 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf377 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf378 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf379 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf380 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf386 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf387 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf388 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf389 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf390 = buf376; del buf376  # reuse
            buf391 = buf390; del buf390  # reuse
            buf392 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf393 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_8, getitem_166, omega_9, stretch_5, matmul_43, tangent_5, matmul_44, squeeze_11, truediv_133, cross_15, moment_5, pad_32, pad_33, sub_86, pad_34, add_125, torques_15, cross_16, mul_188, torques_16, cross_17, add_128, mul_192, truediv_141, torques_17, mul_195, mul_196, truediv_143, add_132, pow_12], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31.run(buf362, buf391, buf357, buf368, buf369, buf370, buf371, buf372, buf375, buf359, buf360, buf381, buf325, buf326, buf385, primals_16, primals_20, buf377, buf378, buf379, buf380, buf386, buf387, buf388, buf389, buf392, buf393, 45, stream=raw_stream0)
            buf394 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_30, pad_31, forces_5, truediv_142, add_130, mul_193, add_131, velocity_10, getitem_199, velocity_11], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf327, buf362, primals_17, primals_18, primals_19, buf394, 48, stream=raw_stream0)
            buf395 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_10, getitem_201, omega_11, getitem_204, mul_199], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf392, buf393, buf395, 42, stream=raw_stream0)
            buf405 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf396 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_11, neg_39, neg_40, neg_41, skew_28], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf396, 14, stream=raw_stream0)
            buf397 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf399 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf398 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf402 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf401 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf403 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf406 = reinterpret_tensor(buf367, (1, 14), (14, 1), 0); del buf367  # reuse
            buf407 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_11, neg_39, neg_40, neg_41, skew_28, square_56, sum_30, squared_17, small_11], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf395, buf397, buf399, buf398, buf402, buf401, buf403, buf406, buf407, 14, stream=raw_stream0)
            buf400 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_11, neg_39, neg_40, neg_41, skew_28], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf400, 14, stream=raw_stream0)
            buf404 = reinterpret_tensor(buf405, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_11, neg_39, neg_40, neg_41, skew_28], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf404, 14, stream=raw_stream0)
            buf408 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_29, matmul_46], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf405, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf405, (14, 3, 3), (9, 3, 1), 0), out=buf408)
            buf409 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_29, square_56, sum_30, squared_17, clamp_min_17, angle_11, truediv_144, sub_88, square_57, truediv_145, add_134, sin_22, truediv_146, first_11, truediv_147, sub_89, truediv_148, add_135, mul_200, sin_23, truediv_149, square_59, mul_201, second_11, mul_202, add_136, matmul_46, mul_203, add_137], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf407, buf406, buf405, buf408, buf409, 14, 9, stream=raw_stream0)
            buf410 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_189, relative_5, rotated_11], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf409, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf356, (14, 3, 3), (9, 3, 1), 9), out=buf410)
            buf411 = buf344; del buf344  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, mul_205], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_37.run(primals_4, primals_2, primals_3, primals_1, buf411, 12, stream=raw_stream0)
            buf412 = buf345; del buf345  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, mul_205, strain_12], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf411, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf412)
            buf416 = buf375; del buf375  # reuse
            buf413 = reinterpret_tensor(buf416, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_12, strain_13, axial_6, sigma_12], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf413, 15, stream=raw_stream0)
            buf414 = reinterpret_tensor(buf416, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_12, strain_13, axial_6, sigma_12], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf414, 15, stream=raw_stream0)
            buf415 = reinterpret_tensor(buf416, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_12, strain_13, axial_6, sigma_12], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf412, buf415, 15, stream=raw_stream0)
            buf419 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf417 = reinterpret_tensor(buf419, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_12, strain_13, getitem_211, getitem_212, add_139, curvature_6], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf412, buf417, 28, stream=raw_stream0)
            del buf413
            del buf414
            del buf415
            buf418 = reinterpret_tensor(buf419, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_12, strain_13, getitem_211, getitem_212, add_139, curvature_6, kappa_12], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf418, 14, stream=raw_stream0)
            buf420 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_11, directors_11], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf410, buf420, 135, stream=raw_stream0)
            del buf417
            del buf418
            buf421 = buf410; del buf410  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_11, directors_11, getitem_221, rotated_12], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf409, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf420, (14, 3, 3), (9, 3, 1), 9), out=buf421)
            buf422 = buf327; del buf327  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_187, getitem_203, mul_198, moved_11, position_11, getitem_214, moved_12, position_12], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf355, buf394, buf422, 48, stream=raw_stream0)
            buf423 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_12, directors_12], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf421, buf423, 135, stream=raw_stream0)
            del buf421
            buf449 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_203, getitem_232, delta_v_6], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf394, buf449, 45, stream=raw_stream0)
            buf424 = buf357; del buf357  # reuse
            buf450 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf451 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf452 = reinterpret_tensor(buf450, (1, 15, 1), (15, 1, 1), 0); del buf450  # reuse
            # Topologically Sorted Source Nodes: [getitem_222, getitem_223, edges_6, lengths_6, mul_224, sum_34, mul_225, stretch_rate_6], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf452, buf422, buf449, buf424, buf451, 15, stream=raw_stream0)
            buf425 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_222, getitem_223, edges_6, truediv_157], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf422, buf424, buf425, 45, stream=raw_stream0)
            buf426 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_222, getitem_223, edges_6, truediv_157, unsqueeze_12, matmul_51], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf423, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf425, (15, 3, 1), (3, 1, 0), 0), out=buf426)
            buf427 = buf425; del buf425  # reuse
            # Topologically Sorted Source Nodes: [stretch_6, matmul_51, tangent_6, mul_213, sigma_13, sub_96, stress_6], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf424, buf426, primals_13, buf416, buf427, 45, stream=raw_stream0)
            buf428 = reinterpret_tensor(buf416, (15, 3, 1), (3, 1, 1), 0); del buf416  # reuse
            # Topologically Sorted Source Nodes: [transpose_18, unsqueeze_13, matmul_52], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf423, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf427, (15, 3, 1), (3, 1, 1), 0), out=buf428)
            buf430 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_224, getitem_225, transpose_19, relative_6], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf423, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf423, (14, 3, 3), (9, 1, 3), 0), out=buf430)
            buf431 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_6, transpose_20, sub_98, skew_32, getitem_226, getitem_227, getitem_228, vector_6], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf430, buf431, 42, stream=raw_stream0)
            buf432 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf433 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf434 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_6, diagonal_6, sum_32, sub_99, cosine_6, square_64, squared_19, clamp_min_19, sine_6, lt_19, gt_6, and__6, truediv_159, add_145, square_65, mul_217, truediv_160, add_146, atan2_6, truediv_161, factor_6], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf430, buf431, buf432, buf433, buf434, 14, stream=raw_stream0)
            del buf430
            buf435 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_6, square_64, squared_19, clamp_min_19, sine_6, truediv_159, add_145, square_65, mul_217, truediv_160, add_146, atan2_6, truediv_161, factor_6, mul_218, neg_45, kappa_13, getitem_229, getitem_230, add_147, joint_stretch_6, sub_100, mul_220, pow_13, couple_6], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf431, buf434, buf419, buf424, buf435, 42, stream=raw_stream0)
            buf436 = buf419; del buf419  # reuse
            buf437 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf438 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf439 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf442 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf440 = reinterpret_tensor(buf442, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_64, squared_19, clamp_min_19, sine_6, truediv_159, add_145, square_65, mul_217, truediv_160, add_146, atan2_6, truediv_161, factor_6, mul_218, neg_45, kappa_13, cross_18, moment_6], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf431, buf434, buf435, buf436, buf437, buf438, buf439, buf440, 42, stream=raw_stream0)
            buf441 = reinterpret_tensor(buf442, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_18, moment_6, pad_41], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf441, 3, stream=raw_stream0)
            buf448 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf688 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_10, getitem_201, omega_11, stretch_6, mul_223, momentum_6, mul_226, truediv_166, div_417], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_30.run(primals_16, buf392, buf393, buf424, buf452, buf448, buf688, 45, stream=raw_stream0)
            del buf440
            del buf441
            buf429 = reinterpret_tensor(buf428, (1, 15, 3), (45, 3, 1), 0); del buf428  # reuse
            buf443 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf444 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf445 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf446 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf447 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf453 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf454 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf455 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf456 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf457 = buf443; del buf443  # reuse
            buf458 = buf457; del buf457  # reuse
            buf459 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf460 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_10, getitem_201, omega_11, stretch_6, matmul_51, tangent_6, matmul_52, squeeze_13, truediv_158, cross_18, moment_6, pad_38, pad_39, sub_101, pad_40, add_148, torques_18, cross_19, mul_222, torques_19, cross_20, add_151, mul_226, truediv_166, torques_20, mul_229, mul_230, truediv_168, add_155, pow_14], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31.run(buf429, buf458, buf424, buf435, buf436, buf437, buf438, buf439, buf442, buf426, buf427, buf448, buf392, buf393, buf452, primals_16, primals_20, buf444, buf445, buf446, buf447, buf453, buf454, buf455, buf456, buf459, buf460, 45, stream=raw_stream0)
            buf461 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_36, pad_37, forces_6, truediv_167, add_153, mul_227, add_154, velocity_12, getitem_234, velocity_13], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf394, buf429, primals_17, primals_18, primals_19, buf461, 48, stream=raw_stream0)
            buf462 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_12, getitem_236, omega_13, getitem_239, mul_233], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf459, buf460, buf462, 42, stream=raw_stream0)
            buf472 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf463 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_13, neg_46, neg_47, neg_48, skew_33], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf463, 14, stream=raw_stream0)
            buf464 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf466 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf465 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf469 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf468 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf470 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf473 = reinterpret_tensor(buf434, (1, 14), (14, 1), 0); del buf434  # reuse
            buf474 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_13, neg_46, neg_47, neg_48, skew_33, square_66, sum_35, squared_20, small_13], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf462, buf464, buf466, buf465, buf469, buf468, buf470, buf473, buf474, 14, stream=raw_stream0)
            buf467 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_13, neg_46, neg_47, neg_48, skew_33], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf467, 14, stream=raw_stream0)
            buf471 = reinterpret_tensor(buf472, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_13, neg_46, neg_47, neg_48, skew_33], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf471, 14, stream=raw_stream0)
            buf475 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_34, matmul_54], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf472, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf472, (14, 3, 3), (9, 3, 1), 0), out=buf475)
            buf476 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_34, square_66, sum_35, squared_20, clamp_min_20, angle_13, truediv_169, sub_103, square_67, truediv_170, add_157, sin_26, truediv_171, first_13, truediv_172, sub_104, truediv_173, add_158, mul_234, sin_27, truediv_174, square_69, mul_235, second_13, mul_236, add_159, matmul_54, mul_237, add_160], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf474, buf473, buf472, buf475, buf476, 14, 9, stream=raw_stream0)
            buf477 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_224, relative_6, rotated_13], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf476, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf423, (14, 3, 3), (9, 3, 1), 9), out=buf477)
            buf478 = buf411; del buf411  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, mul_239], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_38.run(primals_4, primals_2, primals_3, primals_1, buf478, 12, stream=raw_stream0)
            buf479 = buf412; del buf412  # reuse
            # Topologically Sorted Source Nodes: [getattr_1, strain_14], Original ATen: [aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf478, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf479)
            buf483 = buf442; del buf442  # reuse
            buf480 = reinterpret_tensor(buf483, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_14, strain_15, axial_7, sigma_14], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf480, 15, stream=raw_stream0)
            buf481 = reinterpret_tensor(buf483, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_14, strain_15, axial_7, sigma_14], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf481, 15, stream=raw_stream0)
            buf482 = reinterpret_tensor(buf483, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_14, strain_15, axial_7, sigma_14], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf479, buf482, 15, stream=raw_stream0)
            buf486 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf484 = reinterpret_tensor(buf486, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_14, strain_15, getitem_246, getitem_247, add_162, curvature_7], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf479, buf484, 28, stream=raw_stream0)
            del buf480
            del buf481
            del buf482
            buf485 = reinterpret_tensor(buf486, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_14, strain_15, getitem_246, getitem_247, add_162, curvature_7, kappa_14], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf485, 14, stream=raw_stream0)
            buf487 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_13, directors_13], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf477, buf487, 135, stream=raw_stream0)
            del buf484
            del buf485
            buf488 = buf477; del buf477  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_13, directors_13, getitem_256, rotated_14], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf476, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf487, (14, 3, 3), (9, 3, 1), 9), out=buf488)
            buf489 = buf394; del buf394  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_222, getitem_238, mul_232, moved_13, position_13, getitem_249, moved_14, position_14], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf422, buf461, buf489, 48, stream=raw_stream0)
            buf490 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_14, directors_14], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf488, buf490, 135, stream=raw_stream0)
            del buf488
            buf516 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_238, getitem_267, delta_v_7], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf461, buf516, 45, stream=raw_stream0)
            buf491 = buf424; del buf424  # reuse
            buf517 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf518 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf519 = reinterpret_tensor(buf517, (1, 15, 1), (15, 1, 1), 0); del buf517  # reuse
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, lengths_7, mul_258, sum_39, mul_259, stretch_rate_7], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf519, buf489, buf516, buf491, buf518, 15, stream=raw_stream0)
            buf492 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, truediv_182], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf489, buf491, buf492, 45, stream=raw_stream0)
            buf493 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, truediv_182, unsqueeze_14, matmul_59], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf490, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf492, (15, 3, 1), (3, 1, 0), 0), out=buf493)
            buf494 = buf492; del buf492  # reuse
            # Topologically Sorted Source Nodes: [stretch_7, matmul_59, tangent_7, mul_247, sigma_15, sub_111, stress_7], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf491, buf493, primals_13, buf483, buf494, 45, stream=raw_stream0)
            buf495 = reinterpret_tensor(buf483, (15, 3, 1), (3, 1, 1), 0); del buf483  # reuse
            # Topologically Sorted Source Nodes: [transpose_21, unsqueeze_15, matmul_60], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf490, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf494, (15, 3, 1), (3, 1, 1), 0), out=buf495)
            buf497 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_259, getitem_260, transpose_22, relative_7], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf490, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf490, (14, 3, 3), (9, 1, 3), 0), out=buf497)
            buf498 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_7, transpose_23, sub_113, skew_37, getitem_261, getitem_262, getitem_263, vector_7], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf497, buf498, 42, stream=raw_stream0)
            buf499 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf500 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf501 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_7, diagonal_7, sum_37, sub_114, cosine_7, square_74, squared_22, clamp_min_22, sine_7, lt_22, gt_7, and__7, truediv_184, add_168, square_75, mul_251, truediv_185, add_169, atan2_7, truediv_186, factor_7], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf497, buf498, buf499, buf500, buf501, 14, stream=raw_stream0)
            del buf497
            buf502 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_7, square_74, squared_22, clamp_min_22, sine_7, truediv_184, add_168, square_75, mul_251, truediv_185, add_169, atan2_7, truediv_186, factor_7, mul_252, neg_52, kappa_15, getitem_264, getitem_265, add_170, joint_stretch_7, sub_115, mul_254, pow_15, couple_7], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf498, buf501, buf486, buf491, buf502, 42, stream=raw_stream0)
            buf503 = buf486; del buf486  # reuse
            buf504 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf505 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf506 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf509 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf507 = reinterpret_tensor(buf509, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_74, squared_22, clamp_min_22, sine_7, truediv_184, add_168, square_75, mul_251, truediv_185, add_169, atan2_7, truediv_186, factor_7, mul_252, neg_52, kappa_15, cross_21, moment_7], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf498, buf501, buf502, buf503, buf504, buf505, buf506, buf507, 42, stream=raw_stream0)
            buf508 = reinterpret_tensor(buf509, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_21, moment_7, pad_47], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf508, 3, stream=raw_stream0)
            buf515 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf687 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_12, getitem_236, omega_13, stretch_7, mul_257, momentum_7, mul_260, truediv_191, div_366], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_30.run(primals_16, buf459, buf460, buf491, buf519, buf515, buf687, 45, stream=raw_stream0)
            del buf507
            del buf508
            buf496 = reinterpret_tensor(buf495, (1, 15, 3), (45, 3, 1), 0); del buf495  # reuse
            buf510 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf511 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf512 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf513 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf514 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf520 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf521 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf522 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf523 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf524 = buf510; del buf510  # reuse
            buf525 = buf524; del buf524  # reuse
            buf526 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf527 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_12, getitem_236, omega_13, stretch_7, matmul_59, tangent_7, matmul_60, squeeze_15, truediv_183, cross_21, moment_7, pad_44, pad_45, sub_116, pad_46, add_171, torques_21, cross_22, mul_256, torques_22, cross_23, add_174, mul_260, truediv_191, torques_23, mul_263, mul_264, truediv_193, add_178, pow_16], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31.run(buf496, buf525, buf491, buf502, buf503, buf504, buf505, buf506, buf509, buf493, buf494, buf515, buf459, buf460, buf519, primals_16, primals_20, buf511, buf512, buf513, buf514, buf520, buf521, buf522, buf523, buf526, buf527, 45, stream=raw_stream0)
            buf528 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_42, pad_43, forces_7, truediv_192, add_176, mul_261, add_177, velocity_14, getitem_269, velocity_15], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf461, buf496, primals_17, primals_18, primals_19, buf528, 48, stream=raw_stream0)
            buf529 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_14, getitem_271, omega_15, getitem_274, mul_267], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf526, buf527, buf529, 42, stream=raw_stream0)
            buf539 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf530 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_15, neg_53, neg_54, neg_55, skew_38], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf530, 14, stream=raw_stream0)
            buf531 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf533 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf532 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf536 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf535 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf537 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf540 = reinterpret_tensor(buf501, (1, 14), (14, 1), 0); del buf501  # reuse
            buf541 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_15, neg_53, neg_54, neg_55, skew_38, square_76, sum_40, squared_23, small_15], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf529, buf531, buf533, buf532, buf536, buf535, buf537, buf540, buf541, 14, stream=raw_stream0)
            buf534 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_15, neg_53, neg_54, neg_55, skew_38], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf534, 14, stream=raw_stream0)
            buf538 = reinterpret_tensor(buf539, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_15, neg_53, neg_54, neg_55, skew_38], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf538, 14, stream=raw_stream0)
            buf542 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_39, matmul_62], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf539, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf539, (14, 3, 3), (9, 3, 1), 0), out=buf542)
            buf543 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_39, square_76, sum_40, squared_23, clamp_min_23, angle_15, truediv_194, sub_118, square_77, truediv_195, add_180, sin_30, truediv_196, first_15, truediv_197, sub_119, truediv_198, add_181, mul_268, sin_31, truediv_199, square_79, mul_269, second_15, mul_270, add_182, matmul_62, mul_271, add_183], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf541, buf540, buf539, buf542, buf543, 14, 9, stream=raw_stream0)
            buf544 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_259, relative_7, rotated_15], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf543, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf490, (14, 3, 3), (9, 3, 1), 9), out=buf544)
            buf545 = buf478; del buf478  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, sub_120, mul_272, activation_8, mul_273], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_39.run(primals_4, primals_2, primals_3, primals_1, buf545, 12, stream=raw_stream0)
            buf546 = buf479; del buf479  # reuse
            # Topologically Sorted Source Nodes: [getattr_1, strain_16], Original ATen: [aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf545, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf546)
            buf550 = buf509; del buf509  # reuse
            buf547 = reinterpret_tensor(buf550, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_16, strain_17, axial_8, sigma_16], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf547, 15, stream=raw_stream0)
            buf548 = reinterpret_tensor(buf550, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_16, strain_17, axial_8, sigma_16], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf548, 15, stream=raw_stream0)
            buf549 = reinterpret_tensor(buf550, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_16, strain_17, axial_8, sigma_16], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf546, buf549, 15, stream=raw_stream0)
            buf553 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf551 = reinterpret_tensor(buf553, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_16, strain_17, getitem_281, getitem_282, add_185, curvature_8], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf546, buf551, 28, stream=raw_stream0)
            del buf547
            del buf548
            del buf549
            buf552 = reinterpret_tensor(buf553, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_16, strain_17, getitem_281, getitem_282, add_185, curvature_8, kappa_16], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf552, 14, stream=raw_stream0)
            buf554 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_15, directors_15], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf544, buf554, 135, stream=raw_stream0)
            del buf551
            del buf552
            buf555 = buf544; del buf544  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_15, directors_15, getitem_291, rotated_16], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf543, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf554, (14, 3, 3), (9, 3, 1), 9), out=buf555)
            buf556 = buf461; del buf461  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_257, getitem_273, mul_266, moved_15, position_15, getitem_284, moved_16, position_16], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf489, buf528, buf556, 48, stream=raw_stream0)
            buf557 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_16, directors_16], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf555, buf557, 135, stream=raw_stream0)
            del buf555
            buf583 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_273, getitem_302, delta_v_8], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf528, buf583, 45, stream=raw_stream0)
            buf558 = buf491; del buf491  # reuse
            buf584 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf585 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf586 = reinterpret_tensor(buf584, (1, 15, 1), (15, 1, 1), 0); del buf584  # reuse
            # Topologically Sorted Source Nodes: [getitem_292, getitem_293, edges_8, lengths_8, mul_292, sum_44, mul_293, stretch_rate_8], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf586, buf556, buf583, buf558, buf585, 15, stream=raw_stream0)
            buf559 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_292, getitem_293, edges_8, truediv_207], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf556, buf558, buf559, 45, stream=raw_stream0)
            buf560 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_292, getitem_293, edges_8, truediv_207, unsqueeze_16, matmul_67], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf557, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf559, (15, 3, 1), (3, 1, 0), 0), out=buf560)
            buf561 = buf559; del buf559  # reuse
            # Topologically Sorted Source Nodes: [stretch_8, matmul_67, tangent_8, mul_281, sigma_17, sub_126, stress_8], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf558, buf560, primals_13, buf550, buf561, 45, stream=raw_stream0)
            buf562 = reinterpret_tensor(buf550, (15, 3, 1), (3, 1, 1), 0); del buf550  # reuse
            # Topologically Sorted Source Nodes: [transpose_24, unsqueeze_17, matmul_68], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf557, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf561, (15, 3, 1), (3, 1, 1), 0), out=buf562)
            buf564 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_294, getitem_295, transpose_25, relative_8], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf557, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf557, (14, 3, 3), (9, 1, 3), 0), out=buf564)
            buf565 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_8, transpose_26, sub_128, skew_42, getitem_296, getitem_297, getitem_298, vector_8], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf564, buf565, 42, stream=raw_stream0)
            buf566 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf567 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf568 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_8, diagonal_8, sum_42, sub_129, cosine_8, square_84, squared_25, clamp_min_25, sine_8, lt_25, gt_8, and__8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, atan2_8, truediv_211, factor_8], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf564, buf565, buf566, buf567, buf568, 14, stream=raw_stream0)
            del buf564
            buf569 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_8, square_84, squared_25, clamp_min_25, sine_8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, atan2_8, truediv_211, factor_8, mul_286, neg_59, kappa_17, getitem_299, getitem_300, add_193, joint_stretch_8, sub_130, mul_288, pow_17, couple_8], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf565, buf568, buf553, buf558, buf569, 42, stream=raw_stream0)
            buf570 = buf553; del buf553  # reuse
            buf571 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf572 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf573 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf576 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf574 = reinterpret_tensor(buf576, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_84, squared_25, clamp_min_25, sine_8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, atan2_8, truediv_211, factor_8, mul_286, neg_59, kappa_17, cross_24, moment_8], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf565, buf568, buf569, buf570, buf571, buf572, buf573, buf574, 42, stream=raw_stream0)
            buf575 = reinterpret_tensor(buf576, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_24, moment_8, pad_53], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf575, 3, stream=raw_stream0)
            buf582 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf686 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_14, getitem_271, omega_15, stretch_8, mul_291, momentum_8, mul_294, truediv_216, div_315], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_30.run(primals_16, buf526, buf527, buf558, buf586, buf582, buf686, 45, stream=raw_stream0)
            del buf574
            del buf575
            buf563 = reinterpret_tensor(buf562, (1, 15, 3), (45, 3, 1), 0); del buf562  # reuse
            buf577 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf578 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf579 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf580 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf581 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf587 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf588 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf589 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf590 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf591 = buf577; del buf577  # reuse
            buf592 = buf591; del buf591  # reuse
            buf593 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf594 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_14, getitem_271, omega_15, stretch_8, matmul_67, tangent_8, matmul_68, squeeze_17, truediv_208, cross_24, moment_8, pad_50, pad_51, sub_131, pad_52, add_194, torques_24, cross_25, mul_290, torques_25, cross_26, add_197, mul_294, truediv_216, torques_26, mul_297, mul_298, truediv_218, add_201, pow_18], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_31.run(buf563, buf592, buf558, buf569, buf570, buf571, buf572, buf573, buf576, buf560, buf561, buf582, buf526, buf527, buf586, primals_16, primals_20, buf578, buf579, buf580, buf581, buf587, buf588, buf589, buf590, buf593, buf594, 45, stream=raw_stream0)
            buf595 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_48, pad_49, forces_8, truediv_217, add_199, mul_295, add_200, velocity_16, getitem_304, velocity_17], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf528, buf563, primals_17, primals_18, primals_19, buf595, 48, stream=raw_stream0)
            buf596 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_16, getitem_306, omega_17, getitem_309, mul_301], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_25.run(buf593, buf594, buf596, 42, stream=raw_stream0)
            buf606 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf597 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_17, neg_60, neg_61, neg_62, skew_43], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf597, 14, stream=raw_stream0)
            buf598 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf600 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf599 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf603 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf602 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf604 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf607 = reinterpret_tensor(buf568, (1, 14), (14, 1), 0); del buf568  # reuse
            buf608 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_17, neg_60, neg_61, neg_62, skew_43, square_86, sum_45, squared_26, small_17], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf596, buf598, buf600, buf599, buf603, buf602, buf604, buf607, buf608, 14, stream=raw_stream0)
            buf601 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_17, neg_60, neg_61, neg_62, skew_43], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf601, 14, stream=raw_stream0)
            buf605 = reinterpret_tensor(buf606, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_17, neg_60, neg_61, neg_62, skew_43], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf605, 14, stream=raw_stream0)
            buf609 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_44, matmul_70], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf606, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf606, (14, 3, 3), (9, 3, 1), 0), out=buf609)
            buf610 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_44, square_86, sum_45, squared_26, clamp_min_26, angle_17, truediv_219, sub_133, square_87, truediv_220, add_203, sin_34, truediv_221, first_17, truediv_222, sub_134, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17, mul_304, add_205, matmul_70, mul_305, add_206], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf608, buf607, buf606, buf609, buf610, 14, 9, stream=raw_stream0)
            buf611 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_294, relative_8, rotated_17], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf610, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf557, (14, 3, 3), (9, 3, 1), 9), out=buf611)
            buf612 = buf545; del buf545  # reuse
            buf613 = buf612; del buf612  # reuse
            buf614 = empty_strided_cuda((1, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, sub_120, mul_272, activation_8, sub_135, mul_306, activation_9, mul_307], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_40.run(buf613, primals_1, primals_2, primals_3, primals_4, buf614, 12, stream=raw_stream0)
            del primals_1
            del primals_2
            buf615 = buf546; del buf546  # reuse
            # Topologically Sorted Source Nodes: [sub_1, getattr_1, mul_307, strain_18], Original ATen: [aten.sub, aten.permute, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf614, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf615)
            del buf614
            buf619 = buf576; del buf576  # reuse
            buf616 = reinterpret_tensor(buf619, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_18, strain_19, axial_9, sigma_18], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf616, 15, stream=raw_stream0)
            buf617 = reinterpret_tensor(buf619, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_18, strain_19, axial_9, sigma_18], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf617, 15, stream=raw_stream0)
            buf618 = reinterpret_tensor(buf619, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_18, strain_19, axial_9, sigma_18], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf615, buf618, 15, stream=raw_stream0)
            buf622 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf620 = reinterpret_tensor(buf622, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_18, strain_19, getitem_316, getitem_317, add_208, curvature_9], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf615, buf620, 28, stream=raw_stream0)
            del buf615
            del buf616
            del buf617
            del buf618
            buf621 = reinterpret_tensor(buf622, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_18, strain_19, getitem_316, getitem_317, add_208, curvature_9, kappa_18], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf621, 14, stream=raw_stream0)
            buf623 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_17, directors_17], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf611, buf623, 135, stream=raw_stream0)
            del buf620
            del buf621
            buf624 = buf611; del buf611  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_17, directors_17, getitem_326, rotated_18], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf610, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf623, (14, 3, 3), (9, 3, 1), 9), out=buf624)
            buf625 = buf528; del buf528  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_292, getitem_308, mul_300, moved_17, position_17, getitem_319, moved_18, position_18], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_27.run(primals_11, buf556, buf595, buf625, 48, stream=raw_stream0)
            buf626 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_18, directors_18], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf624, buf626, 135, stream=raw_stream0)
            del buf624
            buf652 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_308, getitem_337, delta_v_9], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_13.run(buf595, buf652, 45, stream=raw_stream0)
            buf627 = buf558; del buf558  # reuse
            buf653 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf654 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf655 = reinterpret_tensor(buf653, (1, 15, 1), (15, 1, 1), 0); del buf653  # reuse
            # Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, lengths_9, mul_326, sum_49, mul_327, stretch_rate_9], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_14.run(buf655, buf625, buf652, buf627, buf654, 15, stream=raw_stream0)
            buf628 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, truediv_232], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_15.run(buf625, buf627, buf628, 45, stream=raw_stream0)
            buf629 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, truediv_232, unsqueeze_18, matmul_75], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf626, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf628, (15, 3, 1), (3, 1, 0), 0), out=buf629)
            buf630 = buf628; del buf628  # reuse
            # Topologically Sorted Source Nodes: [stretch_9, matmul_75, tangent_9, mul_315, sigma_19, sub_141, stress_9], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_16.run(primals_14, buf627, buf629, primals_13, buf619, buf630, 45, stream=raw_stream0)
            del primals_13
            buf631 = reinterpret_tensor(buf619, (15, 3, 1), (3, 1, 1), 0); del buf619  # reuse
            # Topologically Sorted Source Nodes: [transpose_27, unsqueeze_19, matmul_76], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf626, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf630, (15, 3, 1), (3, 1, 1), 0), out=buf631)
            buf632 = reinterpret_tensor(buf631, (1, 15, 3), (45, 3, 1), 0); del buf631  # reuse
            buf651 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_16, getitem_306, omega_17, stretch_9, matmul_76, squeeze_19, truediv_233, mul_325, momentum_9], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_squeeze_view_41.run(buf632, buf627, primals_16, buf593, buf594, buf651, 45, stream=raw_stream0)
            buf633 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_329, getitem_330, transpose_28, relative_9], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf626, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf626, (14, 3, 3), (9, 1, 3), 0), out=buf633)
            buf634 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_9, transpose_29, sub_143, skew_47, getitem_331, getitem_332, getitem_333, vector_9], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_17.run(buf633, buf634, 42, stream=raw_stream0)
            buf635 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf636 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf637 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_9, diagonal_9, sum_47, sub_144, cosine_9, square_94, squared_28, clamp_min_28, sine_9, lt_28, gt_9, and__9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, atan2_9, truediv_236, factor_9], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_18.run(buf633, buf634, buf635, buf636, buf637, 14, stream=raw_stream0)
            del buf633
            buf638 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_9, square_94, squared_28, clamp_min_28, sine_9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, atan2_9, truediv_236, factor_9, mul_320, neg_66, kappa_19, getitem_334, getitem_335, add_216, joint_stretch_9, sub_145, mul_322, pow_19, couple_9], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_19.run(primals_15, buf634, buf637, buf622, buf627, buf638, 42, stream=raw_stream0)
            buf639 = buf622; del buf622  # reuse
            buf640 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf641 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf642 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf645 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf643 = reinterpret_tensor(buf645, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_94, squared_28, clamp_min_28, sine_9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, atan2_9, truediv_236, factor_9, mul_320, neg_66, kappa_19, cross_27, moment_9], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_28.run(buf634, buf637, buf638, buf639, buf640, buf641, buf642, buf643, 42, stream=raw_stream0)
            buf644 = reinterpret_tensor(buf645, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_27, moment_9, pad_59], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_29.run(buf644, 3, stream=raw_stream0)
            buf646 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf647 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf648 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf649 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf650 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf656 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf657 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf658 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf659 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf660 = buf646; del buf646  # reuse
            buf661 = buf660; del buf660  # reuse
            buf685 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf662 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf663 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_16, getitem_306, omega_17, stretch_9, matmul_75, tangent_9, cross_27, moment_9, pad_56, pad_57, sub_146, pad_58, add_217, torques_27, cross_28, mul_324, torques_28, cross_29, add_220, mul_328, truediv_241, torques_29, mul_331, mul_332, truediv_243, add_224, pow_20, div_264], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_42.run(buf661, buf638, buf639, buf640, buf641, buf642, buf645, buf629, buf630, buf651, buf593, buf594, buf655, buf627, primals_16, primals_20, buf647, buf648, buf649, buf650, buf656, buf657, buf658, buf659, buf685, buf662, buf663, 45, stream=raw_stream0)
            del buf627
            del buf643
            del buf644
            buf664 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_54, pad_55, forces_9, truediv_242, add_222, mul_329, add_223, velocity_18, getitem_339, velocity_19], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_32.run(buf595, buf632, primals_17, primals_18, primals_19, buf664, 48, stream=raw_stream0)
            del primals_18
            buf665 = buf645; del buf645  # reuse
            # Topologically Sorted Source Nodes: [omega_18, getitem_341, omega_19], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_43.run(buf662, buf663, buf665, 45, stream=raw_stream0)
            buf666 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_344, mul_335], Original ATen: [aten.slice, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_6.run(buf665, buf666, 42, stream=raw_stream0)
            buf676 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf667 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_19, neg_67, neg_68, neg_69, skew_48], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_7.run(buf667, 14, stream=raw_stream0)
            buf668 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf670 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf669 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf673 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf672 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf674 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf677 = reinterpret_tensor(buf637, (1, 14), (14, 1), 0); del buf637  # reuse
            buf678 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_19, neg_67, neg_68, neg_69, skew_48, square_96, sum_50, squared_29, small_19], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_8.run(buf666, buf668, buf670, buf669, buf673, buf672, buf674, buf677, buf678, 14, stream=raw_stream0)
            buf671 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_19, neg_67, neg_68, neg_69, skew_48], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf671, 14, stream=raw_stream0)
            buf675 = reinterpret_tensor(buf676, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_19, neg_67, neg_68, neg_69, skew_48], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_neg_stack_unbind_zeros_like_9.run(buf675, 14, stream=raw_stream0)
            buf679 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_49, matmul_78], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf676, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf676, (14, 3, 3), (9, 3, 1), 0), out=buf679)
            buf680 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_49, square_96, sum_50, squared_29, clamp_min_29, angle_19, truediv_244, sub_148, square_97, truediv_245, add_226, sin_38, truediv_246, first_19, truediv_247, sub_149, truediv_248, add_227, mul_336, sin_39, truediv_249, square_99, mul_337, second_19, mul_338, add_228, matmul_78, mul_339, add_229], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_10.run(buf678, buf677, buf676, buf679, buf680, 14, 9, stream=raw_stream0)
            buf681 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_329, relative_9, rotated_19], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf680, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf626, (14, 3, 3), (9, 3, 1), 9), out=buf681)
            buf682 = buf595; del buf595  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_327, getitem_343, mul_334, moved_19, position_19], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_11.run(primals_11, buf625, buf664, buf682, 48, stream=raw_stream0)
            del primals_11
            buf683 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_19, directors_19], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_12.run(primals_12, buf681, buf683, 135, stream=raw_stream0)
            del buf681
            del primals_12
            assert_size_stride(primals_21, (1, ), (1, ))
            primals_21 = copy_misaligned(primals_21)
            buf684 = empty_strided_cuda((1, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [add_230], Original ATen: [aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_44.run(primals_21, buf684, 1, stream=raw_stream0)
            del primals_21
        return (buf682, buf683, buf664, buf665, buf613, buf684, primals_3, primals_4, primals_14, primals_15, primals_16, primals_17, primals_19, primals_20, buf9, buf19, reinterpret_tensor(buf20, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf21, buf22, buf25, buf26, buf29, reinterpret_tensor(buf30, (15, 3, 1), (3, 1, 1), 0), buf32, buf34, buf35, buf36, buf38, buf40, buf41, buf42, buf43, buf45, buf46, buf48, buf49, buf50, buf51, buf52, buf53, buf54, buf55, buf56, buf60, buf70, reinterpret_tensor(buf71, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf72, buf73, buf87, buf88, buf91, reinterpret_tensor(buf92, (15, 3, 1), (3, 1, 1), 0), buf94, buf96, buf97, buf98, buf100, buf101, buf102, buf103, buf104, buf109, buf110, buf111, buf112, buf113, buf114, buf116, buf117, buf118, buf119, buf120, buf121, buf123, buf124, buf125, buf127, buf137, reinterpret_tensor(buf138, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf139, buf140, buf154, buf155, buf158, reinterpret_tensor(buf159, (15, 3, 1), (3, 1, 1), 0), buf161, buf163, buf164, buf165, buf167, buf168, buf169, buf170, buf171, buf176, buf177, buf178, buf179, buf180, buf181, buf183, buf184, buf185, buf186, buf187, buf188, buf190, buf191, buf192, buf194, buf204, reinterpret_tensor(buf205, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf206, buf207, buf221, buf222, buf225, reinterpret_tensor(buf226, (15, 3, 1), (3, 1, 1), 0), buf228, buf230, buf231, buf232, buf234, buf235, buf236, buf237, buf238, buf243, buf244, buf245, buf246, buf247, buf248, buf250, buf251, buf252, buf253, buf254, buf255, buf257, buf258, buf259, buf261, buf271, reinterpret_tensor(buf272, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf273, buf274, buf288, buf289, buf292, reinterpret_tensor(buf293, (15, 3, 1), (3, 1, 1), 0), buf295, buf297, buf298, buf299, buf301, buf302, buf303, buf304, buf305, buf310, buf311, buf312, buf313, buf314, buf315, buf317, buf318, buf319, buf320, buf321, buf322, buf324, buf325, buf326, buf328, buf338, reinterpret_tensor(buf339, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf340, buf341, buf355, buf356, buf359, reinterpret_tensor(buf360, (15, 3, 1), (3, 1, 1), 0), buf362, buf364, buf365, buf366, buf368, buf369, buf370, buf371, buf372, buf377, buf378, buf379, buf380, buf381, buf382, buf384, buf385, buf386, buf387, buf388, buf389, buf391, buf392, buf393, buf395, buf405, reinterpret_tensor(buf406, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf407, buf408, buf422, buf423, buf426, reinterpret_tensor(buf427, (15, 3, 1), (3, 1, 1), 0), buf429, buf431, buf432, buf433, buf435, buf436, buf437, buf438, buf439, buf444, buf445, buf446, buf447, buf448, buf449, buf451, buf452, buf453, buf454, buf455, buf456, buf458, buf459, buf460, buf462, buf472, reinterpret_tensor(buf473, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf474, buf475, buf489, buf490, buf493, reinterpret_tensor(buf494, (15, 3, 1), (3, 1, 1), 0), buf496, buf498, buf499, buf500, buf502, buf503, buf504, buf505, buf506, buf511, buf512, buf513, buf514, buf515, buf516, buf518, buf519, buf520, buf521, buf522, buf523, buf525, buf526, buf527, buf529, buf539, reinterpret_tensor(buf540, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf541, buf542, buf556, buf557, buf560, reinterpret_tensor(buf561, (15, 3, 1), (3, 1, 1), 0), buf563, buf565, buf566, buf567, buf569, buf570, buf571, buf572, buf573, buf578, buf579, buf580, buf581, buf582, buf583, buf585, buf586, buf587, buf588, buf589, buf590, buf592, buf593, buf594, buf596, buf606, reinterpret_tensor(buf607, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf608, buf609, buf625, buf626, buf629, reinterpret_tensor(buf630, (15, 3, 1), (3, 1, 1), 0), buf632, buf634, buf635, buf636, buf638, buf639, buf640, buf641, buf642, buf647, buf648, buf649, buf650, buf651, buf652, buf654, buf655, buf656, buf657, buf658, buf659, buf661, buf662, buf663, buf666, buf676, reinterpret_tensor(buf677, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf678, buf679, reinterpret_tensor(buf680, (14, 3, 3), (9, 1, 3), 0), buf685, reinterpret_tensor(buf610, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf623, (14, 3, 3), (9, 1, 3), 9), primals_5, buf686, reinterpret_tensor(buf543, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf554, (14, 3, 3), (9, 1, 3), 9), buf687, reinterpret_tensor(buf476, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf487, (14, 3, 3), (9, 1, 3), 9), buf688, reinterpret_tensor(buf409, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf420, (14, 3, 3), (9, 1, 3), 9), buf689, reinterpret_tensor(buf342, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf353, (14, 3, 3), (9, 1, 3), 9), buf690, reinterpret_tensor(buf275, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf286, (14, 3, 3), (9, 1, 3), 9), buf691, reinterpret_tensor(buf208, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf219, (14, 3, 3), (9, 1, 3), 9), buf692, reinterpret_tensor(buf141, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf152, (14, 3, 3), (9, 1, 3), 9), buf693, reinterpret_tensor(buf74, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf85, (14, 3, 3), (9, 1, 3), 9), buf694, reinterpret_tensor(buf23, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(primals_10, (14, 3, 3), (9, 1, 3), 9), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((1, 3, 4), (12, 4, 1), device='cuda:0', dtype=torch.float64)
    primals_2 = rand_strided((1, 3, 4), (12, 4, 1), device='cuda:0', dtype=torch.float64)
    primals_3 = rand_strided((1, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    primals_4 = rand_strided((1, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    primals_5 = rand_strided((3, 4), (4, 1), device='cuda:0', dtype=torch.float64)
    primals_6 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float64)
    primals_7 = rand_strided((1, 16, 3), (48, 3, 1), device='cuda:0', dtype=torch.float64)
    primals_8 = 45
    primals_9 = rand_strided((1, 15, 3), (45, 3, 1), device='cuda:0', dtype=torch.float64)
    primals_10 = rand_strided((1, 15, 3, 3), (135, 9, 3, 1), device='cuda:0', dtype=torch.float64)
    primals_11 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    primals_12 = rand_strided((3, 3), (3, 1), device='cuda:0', dtype=torch.float64)
    primals_13 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    primals_14 = rand_strided((1, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    primals_15 = rand_strided((1, 14, 3), (42, 3, 1), device='cuda:0', dtype=torch.float64)
    primals_16 = rand_strided((1, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    primals_17 = rand_strided((1, 16, 1), (16, 1, 1), device='cuda:0', dtype=torch.float64)
    primals_18 = rand_strided((3, ), (1, ), device='cuda:0', dtype=torch.float64)
    primals_19 = rand_strided((1, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float64)
    primals_20 = rand_strided((1, 1, 3), (3, 3, 1), device='cuda:0', dtype=torch.float64)
    primals_21 = rand_strided((1, ), (1, ), device='cuda:0', dtype=torch.float64)
    return [primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
