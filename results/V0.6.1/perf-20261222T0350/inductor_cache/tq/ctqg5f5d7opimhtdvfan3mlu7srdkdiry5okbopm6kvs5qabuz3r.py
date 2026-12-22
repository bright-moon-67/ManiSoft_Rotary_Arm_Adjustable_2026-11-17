# AOT ID: ['24_forward']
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/sd/csds7axovymmwnavsqhw5ajimneg2eb2gxvagezeif4ckt3kwpmq.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   getitem_6 => slice_8
#   mul_4 => mul_5
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8
#   unbind => unbind
#   zero_1 => full_1
# Graph fragment:
#   %slice_8 : Tensor "f64[1, 14, 3][s92, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_9, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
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
#   %cat_2 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_5, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_5], -1), kwargs = {})
#   return %buf9
triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6 = async_compile.triton('triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (9*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/x4/cx4ms777xwuff72oj3etssv5cfp6cr6hv74zcbxdfvckhfnfisda.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, neg, neg_1, neg_2, skew, square, sum_1, squared, clamp_min, angle, small, square_1, truediv_3, sub_3, truediv_4, add_4, mul_5, sin_1, truediv_5, square_3, mul_6, second], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.neg, aten.stack, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.lt, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
# Source node to ATen node mapping:
#   add_4 => add_4
#   angle => sqrt
#   clamp_min => clamp_min
#   getitem_6 => slice_8
#   mul_4 => mul_5
#   mul_5 => mul_6
#   mul_6 => mul_7
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   second => where_1
#   sin_1 => sin_1
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8
#   small => lt
#   square => pow_1
#   square_1 => pow_2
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
#   %primals_9 : Tensor "f64[1, 15, 3][s92, 3, 1]cuda:0" = PlaceHolder[target=primals_9]
#   %slice_8 : Tensor "f64[1, 14, 3][s92, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_9, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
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
#   %cat_2 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_5, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_5], -1), kwargs = {})
#   %pow_1 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_5, 2), kwargs = {})
#   %sum_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1]), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, 2), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, 3), kwargs = {})
#   %clamp_min : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %sqrt : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min,), kwargs = {})
#   %lt : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %pow_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_15, 2), kwargs = {})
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
#   return %buf10,%buf12,%buf11,%buf15,%buf14,%buf16,%where_1
triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_7 = async_compile.triton('triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_7', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 7, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 224}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_7(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (3 + 3*x0), xmask, eviction_policy='evict_last')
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
    tl.store(out_ptr0 + (9*x0), tmp3, xmask)
    tl.store(out_ptr1 + (9*x0), tmp2, xmask)
    tl.store(out_ptr2 + (9*x0), tmp5, xmask)
    tl.store(out_ptr3 + (9*x0), tmp6, xmask)
    tl.store(out_ptr4 + (9*x0), tmp9, xmask)
    tl.store(out_ptr5 + (9*x0), tmp8, xmask)
    tl.store(out_ptr6 + (x0), tmp33, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ui/cuibenyfso6bpgupayhhfeuerw4hbni6z5gzhxxhpvl3smp5h424.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.neg, aten.stack]
# Source node to ATen node mapping:
#   getitem_6 => slice_8
#   mul_4 => mul_5
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   skew => cat_2, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_5, unsqueeze_6, unsqueeze_7, unsqueeze_8
#   unbind => unbind
#   zero_1 => full_1
# Graph fragment:
#   %slice_8 : Tensor "f64[1, 14, 3][s92, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_9, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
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
#   %cat_2 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_6, %unsqueeze_7, %unsqueeze_8, %unsqueeze_5, %unsqueeze_10, %unsqueeze_11, %unsqueeze_12, %unsqueeze_5], -1), kwargs = {})
#   return %buf13
triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8 = async_compile.triton('triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 0}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (9*x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ix/cixtjrchkuvzrylycuuzrroxae7jgvavsw4nd3ai45nvjl6ajsmf.py
# Topologically Sorted Source Nodes: [getitem_6, mul_4, skew_1, square, sum_1, squared, clamp_min, angle, small, truediv, sub_2, square_1, truediv_1, add_3, sin, truediv_2, first, identity, mul_7, add_5, matmul_1, mul_8, add_6], Original ATen: [aten.slice, aten.mul, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.lt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.eye]
# Source node to ATen node mapping:
#   add_3 => add_3
#   add_5 => add_5
#   add_6 => add_6
#   angle => sqrt
#   clamp_min => clamp_min
#   first => where
#   getitem_6 => slice_8
#   identity => convert_element_type, eq, iota, unsqueeze_16
#   matmul_1 => view_6
#   mul_4 => mul_5
#   mul_7 => mul_8
#   mul_8 => mul_9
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
#   %primals_9 : Tensor "f64[1, 15, 3][s92, 3, 1]cuda:0" = PlaceHolder[target=primals_9]
#   %cat_2 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_2]
#   %add_5 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0" = PlaceHolder[target=add_5]
#   %where_1 : Tensor "f64[1, 14, 1, 1][14, 1, 14, 14]cuda:0" = PlaceHolder[target=where_1]
#   %bmm : Tensor "f64[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm]
#   %slice_8 : Tensor "f64[1, 14, 3][s92, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_9, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_8, -4e-05), kwargs = {})
#   %view_3 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_2, [1, 14, 3, 3]), kwargs = {})
#   %pow_1 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_5, 2), kwargs = {})
#   %sum_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [-1]), kwargs = {})
#   %unsqueeze_14 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_1, 2), kwargs = {})
#   %unsqueeze_15 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, 3), kwargs = {})
#   %clamp_min : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %sqrt : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min,), kwargs = {})
#   %lt : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_15, 1e-06), kwargs = {})
#   %div : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_15, 6), kwargs = {})
#   %sub_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div), kwargs = {})
#   %pow_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_15, 2), kwargs = {})
#   %div_1 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_2, 120), kwargs = {})
#   %add_3 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_2, %div_1), kwargs = {})
#   %sin : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt,), kwargs = {})
#   %div_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin, %sqrt), kwargs = {})
#   %where : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt, %add_3, %div_2), kwargs = {})
#   %iota : Tensor "u8[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_16 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %eq : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_16, %iota), kwargs = {})
#   %convert_element_type : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=11] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float64), kwargs = {})
#   %mul_8 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %view_3), kwargs = {})
#   %add_5 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, %mul_8), kwargs = {})
#   %view_6 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1, 14, 3, 3]), kwargs = {})
#   %mul_9 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %view_6), kwargs = {})
#   %add_6 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %mul_9), kwargs = {})
#   return %add_5,%expand_3
triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_9 = async_compile.triton('triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 112, 'x': 4032}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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
    tmp6 = tl.load(in_ptr0 + (3 + 3*y0), ymask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr0 + (4 + 3*y0), ymask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr0 + (5 + 3*y0), ymask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr1 + (x3 + 9*y0), xmask & ymask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr3 + (x3 + 9*y0), xmask & ymask, eviction_policy='evict_last')
    tmp0 = x2
    tmp1 = tmp0.to(tl.int16).to(tl.uint8)
    tmp2 = x1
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
    tl.store(in_out_ptr0 + (x3 + 9*y0), tmp39, xmask & ymask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/pd/cpdan2e3mbq3m56ppobedufdcet2xza5lylmrqql7m25o6zqhz43.py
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
triton_poi_fused_cat_expand_view_10 = async_compile.triton('triton_poi_fused_cat_expand_view_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_expand_view_10', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3240}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_view_10(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/6c/c6cizyhrhsixxig3vdsbymu5czluzmjzubk3iw53oyyuust2c3qp.py
# Topologically Sorted Source Nodes: [getitem_4, getitem_5, mul_3, moved, expand, position, getitem_12, getitem_13, edges], Original ATen: [aten.slice, aten.mul, aten.add, aten.expand, aten.cat, aten.sub]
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
#   %primals_11 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_11]
#   %primals_6 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_6]
#   %primals_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %slice_6 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_7 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_3 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_7, 4e-05), kwargs = {})
#   %add_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_6, %mul_3), kwargs = {})
#   %expand_5 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.expand.default](args = (%primals_11, [1, 1, 3]), kwargs = {})
#   %cat_3 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_2], 1), kwargs = {})
#   %slice_10 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_11 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 0, -1), kwargs = {})
#   %sub_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_10, %slice_11), kwargs = {})
#   return %sub_4
triton_poi_fused_add_cat_expand_mul_slice_sub_11 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_sub_11', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_sub_11', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2184}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_sub_11(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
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
    tmp5 = tl.load(in_ptr0 + (x0), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 16, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (3 + x0 + 3*(x1)), tmp6 & xmask, other=0.0)
    tmp10 = tl.load(in_ptr2 + (3 + x0 + 3*(x1)), tmp6 & xmask, other=0.0)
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
    tmp23 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x1)), tmp21 & xmask, other=0.0)
    tmp24 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x1)), tmp21 & xmask, other=0.0)
    tmp25 = tl.full([1], 4e-05, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 + tmp26
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp21, tmp27, tmp28)
    tmp30 = tl.where(tmp19, tmp20, tmp29)
    tmp31 = tmp16 - tmp30
    tl.store(out_ptr0 + (x2), tmp31, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/i3/ci37hfxdwc6yt5wdnlctknv74vx6a5dk2rc6szoyhew4jjsppzwx.py
# Topologically Sorted Source Nodes: [getitem_5, lengths, stretch, getitem_22, delta_v, mul_20, sum_4], Original ATen: [aten.slice, aten.linalg_vector_norm, aten.div, aten.sub, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   delta_v => sub_14
#   getitem_22 => slice_17
#   getitem_5 => slice_7
#   lengths => pow_5, pow_6, sum_2
#   mul_20 => mul_25
#   stretch => div_6
#   sum_4 => sum_5
# Graph fragment:
#   %sub_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %primals_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %slice_7 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_7, 1, 1, 9223372036854775807), kwargs = {})
#   %pow_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %slice_17 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_7, 1, 0, -1), kwargs = {})
#   %sub_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_7, %slice_17), kwargs = {})
#   %mul_25 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %sub_14), kwargs = {})
#   %sum_5 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_25, [-1], True), kwargs = {})
#   return %div_6,%sum_5
triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_12 = async_compile.triton('triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_12', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 480}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_12(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr1 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr1 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tmp0 * tmp0
    tmp3 = tmp2 * tmp2
    tmp4 = tmp1 + tmp3
    tmp6 = tmp5 * tmp5
    tmp7 = tmp4 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 50.76142131979695, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp13 = tmp11 - tmp12
    tmp14 = tmp0 * tmp13
    tmp17 = tmp15 - tmp16
    tmp18 = tmp2 * tmp17
    tmp19 = tmp14 + tmp18
    tmp22 = tmp20 - tmp21
    tmp23 = tmp5 * tmp22
    tmp24 = tmp19 + tmp23
    tl.store(out_ptr0 + (x0), tmp10, xmask)
    tl.store(out_ptr1 + (x0), tmp24, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/lu/clue4nubphgcnrk4h2fpowmojc3b4tmvtpjuvco7nqz37qsws7o2.py
# Topologically Sorted Source Nodes: [lengths, truediv_7], Original ATen: [aten.linalg_vector_norm, aten.div]
# Source node to ATen node mapping:
#   lengths => pow_5, pow_6, sum_2
#   truediv_7 => div_7
# Graph fragment:
#   %sub_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %pow_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %div_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_4, %pow_6), kwargs = {})
#   return %div_7
triton_poi_fused_div_linalg_vector_norm_13 = async_compile.triton('triton_poi_fused_div_linalg_vector_norm_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_linalg_vector_norm_13', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1080}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_linalg_vector_norm_13(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/lv/clv7tcj4c3av2nys3f3tjasyktmn2rtudc7oe4rpihojiqu7gl4h.py
# Topologically Sorted Source Nodes: [matmul_3, tangent, mul_9, sigma_1, sub_6, stress], Original ATen: [aten.view, aten.squeeze, aten.mul, aten.sub]
# Source node to ATen node mapping:
#   matmul_3 => view_12
#   mul_9 => mul_10
#   sigma_1 => sub_5
#   stress => mul_11
#   sub_6 => sub_6
#   tangent => squeeze
# Graph fragment:
#   %primals_14 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %div_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_6]
#   %bmm_2 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %primals_13 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_13]
#   %cat : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat]
#   %view_12 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1, 15, 3, 1]), kwargs = {})
#   %squeeze : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_12, -1), kwargs = {})
#   %mul_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_6, %squeeze), kwargs = {})
#   %sub_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_10, %primals_13), kwargs = {})
#   %sub_6 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_5, %cat), kwargs = {})
#   %mul_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_14, %sub_6), kwargs = {})
#   return %mul_11
triton_poi_fused_mul_squeeze_sub_view_14 = async_compile.triton('triton_poi_fused_mul_squeeze_sub_view_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_squeeze_sub_view_14', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1488}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_squeeze_sub_view_14(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x2), xmask)
    tmp4 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr4 + (x2), xmask)
    tmp3 = tmp1 * tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tmp5 - tmp6
    tmp8 = tmp0 * tmp7
    tl.store(out_ptr0 + (x2), tmp8, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ud/cudotumxpetn3l7cmvm232tefwgsmpdloyx6o6suh3gav74mlnph.py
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
#   %cat_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_19, %unsqueeze_20, %unsqueeze_21], -1), kwargs = {})
#   return %cat_5
triton_poi_fused_mul_select_stack_sub_transpose_view_15 = async_compile.triton('triton_poi_fused_mul_select_stack_sub_transpose_view_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_select_stack_sub_transpose_view_15', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_select_stack_sub_transpose_view_15(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/yb/cybcjrn6x5bni3boh3md5hyqkvem32exrckkk44bgvglsqu74axu.py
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
#   %cat_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %bmm_4 : Tensor "f64[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %view_18 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1, 14, 3, 3]), kwargs = {})
#   %diagonal : Tensor "f64[1, 14, 3][126, 9, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.diagonal.default](args = (%view_18, 0, -2, -1), kwargs = {})
#   %sum_3 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%diagonal, [-1], True), kwargs = {})
#   %sub_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_3, 1), kwargs = {})
#   %mul_13 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, 0.5), kwargs = {})
#   %pow_7 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_5, 2), kwargs = {})
#   %sum_4 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_7, [-1], True), kwargs = {})
#   %clamp_min_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_4, 2.2250738585072014e-308), kwargs = {})
#   %sqrt_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_1,), kwargs = {})
#   %lt_1 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%sum_4, 1e-06), kwargs = {})
#   %gt : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%mul_13, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt_1, %gt), kwargs = {})
#   %div_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_4, 6), kwargs = {})
#   %add_7 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_9, 1), kwargs = {})
#   %pow_8 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 2), kwargs = {})
#   %mul_14 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_8, 3), kwargs = {})
#   %div_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_14, 40), kwargs = {})
#   %add_8 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %div_10), kwargs = {})
#   %atan2 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_1, %mul_13), kwargs = {})
#   %div_11 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2, %sqrt_1), kwargs = {})
#   %where_2 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and, %add_8, %div_11), kwargs = {})
#   return %where_2
triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_16 = async_compile.triton('triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_16', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 224}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_16(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/wn/cwnwdujttd4xc4amep5fz53bsco6jkcehrm7optdpq5e66slmsah.py
# Topologically Sorted Source Nodes: [mul_14, neg_3, kappa_1, getitem_19, getitem_20, add_9, joint_stretch, sub_10, mul_16, pow_1, couple], Original ATen: [aten.mul, aten.neg, aten.div, aten.slice, aten.add, aten.sub, aten.pow]
# Source node to ATen node mapping:
#   add_9 => add_9
#   couple => div_13
#   getitem_19 => slice_14
#   getitem_20 => slice_15
#   joint_stretch => mul_16
#   kappa_1 => div_12
#   mul_14 => mul_15
#   mul_16 => mul_17
#   neg_3 => neg_3
#   pow_1 => pow_9
#   sub_10 => sub_10
# Graph fragment:
#   %cat_5 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %where_2 : Tensor "f64[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=where_2]
#   %primals_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %div_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_12]
#   %cat_1 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_1]
#   %div_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_6]
#   %mul_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_5, %where_2), kwargs = {})
#   %neg_3 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%mul_15,), kwargs = {})
#   %div_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_3, 0.019700000000000002), kwargs = {})
#   %slice_14 : Tensor "f64[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_15 : Tensor "f64[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_6, 1, 0, -1), kwargs = {})
#   %add_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_14, %slice_15), kwargs = {})
#   %mul_16 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, 0.5), kwargs = {})
#   %sub_10 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_12, %cat_1), kwargs = {})
#   %mul_17 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_15, %sub_10), kwargs = {})
#   %pow_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_16, 3), kwargs = {})
#   %div_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_17, %pow_9), kwargs = {})
#   return %div_12,%div_13
triton_poi_fused_add_div_mul_neg_pow_slice_sub_17 = async_compile.triton('triton_poi_fused_add_div_mul_neg_pow_slice_sub_17', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_pow_slice_sub_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2352}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_pow_slice_sub_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr1 + (x2), xmask)
    tmp7 = tl.load(in_ptr2 + (x2), xmask)
    tmp10 = tl.load(in_ptr3 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = -tmp2
    tmp4 = tl.full([1], 50.76142131979695, tl.float64)
    tmp5 = tmp3 * tmp4
    tmp8 = tmp5 - tmp7
    tmp9 = tmp6 * tmp8
    tmp12 = tmp10 + tmp11
    tmp13 = tl.full([1], 0.5, tl.float64)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tmp15 * tmp14
    tmp17 = (tmp9 / tmp16)
    tl.store(in_out_ptr0 + (x2), tmp5, xmask)
    tl.store(out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/xp/cxpezhpi6vip3dola5tqbsqvxsdo3hae5qmis6buveoztxbjb75x.py
# Topologically Sorted Source Nodes: [cross, moment], Original ATen: [aten.linalg_cross, aten.mul]
# Source node to ATen node mapping:
#   cross => add_10, add_11, index, index_1, index_2, index_3, iota_2, mul_18, mul_19, remainder, remainder_1, sub_11
#   moment => mul_20
# Graph fragment:
#   %div_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_12]
#   %div_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_13]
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
triton_poi_fused_linalg_cross_mul_18 = async_compile.triton('triton_poi_fused_linalg_cross_mul_18', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_linalg_cross_mul_18', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_linalg_cross_mul_18(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp1 = tl.load(in_ptr1 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 - tmp5
    tmp7 = tl.full([1], 0.009850000000000001, tl.float64)
    tmp8 = tmp6 * tmp7
    tl.store(out_ptr0 + (x2), tmp8, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/4i/c4i57ahqbe7k2zvy4kvgzrjdsysmb25keeih2acrz65xmiwz7nnp.py
# Topologically Sorted Source Nodes: [cross, moment, pad_5], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   cross => add_10, add_11, index, index_1, index_2, index_3, iota_2, mul_18, mul_19, remainder, remainder_1, sub_11
#   moment => mul_20
#   pad_5 => constant_pad_nd_5
# Graph fragment:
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
#   %constant_pad_nd_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_20, [0, 0, 0, 1], 0.0), kwargs = {})
#   return %buf41
triton_poi_fused_constant_pad_nd_linalg_cross_mul_19 = async_compile.triton('triton_poi_fused_constant_pad_nd_linalg_cross_mul_19', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_constant_pad_nd_linalg_cross_mul_19', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 18}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_constant_pad_nd_linalg_cross_mul_19(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/z5/cz5fjdhoyzgw4s2c2efybjn27vtxqswcvhuiq7zfhyipze6x5mhz.py
# Topologically Sorted Source Nodes: [lengths, matmul_3, tangent, matmul_4, squeeze_1, truediv_8, cross, moment, pad_2, pad_3, sub_11, pad_4, add_10, torques, cross_1, mul_18, torques_1, mul_19, momentum, mul_21, stretch_rate, cross_2, add_13, mul_22, truediv_16, torques_2, mul_25, mul_26, truediv_18, add_17, pow_2, omega], Original ATen: [aten.linalg_vector_norm, aten.view, aten.squeeze, aten.div, aten.linalg_cross, aten.mul, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
# Source node to ATen node mapping:
#   add_10 => add_14
#   add_13 => add_25
#   add_17 => add_29
#   cross => add_10, add_11, index, index_1, index_2, index_3, iota_2, mul_18, mul_19, remainder, remainder_1, sub_11
#   cross_1 => index_4, index_5, index_6, index_7, mul_21, mul_22, sub_13
#   cross_2 => index_10, index_11, index_8, index_9, mul_27, mul_28, sub_15
#   lengths => pow_5, pow_6, sum_2
#   matmul_3 => view_12
#   matmul_4 => view_15
#   moment => mul_20
#   momentum => div_14
#   mul_18 => mul_23
#   mul_19 => mul_24
#   mul_21 => mul_26
#   mul_22 => mul_29
#   mul_25 => mul_32
#   mul_26 => mul_33
#   omega => mul_34
#   pad_2 => constant_pad_nd_2
#   pad_3 => constant_pad_nd_3
#   pad_4 => constant_pad_nd_4
#   pow_2 => pow_10
#   squeeze_1 => squeeze_1
#   stretch_rate => div_15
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
#   %div_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_6]
#   %div_13 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_13]
#   %div_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_12]
#   %bmm_2 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %add_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_14]
#   %constant_pad_nd_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_5]
#   %index_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_4]
#   %mul_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_11]
#   %index_6 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_6]
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %primals_9 : Tensor "f64[1, 15, 3][s92, 3, 1]cuda:0" = PlaceHolder[target=primals_9]
#   %primals_20 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_20]
#   %add_25 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_25]
#   %sum_5 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_5]
#   %sub_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_4]
#   %pow_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_10]
#   %pow_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_2 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [-1], True), kwargs = {})
#   %pow_6 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %view_12 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1, 15, 3, 1]), kwargs = {})
#   %squeeze : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_12, -1), kwargs = {})
#   %view_15 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_3, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_1 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_15, -1), kwargs = {})
#   %div_8 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_1, %div_6), kwargs = {})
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
#   %constant_pad_nd_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_13, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_3 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_13, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_12 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_2, %constant_pad_nd_3), kwargs = {})
#   %constant_pad_nd_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_20, [0, 0, 1, 0], 0.0), kwargs = {})
#   %add_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_12, %constant_pad_nd_4), kwargs = {})
#   %add_15 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %constant_pad_nd_5), kwargs = {})
#   %index_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze, [None, None, %remainder]), kwargs = {})
#   %index_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_11, [None, None, %remainder_1]), kwargs = {})
#   %mul_21 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_4, %index_5), kwargs = {})
#   %index_6 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze, [None, None, %remainder_1]), kwargs = {})
#   %index_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_11, [None, None, %remainder]), kwargs = {})
#   %mul_22 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_6, %index_7), kwargs = {})
#   %sub_13 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_21, %mul_22), kwargs = {})
#   %mul_23 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, 0.019700000000000002), kwargs = {})
#   %add_20 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %mul_23), kwargs = {})
#   %mul_24 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_16, %primals_9), kwargs = {})
#   %div_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_24, %div_6), kwargs = {})
#   %mul_26 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_6, 0.019700000000000002), kwargs = {})
#   %div_15 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_5, %mul_26), kwargs = {})
#   %index_8 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_14, [None, None, %remainder]), kwargs = {})
#   %index_9 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%primals_9, [None, None, %remainder_1]), kwargs = {})
#   %mul_27 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_8, %index_9), kwargs = {})
#   %index_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_14, [None, None, %remainder_1]), kwargs = {})
#   %index_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%primals_9, [None, None, %remainder]), kwargs = {})
#   %mul_28 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_10, %index_11), kwargs = {})
#   %sub_15 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_27, %mul_28), kwargs = {})
#   %add_25 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_20, %sub_15), kwargs = {})
#   %mul_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_14, %div_15), kwargs = {})
#   %div_16 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_29, %div_6), kwargs = {})
#   %add_26 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_25, %div_16), kwargs = {})
#   %mul_32 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_26, 8e-05), kwargs = {})
#   %mul_33 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, %div_6), kwargs = {})
#   %div_18 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_33, %primals_16), kwargs = {})
#   %add_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_9, %div_18), kwargs = {})
#   %pow_10 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%primals_20, %div_6), kwargs = {})
#   %mul_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %pow_10), kwargs = {})
#   return %div_8,%add_14,%index_4,%index_6,%add_25,%pow_10,%mul_34
triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_pow_squeeze_sub_view_20 = async_compile.triton('triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_pow_squeeze_sub_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_pow_squeeze_sub_view_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 24, 'num_store': 5, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5400}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_pow_squeeze_sub_view_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp33 = tl.load(in_ptr4 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr5 + (x2), xmask)
    tmp36 = tl.load(in_ptr6 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr6 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp44 = tl.load(in_ptr7 + (((1 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr8 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp48 = tl.load(in_ptr8 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr7 + (((2 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp56 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr8 + (x2), xmask)
    tmp59 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr10 + (x1), xmask, eviction_policy='evict_last')
    tmp63 = tl.load(in_ptr11 + (3*x1), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr11 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr11 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp2 = (tmp0 / tmp1)
    tmp3 = x1
    tmp4 = tl.full([1], 0, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tl.full([1], 14, tl.int64)
    tmp7 = tmp3 < tmp6
    tmp8 = tl.load(in_ptr2 + (x0 + 3*(x1)), tmp7 & xmask, other=0.0)
    tmp9 = tmp3 >= tmp6
    tmp10 = tl.full([1], 15, tl.int64)
    tmp11 = tmp3 < tmp10
    tmp12 = tl.full([1], 0.0, tl.float64)
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp9, tmp12, tmp13)
    tmp15 = tl.where(tmp7, tmp8, tmp14)
    tmp16 = (-1) + x1
    tmp17 = tmp16 >= tmp4
    tmp18 = tl.load(in_ptr2 + ((-3) + x2), tmp17 & xmask, other=0.0)
    tmp19 = tmp15 - tmp18
    tmp20 = tl.load(in_ptr3 + ((-3) + 3*x1 + (((1 + x0) % 3))), tmp17 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr2 + ((-3) + 3*x1 + (((2 + x0) % 3))), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 * tmp21
    tmp23 = tl.load(in_ptr3 + ((-3) + 3*x1 + (((2 + x0) % 3))), tmp17 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr2 + ((-3) + 3*x1 + (((1 + x0) % 3))), tmp17 & xmask, other=0.0)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 - tmp25
    tmp27 = tl.full([1], 0.009850000000000001, tl.float64)
    tmp28 = tmp26 * tmp27
    tmp29 = tl.full(tmp28.shape, 0.0, tmp28.dtype)
    tmp30 = tl.where(tmp17, tmp28, tmp29)
    tmp31 = tmp19 + tmp30
    tmp35 = tmp31 + tmp34
    tmp37 = tmp32 * tmp36
    tmp39 = tmp33 * tmp38
    tmp40 = tmp37 - tmp39
    tmp41 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp42 = tmp40 * tmp41
    tmp43 = tmp35 + tmp42
    tmp46 = tmp44 * tmp45
    tmp47 = (tmp46 / tmp1)
    tmp49 = tmp47 * tmp48
    tmp51 = tmp50 * tmp48
    tmp52 = (tmp51 / tmp1)
    tmp53 = tmp52 * tmp45
    tmp54 = tmp49 - tmp53
    tmp55 = tmp43 + tmp54
    tmp57 = libdevice.pow(tmp56, tmp1)
    tmp60 = tmp59 * tmp58
    tmp61 = (tmp60 / tmp1)
    tmp64 = tmp63 * tmp63
    tmp66 = tmp65 * tmp65
    tmp67 = tmp64 + tmp66
    tmp69 = tmp68 * tmp68
    tmp70 = tmp67 + tmp69
    tmp71 = libdevice.sqrt(tmp70)
    tmp72 = tmp71 * tmp41
    tmp73 = (tmp62 / tmp72)
    tmp74 = tmp61 * tmp73
    tmp75 = (tmp74 / tmp1)
    tmp76 = tmp55 + tmp75
    tmp77 = tl.full([1], 8e-05, tl.float64)
    tmp78 = tmp76 * tmp77
    tmp79 = tmp78 * tmp1
    tmp80 = (tmp79 / tmp59)
    tmp81 = tmp58 + tmp80
    tmp82 = tmp81 * tmp57
    tl.store(out_ptr0 + (x2), tmp2, xmask)
    tl.store(out_ptr1 + (x2), tmp32, xmask)
    tl.store(out_ptr2 + (x2), tmp33, xmask)
    tl.store(out_ptr3 + (x2), tmp57, xmask)
    tl.store(in_out_ptr0 + (x2), tmp82, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/oj/cojlvcs3s75nctif3jcqetykysrxjfweuxciydvrqxc5r7ewe4fr.py
# Topologically Sorted Source Nodes: [zeros_like_2], Original ATen: [aten.zeros_like]
# Source node to ATen node mapping:
#   zeros_like_2 => full_default
# Graph fragment:
#   %full_default : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.full.default](args = ([1, 1, 3], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   return %full_default
triton_poi_fused_zeros_like_21 = async_compile.triton('triton_poi_fused_zeros_like_21', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_zeros_like_21', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 18}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_zeros_like_21(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.full([1], 0.0, tl.float64)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/6i/c6irl7hymhff6zbvthtwgtjcgewkkrmhowsfavaz57h4luowsyso.py
# Topologically Sorted Source Nodes: [pad_1, forces, truediv_17, add_15, mul_23, add_16, velocity, zeros_like_2, getitem_24, velocity_1], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.zeros_like, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   add_15 => add_27
#   add_16 => add_28
#   forces => sub_7
#   getitem_24 => slice_19
#   mul_23 => mul_30
#   pad_1 => constant_pad_nd_1
#   truediv_17 => div_17
#   velocity => mul_31
#   velocity_1 => cat_6
#   zeros_like_2 => full_default
# Graph fragment:
#   %primals_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %constant_pad_nd : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=constant_pad_nd]
#   %div_8 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0" = PlaceHolder[target=div_8]
#   %primals_17 : Tensor "f64[1, 16, 1][16, 1, 1]cuda:0" = PlaceHolder[target=primals_17]
#   %primals_18 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_19 : Tensor "f64[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=primals_19]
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
#   return %buf50
triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_22 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_22', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_22(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (3 + x2), xmask)
    tmp1 = tl.load(in_ptr1 + (3 + x2), xmask)
    tmp7 = tl.load(in_ptr3 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (0))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp2 = x1
    tmp3 = tl.full([1], 0, tl.int64)
    tmp4 = tmp2 >= tmp3
    tmp5 = tl.load(in_ptr2 + (x2), tmp4 & xmask, other=0.0)
    tmp6 = tmp1 - tmp5
    tmp8 = (tmp6 / tmp7)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 8e-05, tl.float64)
    tmp12 = tmp10 * tmp11
    tmp13 = tmp0 + tmp12
    tmp16 = tmp13 * tmp15
    tl.store(out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/z6/cz63sfawotdcdagyc52csm3l3yvsiuwkw7jaexw3h57lryotgufd.py
# Topologically Sorted Source Nodes: [getitem_26, omega_1, getitem_29, mul_29], Original ATen: [aten.slice, aten.cat, aten.mul]
# Source node to ATen node mapping:
#   getitem_26 => slice_21
#   getitem_29 => slice_24
#   mul_29 => mul_36
#   omega_1 => cat_7
# Graph fragment:
#   %mul_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_34]
#   %slice_21 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_34, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_21], 1), kwargs = {})
#   %slice_24 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_36 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_24, -4e-05), kwargs = {})
#   return %mul_36
triton_poi_fused_cat_mul_slice_23 = async_compile.triton('triton_poi_fused_cat_mul_slice_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_mul_slice_23', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_mul_slice_23(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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
    tmp12 = tl.where(tmp4, tmp7, tmp11)
    tmp13 = tl.full([1], -4e-05, tl.float64)
    tmp14 = tmp12 * tmp13
    tl.store(out_ptr0 + (x2), tmp14, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/4b/c4bqzixb43r7kb5pcykehohyj3ecgqavtxebzx6n6yfpovv42ers.py
# Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3, square_6, sum_5, squared_2, small_1], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
# Source node to ATen node mapping:
#   neg_4 => neg_4
#   neg_5 => neg_5
#   neg_6 => neg_6
#   skew => unsqueeze_5
#   skew_3 => cat_8, unsqueeze_23, unsqueeze_24, unsqueeze_25, unsqueeze_27, unsqueeze_28, unsqueeze_29
#   small_1 => lt_2
#   square_6 => pow_11
#   squared_2 => unsqueeze_31, unsqueeze_32
#   sum_5 => sum_6
#   unbind_1 => unbind_1
#   zero_1 => full_1
# Graph fragment:
#   %mul_36 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=mul_36]
#   %sum_6 : Tensor "f64[1, 14][14, 1]cuda:0" = PlaceHolder[target=sum_6]
#   %full_1 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1, 14], 0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %unsqueeze_5 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=11] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%full_1, 2), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%mul_36, -1), kwargs = {})
#   %neg_4 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_5,), kwargs = {})
#   %neg_5 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_3,), kwargs = {})
#   %neg_6 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_4,), kwargs = {})
#   %unsqueeze_23 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_4, 2), kwargs = {})
#   %unsqueeze_24 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_4, 2), kwargs = {})
#   %unsqueeze_25 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_5, 2), kwargs = {})
#   %unsqueeze_27 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_5, 2), kwargs = {})
#   %unsqueeze_28 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_6, 2), kwargs = {})
#   %unsqueeze_29 : Tensor "f64[1, 14, 1][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_3, 2), kwargs = {})
#   %cat_8 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_5, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_5, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29, %unsqueeze_5], -1), kwargs = {})
#   %pow_11 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_36, 2), kwargs = {})
#   %sum_6 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_11, [-1]), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_6, 2), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_31, 3), kwargs = {})
#   %lt_2 : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.lt.Scalar](args = (%unsqueeze_32, 1e-06), kwargs = {})
#   return %buf54,%buf56,%buf55,%buf59,%buf58,%buf60,%sum_6,%lt_2
triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24 = async_compile.triton('triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 8, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 252}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24(in_ptr0, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/4a/c4a7h2lb6q7ddqhdjod3xc7hlcto3k2wumnwxzubspiximkckvjp.py
# Topologically Sorted Source Nodes: [identity, skew_4, square_6, sum_5, squared_2, clamp_min_2, angle_1, truediv_19, sub_13, square_7, truediv_20, add_19, sin_2, truediv_21, first_1, truediv_22, sub_14, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1, mul_32, add_21, matmul_6, mul_33, add_22], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
# Source node to ATen node mapping:
#   add_19 => add_31
#   add_20 => add_32
#   add_21 => add_33
#   add_22 => add_34
#   angle_1 => sqrt_2
#   clamp_min_2 => clamp_min_2
#   first_1 => where_3
#   identity => convert_element_type, eq, iota, unsqueeze_16
#   matmul_6 => view_22
#   mul_30 => mul_37
#   mul_31 => mul_38
#   mul_32 => mul_39
#   mul_33 => mul_40
#   second_1 => where_4
#   sin_2 => sin_2
#   sin_3 => sin_3
#   skew_4 => view_19
#   square_6 => pow_11
#   square_7 => pow_12
#   square_9 => pow_14
#   squared_2 => unsqueeze_31, unsqueeze_32
#   sub_13 => sub_16
#   sub_14 => sub_17
#   sum_5 => sum_6
#   truediv_19 => div_19
#   truediv_20 => div_20
#   truediv_21 => div_21
#   truediv_22 => div_22
#   truediv_23 => div_23
#   truediv_24 => div_24
# Graph fragment:
#   %lt_2 : Tensor "b8[1, 14, 1, 1][14, 1, 1, 1]cuda:0" = PlaceHolder[target=lt_2]
#   %sum_6 : Tensor "f64[1, 14][14, 1]cuda:0" = PlaceHolder[target=sum_6]
#   %cat_8 : Tensor "f64[1, 14, 9][126, 9, 1]cuda:0" = PlaceHolder[target=cat_8]
#   %bmm_5 : Tensor "f64[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %iota : Tensor "u8[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.uint8, device: cuda:0, requires_grad: False})
#   %unsqueeze_16 : Tensor "u8[3, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, -1), kwargs = {})
#   %eq : Tensor "b8[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%unsqueeze_16, %iota), kwargs = {})
#   %convert_element_type : Tensor "f64[3, 3][3, 1]cuda:0"[num_users=11] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%eq, torch.float64), kwargs = {})
#   %view_19 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_8, [1, 14, 3, 3]), kwargs = {})
#   %pow_11 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_36, 2), kwargs = {})
#   %sum_6 : Tensor "f64[1, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_11, [-1]), kwargs = {})
#   %unsqueeze_31 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sum_6, 2), kwargs = {})
#   %unsqueeze_32 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=6] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_31, 3), kwargs = {})
#   %clamp_min_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%unsqueeze_32, 1e-06), kwargs = {})
#   %sqrt_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_2,), kwargs = {})
#   %div_19 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_32, 6), kwargs = {})
#   %sub_16 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_19), kwargs = {})
#   %pow_12 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%unsqueeze_32, 2), kwargs = {})
#   %div_20 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_12, 120), kwargs = {})
#   %add_31 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_16, %div_20), kwargs = {})
#   %sin_2 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%sqrt_2,), kwargs = {})
#   %div_21 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_2, %sqrt_2), kwargs = {})
#   %where_3 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_2, %add_31, %div_21), kwargs = {})
#   %div_22 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_32, 24), kwargs = {})
#   %sub_17 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (0.5, %div_22), kwargs = {})
#   %div_23 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_12, 720), kwargs = {})
#   %add_32 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_17, %div_23), kwargs = {})
#   %mul_37 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sqrt_2, 0.5), kwargs = {})
#   %sin_3 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%mul_37,), kwargs = {})
#   %div_24 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sin_3, %sqrt_2), kwargs = {})
#   %pow_14 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%div_24, 2), kwargs = {})
#   %mul_38 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_14, 2), kwargs = {})
#   %where_4 : Tensor "f64[1, 14, 1, 1][14, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%lt_2, %add_32, %mul_38), kwargs = {})
#   %mul_39 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_3, %view_19), kwargs = {})
#   %add_33 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, %mul_39), kwargs = {})
#   %view_22 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1, 14, 3, 3]), kwargs = {})
#   %mul_40 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_4, %view_22), kwargs = {})
#   %add_34 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_33, %mul_40), kwargs = {})
#   return %expand_15
triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25 = async_compile.triton('triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 126, 'x': 4032}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/md/cmda4zgfjeunmmlsd5n5r4yht4ptc5knt66rojdnwjz4c3wmtewl.py
# Topologically Sorted Source Nodes: [getitem_4, getitem_5, mul_3, moved, expand, position, getitem_12, getitem_28, mul_28, moved_1, position_1, getitem_39, moved_2, getitem_57, delta_v_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.expand, aten.cat, aten.sub]
# Source node to ATen node mapping:
#   delta_v_1 => sub_32
#   expand => expand_5
#   getitem_12 => slice_10
#   getitem_28 => slice_23
#   getitem_39 => slice_31
#   getitem_4 => slice_6
#   getitem_5 => slice_7
#   getitem_57 => slice_42
#   moved => add_2
#   moved_1 => add_30
#   moved_2 => add_37
#   mul_28 => mul_35
#   mul_3 => mul_3
#   position => cat_3
#   position_1 => cat_9
# Graph fragment:
#   %primals_11 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_11]
#   %primals_6 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_6]
#   %primals_7 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=primals_7]
#   %cat_6 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_6]
#   %slice_6 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_6, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_7 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_7, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_3 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_7, 4e-05), kwargs = {})
#   %add_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_6, %mul_3), kwargs = {})
#   %expand_5 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.expand.default](args = (%primals_11, [1, 1, 3]), kwargs = {})
#   %cat_3 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_2], 1), kwargs = {})
#   %slice_10 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_3, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_23 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_35 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_23, 4e-05), kwargs = {})
#   %add_30 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_10, %mul_35), kwargs = {})
#   %cat_9 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_30], 1), kwargs = {})
#   %slice_31 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_9, 1, 1, 9223372036854775807), kwargs = {})
#   %add_37 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_31, %mul_35), kwargs = {})
#   %slice_42 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_6, 1, 0, -1), kwargs = {})
#   %sub_32 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_23, %slice_42), kwargs = {})
#   return %add_37,%sub_32
triton_poi_fused_add_cat_expand_mul_slice_sub_27 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_sub_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_sub_27', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2904}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_sub_27(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp35 = tl.load(in_ptr3 + (3 + x2), xmask)
    tmp39 = tl.load(in_ptr3 + (x2), xmask)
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
    tmp20 = tl.load(in_ptr1 + (3 + x0 + 3*(x1)), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr2 + (3 + x0 + 3*(x1)), tmp19 & xmask, other=0.0)
    tmp22 = tl.full([1], 4e-05, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp20 + tmp23
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp19, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp15, tmp26)
    tmp28 = tl.load(in_ptr3 + (3 + x0 + 3*(x1)), tmp6 & xmask, other=0.0)
    tmp29 = tl.full([1], 4e-05, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp27 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tl.where(tmp4, tmp5, tmp33)
    tmp36 = tl.full([1], 4e-05, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tmp34 + tmp37
    tmp40 = tmp35 - tmp39
    tl.store(out_ptr0 + (x2), tmp38, xmask)
    tl.store(out_ptr1 + (x2), tmp40, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/zn/cznbpfk7wrjzpdunxznwfht3aj7thyfvddw5y5r54gnbouvsd2ot.py
# Topologically Sorted Source Nodes: [expand, position_2], Original ATen: [aten.expand, aten.cat]
# Source node to ATen node mapping:
#   expand => expand_5
#   position_2 => cat_14
# Graph fragment:
#   %primals_11 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_11]
#   %expand_5 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.expand.default](args = (%primals_11, [1, 1, 3]), kwargs = {})
#   %cat_14 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_37], 1), kwargs = {})
#   return %buf80
triton_poi_fused_cat_expand_28 = async_compile.triton('triton_poi_fused_cat_expand_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_expand_28', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 27}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_28(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/z4/cz4vtd25b4wxnsfkeq7bnfizxidzge7bll76ujrlp4ndn44c3b4e.py
# Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, lengths_1, mul_54, sum_9, mul_55, stretch_rate_1], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
# Source node to ATen node mapping:
#   edges_1 => sub_22
#   getitem_47 => slice_35
#   getitem_48 => slice_36
#   lengths_1 => pow_19, pow_20, sum_8
#   mul_54 => mul_65
#   mul_55 => mul_66
#   stretch_rate_1 => div_40
#   sum_9 => sum_11
# Graph fragment:
#   %cat_14 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_14]
#   %sub_32 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=sub_32]
#   %pow_20 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_20]
#   %sum_11 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=sum_11]
#   %mul_66 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=mul_66]
#   %slice_35 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_36 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 0, -1), kwargs = {})
#   %sub_22 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_35, %slice_36), kwargs = {})
#   %pow_19 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_22, 2), kwargs = {})
#   %sum_8 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_19, [-1], True), kwargs = {})
#   %pow_20 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_8, 0.5), kwargs = {})
#   %mul_65 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %sub_32), kwargs = {})
#   %sum_11 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_65, [-1], True), kwargs = {})
#   %mul_66 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %div_40 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_11, %mul_66), kwargs = {})
#   return %pow_20,%sum_11,%mul_66,%div_40
triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29 = async_compile.triton('triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 720}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29(in_out_ptr0, in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/kn/ckn3q3iqdol5hwdpilw2rdtydldyvn3vp5frlgrkyidpxiwc2xfx.py
# Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, truediv_32], Original ATen: [aten.slice, aten.sub, aten.div]
# Source node to ATen node mapping:
#   edges_1 => sub_22
#   getitem_47 => slice_35
#   getitem_48 => slice_36
#   truediv_32 => div_32
# Graph fragment:
#   %cat_14 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_14]
#   %pow_20 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_20]
#   %slice_35 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_36 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 0, -1), kwargs = {})
#   %sub_22 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_35, %slice_36), kwargs = {})
#   %div_32 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_22, %pow_20), kwargs = {})
#   return %div_32
triton_poi_fused_div_slice_sub_30 = async_compile.triton('triton_poi_fused_div_slice_sub_30', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_slice_sub_30', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_slice_sub_30(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/rn/crnhj5xbqzj4ucq2ea6qrqmaypw3nznvcxczzi6lcuitbinj76j2.py
# Topologically Sorted Source Nodes: [stretch_1, matmul_11, tangent_1, mul_43, sigma_3, sub_21, stress_1], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
# Source node to ATen node mapping:
#   matmul_11 => view_38
#   mul_43 => mul_50
#   sigma_3 => sub_23
#   stress_1 => mul_51
#   stretch_1 => div_31
#   sub_21 => sub_24
#   tangent_1 => squeeze_2
# Graph fragment:
#   %primals_14 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_14]
#   %pow_20 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_20]
#   %bmm_9 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %primals_13 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_13]
#   %cat_11 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_11]
#   %div_31 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %view_38 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_2 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_38, -1), kwargs = {})
#   %mul_50 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_31, %squeeze_2), kwargs = {})
#   %sub_23 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_50, %primals_13), kwargs = {})
#   %sub_24 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sub_23, %cat_11), kwargs = {})
#   %mul_51 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_14, %sub_24), kwargs = {})
#   return %mul_51
triton_poi_fused_div_mul_squeeze_sub_view_31 = async_compile.triton('triton_poi_fused_div_mul_squeeze_sub_view_31', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_mul_squeeze_sub_view_31', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1488}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_mul_squeeze_sub_view_31(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/63/c63xi7fu3iiowhvax5f4ewzxt5jiqxfbkh5rembosvoqfolq3iyt.py
# Topologically Sorted Source Nodes: [relative_1, diagonal_1, sum_7, sub_24, cosine_1, square_14, squared_4, clamp_min_4, sine_1, lt_4, gt_1, and__1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
# Source node to ATen node mapping:
#   add_30 => add_42
#   add_31 => add_43
#   and__1 => bitwise_and_1
#   atan2_1 => atan2_1
#   clamp_min_4 => clamp_min_4
#   cosine_1 => mul_53
#   diagonal_1 => diagonal_1
#   factor_1 => where_7
#   gt_1 => gt_1
#   lt_4 => lt_4
#   mul_47 => mul_54
#   relative_1 => view_44
#   sine_1 => sqrt_4
#   square_14 => pow_21
#   square_15 => pow_22
#   squared_4 => sum_10
#   sub_24 => sub_27
#   sum_7 => sum_9
#   truediv_34 => div_34
#   truediv_35 => div_35
#   truediv_36 => div_36
# Graph fragment:
#   %bmm_11 : Tensor "f64[14, 3, 3][9, 3, 1]cuda:0" = PlaceHolder[target=bmm_11]
#   %cat_16 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_16]
#   %mul_53 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0" = PlaceHolder[target=mul_53]
#   %bitwise_and_1 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0" = PlaceHolder[target=bitwise_and_1]
#   %view_44 : Tensor "f64[1, 14, 3, 3][126, 9, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_11, [1, 14, 3, 3]), kwargs = {})
#   %diagonal_1 : Tensor "f64[1, 14, 3][126, 9, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.diagonal.default](args = (%view_44, 0, -2, -1), kwargs = {})
#   %sum_9 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%diagonal_1, [-1], True), kwargs = {})
#   %sub_27 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_9, 1), kwargs = {})
#   %mul_53 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_27, 0.5), kwargs = {})
#   %pow_21 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%cat_16, 2), kwargs = {})
#   %sum_10 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_21, [-1], True), kwargs = {})
#   %clamp_min_4 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sum_10, 2.2250738585072014e-308), kwargs = {})
#   %sqrt_4 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sqrt.default](args = (%clamp_min_4,), kwargs = {})
#   %lt_4 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%sum_10, 1e-06), kwargs = {})
#   %gt_1 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%mul_53, 0), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[1, 14, 1][14, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%lt_4, %gt_1), kwargs = {})
#   %div_34 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sum_10, 6), kwargs = {})
#   %add_42 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%div_34, 1), kwargs = {})
#   %pow_22 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_10, 2), kwargs = {})
#   %mul_54 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%pow_22, 3), kwargs = {})
#   %div_35 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_54, 40), kwargs = {})
#   %add_43 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_42, %div_35), kwargs = {})
#   %atan2_1 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.atan2.default](args = (%sqrt_4, %mul_53), kwargs = {})
#   %div_36 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%atan2_1, %sqrt_4), kwargs = {})
#   %where_7 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_1, %add_43, %div_36), kwargs = {})
#   return %mul_53,%bitwise_and_1,%where_7
triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32 = async_compile.triton('triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 476}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32(in_ptr0, in_ptr1, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/rw/crwr2b2yhcjxaifpdpmi6n23vt5agexpz45addejbuzjysr6qqd3.py
# Topologically Sorted Source Nodes: [stretch_1, square_14, squared_4, clamp_min_4, sine_1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1, mul_48, neg_10, kappa_3, getitem_54, getitem_55, add_32, joint_stretch_1, sub_25, mul_50, pow_3, couple_1], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
# Source node to ATen node mapping:
#   add_30 => add_42
#   add_31 => add_43
#   add_32 => add_44
#   atan2_1 => atan2_1
#   clamp_min_4 => clamp_min_4
#   couple_1 => div_38
#   factor_1 => where_7
#   getitem_54 => slice_39
#   getitem_55 => slice_40
#   joint_stretch_1 => mul_56
#   kappa_3 => div_37
#   mul_47 => mul_54
#   mul_48 => mul_55
#   mul_50 => mul_57
#   neg_10 => neg_10
#   pow_3 => pow_23
#   sine_1 => sqrt_4
#   square_14 => pow_21
#   square_15 => pow_22
#   squared_4 => sum_10
#   stretch_1 => div_31
#   sub_25 => sub_28
#   truediv_34 => div_34
#   truediv_35 => div_35
#   truediv_36 => div_36
# Graph fragment:
#   %primals_15 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=primals_15]
#   %cat_16 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_16]
#   %where_7 : Tensor "f64[1, 14, 1][14, 1, 14]cuda:0" = PlaceHolder[target=where_7]
#   %cat_12 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=cat_12]
#   %pow_20 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_20]
#   %div_31 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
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
#   %slice_39 : Tensor "f64[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_31, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_40 : Tensor "f64[1, 14, 1][15, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_31, 1, 0, -1), kwargs = {})
#   %add_44 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_39, %slice_40), kwargs = {})
#   %mul_56 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_44, 0.5), kwargs = {})
#   %sub_28 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%div_37, %cat_12), kwargs = {})
#   %mul_57 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_15, %sub_28), kwargs = {})
#   %pow_23 : Tensor "f64[1, 14, 1][14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%mul_56, 3), kwargs = {})
#   %div_38 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_57, %pow_23), kwargs = {})
#   return %div_38
triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33 = async_compile.triton('triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/kv/ckvizep27p2ozjjnhajhfwixpevuw3kqtgoyigr3dgwz46vxauth.py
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
triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34 = async_compile.triton('triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3360}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/mj/cmjl5txw7bfgpa7jl642kulgyg2sqcutqg5454db273vwkujawij.py
# Topologically Sorted Source Nodes: [getitem_26, omega_1, stretch_1, mul_53, momentum_1, mul_56, truediv_41, div_672], Original ATen: [aten.slice, aten.cat, aten.div, aten.mul]
# Source node to ATen node mapping:
#   div_672 => div_672
#   getitem_26 => slice_21
#   momentum_1 => div_39
#   mul_53 => mul_64
#   mul_56 => mul_69
#   omega_1 => cat_7
#   stretch_1 => div_31
#   truediv_41 => div_41
# Graph fragment:
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %mul_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_34]
#   %pow_20 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_20]
#   %div_39 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_39]
#   %div_40 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_40]
#   %slice_21 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_34, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_7 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_21], 1), kwargs = {})
#   %div_31 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_20, 0.019700000000000002), kwargs = {})
#   %mul_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_16, %cat_7), kwargs = {})
#   %div_39 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_64, %div_31), kwargs = {})
#   %mul_69 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_39, %div_40), kwargs = {})
#   %div_41 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_69, %div_31), kwargs = {})
#   %div_672 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_41, %div_31), kwargs = {})
#   return %div_39,%div_672
triton_poi_fused_cat_div_mul_slice_35 = async_compile.triton('triton_poi_fused_cat_div_mul_slice_35', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_div_mul_slice_35', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_div_mul_slice_35(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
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
    tmp13 = tl.where(tmp5, tmp8, tmp12)
    tmp14 = tmp0 * tmp13
    tmp16 = tl.full([1], 50.76142131979695, tl.float64)
    tmp17 = tmp15 * tmp16
    tmp18 = (tmp14 / tmp17)
    tmp20 = tmp18 * tmp19
    tmp21 = (tmp20 / tmp17)
    tmp22 = (tmp21 / tmp17)
    tl.store(out_ptr0 + (x2), tmp18, xmask)
    tl.store(out_ptr1 + (x2), tmp22, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/77/c77hw6oplkeo4t5h4eex3t3cgnymxyclgvnuhfdvr7rhkvwna3p2.py
# Topologically Sorted Source Nodes: [cross, getitem_26, omega_1, stretch_1, matmul_11, tangent_1, matmul_12, squeeze_3, truediv_33, cross_3, moment_1, pad_8, pad_9, sub_26, pad_10, add_33, torques_3, cross_4, mul_52, torques_4, cross_5, add_36, mul_56, truediv_41, torques_5, mul_59, mul_60, truediv_43, add_40, pow_4], Original ATen: [aten.linalg_cross, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.mul, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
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
#   %mul_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_34]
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
triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_36 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_36', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 22, 'num_store': 12, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 11808}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_36(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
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
    tmp49 = tl.load(in_ptr9 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp62 = tl.load(in_ptr9 + (x2), xmask)
    tmp63 = tl.load(in_ptr11 + (x1), xmask, eviction_policy='evict_last')
    tmp72 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp75 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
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
    tmp48 = tl.where(tmp42, tmp45, tmp47)
    tmp50 = tl.load(in_ptr10 + (3 + 3*((-1) + x1) + (((1 + x0) % 3))), tmp46 & xmask, other=0.0)
    tmp51 = tl.where(tmp42, tmp45, tmp50)
    tmp52 = tmp36 * tmp37
    tmp53 = tmp38 * tmp39
    tmp54 = tmp52 - tmp53
    tmp55 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp56 = tmp54 * tmp55
    tmp57 = tmp35 + tmp56
    tmp58 = tmp40 * tmp48
    tmp59 = tmp49 * tmp51
    tmp60 = tmp58 - tmp59
    tmp61 = tmp57 + tmp60
    tmp64 = tmp62 * tmp63
    tmp65 = (tmp64 / tmp3)
    tmp66 = tmp61 + tmp65
    tmp67 = tl.full([1], 8e-05, tl.float64)
    tmp68 = tmp66 * tmp67
    tmp69 = tl.load(in_ptr10 + (3 + x0 + 3*((-1) + x1)), tmp46 & xmask, other=0.0)
    tmp70 = tl.where(tmp42, tmp45, tmp69)
    tmp71 = tmp68 * tmp3
    tmp73 = (tmp71 / tmp72)
    tmp74 = tmp70 + tmp73
    tmp76 = libdevice.pow(tmp75, tmp3)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
    tl.store(out_ptr0 + (x2), tmp36, xmask)
    tl.store(out_ptr1 + (x2), tmp37, xmask)
    tl.store(out_ptr2 + (x2), tmp38, xmask)
    tl.store(out_ptr3 + (x2), tmp39, xmask)
    tl.store(out_ptr4 + (x2), tmp40, xmask)
    tl.store(out_ptr5 + (x2), tmp48, xmask)
    tl.store(out_ptr6 + (x2), tmp49, xmask)
    tl.store(out_ptr7 + (x2), tmp51, xmask)
    tl.store(in_out_ptr1 + (x2), tmp68, xmask)
    tl.store(out_ptr8 + (x2), tmp74, xmask)
    tl.store(out_ptr9 + (x2), tmp76, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/gb/cgbp2u5vnx36og7xdjqtzvhvd5mwptxy47c5ibdmebleqmh6gjg6.py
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
triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1512}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/a7/ca74i4zfey7s2ies5abw3eyqz2qnrsue2qplvh7ypwmksgzgxxva.py
# Topologically Sorted Source Nodes: [omega_2, getitem_61, omega_3, getitem_64, mul_63], Original ATen: [aten.mul, aten.slice, aten.cat]
# Source node to ATen node mapping:
#   getitem_61 => slice_46
#   getitem_64 => slice_49
#   mul_63 => mul_76
#   omega_2 => mul_74
#   omega_3 => cat_18
# Graph fragment:
#   %add_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_64]
#   %pow_24 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_24]
#   %mul_74 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_64, %pow_24), kwargs = {})
#   %slice_46 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_74, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_46], 1), kwargs = {})
#   %slice_49 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_18, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_76 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_49, -4e-05), kwargs = {})
#   return %mul_76
triton_poi_fused_cat_mul_slice_38 = async_compile.triton('triton_poi_fused_cat_mul_slice_38', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_mul_slice_38', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1344}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_mul_slice_38(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/cf/ccf3rjlshxxuzloyep7yha2jwdwqfmqkvucczmccqy342osm7uey.py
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
    tmp17 = tmp3 * tmp16
    tl.store(out_ptr0 + (x0), tmp17, xmask)
''', device_str='cuda')


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/g7/cg7bulrkn2exylfweanlgkyzrepugwrage6x2j3d5bgx2nkxjm4z.py
# Topologically Sorted Source Nodes: [expand, getitem_47, getitem_63, mul_62, moved_3, position_3, getitem_74, moved_4, position_4], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   expand => expand_5
#   getitem_47 => slice_35
#   getitem_63 => slice_48
#   getitem_74 => slice_56
#   moved_3 => add_65
#   moved_4 => add_72
#   mul_62 => mul_75
#   position_3 => cat_20
#   position_4 => cat_25
# Graph fragment:
#   %primals_11 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_11]
#   %cat_14 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_14]
#   %cat_17 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_17]
#   %expand_5 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.expand.default](args = (%primals_11, [1, 1, 3]), kwargs = {})
#   %slice_35 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_14, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_48 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_17, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_75 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_48, 4e-05), kwargs = {})
#   %add_65 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_35, %mul_75), kwargs = {})
#   %cat_20 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_65], 1), kwargs = {})
#   %slice_56 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_20, 1, 1, 9223372036854775807), kwargs = {})
#   %add_72 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_56, %mul_75), kwargs = {})
#   %cat_25 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_72], 1), kwargs = {})
#   return %cat_25
triton_poi_fused_add_cat_expand_mul_slice_40 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_40', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_40', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1944}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_40(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/55/c55d3o5hth7enstryzqsm7hs7e256bqggnfsriuxulmpvxasflyn.py
# Topologically Sorted Source Nodes: [getitem_63, getitem_92, delta_v_2], Original ATen: [aten.slice, aten.sub]
# Source node to ATen node mapping:
#   delta_v_2 => sub_50
#   getitem_63 => slice_48
#   getitem_92 => slice_67
# Graph fragment:
#   %cat_17 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_17]
#   %slice_48 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_17, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_67 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_17, 1, 0, -1), kwargs = {})
#   %sub_50 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_48, %slice_67), kwargs = {})
#   return %sub_50
triton_poi_fused_slice_sub_41 = async_compile.triton('triton_poi_fused_slice_sub_41', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_slice_sub_41', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_slice_sub_41(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/g6/cg67jgbh2zfmo5p6pzny46chdoiqqyvpq5d7gzghtoy5wprihmh5.py
# Topologically Sorted Source Nodes: [omega_2, getitem_61, omega_3, stretch_2, mul_87, momentum_2, mul_90, truediv_66, div_621], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
# Source node to ATen node mapping:
#   div_621 => div_621
#   getitem_61 => slice_46
#   momentum_2 => div_64
#   mul_87 => mul_104
#   mul_90 => mul_109
#   omega_2 => mul_74
#   omega_3 => cat_18
#   stretch_2 => div_56
#   truediv_66 => div_66
# Graph fragment:
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %add_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_64]
#   %pow_24 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_24]
#   %pow_34 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_34]
#   %div_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_64]
#   %div_65 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_65]
#   %mul_74 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_64, %pow_24), kwargs = {})
#   %slice_46 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_74, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_46], 1), kwargs = {})
#   %div_56 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_34, 0.019700000000000002), kwargs = {})
#   %mul_104 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_16, %cat_18), kwargs = {})
#   %div_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_104, %div_56), kwargs = {})
#   %mul_109 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_64, %div_65), kwargs = {})
#   %div_66 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_109, %div_56), kwargs = {})
#   %div_621 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%div_66, %div_56), kwargs = {})
#   return %div_64,%div_621
triton_poi_fused_cat_div_mul_slice_42 = async_compile.triton('triton_poi_fused_cat_div_mul_slice_42', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_div_mul_slice_42', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2184}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_div_mul_slice_42(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/ek/cekbkdfykuahkzp3ihwmk3tdktijagcplegopvc3lefy5lagumrb.py
# Topologically Sorted Source Nodes: [cross, omega_2, getitem_61, omega_3, stretch_2, matmul_19, tangent_2, matmul_20, squeeze_5, truediv_58, cross_6, moment_2, pad_14, pad_15, sub_41, pad_16, add_56, torques_6, cross_7, mul_86, torques_7, cross_8, add_59, mul_90, truediv_66, torques_8, mul_93, mul_94, truediv_68, add_63, pow_6], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
# Source node to ATen node mapping:
#   add_56 => add_84
#   add_59 => add_95
#   add_63 => add_99
#   cross => add_10, add_11, iota_2, remainder, remainder_1
#   cross_6 => mul_98, mul_99, sub_47
#   cross_7 => index_28, index_29, index_30, index_31, mul_101, mul_102, sub_49
#   cross_8 => index_32, index_33, index_34, index_35, mul_107, mul_108, sub_51
#   getitem_61 => slice_46
#   matmul_19 => view_64
#   matmul_20 => view_67
#   moment_2 => mul_100
#   mul_86 => mul_103
#   mul_90 => mul_109
#   mul_93 => mul_112
#   mul_94 => mul_113
#   omega_2 => mul_74
#   omega_3 => cat_18
#   pad_14 => constant_pad_nd_14
#   pad_15 => constant_pad_nd_15
#   pad_16 => constant_pad_nd_16
#   pow_6 => pow_38
#   squeeze_5 => squeeze_5
#   stretch_2 => div_56
#   sub_41 => sub_48
#   tangent_2 => squeeze_4
#   torques_6 => add_85
#   torques_7 => add_90
#   torques_8 => add_96
#   truediv_58 => div_58
#   truediv_66 => div_66
#   truediv_68 => div_68
# Graph fragment:
#   %bmm_17 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_17]
#   %pow_34 : Tensor "f64[1, 15, 1][15, 1, 15]cuda:0" = PlaceHolder[target=pow_34]
#   %div_63 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=div_63]
#   %index_24 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_24]
#   %index_25 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_25]
#   %index_26 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_26]
#   %index_27 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0" = PlaceHolder[target=index_27]
#   %constant_pad_nd_17 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=constant_pad_nd_17]
#   %bmm_16 : Tensor "f64[15, 3, 1][3, 1, 1]cuda:0" = PlaceHolder[target=bmm_16]
#   %mul_91 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_91]
#   %div_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=div_64]
#   %add_64 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_64]
#   %pow_24 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=pow_24]
#   %add_85 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_85]
#   %index_28 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_28]
#   %index_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_29]
#   %index_30 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_30]
#   %index_31 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_31]
#   %index_32 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_32]
#   %index_33 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_33]
#   %index_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_34]
#   %index_35 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=index_35]
#   %add_95 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=add_95]
#   %div_65 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0" = PlaceHolder[target=div_65]
#   %mul_112 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=mul_112]
#   %primals_16 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_16]
#   %primals_20 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0" = PlaceHolder[target=primals_20]
#   %iota_2 : Tensor "i64[3][1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.iota.default](args = (3,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_10 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 1), kwargs = {})
#   %remainder : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_10, 3), kwargs = {})
#   %add_11 : Tensor "i64[3][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 2), kwargs = {})
#   %remainder_1 : Tensor "i64[3][1]cuda:0"[num_users=60] = call_function[target=torch.ops.aten.remainder.Scalar](args = (%add_11, 3), kwargs = {})
#   %mul_74 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_64, %pow_24), kwargs = {})
#   %slice_46 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%mul_74, 1, 1, 9223372036854775807), kwargs = {})
#   %cat_18 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=5] = call_function[target=torch.ops.aten.cat.default](args = ([%full_default, %slice_46], 1), kwargs = {})
#   %div_56 : Tensor "f64[1, 15, 1][15, 1, 1]cuda:0"[num_users=9] = call_function[target=torch.ops.aten.div.Tensor](args = (%pow_34, 0.019700000000000002), kwargs = {})
#   %view_64 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_16, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_4 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_64, -1), kwargs = {})
#   %view_67 : Tensor "f64[1, 15, 3, 1][45, 3, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_17, [1, 15, 3, 1]), kwargs = {})
#   %squeeze_5 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%view_67, -1), kwargs = {})
#   %div_58 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%squeeze_5, %div_56), kwargs = {})
#   %mul_98 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_24, %index_25), kwargs = {})
#   %mul_99 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_26, %index_27), kwargs = {})
#   %sub_47 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_98, %mul_99), kwargs = {})
#   %mul_100 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_47, 0.009850000000000001), kwargs = {})
#   %constant_pad_nd_14 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_63, [0, 0, 0, 1], 0.0), kwargs = {})
#   %constant_pad_nd_15 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%div_63, [0, 0, 1, 0], 0.0), kwargs = {})
#   %sub_48 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%constant_pad_nd_14, %constant_pad_nd_15), kwargs = {})
#   %constant_pad_nd_16 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_100, [0, 0, 1, 0], 0.0), kwargs = {})
#   %add_84 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sub_48, %constant_pad_nd_16), kwargs = {})
#   %add_85 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_84, %constant_pad_nd_17), kwargs = {})
#   %index_28 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_4, [None, None, %remainder]), kwargs = {})
#   %index_29 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_91, [None, None, %remainder_1]), kwargs = {})
#   %mul_101 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_28, %index_29), kwargs = {})
#   %index_30 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%squeeze_4, [None, None, %remainder_1]), kwargs = {})
#   %index_31 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_91, [None, None, %remainder]), kwargs = {})
#   %mul_102 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_30, %index_31), kwargs = {})
#   %sub_49 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_101, %mul_102), kwargs = {})
#   %mul_103 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_49, 0.019700000000000002), kwargs = {})
#   %add_90 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_85, %mul_103), kwargs = {})
#   %index_32 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_64, [None, None, %remainder]), kwargs = {})
#   %index_33 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_18, [None, None, %remainder_1]), kwargs = {})
#   %mul_107 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_32, %index_33), kwargs = {})
#   %index_34 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%div_64, [None, None, %remainder_1]), kwargs = {})
#   %index_35 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%cat_18, [None, None, %remainder]), kwargs = {})
#   %mul_108 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%index_34, %index_35), kwargs = {})
#   %sub_51 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_107, %mul_108), kwargs = {})
#   %add_95 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_90, %sub_51), kwargs = {})
#   %mul_109 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_64, %div_65), kwargs = {})
#   %div_66 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_109, %div_56), kwargs = {})
#   %add_96 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_95, %div_66), kwargs = {})
#   %mul_112 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_96, 8e-05), kwargs = {})
#   %mul_113 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_112, %div_56), kwargs = {})
#   %div_68 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_113, %primals_16), kwargs = {})
#   %add_99 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_18, %div_68), kwargs = {})
#   %pow_38 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Tensor](args = (%primals_20, %div_56), kwargs = {})
#   return %div_58,%add_85,%index_28,%index_29,%index_30,%index_31,%index_32,%index_33,%index_34,%index_35,%add_95,%mul_112,%add_99,%pow_38
triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 25, 'num_store': 12, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 12168}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/hy/chyuwlmt2vgbp7obxgtx7jkwcpasouv5pycvuw47c2bzteiqycu7.py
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
triton_poi_fused_add_mul_sub_44 = async_compile.triton('triton_poi_fused_add_mul_sub_44', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_44', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_44(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/jz/cjzn5mgpbyntbbojty6jiwwoy32ow6kqvewmk7cyxim4zkypuwlt.py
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
triton_poi_fused_add_mul_sub_45 = async_compile.triton('triton_poi_fused_add_mul_sub_45', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_45', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_45(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/rh/crhc3ihxne76u2ldcxcz2l5yis3abiahg77rljnad75ownswlw3x.py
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
triton_poi_fused_add_mul_sub_46 = async_compile.triton('triton_poi_fused_add_mul_sub_46', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_46', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_46(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/zd/czdgsqjep67io3apoe37cvvgwbh24i6et6pavldok3jqsanspgqg.py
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
triton_poi_fused_add_mul_sub_47 = async_compile.triton('triton_poi_fused_add_mul_sub_47', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_47', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_47(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/bk/cbkcedfovf2pct6xourrl2e46g4qcphezpvhqwkp64nz4sjmbsrm.py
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
triton_poi_fused_add_mul_sub_48 = async_compile.triton('triton_poi_fused_add_mul_sub_48', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_48', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_48(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/iz/cizj2cuyuflhhl7magqltldherbfetlku5wplyju6zooklycdmw6.py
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
triton_poi_fused_add_mul_sub_49 = async_compile.triton('triton_poi_fused_add_mul_sub_49', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_49', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 384}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_49(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/kn/cknorlznsuibhucybsgq5xixn6ow767vdufj5lzyhtacqvlxyjxn.py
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
triton_poi_fused_add_mul_sub_50 = async_compile.triton('triton_poi_fused_add_mul_sub_50', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 576}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_50(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/o7/co7awv5wrrhbnzynhkwzm7oknos4uefrezia73ow7g7xnndfmbvg.py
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
triton_poi_fused_cat_div_mul_slice_squeeze_view_51 = async_compile.triton('triton_poi_fused_cat_div_mul_slice_squeeze_view_51', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_div_mul_slice_squeeze_view_51', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2544}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_div_mul_slice_squeeze_view_51(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/y5/cy5jtfbpp7lp4jyotmghzentafely2rzcgegkdi2s2x7yptlm6ey.py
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
triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_52 = async_compile.triton('triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_52', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_52', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 24, 'num_store': 12, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 11808}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_52(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, out_ptr10, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/qc/cqcntnn7qsgau2fktqjqc2fvbrzvyos7whesbwsosor5e2ydryii.py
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
triton_poi_fused_cat_mul_slice_53 = async_compile.triton('triton_poi_fused_cat_mul_slice_53', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_mul_slice_53', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_mul_slice_53(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/oy/coyhu423k4gcw2yqjog5emh4mqomzcvdg6jqijrlehvrj3s7zvin.py
# Topologically Sorted Source Nodes: [getitem_344, mul_335], Original ATen: [aten.slice, aten.mul]
# Source node to ATen node mapping:
#   getitem_344 => slice_249
#   mul_335 => mul_396
# Graph fragment:
#   %cat_106 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0" = PlaceHolder[target=cat_106]
#   %slice_249 : Tensor "f64[1, 14, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_106, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_396 : Tensor "f64[1, 14, 3][42, 3, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_249, -4e-05), kwargs = {})
#   return %mul_396
triton_poi_fused_mul_slice_54 = async_compile.triton('triton_poi_fused_mul_slice_54', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_slice_54', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_slice_54(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/wu/cwusgr3pqlnzkdpnp4rg5hn7ahkxvlfaekhxvvwt5mckmm2xi3n7.py
# Topologically Sorted Source Nodes: [expand, getitem_327, getitem_343, mul_334, moved_19, position_19], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   expand => expand_5
#   getitem_327 => slice_235
#   getitem_343 => slice_248
#   moved_19 => add_345
#   mul_334 => mul_395
#   position_19 => cat_108
# Graph fragment:
#   %primals_11 : Tensor "f64[3][1]cuda:0" = PlaceHolder[target=primals_11]
#   %cat_102 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_102]
#   %cat_105 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0" = PlaceHolder[target=cat_105]
#   %expand_5 : Tensor "f64[1, 1, 3][3, 3, 1]cuda:0"[num_users=20] = call_function[target=torch.ops.aten.expand.default](args = (%primals_11, [1, 1, 3]), kwargs = {})
#   %slice_235 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_102, 1, 1, 9223372036854775807), kwargs = {})
#   %slice_248 : Tensor "f64[1, 15, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%cat_105, 1, 1, 9223372036854775807), kwargs = {})
#   %mul_395 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_248, 4e-05), kwargs = {})
#   %add_345 : Tensor "f64[1, 15, 3][45, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_235, %mul_395), kwargs = {})
#   %cat_108 : Tensor "f64[1, 16, 3][48, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_5, %add_345], 1), kwargs = {})
#   return %cat_108
triton_poi_fused_add_cat_expand_mul_slice_55 = async_compile.triton('triton_poi_fused_add_cat_expand_mul_slice_55', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_expand_mul_slice_55', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1560}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_expand_mul_slice_55(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17/results/V0.6.1/perf-20261222T0350/inductor_cache/yn/cynsorwictszmhffmb6xmadauvteau57xz45d6bkzqyfpieghyf4.py
# Topologically Sorted Source Nodes: [add_230], Original ATen: [aten.add]
# Source node to ATen node mapping:
#   add_230 => add_350
# Graph fragment:
#   %primals_21 : Tensor "f64[1][1]cuda:0" = PlaceHolder[target=primals_21]
#   %add_350 : Tensor "f64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_21, 0.0008), kwargs = {})
#   return %add_350
triton_poi_fused_add_56 = async_compile.triton('triton_poi_fused_add_56', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_56', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_56(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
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
            buf18 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf9 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf9, 14, stream=raw_stream0)
            del buf6
            del buf7
            assert_size_stride(primals_9, (1, 15, 3), (s92, 3, 1))
            primals_9 = copy_misaligned(primals_9)
            buf10 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf12 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf11 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf15 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf14 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf16 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf19 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 14, 14), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, neg, neg_1, neg_2, skew, square, sum_1, squared, clamp_min, angle, small, square_1, truediv_3, sub_3, truediv_4, add_4, mul_5, sin_1, truediv_5, square_3, mul_6, second], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.neg, aten.stack, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.lt, aten.div, aten.rsub, aten.add, aten.sin, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_sin_slice_sqrt_stack_sum_unbind_unsqueeze_where_zeros_like_7.run(primals_9, buf10, buf12, buf11, buf15, buf14, buf16, buf19, 14, stream=raw_stream0)
            buf13 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf13, 14, stream=raw_stream0)
            buf17 = reinterpret_tensor(buf18, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, unbind, zero_1, neg, neg_1, neg_2, skew], Original ATen: [aten.slice, aten.mul, aten.unbind, aten.zeros_like, aten.neg, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf17, 14, stream=raw_stream0)
            del buf10
            del buf11
            del buf12
            del buf13
            del buf14
            del buf15
            del buf16
            del buf17
            del buf9
            buf21 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_1, matmul_1], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf18, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf18, (14, 3, 3), (9, 3, 1), 0), out=buf21)
            buf20 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            buf22 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [getitem_6, mul_4, skew_1, square, sum_1, squared, clamp_min, angle, small, truediv, sub_2, square_1, truediv_1, add_3, sin, truediv_2, first, identity, mul_7, add_5, matmul_1, mul_8, add_6], Original ATen: [aten.slice, aten.mul, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.lt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.eye]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_9.run(buf22, primals_9, buf18, buf19, buf21, 14, 9, stream=raw_stream0)
            del buf18
            assert_size_stride(primals_10, (1, 15, 3, 3), (135, 9, 3, 1))
            primals_10 = copy_misaligned(primals_10)
            buf23 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [matmul_1, mul_8, add_6, getitem_11, rotated], Original ATen: [aten.view, aten.mul, aten.add, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf22, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(primals_10, (14, 3, 3), (9, 3, 1), 9), out=buf23)
            del buf22
            del primals_10
            assert_size_stride(primals_12, (3, 3), (3, 1))
            primals_12 = copy_misaligned(primals_12)
            buf24 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [rotated, expand_1, directors], Original ATen: [aten.view, aten.expand, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf23, buf24, 135, stream=raw_stream0)
            del buf23
            assert_size_stride(primals_11, (3, ), (1, ))
            assert_size_stride(primals_6, (1, 16, 3), (48, 3, 1))
            assert_size_stride(primals_7, (1, 16, 3), (48, 3, 1))
            primals_11 = copy_misaligned(primals_11)
            primals_6 = copy_misaligned(primals_6)
            primals_7 = copy_misaligned(primals_7)
            buf25 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_4, getitem_5, mul_3, moved, expand, position, getitem_12, getitem_13, edges], Original ATen: [aten.slice, aten.mul, aten.add, aten.expand, aten.cat, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_11.run(primals_11, primals_6, primals_7, buf25, 45, stream=raw_stream0)
            buf26 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf45 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_5, lengths, stretch, getitem_22, delta_v, mul_20, sum_4], Original ATen: [aten.slice, aten.linalg_vector_norm, aten.div, aten.sub, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_12.run(buf25, primals_7, buf26, buf45, 15, stream=raw_stream0)
            buf27 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [lengths, truediv_7], Original ATen: [aten.linalg_vector_norm, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_13.run(buf25, buf27, 45, stream=raw_stream0)
            buf28 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [lengths, truediv_7, unsqueeze, matmul_3], Original ATen: [aten.linalg_vector_norm, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf24, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf27, (15, 3, 1), (3, 1, 0), 0), out=buf28)
            assert_size_stride(primals_14, (1, 1, 3), (3, 3, 1))
            assert_size_stride(primals_13, (3, ), (1, ))
            primals_14 = copy_misaligned(primals_14)
            primals_13 = copy_misaligned(primals_13)
            buf29 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [matmul_3, tangent, mul_9, sigma_1, sub_6, stress], Original ATen: [aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_squeeze_sub_view_14.run(primals_14, buf26, buf28, primals_13, buf5, buf29, 45, stream=raw_stream0)
            buf30 = reinterpret_tensor(buf5, (15, 3, 1), (3, 1, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [transpose, unsqueeze_1, matmul_4], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf24, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf29, (15, 3, 1), (3, 1, 1), 0), out=buf30)
            buf34 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_14, getitem_15, transpose_1, relative], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf24, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf24, (14, 3, 3), (9, 1, 3), 0), out=buf34)
            buf35 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative, transpose_2, sub_8, skew_2, getitem_16, getitem_17, getitem_18, vector], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf34, buf35, 42, stream=raw_stream0)
            buf36 = reinterpret_tensor(buf19, (1, 14, 1), (14, 1, 14), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [relative, diagonal, sum_2, sub_9, cosine, square_4, squared_1, clamp_min_1, sine, lt_1, gt, and_, truediv_9, add_7, square_5, mul_13, truediv_10, add_8, atan2, truediv_11, factor], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_16.run(buf35, buf34, buf36, 14, stream=raw_stream0)
            del buf34
            assert_size_stride(primals_15, (1, 14, 3), (42, 3, 1))
            primals_15 = copy_misaligned(primals_15)
            buf37 = buf35; del buf35  # reuse
            buf38 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [mul_14, neg_3, kappa_1, getitem_19, getitem_20, add_9, joint_stretch, sub_10, mul_16, pow_1, couple], Original ATen: [aten.mul, aten.neg, aten.div, aten.slice, aten.add, aten.sub, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_div_mul_neg_pow_slice_sub_17.run(buf37, buf36, primals_15, buf8, buf26, buf38, 42, stream=raw_stream0)
            buf42 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf40 = reinterpret_tensor(buf42, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, moment], Original ATen: [aten.linalg_cross, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_linalg_cross_mul_18.run(buf37, buf38, buf40, 42, stream=raw_stream0)
            buf41 = reinterpret_tensor(buf42, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross, moment, pad_5], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf41, 3, stream=raw_stream0)
            assert_size_stride(primals_16, (1, 1, 3), (3, 3, 1))
            assert_size_stride(primals_20, (1, 1, 3), (3, 3, 1))
            primals_16 = copy_misaligned(primals_16)
            primals_20 = copy_misaligned(primals_20)
            buf33 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            buf31 = reinterpret_tensor(buf33, (1, 15, 3), (48, 3, 1), 0)  # alias
            buf39 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf43 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf44 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf46 = buf39; del buf39  # reuse
            buf47 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf48 = buf46; del buf46  # reuse
            # Topologically Sorted Source Nodes: [lengths, matmul_3, tangent, matmul_4, squeeze_1, truediv_8, cross, moment, pad_2, pad_3, sub_11, pad_4, add_10, torques, cross_1, mul_18, torques_1, mul_19, momentum, mul_21, stretch_rate, cross_2, add_13, mul_22, truediv_16, torques_2, mul_25, mul_26, truediv_18, add_17, pow_2, omega], Original ATen: [aten.linalg_vector_norm, aten.view, aten.squeeze, aten.div, aten.linalg_cross, aten.mul, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_pow_squeeze_sub_view_20.run(buf48, buf30, buf26, buf38, buf37, buf28, buf42, buf29, primals_16, primals_9, primals_20, buf45, buf25, buf31, buf43, buf44, buf47, 45, stream=raw_stream0)
            del buf40
            del buf41
            del primals_9
            buf32 = reinterpret_tensor(buf33, (1, 1, 3), (48, 3, 1), 45)  # alias
            # Topologically Sorted Source Nodes: [matmul_4, squeeze_1, truediv_8, pad], Original ATen: [aten.view, aten.squeeze, aten.div, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf32, 3, stream=raw_stream0)
            buf51 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            buf49 = reinterpret_tensor(buf51, (1, 1, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zeros_like_2], Original ATen: [aten.zeros_like]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_zeros_like_21.run(buf49, 3, stream=raw_stream0)
            del buf32
            assert_size_stride(primals_17, (1, 16, 1), (16, 1, 1))
            assert_size_stride(primals_18, (3, ), (1, ))
            assert_size_stride(primals_19, (1, 1, 1), (1, 1, 1))
            primals_17 = copy_misaligned(primals_17)
            primals_18 = copy_misaligned(primals_18)
            primals_19 = copy_misaligned(primals_19)
            buf50 = reinterpret_tensor(buf51, (1, 15, 3), (48, 3, 1), 3)  # alias
            # Topologically Sorted Source Nodes: [pad_1, forces, truediv_17, add_15, mul_23, add_16, velocity, zeros_like_2, getitem_24, velocity_1], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.zeros_like, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_zeros_like_22.run(primals_7, buf33, buf31, primals_17, primals_18, primals_19, buf50, 45, stream=raw_stream0)
            del buf31
            buf52 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [getitem_26, omega_1, getitem_29, mul_29], Original ATen: [aten.slice, aten.cat, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_23.run(buf48, buf52, 42, stream=raw_stream0)
            del buf49
            del buf50
            buf62 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf53 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf53, 14, stream=raw_stream0)
            buf54 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf56 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf55 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf59 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf58 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf60 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf63 = reinterpret_tensor(buf36, (1, 14), (14, 1), 0); del buf36  # reuse
            buf64 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3, square_6, sum_5, squared_2, small_1], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf52, buf54, buf56, buf55, buf59, buf58, buf60, buf63, buf64, 14, stream=raw_stream0)
            buf57 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf57, 14, stream=raw_stream0)
            buf61 = reinterpret_tensor(buf62, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_1, neg_4, neg_5, neg_6, skew_3], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf61, 14, stream=raw_stream0)
            buf65 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_4, matmul_6], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf62, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf62, (14, 3, 3), (9, 3, 1), 0), out=buf65)
            buf66 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_4, square_6, sum_5, squared_2, clamp_min_2, angle_1, truediv_19, sub_13, square_7, truediv_20, add_19, sin_2, truediv_21, first_1, truediv_22, sub_14, truediv_23, add_20, mul_30, sin_3, truediv_24, square_9, mul_31, second_1, mul_32, add_21, matmul_6, mul_33, add_22], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf64, buf63, buf62, buf65, buf66, 14, 9, stream=raw_stream0)
            buf67 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_14, relative, rotated_1], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf66, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf24, (14, 3, 3), (9, 3, 1), 9), out=buf67)
            buf68 = buf0; del buf0  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, mul_35], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_26.run(primals_4, primals_2, primals_3, primals_1, buf68, 12, stream=raw_stream0)
            buf69 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, mul_35, strain_2], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf68, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf69)
            buf73 = buf42; del buf42  # reuse
            buf70 = reinterpret_tensor(buf73, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_2, strain_3, axial_1, sigma_2], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf70, 15, stream=raw_stream0)
            buf71 = reinterpret_tensor(buf73, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_2, strain_3, axial_1, sigma_2], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf71, 15, stream=raw_stream0)
            buf72 = reinterpret_tensor(buf73, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_2, strain_3, axial_1, sigma_2], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf69, buf72, 15, stream=raw_stream0)
            buf76 = buf8; del buf8  # reuse
            buf74 = reinterpret_tensor(buf76, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_2, strain_3, getitem_36, getitem_37, add_24, curvature_1], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf69, buf74, 28, stream=raw_stream0)
            del buf70
            del buf71
            del buf72
            buf75 = reinterpret_tensor(buf76, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_2, strain_3, getitem_36, getitem_37, add_24, curvature_1, kappa_2], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf75, 14, stream=raw_stream0)
            buf81 = buf33; del buf33  # reuse
            buf77 = reinterpret_tensor(buf81, (1, 15, 3), (48, 3, 1), 3)  # alias
            buf108 = reinterpret_tensor(buf30, (1, 15, 3), (45, 3, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [getitem_4, getitem_5, mul_3, moved, expand, position, getitem_12, getitem_28, mul_28, moved_1, position_1, getitem_39, moved_2, getitem_57, delta_v_1], Original ATen: [aten.slice, aten.mul, aten.add, aten.expand, aten.cat, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_sub_27.run(primals_11, primals_6, primals_7, buf51, buf77, buf108, 45, stream=raw_stream0)
            del buf74
            del buf75
            del primals_6
            del primals_7
            buf78 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_1, directors_1], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf67, buf78, 135, stream=raw_stream0)
            buf79 = buf67; del buf67  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_1, directors_1, getitem_46, rotated_2], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf66, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf78, (14, 3, 3), (9, 3, 1), 9), out=buf79)
            buf80 = reinterpret_tensor(buf81, (1, 1, 3), (48, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [expand, position_2], Original ATen: [aten.expand, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_28.run(primals_11, buf80, 3, stream=raw_stream0)
            buf82 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_2, directors_2], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf79, buf82, 135, stream=raw_stream0)
            del buf79
            buf83 = buf45; del buf45  # reuse
            buf109 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf110 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf111 = reinterpret_tensor(buf109, (1, 15, 1), (15, 1, 1), 0); del buf109  # reuse
            # Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, lengths_1, mul_54, sum_9, mul_55, stretch_rate_1], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf111, buf81, buf108, buf83, buf110, 15, stream=raw_stream0)
            buf84 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, truediv_32], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf81, buf83, buf84, 45, stream=raw_stream0)
            buf85 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [getitem_47, getitem_48, edges_1, truediv_32, unsqueeze_2, matmul_11], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf82, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf84, (15, 3, 1), (3, 1, 0), 0), out=buf85)
            buf86 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [stretch_1, matmul_11, tangent_1, mul_43, sigma_3, sub_21, stress_1], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf83, buf85, primals_13, buf73, buf86, 45, stream=raw_stream0)
            buf87 = reinterpret_tensor(buf73, (15, 3, 1), (3, 1, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, unsqueeze_3, matmul_12], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf82, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf86, (15, 3, 1), (3, 1, 1), 0), out=buf87)
            buf101 = buf25; del buf25  # reuse
            buf100 = reinterpret_tensor(buf101, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_3, moment_1, pad_11], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf100, 3, stream=raw_stream0)
            buf89 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_49, getitem_50, transpose_4, relative_1], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf82, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf82, (14, 3, 3), (9, 1, 3), 0), out=buf89)
            buf90 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_1, transpose_5, sub_23, skew_7, getitem_51, getitem_52, getitem_53, vector_1], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf89, buf90, 42, stream=raw_stream0)
            buf91 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf92 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf93 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_1, diagonal_1, sum_7, sub_24, cosine_1, square_14, squared_4, clamp_min_4, sine_1, lt_4, gt_1, and__1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf89, buf90, buf91, buf92, buf93, 14, stream=raw_stream0)
            del buf89
            buf94 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_1, square_14, squared_4, clamp_min_4, sine_1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1, mul_48, neg_10, kappa_3, getitem_54, getitem_55, add_32, joint_stretch_1, sub_25, mul_50, pow_3, couple_1], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf90, buf93, buf76, buf83, buf94, 42, stream=raw_stream0)
            buf95 = buf76; del buf76  # reuse
            buf96 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf97 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf98 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf99 = reinterpret_tensor(buf101, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_14, squared_4, clamp_min_4, sine_1, truediv_34, add_30, square_15, mul_47, truediv_35, add_31, atan2_1, truediv_36, factor_1, mul_48, neg_10, kappa_3, cross_3, moment_1], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf90, buf93, buf94, buf95, buf96, buf97, buf98, buf99, 42, stream=raw_stream0)
            buf107 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf687 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_26, omega_1, stretch_1, mul_53, momentum_1, mul_56, truediv_41, div_672], Original ATen: [aten.slice, aten.cat, aten.div, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_35.run(primals_16, buf48, buf83, buf111, buf107, buf687, 45, stream=raw_stream0)
            del buf100
            del buf99
            buf88 = reinterpret_tensor(buf87, (1, 15, 3), (45, 3, 1), 0); del buf87  # reuse
            buf102 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf103 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf104 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf105 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf106 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf112 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf113 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf114 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf115 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf116 = buf102; del buf102  # reuse
            buf117 = buf116; del buf116  # reuse
            buf118 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf119 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, getitem_26, omega_1, stretch_1, matmul_11, tangent_1, matmul_12, squeeze_3, truediv_33, cross_3, moment_1, pad_8, pad_9, sub_26, pad_10, add_33, torques_3, cross_4, mul_52, torques_4, cross_5, add_36, mul_56, truediv_41, torques_5, mul_59, mul_60, truediv_43, add_40, pow_4], Original ATen: [aten.linalg_cross, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.mul, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_36.run(buf88, buf117, buf83, buf94, buf95, buf96, buf97, buf98, buf101, buf85, buf86, buf107, buf48, buf111, primals_16, primals_20, buf103, buf104, buf105, buf106, buf112, buf113, buf114, buf115, buf118, buf119, 45, stream=raw_stream0)
            buf120 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_6, pad_7, forces_1, truediv_42, add_38, mul_57, add_39, velocity_2, getitem_59, velocity_3], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf51, buf88, primals_17, primals_18, primals_19, buf120, 48, stream=raw_stream0)
            buf121 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_2, getitem_61, omega_3, getitem_64, mul_63], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_38.run(buf118, buf119, buf121, 42, stream=raw_stream0)
            buf131 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf122 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_3, neg_11, neg_12, neg_13, skew_8], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf122, 14, stream=raw_stream0)
            buf123 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf125 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf124 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf128 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf127 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf129 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf132 = reinterpret_tensor(buf93, (1, 14), (14, 1), 0); del buf93  # reuse
            buf133 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_3, neg_11, neg_12, neg_13, skew_8, square_16, sum_10, squared_5, small_3], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf121, buf123, buf125, buf124, buf128, buf127, buf129, buf132, buf133, 14, stream=raw_stream0)
            buf126 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_3, neg_11, neg_12, neg_13, skew_8], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf126, 14, stream=raw_stream0)
            buf130 = reinterpret_tensor(buf131, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_3, neg_11, neg_12, neg_13, skew_8], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf130, 14, stream=raw_stream0)
            buf134 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_9, matmul_14], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf131, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf131, (14, 3, 3), (9, 3, 1), 0), out=buf134)
            buf135 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_9, square_16, sum_10, squared_5, clamp_min_5, angle_3, truediv_44, sub_28, square_17, truediv_45, add_42, sin_6, truediv_46, first_3, truediv_47, sub_29, truediv_48, add_43, mul_64, sin_7, truediv_49, square_19, mul_65, second_3, mul_66, add_44, matmul_14, mul_67, add_45], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf133, buf132, buf131, buf134, buf135, 14, 9, stream=raw_stream0)
            buf136 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_49, relative_1, rotated_3], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf135, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf82, (14, 3, 3), (9, 3, 1), 9), out=buf136)
            buf137 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, mul_69], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_39.run(primals_4, primals_2, primals_3, primals_1, buf137, 12, stream=raw_stream0)
            buf138 = buf69; del buf69  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, mul_69, strain_4], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf137, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf138)
            buf142 = buf48; del buf48  # reuse
            buf139 = reinterpret_tensor(buf142, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_4, strain_5, axial_2, sigma_4], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf139, 15, stream=raw_stream0)
            buf140 = reinterpret_tensor(buf142, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_4, strain_5, axial_2, sigma_4], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf140, 15, stream=raw_stream0)
            buf141 = reinterpret_tensor(buf142, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_4, strain_5, axial_2, sigma_4], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf138, buf141, 15, stream=raw_stream0)
            buf145 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf143 = reinterpret_tensor(buf145, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_4, strain_5, getitem_71, getitem_72, add_47, curvature_2], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf138, buf143, 28, stream=raw_stream0)
            del buf139
            del buf140
            del buf141
            buf144 = reinterpret_tensor(buf145, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_4, strain_5, getitem_71, getitem_72, add_47, curvature_2, kappa_4], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf144, 14, stream=raw_stream0)
            buf146 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_3, directors_3], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf136, buf146, 135, stream=raw_stream0)
            del buf143
            del buf144
            buf147 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_3, directors_3, getitem_81, rotated_4], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf135, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf146, (14, 3, 3), (9, 3, 1), 9), out=buf147)
            buf148 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_47, getitem_63, mul_62, moved_3, position_3, getitem_74, moved_4, position_4], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_40.run(primals_11, buf81, buf120, buf148, 48, stream=raw_stream0)
            buf149 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_4, directors_4], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf147, buf149, 135, stream=raw_stream0)
            del buf147
            buf175 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [getitem_63, getitem_92, delta_v_2], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_41.run(buf120, buf175, 45, stream=raw_stream0)
            buf150 = buf83; del buf83  # reuse
            buf176 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf177 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf178 = reinterpret_tensor(buf176, (1, 15, 1), (15, 1, 1), 0); del buf176  # reuse
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, lengths_2, mul_88, sum_14, mul_89, stretch_rate_2], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf178, buf148, buf175, buf150, buf177, 15, stream=raw_stream0)
            buf151 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, truediv_57], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf148, buf150, buf151, 45, stream=raw_stream0)
            buf152 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_82, getitem_83, edges_2, truediv_57, unsqueeze_4, matmul_19], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf149, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf151, (15, 3, 1), (3, 1, 0), 0), out=buf152)
            buf153 = buf151; del buf151  # reuse
            # Topologically Sorted Source Nodes: [stretch_2, matmul_19, tangent_2, mul_77, sigma_5, sub_36, stress_2], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf150, buf152, primals_13, buf142, buf153, 45, stream=raw_stream0)
            buf154 = reinterpret_tensor(buf142, (15, 3, 1), (3, 1, 1), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [transpose_6, unsqueeze_5, matmul_20], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf149, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf153, (15, 3, 1), (3, 1, 1), 0), out=buf154)
            buf156 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_84, getitem_85, transpose_7, relative_2], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf149, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf149, (14, 3, 3), (9, 1, 3), 0), out=buf156)
            buf157 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_2, transpose_8, sub_38, skew_12, getitem_86, getitem_87, getitem_88, vector_2], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf156, buf157, 42, stream=raw_stream0)
            buf158 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf159 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf160 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_2, diagonal_2, sum_12, sub_39, cosine_2, square_24, squared_7, clamp_min_7, sine_2, lt_7, gt_2, and__2, truediv_59, add_53, square_25, mul_81, truediv_60, add_54, atan2_2, truediv_61, factor_2], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf156, buf157, buf158, buf159, buf160, 14, stream=raw_stream0)
            del buf156
            buf161 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_2, square_24, squared_7, clamp_min_7, sine_2, truediv_59, add_53, square_25, mul_81, truediv_60, add_54, atan2_2, truediv_61, factor_2, mul_82, neg_17, kappa_5, getitem_89, getitem_90, add_55, joint_stretch_2, sub_40, mul_84, pow_5, couple_2], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf157, buf160, buf145, buf150, buf161, 42, stream=raw_stream0)
            buf162 = buf145; del buf145  # reuse
            buf163 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf164 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf165 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf168 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf166 = reinterpret_tensor(buf168, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_24, squared_7, clamp_min_7, sine_2, truediv_59, add_53, square_25, mul_81, truediv_60, add_54, atan2_2, truediv_61, factor_2, mul_82, neg_17, kappa_5, cross_6, moment_2], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf157, buf160, buf161, buf162, buf163, buf164, buf165, buf166, 42, stream=raw_stream0)
            buf167 = reinterpret_tensor(buf168, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_6, moment_2, pad_17], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf167, 3, stream=raw_stream0)
            buf174 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf686 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_2, getitem_61, omega_3, stretch_2, mul_87, momentum_2, mul_90, truediv_66, div_621], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_42.run(primals_16, buf118, buf119, buf150, buf178, buf174, buf686, 45, stream=raw_stream0)
            del buf166
            del buf167
            buf155 = reinterpret_tensor(buf154, (1, 15, 3), (45, 3, 1), 0); del buf154  # reuse
            buf169 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf170 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf171 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf172 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf173 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf179 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf180 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf181 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf182 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf183 = buf169; del buf169  # reuse
            buf184 = buf183; del buf183  # reuse
            buf185 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf186 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_2, getitem_61, omega_3, stretch_2, matmul_19, tangent_2, matmul_20, squeeze_5, truediv_58, cross_6, moment_2, pad_14, pad_15, sub_41, pad_16, add_56, torques_6, cross_7, mul_86, torques_7, cross_8, add_59, mul_90, truediv_66, torques_8, mul_93, mul_94, truediv_68, add_63, pow_6], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43.run(buf155, buf184, buf150, buf161, buf162, buf163, buf164, buf165, buf168, buf152, buf153, buf174, buf118, buf119, buf178, primals_16, primals_20, buf170, buf171, buf172, buf173, buf179, buf180, buf181, buf182, buf185, buf186, 45, stream=raw_stream0)
            buf187 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_12, pad_13, forces_2, truediv_67, add_61, mul_91, add_62, velocity_4, getitem_94, velocity_5], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf120, buf155, primals_17, primals_18, primals_19, buf187, 48, stream=raw_stream0)
            buf188 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_4, getitem_96, omega_5, getitem_99, mul_97], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_38.run(buf185, buf186, buf188, 42, stream=raw_stream0)
            buf198 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf189 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_5, neg_18, neg_19, neg_20, skew_13], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf189, 14, stream=raw_stream0)
            buf190 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf192 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf191 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf195 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf194 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf196 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf199 = reinterpret_tensor(buf160, (1, 14), (14, 1), 0); del buf160  # reuse
            buf200 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_5, neg_18, neg_19, neg_20, skew_13, square_26, sum_15, squared_8, small_5], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf188, buf190, buf192, buf191, buf195, buf194, buf196, buf199, buf200, 14, stream=raw_stream0)
            buf193 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_5, neg_18, neg_19, neg_20, skew_13], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf193, 14, stream=raw_stream0)
            buf197 = reinterpret_tensor(buf198, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_5, neg_18, neg_19, neg_20, skew_13], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf197, 14, stream=raw_stream0)
            buf201 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_14, matmul_22], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf198, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf198, (14, 3, 3), (9, 3, 1), 0), out=buf201)
            buf202 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_14, square_26, sum_15, squared_8, clamp_min_8, angle_5, truediv_69, sub_43, square_27, truediv_70, add_65, sin_10, truediv_71, first_5, truediv_72, sub_44, truediv_73, add_66, mul_98, sin_11, truediv_74, square_29, mul_99, second_5, mul_100, add_67, matmul_22, mul_101, add_68], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf200, buf199, buf198, buf201, buf202, 14, 9, stream=raw_stream0)
            buf203 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_84, relative_2, rotated_5], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf202, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf149, (14, 3, 3), (9, 3, 1), 9), out=buf203)
            buf204 = buf137; del buf137  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, mul_103], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_44.run(primals_4, primals_2, primals_3, primals_1, buf204, 12, stream=raw_stream0)
            buf205 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, mul_103, strain_6], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf204, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf205)
            buf209 = buf168; del buf168  # reuse
            buf206 = reinterpret_tensor(buf209, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_6, strain_7, axial_3, sigma_6], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf206, 15, stream=raw_stream0)
            buf207 = reinterpret_tensor(buf209, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_6, strain_7, axial_3, sigma_6], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf207, 15, stream=raw_stream0)
            buf208 = reinterpret_tensor(buf209, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_6, strain_7, axial_3, sigma_6], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf205, buf208, 15, stream=raw_stream0)
            buf212 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf210 = reinterpret_tensor(buf212, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_6, strain_7, getitem_106, getitem_107, add_70, curvature_3], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf205, buf210, 28, stream=raw_stream0)
            del buf206
            del buf207
            del buf208
            buf211 = reinterpret_tensor(buf212, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_6, strain_7, getitem_106, getitem_107, add_70, curvature_3, kappa_6], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf211, 14, stream=raw_stream0)
            buf213 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_5, directors_5], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf203, buf213, 135, stream=raw_stream0)
            del buf210
            del buf211
            buf214 = buf203; del buf203  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_5, directors_5, getitem_116, rotated_6], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf202, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf213, (14, 3, 3), (9, 3, 1), 9), out=buf214)
            buf215 = buf120; del buf120  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_82, getitem_98, mul_96, moved_5, position_5, getitem_109, moved_6, position_6], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_40.run(primals_11, buf148, buf187, buf215, 48, stream=raw_stream0)
            buf216 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_6, directors_6], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf214, buf216, 135, stream=raw_stream0)
            del buf214
            buf242 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_98, getitem_127, delta_v_3], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_41.run(buf187, buf242, 45, stream=raw_stream0)
            buf217 = buf150; del buf150  # reuse
            buf243 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf244 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf245 = reinterpret_tensor(buf243, (1, 15, 1), (15, 1, 1), 0); del buf243  # reuse
            # Topologically Sorted Source Nodes: [getitem_117, getitem_118, edges_3, lengths_3, mul_122, sum_19, mul_123, stretch_rate_3], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf245, buf215, buf242, buf217, buf244, 15, stream=raw_stream0)
            buf218 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_117, getitem_118, edges_3, truediv_82], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf215, buf217, buf218, 45, stream=raw_stream0)
            buf219 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_117, getitem_118, edges_3, truediv_82, unsqueeze_6, matmul_27], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf216, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf218, (15, 3, 1), (3, 1, 0), 0), out=buf219)
            buf220 = buf218; del buf218  # reuse
            # Topologically Sorted Source Nodes: [stretch_3, matmul_27, tangent_3, mul_111, sigma_7, sub_51, stress_3], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf217, buf219, primals_13, buf209, buf220, 45, stream=raw_stream0)
            buf221 = reinterpret_tensor(buf209, (15, 3, 1), (3, 1, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [transpose_9, unsqueeze_7, matmul_28], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf216, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf220, (15, 3, 1), (3, 1, 1), 0), out=buf221)
            buf223 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_119, getitem_120, transpose_10, relative_3], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf216, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf216, (14, 3, 3), (9, 1, 3), 0), out=buf223)
            buf224 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_3, transpose_11, sub_53, skew_17, getitem_121, getitem_122, getitem_123, vector_3], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf223, buf224, 42, stream=raw_stream0)
            buf225 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf226 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf227 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_3, diagonal_3, sum_17, sub_54, cosine_3, square_34, squared_10, clamp_min_10, sine_3, lt_10, gt_3, and__3, truediv_84, add_76, square_35, mul_115, truediv_85, add_77, atan2_3, truediv_86, factor_3], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf223, buf224, buf225, buf226, buf227, 14, stream=raw_stream0)
            del buf223
            buf228 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_3, square_34, squared_10, clamp_min_10, sine_3, truediv_84, add_76, square_35, mul_115, truediv_85, add_77, atan2_3, truediv_86, factor_3, mul_116, neg_24, kappa_7, getitem_124, getitem_125, add_78, joint_stretch_3, sub_55, mul_118, pow_7, couple_3], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf224, buf227, buf212, buf217, buf228, 42, stream=raw_stream0)
            buf229 = buf212; del buf212  # reuse
            buf230 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf231 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf232 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf235 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf233 = reinterpret_tensor(buf235, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_34, squared_10, clamp_min_10, sine_3, truediv_84, add_76, square_35, mul_115, truediv_85, add_77, atan2_3, truediv_86, factor_3, mul_116, neg_24, kappa_7, cross_9, moment_3], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf224, buf227, buf228, buf229, buf230, buf231, buf232, buf233, 42, stream=raw_stream0)
            buf234 = reinterpret_tensor(buf235, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_9, moment_3, pad_23], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf234, 3, stream=raw_stream0)
            buf241 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf685 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_4, getitem_96, omega_5, stretch_3, mul_121, momentum_3, mul_124, truediv_91, div_570], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_42.run(primals_16, buf185, buf186, buf217, buf245, buf241, buf685, 45, stream=raw_stream0)
            del buf233
            del buf234
            buf222 = reinterpret_tensor(buf221, (1, 15, 3), (45, 3, 1), 0); del buf221  # reuse
            buf236 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf237 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf238 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf239 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf240 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf246 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf247 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf248 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf249 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf250 = buf236; del buf236  # reuse
            buf251 = buf250; del buf250  # reuse
            buf252 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf253 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_4, getitem_96, omega_5, stretch_3, matmul_27, tangent_3, matmul_28, squeeze_7, truediv_83, cross_9, moment_3, pad_20, pad_21, sub_56, pad_22, add_79, torques_9, cross_10, mul_120, torques_10, cross_11, add_82, mul_124, truediv_91, torques_11, mul_127, mul_128, truediv_93, add_86, pow_8], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43.run(buf222, buf251, buf217, buf228, buf229, buf230, buf231, buf232, buf235, buf219, buf220, buf241, buf185, buf186, buf245, primals_16, primals_20, buf237, buf238, buf239, buf240, buf246, buf247, buf248, buf249, buf252, buf253, 45, stream=raw_stream0)
            buf254 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_18, pad_19, forces_3, truediv_92, add_84, mul_125, add_85, velocity_6, getitem_129, velocity_7], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf187, buf222, primals_17, primals_18, primals_19, buf254, 48, stream=raw_stream0)
            buf255 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_6, getitem_131, omega_7, getitem_134, mul_131], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_38.run(buf252, buf253, buf255, 42, stream=raw_stream0)
            buf265 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf256 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_7, neg_25, neg_26, neg_27, skew_18], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf256, 14, stream=raw_stream0)
            buf257 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf259 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf258 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf262 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf261 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf263 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf266 = reinterpret_tensor(buf227, (1, 14), (14, 1), 0); del buf227  # reuse
            buf267 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_7, neg_25, neg_26, neg_27, skew_18, square_36, sum_20, squared_11, small_7], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf255, buf257, buf259, buf258, buf262, buf261, buf263, buf266, buf267, 14, stream=raw_stream0)
            buf260 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_7, neg_25, neg_26, neg_27, skew_18], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf260, 14, stream=raw_stream0)
            buf264 = reinterpret_tensor(buf265, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_7, neg_25, neg_26, neg_27, skew_18], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf264, 14, stream=raw_stream0)
            buf268 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_19, matmul_30], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf265, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf265, (14, 3, 3), (9, 3, 1), 0), out=buf268)
            buf269 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_19, square_36, sum_20, squared_11, clamp_min_11, angle_7, truediv_94, sub_58, square_37, truediv_95, add_88, sin_14, truediv_96, first_7, truediv_97, sub_59, truediv_98, add_89, mul_132, sin_15, truediv_99, square_39, mul_133, second_7, mul_134, add_90, matmul_30, mul_135, add_91], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf267, buf266, buf265, buf268, buf269, 14, 9, stream=raw_stream0)
            buf270 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_119, relative_3, rotated_7], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf269, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf216, (14, 3, 3), (9, 3, 1), 9), out=buf270)
            buf271 = buf204; del buf204  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, mul_137], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_45.run(primals_4, primals_2, primals_3, primals_1, buf271, 12, stream=raw_stream0)
            buf272 = buf205; del buf205  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, mul_137, strain_8], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf271, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf272)
            buf276 = buf235; del buf235  # reuse
            buf273 = reinterpret_tensor(buf276, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_8, strain_9, axial_4, sigma_8], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf273, 15, stream=raw_stream0)
            buf274 = reinterpret_tensor(buf276, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_8, strain_9, axial_4, sigma_8], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf274, 15, stream=raw_stream0)
            buf275 = reinterpret_tensor(buf276, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_8, strain_9, axial_4, sigma_8], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf272, buf275, 15, stream=raw_stream0)
            buf279 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf277 = reinterpret_tensor(buf279, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_8, strain_9, getitem_141, getitem_142, add_93, curvature_4], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf272, buf277, 28, stream=raw_stream0)
            del buf273
            del buf274
            del buf275
            buf278 = reinterpret_tensor(buf279, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_8, strain_9, getitem_141, getitem_142, add_93, curvature_4, kappa_8], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf278, 14, stream=raw_stream0)
            buf280 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_7, directors_7], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf270, buf280, 135, stream=raw_stream0)
            del buf277
            del buf278
            buf281 = buf270; del buf270  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_7, directors_7, getitem_151, rotated_8], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf269, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf280, (14, 3, 3), (9, 3, 1), 9), out=buf281)
            buf282 = buf187; del buf187  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_117, getitem_133, mul_130, moved_7, position_7, getitem_144, moved_8, position_8], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_40.run(primals_11, buf215, buf254, buf282, 48, stream=raw_stream0)
            buf283 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_8, directors_8], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf281, buf283, 135, stream=raw_stream0)
            del buf281
            buf309 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_133, getitem_162, delta_v_4], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_41.run(buf254, buf309, 45, stream=raw_stream0)
            buf284 = buf217; del buf217  # reuse
            buf310 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf311 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf312 = reinterpret_tensor(buf310, (1, 15, 1), (15, 1, 1), 0); del buf310  # reuse
            # Topologically Sorted Source Nodes: [getitem_152, getitem_153, edges_4, lengths_4, mul_156, sum_24, mul_157, stretch_rate_4], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf312, buf282, buf309, buf284, buf311, 15, stream=raw_stream0)
            buf285 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_152, getitem_153, edges_4, truediv_107], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf282, buf284, buf285, 45, stream=raw_stream0)
            buf286 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_152, getitem_153, edges_4, truediv_107, unsqueeze_8, matmul_35], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf283, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf285, (15, 3, 1), (3, 1, 0), 0), out=buf286)
            buf287 = buf285; del buf285  # reuse
            # Topologically Sorted Source Nodes: [stretch_4, matmul_35, tangent_4, mul_145, sigma_9, sub_66, stress_4], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf284, buf286, primals_13, buf276, buf287, 45, stream=raw_stream0)
            buf288 = reinterpret_tensor(buf276, (15, 3, 1), (3, 1, 1), 0); del buf276  # reuse
            # Topologically Sorted Source Nodes: [transpose_12, unsqueeze_9, matmul_36], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf283, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf287, (15, 3, 1), (3, 1, 1), 0), out=buf288)
            buf290 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_154, getitem_155, transpose_13, relative_4], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf283, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf283, (14, 3, 3), (9, 1, 3), 0), out=buf290)
            buf291 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_4, transpose_14, sub_68, skew_22, getitem_156, getitem_157, getitem_158, vector_4], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf290, buf291, 42, stream=raw_stream0)
            buf292 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf293 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf294 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_4, diagonal_4, sum_22, sub_69, cosine_4, square_44, squared_13, clamp_min_13, sine_4, lt_13, gt_4, and__4, truediv_109, add_99, square_45, mul_149, truediv_110, add_100, atan2_4, truediv_111, factor_4], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf290, buf291, buf292, buf293, buf294, 14, stream=raw_stream0)
            del buf290
            buf295 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_4, square_44, squared_13, clamp_min_13, sine_4, truediv_109, add_99, square_45, mul_149, truediv_110, add_100, atan2_4, truediv_111, factor_4, mul_150, neg_31, kappa_9, getitem_159, getitem_160, add_101, joint_stretch_4, sub_70, mul_152, pow_9, couple_4], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf291, buf294, buf279, buf284, buf295, 42, stream=raw_stream0)
            buf296 = buf279; del buf279  # reuse
            buf297 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf298 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf299 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf302 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf300 = reinterpret_tensor(buf302, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_44, squared_13, clamp_min_13, sine_4, truediv_109, add_99, square_45, mul_149, truediv_110, add_100, atan2_4, truediv_111, factor_4, mul_150, neg_31, kappa_9, cross_12, moment_4], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf291, buf294, buf295, buf296, buf297, buf298, buf299, buf300, 42, stream=raw_stream0)
            buf301 = reinterpret_tensor(buf302, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_12, moment_4, pad_29], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf301, 3, stream=raw_stream0)
            buf308 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf684 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_6, getitem_131, omega_7, stretch_4, mul_155, momentum_4, mul_158, truediv_116, div_519], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_42.run(primals_16, buf252, buf253, buf284, buf312, buf308, buf684, 45, stream=raw_stream0)
            del buf300
            del buf301
            buf289 = reinterpret_tensor(buf288, (1, 15, 3), (45, 3, 1), 0); del buf288  # reuse
            buf303 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf304 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf305 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf306 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf307 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf313 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf314 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf315 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf316 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf317 = buf303; del buf303  # reuse
            buf318 = buf317; del buf317  # reuse
            buf319 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf320 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_6, getitem_131, omega_7, stretch_4, matmul_35, tangent_4, matmul_36, squeeze_9, truediv_108, cross_12, moment_4, pad_26, pad_27, sub_71, pad_28, add_102, torques_12, cross_13, mul_154, torques_13, cross_14, add_105, mul_158, truediv_116, torques_14, mul_161, mul_162, truediv_118, add_109, pow_10], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43.run(buf289, buf318, buf284, buf295, buf296, buf297, buf298, buf299, buf302, buf286, buf287, buf308, buf252, buf253, buf312, primals_16, primals_20, buf304, buf305, buf306, buf307, buf313, buf314, buf315, buf316, buf319, buf320, 45, stream=raw_stream0)
            buf321 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_24, pad_25, forces_4, truediv_117, add_107, mul_159, add_108, velocity_8, getitem_164, velocity_9], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf254, buf289, primals_17, primals_18, primals_19, buf321, 48, stream=raw_stream0)
            buf322 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_8, getitem_166, omega_9, getitem_169, mul_165], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_38.run(buf319, buf320, buf322, 42, stream=raw_stream0)
            buf332 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf323 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_9, neg_32, neg_33, neg_34, skew_23], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf323, 14, stream=raw_stream0)
            buf324 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf326 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf325 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf329 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf328 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf330 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf333 = reinterpret_tensor(buf294, (1, 14), (14, 1), 0); del buf294  # reuse
            buf334 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_9, neg_32, neg_33, neg_34, skew_23, square_46, sum_25, squared_14, small_9], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf322, buf324, buf326, buf325, buf329, buf328, buf330, buf333, buf334, 14, stream=raw_stream0)
            buf327 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_9, neg_32, neg_33, neg_34, skew_23], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf327, 14, stream=raw_stream0)
            buf331 = reinterpret_tensor(buf332, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_9, neg_32, neg_33, neg_34, skew_23], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf331, 14, stream=raw_stream0)
            buf335 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_24, matmul_38], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf332, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf332, (14, 3, 3), (9, 3, 1), 0), out=buf335)
            buf336 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_24, square_46, sum_25, squared_14, clamp_min_14, angle_9, truediv_119, sub_73, square_47, truediv_120, add_111, sin_18, truediv_121, first_9, truediv_122, sub_74, truediv_123, add_112, mul_166, sin_19, truediv_124, square_49, mul_167, second_9, mul_168, add_113, matmul_38, mul_169, add_114], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf334, buf333, buf332, buf335, buf336, 14, 9, stream=raw_stream0)
            buf337 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_154, relative_4, rotated_9], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf336, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf283, (14, 3, 3), (9, 3, 1), 9), out=buf337)
            buf338 = buf271; del buf271  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, mul_171], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_46.run(primals_4, primals_2, primals_3, primals_1, buf338, 12, stream=raw_stream0)
            buf339 = buf272; del buf272  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, mul_171, strain_10], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf338, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf339)
            buf343 = buf302; del buf302  # reuse
            buf340 = reinterpret_tensor(buf343, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_10, strain_11, axial_5, sigma_10], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf340, 15, stream=raw_stream0)
            buf341 = reinterpret_tensor(buf343, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_10, strain_11, axial_5, sigma_10], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf341, 15, stream=raw_stream0)
            buf342 = reinterpret_tensor(buf343, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_10, strain_11, axial_5, sigma_10], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf339, buf342, 15, stream=raw_stream0)
            buf346 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf344 = reinterpret_tensor(buf346, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_10, strain_11, getitem_176, getitem_177, add_116, curvature_5], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf339, buf344, 28, stream=raw_stream0)
            del buf340
            del buf341
            del buf342
            buf345 = reinterpret_tensor(buf346, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_10, strain_11, getitem_176, getitem_177, add_116, curvature_5, kappa_10], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf345, 14, stream=raw_stream0)
            buf347 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_9, directors_9], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf337, buf347, 135, stream=raw_stream0)
            del buf344
            del buf345
            buf348 = buf337; del buf337  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_9, directors_9, getitem_186, rotated_10], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf336, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf347, (14, 3, 3), (9, 3, 1), 9), out=buf348)
            buf349 = buf254; del buf254  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_152, getitem_168, mul_164, moved_9, position_9, getitem_179, moved_10, position_10], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_40.run(primals_11, buf282, buf321, buf349, 48, stream=raw_stream0)
            buf350 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_10, directors_10], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf348, buf350, 135, stream=raw_stream0)
            del buf348
            buf376 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_168, getitem_197, delta_v_5], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_41.run(buf321, buf376, 45, stream=raw_stream0)
            buf351 = buf284; del buf284  # reuse
            buf377 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf378 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf379 = reinterpret_tensor(buf377, (1, 15, 1), (15, 1, 1), 0); del buf377  # reuse
            # Topologically Sorted Source Nodes: [getitem_187, getitem_188, edges_5, lengths_5, mul_190, sum_29, mul_191, stretch_rate_5], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf379, buf349, buf376, buf351, buf378, 15, stream=raw_stream0)
            buf352 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_187, getitem_188, edges_5, truediv_132], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf349, buf351, buf352, 45, stream=raw_stream0)
            buf353 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_187, getitem_188, edges_5, truediv_132, unsqueeze_10, matmul_43], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf350, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf352, (15, 3, 1), (3, 1, 0), 0), out=buf353)
            buf354 = buf352; del buf352  # reuse
            # Topologically Sorted Source Nodes: [stretch_5, matmul_43, tangent_5, mul_179, sigma_11, sub_81, stress_5], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf351, buf353, primals_13, buf343, buf354, 45, stream=raw_stream0)
            buf355 = reinterpret_tensor(buf343, (15, 3, 1), (3, 1, 1), 0); del buf343  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, unsqueeze_11, matmul_44], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf350, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf354, (15, 3, 1), (3, 1, 1), 0), out=buf355)
            buf357 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_189, getitem_190, transpose_16, relative_5], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf350, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf350, (14, 3, 3), (9, 1, 3), 0), out=buf357)
            buf358 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_5, transpose_17, sub_83, skew_27, getitem_191, getitem_192, getitem_193, vector_5], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf357, buf358, 42, stream=raw_stream0)
            buf359 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf360 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf361 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_5, diagonal_5, sum_27, sub_84, cosine_5, square_54, squared_16, clamp_min_16, sine_5, lt_16, gt_5, and__5, truediv_134, add_122, square_55, mul_183, truediv_135, add_123, atan2_5, truediv_136, factor_5], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf357, buf358, buf359, buf360, buf361, 14, stream=raw_stream0)
            del buf357
            buf362 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_5, square_54, squared_16, clamp_min_16, sine_5, truediv_134, add_122, square_55, mul_183, truediv_135, add_123, atan2_5, truediv_136, factor_5, mul_184, neg_38, kappa_11, getitem_194, getitem_195, add_124, joint_stretch_5, sub_85, mul_186, pow_11, couple_5], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf358, buf361, buf346, buf351, buf362, 42, stream=raw_stream0)
            buf363 = buf346; del buf346  # reuse
            buf364 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf365 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf366 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf369 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf367 = reinterpret_tensor(buf369, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_54, squared_16, clamp_min_16, sine_5, truediv_134, add_122, square_55, mul_183, truediv_135, add_123, atan2_5, truediv_136, factor_5, mul_184, neg_38, kappa_11, cross_15, moment_5], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf358, buf361, buf362, buf363, buf364, buf365, buf366, buf367, 42, stream=raw_stream0)
            buf368 = reinterpret_tensor(buf369, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_15, moment_5, pad_35], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf368, 3, stream=raw_stream0)
            buf375 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf683 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_8, getitem_166, omega_9, stretch_5, mul_189, momentum_5, mul_192, truediv_141, div_468], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_42.run(primals_16, buf319, buf320, buf351, buf379, buf375, buf683, 45, stream=raw_stream0)
            del buf367
            del buf368
            buf356 = reinterpret_tensor(buf355, (1, 15, 3), (45, 3, 1), 0); del buf355  # reuse
            buf370 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf371 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf372 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf373 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf374 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf380 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf381 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf382 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf383 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf384 = buf370; del buf370  # reuse
            buf385 = buf384; del buf384  # reuse
            buf386 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf387 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_8, getitem_166, omega_9, stretch_5, matmul_43, tangent_5, matmul_44, squeeze_11, truediv_133, cross_15, moment_5, pad_32, pad_33, sub_86, pad_34, add_125, torques_15, cross_16, mul_188, torques_16, cross_17, add_128, mul_192, truediv_141, torques_17, mul_195, mul_196, truediv_143, add_132, pow_12], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43.run(buf356, buf385, buf351, buf362, buf363, buf364, buf365, buf366, buf369, buf353, buf354, buf375, buf319, buf320, buf379, primals_16, primals_20, buf371, buf372, buf373, buf374, buf380, buf381, buf382, buf383, buf386, buf387, 45, stream=raw_stream0)
            buf388 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_30, pad_31, forces_5, truediv_142, add_130, mul_193, add_131, velocity_10, getitem_199, velocity_11], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf321, buf356, primals_17, primals_18, primals_19, buf388, 48, stream=raw_stream0)
            buf389 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_10, getitem_201, omega_11, getitem_204, mul_199], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_38.run(buf386, buf387, buf389, 42, stream=raw_stream0)
            buf399 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf390 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_11, neg_39, neg_40, neg_41, skew_28], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf390, 14, stream=raw_stream0)
            buf391 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf393 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf392 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf396 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf395 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf397 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf400 = reinterpret_tensor(buf361, (1, 14), (14, 1), 0); del buf361  # reuse
            buf401 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_11, neg_39, neg_40, neg_41, skew_28, square_56, sum_30, squared_17, small_11], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf389, buf391, buf393, buf392, buf396, buf395, buf397, buf400, buf401, 14, stream=raw_stream0)
            buf394 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_11, neg_39, neg_40, neg_41, skew_28], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf394, 14, stream=raw_stream0)
            buf398 = reinterpret_tensor(buf399, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_11, neg_39, neg_40, neg_41, skew_28], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf398, 14, stream=raw_stream0)
            buf402 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_29, matmul_46], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf399, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf399, (14, 3, 3), (9, 3, 1), 0), out=buf402)
            buf403 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_29, square_56, sum_30, squared_17, clamp_min_17, angle_11, truediv_144, sub_88, square_57, truediv_145, add_134, sin_22, truediv_146, first_11, truediv_147, sub_89, truediv_148, add_135, mul_200, sin_23, truediv_149, square_59, mul_201, second_11, mul_202, add_136, matmul_46, mul_203, add_137], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf401, buf400, buf399, buf402, buf403, 14, 9, stream=raw_stream0)
            buf404 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_189, relative_5, rotated_11], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf403, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf350, (14, 3, 3), (9, 3, 1), 9), out=buf404)
            buf405 = buf338; del buf338  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, mul_205], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_47.run(primals_4, primals_2, primals_3, primals_1, buf405, 12, stream=raw_stream0)
            buf406 = buf339; del buf339  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, getattr_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, mul_205, strain_12], Original ATen: [aten.sub, aten.mul, aten.add, aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf405, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf406)
            buf410 = buf369; del buf369  # reuse
            buf407 = reinterpret_tensor(buf410, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_12, strain_13, axial_6, sigma_12], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf407, 15, stream=raw_stream0)
            buf408 = reinterpret_tensor(buf410, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_12, strain_13, axial_6, sigma_12], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf408, 15, stream=raw_stream0)
            buf409 = reinterpret_tensor(buf410, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_12, strain_13, axial_6, sigma_12], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf406, buf409, 15, stream=raw_stream0)
            buf413 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf411 = reinterpret_tensor(buf413, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_12, strain_13, getitem_211, getitem_212, add_139, curvature_6], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf406, buf411, 28, stream=raw_stream0)
            del buf407
            del buf408
            del buf409
            buf412 = reinterpret_tensor(buf413, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_12, strain_13, getitem_211, getitem_212, add_139, curvature_6, kappa_12], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf412, 14, stream=raw_stream0)
            buf414 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_11, directors_11], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf404, buf414, 135, stream=raw_stream0)
            del buf411
            del buf412
            buf415 = buf404; del buf404  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_11, directors_11, getitem_221, rotated_12], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf403, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf414, (14, 3, 3), (9, 3, 1), 9), out=buf415)
            buf416 = buf321; del buf321  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_187, getitem_203, mul_198, moved_11, position_11, getitem_214, moved_12, position_12], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_40.run(primals_11, buf349, buf388, buf416, 48, stream=raw_stream0)
            buf417 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_12, directors_12], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf415, buf417, 135, stream=raw_stream0)
            del buf415
            buf443 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_203, getitem_232, delta_v_6], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_41.run(buf388, buf443, 45, stream=raw_stream0)
            buf418 = buf351; del buf351  # reuse
            buf444 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf445 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf446 = reinterpret_tensor(buf444, (1, 15, 1), (15, 1, 1), 0); del buf444  # reuse
            # Topologically Sorted Source Nodes: [getitem_222, getitem_223, edges_6, lengths_6, mul_224, sum_34, mul_225, stretch_rate_6], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf446, buf416, buf443, buf418, buf445, 15, stream=raw_stream0)
            buf419 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_222, getitem_223, edges_6, truediv_157], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf416, buf418, buf419, 45, stream=raw_stream0)
            buf420 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_222, getitem_223, edges_6, truediv_157, unsqueeze_12, matmul_51], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf417, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf419, (15, 3, 1), (3, 1, 0), 0), out=buf420)
            buf421 = buf419; del buf419  # reuse
            # Topologically Sorted Source Nodes: [stretch_6, matmul_51, tangent_6, mul_213, sigma_13, sub_96, stress_6], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf418, buf420, primals_13, buf410, buf421, 45, stream=raw_stream0)
            buf422 = reinterpret_tensor(buf410, (15, 3, 1), (3, 1, 1), 0); del buf410  # reuse
            # Topologically Sorted Source Nodes: [transpose_18, unsqueeze_13, matmul_52], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf417, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf421, (15, 3, 1), (3, 1, 1), 0), out=buf422)
            buf424 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_224, getitem_225, transpose_19, relative_6], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf417, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf417, (14, 3, 3), (9, 1, 3), 0), out=buf424)
            buf425 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_6, transpose_20, sub_98, skew_32, getitem_226, getitem_227, getitem_228, vector_6], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf424, buf425, 42, stream=raw_stream0)
            buf426 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf427 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf428 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_6, diagonal_6, sum_32, sub_99, cosine_6, square_64, squared_19, clamp_min_19, sine_6, lt_19, gt_6, and__6, truediv_159, add_145, square_65, mul_217, truediv_160, add_146, atan2_6, truediv_161, factor_6], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf424, buf425, buf426, buf427, buf428, 14, stream=raw_stream0)
            del buf424
            buf429 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_6, square_64, squared_19, clamp_min_19, sine_6, truediv_159, add_145, square_65, mul_217, truediv_160, add_146, atan2_6, truediv_161, factor_6, mul_218, neg_45, kappa_13, getitem_229, getitem_230, add_147, joint_stretch_6, sub_100, mul_220, pow_13, couple_6], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf425, buf428, buf413, buf418, buf429, 42, stream=raw_stream0)
            buf430 = buf413; del buf413  # reuse
            buf431 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf432 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf433 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf436 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf434 = reinterpret_tensor(buf436, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_64, squared_19, clamp_min_19, sine_6, truediv_159, add_145, square_65, mul_217, truediv_160, add_146, atan2_6, truediv_161, factor_6, mul_218, neg_45, kappa_13, cross_18, moment_6], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf425, buf428, buf429, buf430, buf431, buf432, buf433, buf434, 42, stream=raw_stream0)
            buf435 = reinterpret_tensor(buf436, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_18, moment_6, pad_41], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf435, 3, stream=raw_stream0)
            buf442 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf682 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_10, getitem_201, omega_11, stretch_6, mul_223, momentum_6, mul_226, truediv_166, div_417], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_42.run(primals_16, buf386, buf387, buf418, buf446, buf442, buf682, 45, stream=raw_stream0)
            del buf434
            del buf435
            buf423 = reinterpret_tensor(buf422, (1, 15, 3), (45, 3, 1), 0); del buf422  # reuse
            buf437 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf438 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf439 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf440 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf441 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf447 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf448 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf449 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf450 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf451 = buf437; del buf437  # reuse
            buf452 = buf451; del buf451  # reuse
            buf453 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf454 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_10, getitem_201, omega_11, stretch_6, matmul_51, tangent_6, matmul_52, squeeze_13, truediv_158, cross_18, moment_6, pad_38, pad_39, sub_101, pad_40, add_148, torques_18, cross_19, mul_222, torques_19, cross_20, add_151, mul_226, truediv_166, torques_20, mul_229, mul_230, truediv_168, add_155, pow_14], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43.run(buf423, buf452, buf418, buf429, buf430, buf431, buf432, buf433, buf436, buf420, buf421, buf442, buf386, buf387, buf446, primals_16, primals_20, buf438, buf439, buf440, buf441, buf447, buf448, buf449, buf450, buf453, buf454, 45, stream=raw_stream0)
            buf455 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_36, pad_37, forces_6, truediv_167, add_153, mul_227, add_154, velocity_12, getitem_234, velocity_13], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf388, buf423, primals_17, primals_18, primals_19, buf455, 48, stream=raw_stream0)
            buf456 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_12, getitem_236, omega_13, getitem_239, mul_233], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_38.run(buf453, buf454, buf456, 42, stream=raw_stream0)
            buf466 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf457 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_13, neg_46, neg_47, neg_48, skew_33], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf457, 14, stream=raw_stream0)
            buf458 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf460 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf459 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf463 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf462 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf464 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf467 = reinterpret_tensor(buf428, (1, 14), (14, 1), 0); del buf428  # reuse
            buf468 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_13, neg_46, neg_47, neg_48, skew_33, square_66, sum_35, squared_20, small_13], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf456, buf458, buf460, buf459, buf463, buf462, buf464, buf467, buf468, 14, stream=raw_stream0)
            buf461 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_13, neg_46, neg_47, neg_48, skew_33], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf461, 14, stream=raw_stream0)
            buf465 = reinterpret_tensor(buf466, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_13, neg_46, neg_47, neg_48, skew_33], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf465, 14, stream=raw_stream0)
            buf469 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_34, matmul_54], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf466, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf466, (14, 3, 3), (9, 3, 1), 0), out=buf469)
            buf470 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_34, square_66, sum_35, squared_20, clamp_min_20, angle_13, truediv_169, sub_103, square_67, truediv_170, add_157, sin_26, truediv_171, first_13, truediv_172, sub_104, truediv_173, add_158, mul_234, sin_27, truediv_174, square_69, mul_235, second_13, mul_236, add_159, matmul_54, mul_237, add_160], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf468, buf467, buf466, buf469, buf470, 14, 9, stream=raw_stream0)
            buf471 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_224, relative_6, rotated_13], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf470, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf417, (14, 3, 3), (9, 3, 1), 9), out=buf471)
            buf472 = buf405; del buf405  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, mul_239], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_48.run(primals_4, primals_2, primals_3, primals_1, buf472, 12, stream=raw_stream0)
            buf473 = buf406; del buf406  # reuse
            # Topologically Sorted Source Nodes: [getattr_1, strain_14], Original ATen: [aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf472, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf473)
            buf477 = buf436; del buf436  # reuse
            buf474 = reinterpret_tensor(buf477, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_14, strain_15, axial_7, sigma_14], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf474, 15, stream=raw_stream0)
            buf475 = reinterpret_tensor(buf477, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_14, strain_15, axial_7, sigma_14], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf475, 15, stream=raw_stream0)
            buf476 = reinterpret_tensor(buf477, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_14, strain_15, axial_7, sigma_14], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf473, buf476, 15, stream=raw_stream0)
            buf480 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf478 = reinterpret_tensor(buf480, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_14, strain_15, getitem_246, getitem_247, add_162, curvature_7], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf473, buf478, 28, stream=raw_stream0)
            del buf474
            del buf475
            del buf476
            buf479 = reinterpret_tensor(buf480, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_14, strain_15, getitem_246, getitem_247, add_162, curvature_7, kappa_14], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf479, 14, stream=raw_stream0)
            buf481 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_13, directors_13], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf471, buf481, 135, stream=raw_stream0)
            del buf478
            del buf479
            buf482 = buf471; del buf471  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_13, directors_13, getitem_256, rotated_14], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf470, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf481, (14, 3, 3), (9, 3, 1), 9), out=buf482)
            buf483 = buf388; del buf388  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_222, getitem_238, mul_232, moved_13, position_13, getitem_249, moved_14, position_14], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_40.run(primals_11, buf416, buf455, buf483, 48, stream=raw_stream0)
            buf484 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_14, directors_14], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf482, buf484, 135, stream=raw_stream0)
            del buf482
            buf510 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_238, getitem_267, delta_v_7], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_41.run(buf455, buf510, 45, stream=raw_stream0)
            buf485 = buf418; del buf418  # reuse
            buf511 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf512 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf513 = reinterpret_tensor(buf511, (1, 15, 1), (15, 1, 1), 0); del buf511  # reuse
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, lengths_7, mul_258, sum_39, mul_259, stretch_rate_7], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf513, buf483, buf510, buf485, buf512, 15, stream=raw_stream0)
            buf486 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, truediv_182], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf483, buf485, buf486, 45, stream=raw_stream0)
            buf487 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_257, getitem_258, edges_7, truediv_182, unsqueeze_14, matmul_59], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf484, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf486, (15, 3, 1), (3, 1, 0), 0), out=buf487)
            buf488 = buf486; del buf486  # reuse
            # Topologically Sorted Source Nodes: [stretch_7, matmul_59, tangent_7, mul_247, sigma_15, sub_111, stress_7], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf485, buf487, primals_13, buf477, buf488, 45, stream=raw_stream0)
            buf489 = reinterpret_tensor(buf477, (15, 3, 1), (3, 1, 1), 0); del buf477  # reuse
            # Topologically Sorted Source Nodes: [transpose_21, unsqueeze_15, matmul_60], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf484, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf488, (15, 3, 1), (3, 1, 1), 0), out=buf489)
            buf491 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_259, getitem_260, transpose_22, relative_7], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf484, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf484, (14, 3, 3), (9, 1, 3), 0), out=buf491)
            buf492 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_7, transpose_23, sub_113, skew_37, getitem_261, getitem_262, getitem_263, vector_7], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf491, buf492, 42, stream=raw_stream0)
            buf493 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf494 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf495 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_7, diagonal_7, sum_37, sub_114, cosine_7, square_74, squared_22, clamp_min_22, sine_7, lt_22, gt_7, and__7, truediv_184, add_168, square_75, mul_251, truediv_185, add_169, atan2_7, truediv_186, factor_7], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf491, buf492, buf493, buf494, buf495, 14, stream=raw_stream0)
            del buf491
            buf496 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_7, square_74, squared_22, clamp_min_22, sine_7, truediv_184, add_168, square_75, mul_251, truediv_185, add_169, atan2_7, truediv_186, factor_7, mul_252, neg_52, kappa_15, getitem_264, getitem_265, add_170, joint_stretch_7, sub_115, mul_254, pow_15, couple_7], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf492, buf495, buf480, buf485, buf496, 42, stream=raw_stream0)
            buf497 = buf480; del buf480  # reuse
            buf498 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf499 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf500 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf503 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf501 = reinterpret_tensor(buf503, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_74, squared_22, clamp_min_22, sine_7, truediv_184, add_168, square_75, mul_251, truediv_185, add_169, atan2_7, truediv_186, factor_7, mul_252, neg_52, kappa_15, cross_21, moment_7], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf492, buf495, buf496, buf497, buf498, buf499, buf500, buf501, 42, stream=raw_stream0)
            buf502 = reinterpret_tensor(buf503, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_21, moment_7, pad_47], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf502, 3, stream=raw_stream0)
            buf509 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf681 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_12, getitem_236, omega_13, stretch_7, mul_257, momentum_7, mul_260, truediv_191, div_366], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_42.run(primals_16, buf453, buf454, buf485, buf513, buf509, buf681, 45, stream=raw_stream0)
            del buf501
            del buf502
            buf490 = reinterpret_tensor(buf489, (1, 15, 3), (45, 3, 1), 0); del buf489  # reuse
            buf504 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf505 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf506 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf507 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf508 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf514 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf515 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf516 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf517 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf518 = buf504; del buf504  # reuse
            buf519 = buf518; del buf518  # reuse
            buf520 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf521 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_12, getitem_236, omega_13, stretch_7, matmul_59, tangent_7, matmul_60, squeeze_15, truediv_183, cross_21, moment_7, pad_44, pad_45, sub_116, pad_46, add_171, torques_21, cross_22, mul_256, torques_22, cross_23, add_174, mul_260, truediv_191, torques_23, mul_263, mul_264, truediv_193, add_178, pow_16], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43.run(buf490, buf519, buf485, buf496, buf497, buf498, buf499, buf500, buf503, buf487, buf488, buf509, buf453, buf454, buf513, primals_16, primals_20, buf505, buf506, buf507, buf508, buf514, buf515, buf516, buf517, buf520, buf521, 45, stream=raw_stream0)
            buf522 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_42, pad_43, forces_7, truediv_192, add_176, mul_261, add_177, velocity_14, getitem_269, velocity_15], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf455, buf490, primals_17, primals_18, primals_19, buf522, 48, stream=raw_stream0)
            buf523 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_14, getitem_271, omega_15, getitem_274, mul_267], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_38.run(buf520, buf521, buf523, 42, stream=raw_stream0)
            buf533 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf524 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_15, neg_53, neg_54, neg_55, skew_38], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf524, 14, stream=raw_stream0)
            buf525 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf527 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf526 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf530 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf529 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf531 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf534 = reinterpret_tensor(buf495, (1, 14), (14, 1), 0); del buf495  # reuse
            buf535 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_15, neg_53, neg_54, neg_55, skew_38, square_76, sum_40, squared_23, small_15], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf523, buf525, buf527, buf526, buf530, buf529, buf531, buf534, buf535, 14, stream=raw_stream0)
            buf528 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_15, neg_53, neg_54, neg_55, skew_38], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf528, 14, stream=raw_stream0)
            buf532 = reinterpret_tensor(buf533, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_15, neg_53, neg_54, neg_55, skew_38], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf532, 14, stream=raw_stream0)
            buf536 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_39, matmul_62], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf533, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf533, (14, 3, 3), (9, 3, 1), 0), out=buf536)
            buf537 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_39, square_76, sum_40, squared_23, clamp_min_23, angle_15, truediv_194, sub_118, square_77, truediv_195, add_180, sin_30, truediv_196, first_15, truediv_197, sub_119, truediv_198, add_181, mul_268, sin_31, truediv_199, square_79, mul_269, second_15, mul_270, add_182, matmul_62, mul_271, add_183], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf535, buf534, buf533, buf536, buf537, 14, 9, stream=raw_stream0)
            buf538 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_259, relative_7, rotated_15], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf537, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf484, (14, 3, 3), (9, 3, 1), 9), out=buf538)
            buf539 = buf472; del buf472  # reuse
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, sub_120, mul_272, activation_8, mul_273], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_49.run(primals_4, primals_2, primals_3, primals_1, buf539, 12, stream=raw_stream0)
            buf540 = buf473; del buf473  # reuse
            # Topologically Sorted Source Nodes: [getattr_1, strain_16], Original ATen: [aten.permute, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf539, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf540)
            buf544 = buf503; del buf503  # reuse
            buf541 = reinterpret_tensor(buf544, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_16, strain_17, axial_8, sigma_16], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf541, 15, stream=raw_stream0)
            buf542 = reinterpret_tensor(buf544, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_16, strain_17, axial_8, sigma_16], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf542, 15, stream=raw_stream0)
            buf543 = reinterpret_tensor(buf544, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_16, strain_17, axial_8, sigma_16], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf540, buf543, 15, stream=raw_stream0)
            buf547 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf545 = reinterpret_tensor(buf547, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_16, strain_17, getitem_281, getitem_282, add_185, curvature_8], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf540, buf545, 28, stream=raw_stream0)
            del buf541
            del buf542
            del buf543
            buf546 = reinterpret_tensor(buf547, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_16, strain_17, getitem_281, getitem_282, add_185, curvature_8, kappa_16], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf546, 14, stream=raw_stream0)
            buf548 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_15, directors_15], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf538, buf548, 135, stream=raw_stream0)
            del buf545
            del buf546
            buf549 = buf538; del buf538  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_15, directors_15, getitem_291, rotated_16], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf537, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf548, (14, 3, 3), (9, 3, 1), 9), out=buf549)
            buf550 = buf455; del buf455  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_257, getitem_273, mul_266, moved_15, position_15, getitem_284, moved_16, position_16], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_40.run(primals_11, buf483, buf522, buf550, 48, stream=raw_stream0)
            buf551 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_16, directors_16], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf549, buf551, 135, stream=raw_stream0)
            del buf549
            buf577 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_273, getitem_302, delta_v_8], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_41.run(buf522, buf577, 45, stream=raw_stream0)
            buf552 = buf485; del buf485  # reuse
            buf578 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf579 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf580 = reinterpret_tensor(buf578, (1, 15, 1), (15, 1, 1), 0); del buf578  # reuse
            # Topologically Sorted Source Nodes: [getitem_292, getitem_293, edges_8, lengths_8, mul_292, sum_44, mul_293, stretch_rate_8], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf580, buf550, buf577, buf552, buf579, 15, stream=raw_stream0)
            buf553 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_292, getitem_293, edges_8, truediv_207], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf550, buf552, buf553, 45, stream=raw_stream0)
            buf554 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_292, getitem_293, edges_8, truediv_207, unsqueeze_16, matmul_67], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf551, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf553, (15, 3, 1), (3, 1, 0), 0), out=buf554)
            buf555 = buf553; del buf553  # reuse
            # Topologically Sorted Source Nodes: [stretch_8, matmul_67, tangent_8, mul_281, sigma_17, sub_126, stress_8], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf552, buf554, primals_13, buf544, buf555, 45, stream=raw_stream0)
            buf556 = reinterpret_tensor(buf544, (15, 3, 1), (3, 1, 1), 0); del buf544  # reuse
            # Topologically Sorted Source Nodes: [transpose_24, unsqueeze_17, matmul_68], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf551, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf555, (15, 3, 1), (3, 1, 1), 0), out=buf556)
            buf558 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_294, getitem_295, transpose_25, relative_8], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf551, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf551, (14, 3, 3), (9, 1, 3), 0), out=buf558)
            buf559 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_8, transpose_26, sub_128, skew_42, getitem_296, getitem_297, getitem_298, vector_8], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf558, buf559, 42, stream=raw_stream0)
            buf560 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf561 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf562 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_8, diagonal_8, sum_42, sub_129, cosine_8, square_84, squared_25, clamp_min_25, sine_8, lt_25, gt_8, and__8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, atan2_8, truediv_211, factor_8], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf558, buf559, buf560, buf561, buf562, 14, stream=raw_stream0)
            del buf558
            buf563 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_8, square_84, squared_25, clamp_min_25, sine_8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, atan2_8, truediv_211, factor_8, mul_286, neg_59, kappa_17, getitem_299, getitem_300, add_193, joint_stretch_8, sub_130, mul_288, pow_17, couple_8], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf559, buf562, buf547, buf552, buf563, 42, stream=raw_stream0)
            buf564 = buf547; del buf547  # reuse
            buf565 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf566 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf567 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf570 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf568 = reinterpret_tensor(buf570, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_84, squared_25, clamp_min_25, sine_8, truediv_209, add_191, square_85, mul_285, truediv_210, add_192, atan2_8, truediv_211, factor_8, mul_286, neg_59, kappa_17, cross_24, moment_8], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf559, buf562, buf563, buf564, buf565, buf566, buf567, buf568, 42, stream=raw_stream0)
            buf569 = reinterpret_tensor(buf570, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_24, moment_8, pad_53], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf569, 3, stream=raw_stream0)
            buf576 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf680 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_14, getitem_271, omega_15, stretch_8, mul_291, momentum_8, mul_294, truediv_216, div_315], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_42.run(primals_16, buf520, buf521, buf552, buf580, buf576, buf680, 45, stream=raw_stream0)
            del buf568
            del buf569
            buf557 = reinterpret_tensor(buf556, (1, 15, 3), (45, 3, 1), 0); del buf556  # reuse
            buf571 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf572 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf573 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf574 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf575 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf581 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf582 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf583 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf584 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf585 = buf571; del buf571  # reuse
            buf586 = buf585; del buf585  # reuse
            buf587 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf588 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_14, getitem_271, omega_15, stretch_8, matmul_67, tangent_8, matmul_68, squeeze_17, truediv_208, cross_24, moment_8, pad_50, pad_51, sub_131, pad_52, add_194, torques_24, cross_25, mul_290, torques_25, cross_26, add_197, mul_294, truediv_216, torques_26, mul_297, mul_298, truediv_218, add_201, pow_18], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_43.run(buf557, buf586, buf552, buf563, buf564, buf565, buf566, buf567, buf570, buf554, buf555, buf576, buf520, buf521, buf580, primals_16, primals_20, buf572, buf573, buf574, buf575, buf581, buf582, buf583, buf584, buf587, buf588, 45, stream=raw_stream0)
            buf589 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_48, pad_49, forces_8, truediv_217, add_199, mul_295, add_200, velocity_16, getitem_304, velocity_17], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf522, buf557, primals_17, primals_18, primals_19, buf589, 48, stream=raw_stream0)
            buf590 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_16, getitem_306, omega_17, getitem_309, mul_301], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_38.run(buf587, buf588, buf590, 42, stream=raw_stream0)
            buf600 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf591 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_17, neg_60, neg_61, neg_62, skew_43], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf591, 14, stream=raw_stream0)
            buf592 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf594 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf593 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf597 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf596 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf598 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf601 = reinterpret_tensor(buf562, (1, 14), (14, 1), 0); del buf562  # reuse
            buf602 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_17, neg_60, neg_61, neg_62, skew_43, square_86, sum_45, squared_26, small_17], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf590, buf592, buf594, buf593, buf597, buf596, buf598, buf601, buf602, 14, stream=raw_stream0)
            buf595 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_17, neg_60, neg_61, neg_62, skew_43], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf595, 14, stream=raw_stream0)
            buf599 = reinterpret_tensor(buf600, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_17, neg_60, neg_61, neg_62, skew_43], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf599, 14, stream=raw_stream0)
            buf603 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_44, matmul_70], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf600, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf600, (14, 3, 3), (9, 3, 1), 0), out=buf603)
            buf604 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_44, square_86, sum_45, squared_26, clamp_min_26, angle_17, truediv_219, sub_133, square_87, truediv_220, add_203, sin_34, truediv_221, first_17, truediv_222, sub_134, truediv_223, add_204, mul_302, sin_35, truediv_224, square_89, mul_303, second_17, mul_304, add_205, matmul_70, mul_305, add_206], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf602, buf601, buf600, buf603, buf604, 14, 9, stream=raw_stream0)
            buf605 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_294, relative_8, rotated_17], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf604, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf551, (14, 3, 3), (9, 3, 1), 9), out=buf605)
            buf606 = buf539; del buf539  # reuse
            buf607 = buf606; del buf606  # reuse
            buf608 = empty_strided_cuda((1, 3, 4), (12, 4, 1), torch.float64)
            # Topologically Sorted Source Nodes: [sub, mul, activation, sub_1, sub_15, mul_34, activation_1, sub_30, mul_68, activation_2, sub_45, mul_102, activation_3, sub_60, mul_136, activation_4, sub_75, mul_170, activation_5, sub_90, mul_204, activation_6, sub_105, mul_238, activation_7, sub_120, mul_272, activation_8, sub_135, mul_306, activation_9, mul_307], Original ATen: [aten.sub, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sub_50.run(buf607, primals_1, primals_2, primals_3, primals_4, buf608, 12, stream=raw_stream0)
            del primals_1
            del primals_2
            buf609 = buf540; del buf540  # reuse
            # Topologically Sorted Source Nodes: [sub_1, getattr_1, mul_307, strain_18], Original ATen: [aten.sub, aten.permute, aten.mul, aten.view, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf608, (3, 4), (4, 1), 0), reinterpret_tensor(primals_5, (4, 3), (1, 4), 0), out=buf609)
            del buf608
            buf613 = buf570; del buf570  # reuse
            buf610 = reinterpret_tensor(buf613, (1, 15, 1), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_18, strain_19, axial_9, sigma_18], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_1.run(buf610, 15, stream=raw_stream0)
            buf611 = reinterpret_tensor(buf613, (1, 15, 1), (45, 3, 1), 1)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_18, strain_19, axial_9, sigma_18], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_2.run(buf611, 15, stream=raw_stream0)
            buf612 = reinterpret_tensor(buf613, (1, 15, 1), (45, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, sigma, strain_18, strain_19, axial_9, sigma_18], Original ATen: [aten.zeros_like, aten.stack, aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.select]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_select_stack_unsqueeze_view_zeros_like_3.run(buf609, buf612, 15, stream=raw_stream0)
            buf616 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf614 = reinterpret_tensor(buf616, (1, 14, 2), (42, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [strain_18, strain_19, getitem_316, getitem_317, add_208, curvature_9], Original ATen: [aten._unsafe_view, aten.unsqueeze, aten.expand, aten.clone, aten.view, aten.slice, aten.add, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_expand_mul_slice_unsqueeze_view_4.run(buf609, buf614, 28, stream=raw_stream0)
            del buf609
            del buf610
            del buf611
            del buf612
            buf615 = reinterpret_tensor(buf616, (1, 14, 1), (42, 3, 1), 2)  # alias
            # Topologically Sorted Source Nodes: [zero, getitem_3, strain_18, strain_19, getitem_316, getitem_317, add_208, curvature_9, kappa_18], Original ATen: [aten.zeros_like, aten.slice, aten.unsqueeze, aten._unsafe_view, aten.expand, aten.clone, aten.view, aten.add, aten.mul, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_cat_clone_expand_mul_slice_unsqueeze_view_zeros_like_5.run(buf615, 14, stream=raw_stream0)
            buf617 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_17, directors_17], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf605, buf617, 135, stream=raw_stream0)
            del buf614
            del buf615
            buf618 = buf605; del buf605  # reuse
            # Topologically Sorted Source Nodes: [expand_1, rotated_17, directors_17, getitem_326, rotated_18], Original ATen: [aten.expand, aten.view, aten.cat, aten.slice, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf604, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf617, (14, 3, 3), (9, 3, 1), 9), out=buf618)
            buf619 = buf522; del buf522  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_292, getitem_308, mul_300, moved_17, position_17, getitem_319, moved_18, position_18], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_40.run(primals_11, buf550, buf589, buf619, 48, stream=raw_stream0)
            buf620 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_18, directors_18], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf618, buf620, 135, stream=raw_stream0)
            del buf618
            buf646 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_308, getitem_337, delta_v_9], Original ATen: [aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_slice_sub_41.run(buf589, buf646, 45, stream=raw_stream0)
            buf621 = buf552; del buf552  # reuse
            buf647 = empty_strided_cuda((1, 15, 1), (15, 1, 15), torch.float64)
            buf648 = empty_strided_cuda((1, 15, 1), (15, 1, 1), torch.float64)
            buf649 = reinterpret_tensor(buf647, (1, 15, 1), (15, 1, 1), 0); del buf647  # reuse
            # Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, lengths_9, mul_326, sum_49, mul_327, stretch_rate_9], Original ATen: [aten.slice, aten.sub, aten.linalg_vector_norm, aten.mul, aten.sum, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_linalg_vector_norm_mul_slice_sub_sum_29.run(buf649, buf619, buf646, buf621, buf648, 15, stream=raw_stream0)
            buf622 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, truediv_232], Original ATen: [aten.slice, aten.sub, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_slice_sub_30.run(buf619, buf621, buf622, 45, stream=raw_stream0)
            buf623 = empty_strided_cuda((15, 3, 1), (3, 1, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_327, getitem_328, edges_9, truediv_232, unsqueeze_18, matmul_75], Original ATen: [aten.slice, aten.sub, aten.div, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf620, (15, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf622, (15, 3, 1), (3, 1, 0), 0), out=buf623)
            buf624 = buf622; del buf622  # reuse
            # Topologically Sorted Source Nodes: [stretch_9, matmul_75, tangent_9, mul_315, sigma_19, sub_141, stress_9], Original ATen: [aten.div, aten.view, aten.squeeze, aten.mul, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_div_mul_squeeze_sub_view_31.run(primals_14, buf621, buf623, primals_13, buf613, buf624, 45, stream=raw_stream0)
            del primals_13
            buf625 = reinterpret_tensor(buf613, (15, 3, 1), (3, 1, 1), 0); del buf613  # reuse
            # Topologically Sorted Source Nodes: [transpose_27, unsqueeze_19, matmul_76], Original ATen: [aten.transpose, aten.unsqueeze, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf620, (15, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf624, (15, 3, 1), (3, 1, 1), 0), out=buf625)
            buf626 = reinterpret_tensor(buf625, (1, 15, 3), (45, 3, 1), 0); del buf625  # reuse
            buf645 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [omega_16, getitem_306, omega_17, stretch_9, matmul_76, squeeze_19, truediv_233, mul_325, momentum_9], Original ATen: [aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_div_mul_slice_squeeze_view_51.run(buf626, buf621, primals_16, buf587, buf588, buf645, 45, stream=raw_stream0)
            buf627 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_329, getitem_330, transpose_28, relative_9], Original ATen: [aten.slice, aten.transpose, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf620, (14, 3, 3), (9, 3, 1), 9), reinterpret_tensor(buf620, (14, 3, 3), (9, 1, 3), 0), out=buf627)
            buf628 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [relative_9, transpose_29, sub_143, skew_47, getitem_331, getitem_332, getitem_333, vector_9], Original ATen: [aten.view, aten.transpose, aten.sub, aten.mul, aten.select, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_select_stack_sub_transpose_view_15.run(buf627, buf628, 42, stream=raw_stream0)
            buf629 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.float64)
            buf630 = empty_strided_cuda((1, 14, 1), (14, 1, 1), torch.bool)
            buf631 = empty_strided_cuda((1, 14, 1), (14, 1, 14), torch.float64)
            # Topologically Sorted Source Nodes: [relative_9, diagonal_9, sum_47, sub_144, cosine_9, square_94, squared_28, clamp_min_28, sine_9, lt_28, gt_9, and__9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, atan2_9, truediv_236, factor_9], Original ATen: [aten.view, aten.diagonal, aten.sum, aten.sub, aten.mul, aten.pow, aten.clamp_min, aten.sqrt, aten.lt, aten.gt, aten.bitwise_and, aten.div, aten.add, aten.atan2, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_bitwise_and_clamp_min_diagonal_div_gt_lt_mul_pow_sqrt_sub_sum_view_where_32.run(buf627, buf628, buf629, buf630, buf631, 14, stream=raw_stream0)
            del buf627
            buf632 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [stretch_9, square_94, squared_28, clamp_min_28, sine_9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, atan2_9, truediv_236, factor_9, mul_320, neg_66, kappa_19, getitem_334, getitem_335, add_216, joint_stretch_9, sub_145, mul_322, pow_19, couple_9], Original ATen: [aten.div, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.add, aten.mul, aten.atan2, aten.where, aten.neg, aten.slice, aten.sub]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_mul_neg_pow_slice_sqrt_sub_sum_where_33.run(primals_15, buf628, buf631, buf616, buf621, buf632, 42, stream=raw_stream0)
            buf633 = buf616; del buf616  # reuse
            buf634 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf635 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf636 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            buf639 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf637 = reinterpret_tensor(buf639, (1, 14, 3), (45, 3, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cross, square_94, squared_28, clamp_min_28, sine_9, truediv_234, add_214, square_95, mul_319, truediv_235, add_215, atan2_9, truediv_236, factor_9, mul_320, neg_66, kappa_19, cross_27, moment_9], Original ATen: [aten.linalg_cross, aten.pow, aten.sum, aten.clamp_min, aten.sqrt, aten.div, aten.add, aten.mul, aten.atan2, aten.where, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_atan2_clamp_min_div_linalg_cross_mul_neg_pow_sqrt_sum_where_34.run(buf628, buf631, buf632, buf633, buf634, buf635, buf636, buf637, 42, stream=raw_stream0)
            buf638 = reinterpret_tensor(buf639, (1, 1, 3), (45, 3, 1), 42)  # alias
            # Topologically Sorted Source Nodes: [cross_27, moment_9, pad_59], Original ATen: [aten.linalg_cross, aten.mul, aten.constant_pad_nd]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_constant_pad_nd_linalg_cross_mul_19.run(buf638, 3, stream=raw_stream0)
            buf640 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf641 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf642 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf643 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf644 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf650 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf651 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf652 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf653 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf654 = buf640; del buf640  # reuse
            buf655 = buf654; del buf654  # reuse
            buf679 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf656 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            buf657 = empty_strided_cuda((1, 15, 3), (45, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [cross, omega_16, getitem_306, omega_17, stretch_9, matmul_75, tangent_9, cross_27, moment_9, pad_56, pad_57, sub_146, pad_58, add_217, torques_27, cross_28, mul_324, torques_28, cross_29, add_220, mul_328, truediv_241, torques_29, mul_331, mul_332, truediv_243, add_224, pow_20, div_264], Original ATen: [aten.linalg_cross, aten.mul, aten.slice, aten.cat, aten.div, aten.view, aten.squeeze, aten.constant_pad_nd, aten.sub, aten.add, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_linalg_cross_mul_pow_slice_squeeze_sub_view_52.run(buf655, buf632, buf633, buf634, buf635, buf636, buf639, buf623, buf624, buf645, buf587, buf588, buf649, buf621, primals_16, primals_20, buf641, buf642, buf643, buf644, buf650, buf651, buf652, buf653, buf679, buf656, buf657, 45, stream=raw_stream0)
            del buf621
            del buf637
            del buf638
            buf658 = empty_strided_cuda((1, 16, 3), (48, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [pad_54, pad_55, forces_9, truediv_242, add_222, mul_329, add_223, velocity_18, getitem_339, velocity_19], Original ATen: [aten.constant_pad_nd, aten.sub, aten.div, aten.add, aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_constant_pad_nd_div_mul_slice_sub_37.run(buf589, buf626, primals_17, primals_18, primals_19, buf658, 48, stream=raw_stream0)
            del primals_18
            buf659 = buf639; del buf639  # reuse
            # Topologically Sorted Source Nodes: [omega_18, getitem_341, omega_19], Original ATen: [aten.mul, aten.slice, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_mul_slice_53.run(buf656, buf657, buf659, 45, stream=raw_stream0)
            buf660 = empty_strided_cuda((1, 14, 3), (42, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_344, mul_335], Original ATen: [aten.slice, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_slice_54.run(buf659, buf660, 42, stream=raw_stream0)
            buf670 = empty_strided_cuda((1, 14, 9), (126, 9, 1), torch.float64)
            buf661 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_19, neg_67, neg_68, neg_69, skew_48], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_6.run(buf661, 14, stream=raw_stream0)
            buf662 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 1)  # alias
            buf664 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 3)  # alias
            buf663 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 2)  # alias
            buf667 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 6)  # alias
            buf666 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 5)  # alias
            buf668 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 7)  # alias
            buf671 = reinterpret_tensor(buf631, (1, 14), (14, 1), 0); del buf631  # reuse
            buf672 = empty_strided_cuda((1, 14, 1, 1), (14, 1, 1, 1), torch.bool)
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_19, neg_67, neg_68, neg_69, skew_48, square_96, sum_50, squared_29, small_19], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg, aten.pow, aten.sum, aten.unsqueeze, aten.lt]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_lt_neg_pow_stack_sum_unbind_unsqueeze_zeros_like_24.run(buf660, buf662, buf664, buf663, buf667, buf666, buf668, buf671, buf672, 14, stream=raw_stream0)
            buf665 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 4)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_19, neg_67, neg_68, neg_69, skew_48], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf665, 14, stream=raw_stream0)
            buf669 = reinterpret_tensor(buf670, (1, 14, 1), (126, 9, 1), 8)  # alias
            # Topologically Sorted Source Nodes: [zero_1, skew, unbind_19, neg_67, neg_68, neg_69, skew_48], Original ATen: [aten.zeros_like, aten.stack, aten.unbind, aten.neg]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_mul_neg_slice_stack_unbind_zeros_like_8.run(buf669, 14, stream=raw_stream0)
            buf673 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [skew_49, matmul_78], Original ATen: [aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf670, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf670, (14, 3, 3), (9, 3, 1), 0), out=buf673)
            buf674 = empty_strided_cuda((1, 14, 3, 3), (126, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [identity, skew_49, square_96, sum_50, squared_29, clamp_min_29, angle_19, truediv_244, sub_148, square_97, truediv_245, add_226, sin_38, truediv_246, first_19, truediv_247, sub_149, truediv_248, add_227, mul_336, sin_39, truediv_249, square_99, mul_337, second_19, mul_338, add_228, matmul_78, mul_339, add_229], Original ATen: [aten.eye, aten.view, aten.pow, aten.sum, aten.unsqueeze, aten.clamp_min, aten.sqrt, aten.div, aten.rsub, aten.add, aten.sin, aten.where, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25.run(buf672, buf671, buf670, buf673, buf674, 14, 9, stream=raw_stream0)
            buf675 = empty_strided_cuda((14, 3, 3), (9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [getitem_329, relative_9, rotated_19], Original ATen: [aten.slice, aten.view, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf674, (14, 3, 3), (9, 3, 1), 0), reinterpret_tensor(buf620, (14, 3, 3), (9, 3, 1), 9), out=buf675)
            buf676 = buf589; del buf589  # reuse
            # Topologically Sorted Source Nodes: [expand, getitem_327, getitem_343, mul_334, moved_19, position_19], Original ATen: [aten.expand, aten.slice, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_expand_mul_slice_55.run(primals_11, buf619, buf658, buf676, 48, stream=raw_stream0)
            del primals_11
            buf677 = empty_strided_cuda((1, 15, 3, 3), (135, 9, 3, 1), torch.float64)
            # Topologically Sorted Source Nodes: [expand_1, rotated_19, directors_19], Original ATen: [aten.expand, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_expand_view_10.run(primals_12, buf675, buf677, 135, stream=raw_stream0)
            del buf675
            del primals_12
            assert_size_stride(primals_21, (1, ), (1, ))
            primals_21 = copy_misaligned(primals_21)
            buf678 = empty_strided_cuda((1, ), (1, ), torch.float64)
            # Topologically Sorted Source Nodes: [add_230], Original ATen: [aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_56.run(primals_21, buf678, 1, stream=raw_stream0)
            del primals_21
        return (buf676, buf677, buf658, buf659, buf607, buf678, primals_3, primals_4, primals_14, primals_15, primals_16, primals_17, primals_19, primals_20, buf24, buf26, buf37, buf43, buf44, buf47, buf52, buf62, reinterpret_tensor(buf63, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf64, buf65, buf81, buf82, buf85, reinterpret_tensor(buf86, (15, 3, 1), (3, 1, 1), 0), buf88, buf90, buf91, buf92, buf94, buf95, buf96, buf97, buf98, buf103, buf104, buf105, buf106, buf107, buf108, buf110, buf111, buf112, buf113, buf114, buf115, buf117, buf118, buf119, buf121, buf131, reinterpret_tensor(buf132, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf133, buf134, buf148, buf149, buf152, reinterpret_tensor(buf153, (15, 3, 1), (3, 1, 1), 0), buf155, buf157, buf158, buf159, buf161, buf162, buf163, buf164, buf165, buf170, buf171, buf172, buf173, buf174, buf175, buf177, buf178, buf179, buf180, buf181, buf182, buf184, buf185, buf186, buf188, buf198, reinterpret_tensor(buf199, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf200, buf201, buf215, buf216, buf219, reinterpret_tensor(buf220, (15, 3, 1), (3, 1, 1), 0), buf222, buf224, buf225, buf226, buf228, buf229, buf230, buf231, buf232, buf237, buf238, buf239, buf240, buf241, buf242, buf244, buf245, buf246, buf247, buf248, buf249, buf251, buf252, buf253, buf255, buf265, reinterpret_tensor(buf266, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf267, buf268, buf282, buf283, buf286, reinterpret_tensor(buf287, (15, 3, 1), (3, 1, 1), 0), buf289, buf291, buf292, buf293, buf295, buf296, buf297, buf298, buf299, buf304, buf305, buf306, buf307, buf308, buf309, buf311, buf312, buf313, buf314, buf315, buf316, buf318, buf319, buf320, buf322, buf332, reinterpret_tensor(buf333, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf334, buf335, buf349, buf350, buf353, reinterpret_tensor(buf354, (15, 3, 1), (3, 1, 1), 0), buf356, buf358, buf359, buf360, buf362, buf363, buf364, buf365, buf366, buf371, buf372, buf373, buf374, buf375, buf376, buf378, buf379, buf380, buf381, buf382, buf383, buf385, buf386, buf387, buf389, buf399, reinterpret_tensor(buf400, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf401, buf402, buf416, buf417, buf420, reinterpret_tensor(buf421, (15, 3, 1), (3, 1, 1), 0), buf423, buf425, buf426, buf427, buf429, buf430, buf431, buf432, buf433, buf438, buf439, buf440, buf441, buf442, buf443, buf445, buf446, buf447, buf448, buf449, buf450, buf452, buf453, buf454, buf456, buf466, reinterpret_tensor(buf467, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf468, buf469, buf483, buf484, buf487, reinterpret_tensor(buf488, (15, 3, 1), (3, 1, 1), 0), buf490, buf492, buf493, buf494, buf496, buf497, buf498, buf499, buf500, buf505, buf506, buf507, buf508, buf509, buf510, buf512, buf513, buf514, buf515, buf516, buf517, buf519, buf520, buf521, buf523, buf533, reinterpret_tensor(buf534, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf535, buf536, buf550, buf551, buf554, reinterpret_tensor(buf555, (15, 3, 1), (3, 1, 1), 0), buf557, buf559, buf560, buf561, buf563, buf564, buf565, buf566, buf567, buf572, buf573, buf574, buf575, buf576, buf577, buf579, buf580, buf581, buf582, buf583, buf584, buf586, buf587, buf588, buf590, buf600, reinterpret_tensor(buf601, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf602, buf603, buf619, buf620, buf623, reinterpret_tensor(buf624, (15, 3, 1), (3, 1, 1), 0), buf626, buf628, buf629, buf630, buf632, buf633, buf634, buf635, buf636, buf641, buf642, buf643, buf644, buf645, buf646, buf648, buf649, buf650, buf651, buf652, buf653, buf655, buf656, buf657, buf660, buf670, reinterpret_tensor(buf671, (1, 14, 1, 1), (14, 1, 1, 1), 0), buf672, buf673, reinterpret_tensor(buf674, (14, 3, 3), (9, 1, 3), 0), buf679, reinterpret_tensor(buf604, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf617, (14, 3, 3), (9, 1, 3), 9), primals_5, buf680, reinterpret_tensor(buf537, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf548, (14, 3, 3), (9, 1, 3), 9), buf681, reinterpret_tensor(buf470, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf481, (14, 3, 3), (9, 1, 3), 9), buf682, reinterpret_tensor(buf403, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf414, (14, 3, 3), (9, 1, 3), 9), buf683, reinterpret_tensor(buf336, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf347, (14, 3, 3), (9, 1, 3), 9), buf684, reinterpret_tensor(buf269, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf280, (14, 3, 3), (9, 1, 3), 9), buf685, reinterpret_tensor(buf202, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf213, (14, 3, 3), (9, 1, 3), 9), buf686, reinterpret_tensor(buf135, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf146, (14, 3, 3), (9, 1, 3), 9), buf687, reinterpret_tensor(buf66, (14, 3, 3), (9, 1, 3), 0), reinterpret_tensor(buf78, (14, 3, 3), (9, 1, 3), 9), )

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
    primals_8 = 48
    primals_9 = rand_strided((1, 15, 3), (48, 3, 1), device='cuda:0', dtype=torch.float64)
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
