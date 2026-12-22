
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
