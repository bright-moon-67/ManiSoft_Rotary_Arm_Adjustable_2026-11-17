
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
