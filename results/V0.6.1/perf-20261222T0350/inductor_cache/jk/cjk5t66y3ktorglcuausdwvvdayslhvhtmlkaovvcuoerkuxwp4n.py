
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_gt_lt_mul_neg_pow_slice_sqrt_sub_sum_where_34', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1176}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_bitwise_and_clamp_min_div_gt_lt_mul_neg_pow_slice_sqrt_sub_sum_where_34(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (3*x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr2 + (x2), xmask)
    tmp36 = tl.load(in_ptr3 + (x2), xmask)
    tmp39 = tl.load(in_ptr4 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp1 * tmp1
    tmp4 = tmp3 * tmp3
    tmp5 = tmp2 + tmp4
    tmp7 = tmp6 * tmp6
    tmp8 = tmp5 + tmp7
    tmp9 = tl.full([1], 1e-06, tl.float32)
    tmp10 = tmp8 < tmp9
    tmp12 = tl.full([1], 0.0, tl.float32)
    tmp13 = tmp11 > tmp12
    tmp14 = tmp10 & tmp13
    tmp15 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp16 = tmp8 * tmp15
    tmp17 = tl.full([1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp8 * tmp8
    tmp20 = tl.full([1], 3.0, tl.float32)
    tmp21 = tmp19 * tmp20
    tmp22 = tl.full([1], 0.025, tl.float32)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp18 + tmp23
    tmp25 = tl.full([1], 1.1754943508222875e-38, tl.float32)
    tmp26 = triton_helpers.maximum(tmp8, tmp25)
    tmp27 = tl.sqrt_rn(tmp26)
    tmp28 = libdevice.atan2(tmp27, tmp11)
    tmp29 = (tmp28 / tmp27)
    tmp30 = tl.where(tmp14, tmp24, tmp29)
    tmp31 = tmp0 * tmp30
    tmp33 = -tmp31
    tmp34 = tl.full([1], 50.76142131979695, tl.float32)
    tmp35 = tmp33 * tmp34
    tmp37 = tmp35 - tmp36
    tmp38 = tmp32 * tmp37
    tmp40 = tmp39 * tmp34
    tmp42 = tmp41 * tmp34
    tmp43 = tmp40 + tmp42
    tmp44 = tl.full([1], 0.5, tl.float32)
    tmp45 = tmp43 * tmp44
    tmp46 = tmp45 * tmp45
    tmp47 = tmp46 * tmp45
    tmp48 = (tmp38 / tmp47)
    tl.store(out_ptr0 + (x2), tmp31, xmask)
    tl.store(out_ptr1 + (x2), tmp48, xmask)
