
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
