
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
