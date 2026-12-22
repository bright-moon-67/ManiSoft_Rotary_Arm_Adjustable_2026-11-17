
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
