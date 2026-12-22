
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
