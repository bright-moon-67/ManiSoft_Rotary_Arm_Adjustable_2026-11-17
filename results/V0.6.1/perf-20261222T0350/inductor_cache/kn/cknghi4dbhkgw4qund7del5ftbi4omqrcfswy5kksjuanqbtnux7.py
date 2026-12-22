
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_linalg_cross_mul_neg_pow_select_backward_slice_slice_backward_squeeze_view_55', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 23, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 5280}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_linalg_cross_mul_neg_pow_select_backward_slice_slice_backward_squeeze_view_55(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp1 = tl.load(in_ptr1 + (((1 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp11 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (((2 + x0) % 3)), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr3 + (x2), xmask)
    tmp20 = tl.load(in_ptr4 + (x2), xmask)
    tmp22 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1], 8e-05, tl.float64)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp10 = tmp8 * tmp9
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp13 * tmp3
    tmp15 = tmp14 * tmp5
    tmp16 = tmp15 * tmp7
    tmp18 = tmp16 * tmp17
    tmp19 = tmp10 - tmp18
    tmp21 = tmp19 + tmp20
    tmp23 = tmp21 * tmp22
    tmp24 = x1
    tmp25 = tl.full([1], 1, tl.int64)
    tmp26 = tmp24 >= tmp25
    tmp27 = x0
    tmp28 = tl.full([1], 1, tl.int64)
    tmp29 = tmp27 >= tmp28
    tmp30 = tmp29 & tmp26
    tmp31 = tl.load(in_ptr6 + ((-4) + x2), tmp30 & xmask, other=0.0)
    tmp32 = tl.load(in_ptr7 + (x1), tmp30 & xmask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.full([1], 50.76142131979695, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = tl.load(in_ptr7 + ((-1) + x1), tmp30 & xmask, eviction_policy='evict_last', other=0.0)
    tmp36 = tmp35 * tmp33
    tmp37 = tmp34 + tmp36
    tmp38 = tl.full([1], 0.5, tl.float64)
    tmp39 = tmp37 * tmp38
    tmp40 = tmp39 * tmp39
    tmp41 = tmp40 * tmp39
    tmp42 = (tmp31 / tmp41)
    tmp43 = tl.load(in_ptr8 + ((-4) + x2), tmp30 & xmask, other=0.0)
    tmp44 = tmp42 * tmp43
    tmp45 = -tmp44
    tmp46 = tmp45 * tmp38
    tmp47 = tl.full(tmp46.shape, 0.0, tmp46.dtype)
    tmp48 = tl.where(tmp30, tmp46, tmp47)
    tmp49 = tl.full([1], 0.0, tl.float64)
    tmp50 = tl.where(tmp29, tmp48, tmp49)
    tmp51 = tl.full(tmp50.shape, 0.0, tmp50.dtype)
    tmp52 = tl.where(tmp26, tmp50, tmp51)
    tmp53 = tl.full([1], 0.0, tl.float64)
    tmp54 = tl.where(tmp26, tmp52, tmp53)
    tmp55 = tl.full([1], 14, tl.int64)
    tmp56 = tmp24 < tmp55
    tmp57 = x0
    tmp58 = tl.full([1], 1, tl.int64)
    tmp59 = tmp57 >= tmp58
    tmp60 = tmp59 & tmp56
    tmp61 = tl.load(in_ptr6 + ((-1) + x2), tmp60 & xmask, other=0.0)
    tmp62 = tl.load(in_ptr7 + (1 + x1), tmp60 & xmask, eviction_policy='evict_last', other=0.0)
    tmp63 = tl.full([1], 50.76142131979695, tl.float64)
    tmp64 = tmp62 * tmp63
    tmp65 = tl.load(in_ptr7 + (x1), tmp60 & xmask, eviction_policy='evict_last', other=0.0)
    tmp66 = tmp65 * tmp63
    tmp67 = tmp64 + tmp66
    tmp68 = tl.full([1], 0.5, tl.float64)
    tmp69 = tmp67 * tmp68
    tmp70 = tmp69 * tmp69
    tmp71 = tmp70 * tmp69
    tmp72 = (tmp61 / tmp71)
    tmp73 = tl.load(in_ptr8 + ((-1) + x2), tmp60 & xmask, other=0.0)
    tmp74 = tmp72 * tmp73
    tmp75 = -tmp74
    tmp76 = tmp75 * tmp68
    tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
    tmp78 = tl.where(tmp60, tmp76, tmp77)
    tmp79 = tl.full([1], 0.0, tl.float64)
    tmp80 = tl.where(tmp59, tmp78, tmp79)
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp56, tmp80, tmp81)
    tmp83 = tl.where(tmp56, tmp82, tmp53)
    tmp84 = tmp54 + tmp83
    tmp85 = tl.load(in_ptr9 + ((-4) + x2), tmp30 & xmask, other=0.0)
    tmp86 = tl.load(in_ptr2 + (x1), tmp30 & xmask, eviction_policy='evict_last', other=0.0)
    tmp87 = tl.load(in_ptr2 + ((-1) + x1), tmp30 & xmask, eviction_policy='evict_last', other=0.0)
    tmp88 = tmp86 + tmp87
    tmp89 = tmp88 * tmp38
    tmp90 = tmp89 * tmp89
    tmp91 = tmp90 * tmp89
    tmp92 = (tmp85 / tmp91)
    tmp93 = tmp92 * tmp43
    tmp94 = -tmp93
    tmp95 = tmp94 * tmp38
    tmp96 = tl.full(tmp95.shape, 0.0, tmp95.dtype)
    tmp97 = tl.where(tmp30, tmp95, tmp96)
    tmp98 = tl.where(tmp29, tmp97, tmp49)
    tmp99 = tl.full(tmp98.shape, 0.0, tmp98.dtype)
    tmp100 = tl.where(tmp26, tmp98, tmp99)
    tmp101 = tl.where(tmp26, tmp100, tmp53)
    tmp102 = tl.load(in_ptr9 + ((-1) + x2), tmp60 & xmask, other=0.0)
    tmp103 = tl.load(in_ptr2 + (1 + x1), tmp60 & xmask, eviction_policy='evict_last', other=0.0)
    tmp104 = tl.load(in_ptr2 + (x1), tmp60 & xmask, eviction_policy='evict_last', other=0.0)
    tmp105 = tmp103 + tmp104
    tmp106 = tmp105 * tmp68
    tmp107 = tmp106 * tmp106
    tmp108 = tmp107 * tmp106
    tmp109 = (tmp102 / tmp108)
    tmp110 = tmp109 * tmp73
    tmp111 = -tmp110
    tmp112 = tmp111 * tmp68
    tmp113 = tl.full(tmp112.shape, 0.0, tmp112.dtype)
    tmp114 = tl.where(tmp60, tmp112, tmp113)
    tmp115 = tl.where(tmp59, tmp114, tmp79)
    tmp116 = tl.full(tmp115.shape, 0.0, tmp115.dtype)
    tmp117 = tl.where(tmp56, tmp115, tmp116)
    tmp118 = tl.where(tmp56, tmp117, tmp53)
    tmp119 = tmp101 + tmp118
    tl.store(in_out_ptr0 + (x2), tmp23, xmask)
    tl.store(out_ptr0 + (x2), tmp84, xmask)
    tl.store(out_ptr1 + (x2), tmp119, xmask)
