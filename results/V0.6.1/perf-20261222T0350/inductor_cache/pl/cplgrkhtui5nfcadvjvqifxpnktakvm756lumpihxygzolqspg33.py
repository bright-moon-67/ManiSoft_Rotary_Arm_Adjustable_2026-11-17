
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_42', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 23, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 6816}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_42(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp53 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp93 = tl.load(in_ptr5 + (0))
    tmp94 = tl.broadcast_to(tmp93, [XBLOCK])
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = x1
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp9 & tmp6
    tmp11 = x1
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 >= tmp12
    tmp14 = tmp13 & tmp10
    tmp15 = tl.load(in_out_ptr0 + (x2), tmp14 & xmask, other=0.0)
    tmp16 = tl.full([1], 0.0, tl.float64)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp10, tmp17, tmp18)
    tmp20 = tl.full([1], 0.0, tl.float64)
    tmp21 = tl.where(tmp9, tmp19, tmp20)
    tmp22 = tl.full([1], 15, tl.int64)
    tmp23 = tmp7 < tmp22
    tmp24 = tmp23 & tmp6
    tmp25 = tl.load(in_ptr0 + (x2), tmp24 & xmask, other=0.0)
    tmp26 = -tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp24, tmp26, tmp27)
    tmp29 = tl.where(tmp23, tmp28, tmp20)
    tmp30 = tmp21 + tmp29
    tmp31 = tl.load(in_ptr0 + ((-3) + x2), tmp10 & xmask, other=0.0)
    tmp32 = tl.where(tmp9, tmp31, tmp20)
    tmp33 = tmp30 + tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp6, tmp33, tmp34)
    tmp36 = tl.full([1], 0.0, tl.float64)
    tmp37 = tl.where(tmp5, tmp35, tmp36)
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp2, tmp37, tmp38)
    tmp40 = tl.full([1], 0.0, tl.float64)
    tmp41 = tl.where(tmp2, tmp39, tmp40)
    tmp42 = tl.full([1], 15, tl.int64)
    tmp43 = tmp0 < tmp42
    tmp44 = tl.load(in_ptr1 + (x2), tmp43 & xmask, other=0.0)
    tmp45 = -tmp44
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp43, tmp45, tmp46)
    tmp48 = tl.where(tmp43, tmp47, tmp40)
    tmp49 = tmp41 + tmp48
    tmp50 = tl.load(in_ptr1 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp51 = tl.where(tmp2, tmp50, tmp40)
    tmp52 = tmp49 + tmp51
    tmp54 = tl.load(in_ptr2 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp55 = tl.load(in_ptr3 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp56 = (tmp54 / tmp55)
    tmp57 = tl.load(in_ptr4 + (3 + x2), tmp43 & xmask, other=0.0)
    tmp58 = tl.load(in_ptr4 + (x2), tmp43 & xmask, other=0.0)
    tmp59 = tmp57 - tmp58
    tmp60 = tmp56 * tmp59
    tmp61 = -tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp43, tmp61, tmp62)
    tmp64 = tl.where(tmp43, tmp63, tmp40)
    tmp65 = tmp53 + tmp64
    tmp66 = tl.load(in_ptr2 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp67 = tl.load(in_ptr3 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp68 = (tmp66 / tmp67)
    tmp69 = tl.load(in_ptr4 + (x2), tmp2 & xmask, other=0.0)
    tmp70 = tl.load(in_ptr4 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp71 = tmp69 - tmp70
    tmp72 = tmp68 * tmp71
    tmp73 = tl.full(tmp72.shape, 0.0, tmp72.dtype)
    tmp74 = tl.where(tmp2, tmp72, tmp73)
    tmp75 = tl.where(tmp2, tmp74, tmp40)
    tmp76 = tmp65 + tmp75
    tmp77 = tl.full([1], 4e-05, tl.float64)
    tmp78 = tmp52 * tmp77
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp2, tmp78, tmp79)
    tmp81 = tl.where(tmp2, tmp80, tmp40)
    tmp82 = tmp76 + tmp81
    tmp83 = tl.where(tmp9, tmp52, tmp20)
    tmp84 = tl.full([1], 4e-05, tl.float64)
    tmp85 = tmp83 * tmp84
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp6, tmp85, tmp86)
    tmp88 = tl.where(tmp5, tmp87, tmp36)
    tmp89 = tmp82 + tmp88
    tmp90 = tl.full(tmp89.shape, 0.0, tmp89.dtype)
    tmp91 = tl.where(tmp2, tmp89, tmp90)
    tmp92 = tl.where(tmp2, tmp91, tmp40)
    tmp95 = tmp92 * tmp94
    tmp96 = tl.load(in_ptr6 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp97 = tl.load(in_ptr7 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp98 = (tmp96 / tmp97)
    tmp99 = tl.load(in_ptr8 + (3 + x2), tmp43 & xmask, other=0.0)
    tmp100 = tl.load(in_ptr8 + (x2), tmp43 & xmask, other=0.0)
    tmp101 = tmp99 - tmp100
    tmp102 = tmp98 * tmp101
    tmp103 = -tmp102
    tmp104 = tl.full(tmp103.shape, 0.0, tmp103.dtype)
    tmp105 = tl.where(tmp43, tmp103, tmp104)
    tmp106 = tl.where(tmp43, tmp105, tmp40)
    tmp107 = tmp95 + tmp106
    tmp108 = tl.load(in_ptr6 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp109 = tl.load(in_ptr7 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp110 = (tmp108 / tmp109)
    tmp111 = tl.load(in_ptr8 + (x2), tmp2 & xmask, other=0.0)
    tmp112 = tl.load(in_ptr8 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp113 = tmp111 - tmp112
    tmp114 = tmp110 * tmp113
    tmp115 = tl.full(tmp114.shape, 0.0, tmp114.dtype)
    tmp116 = tl.where(tmp2, tmp114, tmp115)
    tmp117 = tl.where(tmp2, tmp116, tmp40)
    tmp118 = tmp107 + tmp117
    tl.store(in_out_ptr0 + (x2), tmp52, xmask)
    tl.store(in_out_ptr1 + (x2), tmp82, xmask)
    tl.store(out_ptr0 + (x2), tmp118, xmask)
