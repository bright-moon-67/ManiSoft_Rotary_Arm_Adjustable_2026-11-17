
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'in_ptr15': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_45', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 42, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1304}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_45(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp3 = tl.load(in_ptr1 + (x0), xmask)
    tmp5 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (3*x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr4 + (x0), xmask)
    tmp13 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr3 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr3 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr6 + (3*x0), xmask, eviction_policy='evict_last')
    tmp40 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr6 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr6 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp56 = tl.load(in_ptr8 + (3*x0), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr9 + (3*x0), xmask, eviction_policy='evict_last')
    tmp59 = tl.load(in_ptr10 + (0))
    tmp60 = tl.broadcast_to(tmp59, [XBLOCK])
    tmp62 = tl.load(in_ptr11 + (3*x0), xmask, eviction_policy='evict_last')
    tmp64 = tl.load(in_ptr8 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr9 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp67 = tl.load(in_ptr10 + (1))
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK])
    tmp70 = tl.load(in_ptr11 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp73 = tl.load(in_ptr8 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp74 = tl.load(in_ptr9 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp76 = tl.load(in_ptr10 + (2))
    tmp77 = tl.broadcast_to(tmp76, [XBLOCK])
    tmp79 = tl.load(in_ptr11 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr12 + (3*x0), xmask, eviction_policy='evict_last')
    tmp84 = tl.load(in_ptr13 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr13 + (3*x0), xmask, eviction_policy='evict_last')
    tmp90 = tl.load(in_ptr12 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp92 = tl.load(in_ptr13 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp93 = tl.load(in_ptr13 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr12 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp101 = tl.load(in_ptr13 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp102 = tl.load(in_ptr13 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp108 = tl.load(in_ptr14 + (x0), xmask)
    tmp110 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp111 = tl.load(in_ptr15 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = -tmp5
    tmp9 = tl.full([1], 50.76142131979695, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = (tmp7 / tmp10)
    tmp12 = tmp6 * tmp11
    tmp14 = -tmp13
    tmp16 = (tmp15 / tmp10)
    tmp17 = tmp14 * tmp16
    tmp18 = tmp12 + tmp17
    tmp20 = -tmp19
    tmp22 = (tmp21 / tmp10)
    tmp23 = tmp20 * tmp22
    tmp24 = tmp18 + tmp23
    tmp25 = tmp4 + tmp24
    tmp26 = x0
    tmp27 = tl.full([1], 14, tl.int64)
    tmp28 = tmp26 < tmp27
    tmp29 = tl.load(in_ptr5 + (x0), tmp28 & xmask, other=0.0)
    tmp30 = tl.full([1], 0.0, tl.float64)
    tmp31 = tl.where(tmp28, tmp29, tmp30)
    tmp32 = tmp25 + tmp31
    tmp33 = tl.full([1], 1, tl.int64)
    tmp34 = tmp26 >= tmp33
    tmp35 = tl.load(in_ptr5 + ((-1) + x0), tmp34 & xmask, other=0.0)
    tmp36 = tl.where(tmp34, tmp35, tmp30)
    tmp37 = tmp32 + tmp36
    tmp39 = -tmp38
    tmp41 = (tmp40 / tmp10)
    tmp42 = tmp39 * tmp41
    tmp44 = -tmp43
    tmp46 = (tmp45 / tmp10)
    tmp47 = tmp44 * tmp46
    tmp48 = tmp42 + tmp47
    tmp50 = -tmp49
    tmp52 = (tmp51 / tmp10)
    tmp53 = tmp50 * tmp52
    tmp54 = tmp48 + tmp53
    tmp55 = tmp37 + tmp54
    tmp58 = tmp56 + tmp57
    tmp61 = tmp58 * tmp60
    tmp63 = tmp61 * tmp62
    tmp66 = tmp64 + tmp65
    tmp69 = tmp66 * tmp68
    tmp71 = tmp69 * tmp70
    tmp72 = tmp63 + tmp71
    tmp75 = tmp73 + tmp74
    tmp78 = tmp75 * tmp77
    tmp80 = tmp78 * tmp79
    tmp81 = tmp72 + tmp80
    tmp83 = -tmp82
    tmp86 = tmp84 - tmp85
    tmp87 = (tmp86 / tmp8)
    tmp88 = (tmp87 / tmp8)
    tmp89 = tmp83 * tmp88
    tmp91 = -tmp90
    tmp94 = tmp92 - tmp93
    tmp95 = (tmp94 / tmp8)
    tmp96 = (tmp95 / tmp8)
    tmp97 = tmp91 * tmp96
    tmp98 = tmp89 + tmp97
    tmp100 = -tmp99
    tmp103 = tmp101 - tmp102
    tmp104 = (tmp103 / tmp8)
    tmp105 = (tmp104 / tmp8)
    tmp106 = tmp100 * tmp105
    tmp107 = tmp98 + tmp106
    tmp109 = -tmp108
    tmp112 = (tmp110 / tmp111)
    tmp113 = tmp109 * tmp112
    tmp114 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp115 = tmp113 * tmp114
    tmp116 = tmp115 + tmp107
    tmp117 = tmp55 + tmp81
    tmp118 = tmp117 * tmp9
    tmp119 = tmp116 + tmp118
    tl.store(in_out_ptr1 + (x0), tmp119, xmask)
