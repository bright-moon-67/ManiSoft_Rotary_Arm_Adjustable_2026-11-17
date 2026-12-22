
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'in_ptr15': '*fp32', 'in_ptr16': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8', 'mutated_arg_names': ['in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 50, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 532}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_8(in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (1))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp10 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr1 + (2))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp17 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr3 + (x0), xmask)
    tmp27 = tl.load(in_ptr4 + (3*x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr4 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr5 + (3*x0), xmask, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr5 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr5 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr6 + (3*x0), xmask, eviction_policy='evict_last')
    tmp53 = tl.load(in_ptr6 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr6 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp59 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp63 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp86 = tl.load(in_ptr9 + (3*x0), xmask, eviction_policy='evict_last')
    tmp88 = tl.load(in_ptr10 + (3*x0), xmask, eviction_policy='evict_last')
    tmp91 = tl.load(in_ptr9 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp93 = tl.load(in_ptr10 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp97 = tl.load(in_ptr9 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr10 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp104 = tl.load(in_ptr11 + (3*x0), xmask, eviction_policy='evict_last')
    tmp105 = tl.load(in_ptr12 + (0))
    tmp106 = tl.broadcast_to(tmp105, [XBLOCK])
    tmp108 = tl.load(in_ptr13 + (3*x0), xmask, eviction_policy='evict_last')
    tmp110 = tl.load(in_ptr11 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp111 = tl.load(in_ptr12 + (1))
    tmp112 = tl.broadcast_to(tmp111, [XBLOCK])
    tmp114 = tl.load(in_ptr13 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp117 = tl.load(in_ptr11 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp118 = tl.load(in_ptr12 + (2))
    tmp119 = tl.broadcast_to(tmp118, [XBLOCK])
    tmp121 = tl.load(in_ptr13 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp124 = tl.load(in_ptr14 + (3*x0), xmask, eviction_policy='evict_last')
    tmp126 = tl.load(in_ptr15 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp127 = tl.load(in_ptr15 + (3*x0), xmask, eviction_policy='evict_last')
    tmp132 = tl.load(in_ptr14 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp134 = tl.load(in_ptr15 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp135 = tl.load(in_ptr15 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp141 = tl.load(in_ptr14 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp143 = tl.load(in_ptr15 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp144 = tl.load(in_ptr15 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp151 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp152 = tl.load(in_ptr16 + (x0), xmask)
    tmp3 = (tmp0 / tmp2)
    tmp5 = tmp3 * tmp4
    tmp9 = (tmp6 / tmp8)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp5 + tmp11
    tmp16 = (tmp13 / tmp15)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp12 + tmp18
    tmp21 = tl.full([1], 50.76142131979695, tl.float32)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp3 * tmp22
    tmp24 = tl.full([1], 8e-05, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = -tmp25
    tmp28 = tmp26 * tmp27
    tmp29 = tmp9 * tmp22
    tmp30 = tmp29 * tmp24
    tmp31 = -tmp30
    tmp33 = tmp31 * tmp32
    tmp34 = tmp28 + tmp33
    tmp35 = tmp16 * tmp22
    tmp36 = tmp35 * tmp24
    tmp37 = -tmp36
    tmp39 = tmp37 * tmp38
    tmp40 = tmp34 + tmp39
    tmp41 = (tmp25 / tmp22)
    tmp43 = tmp41 * tmp42
    tmp44 = (tmp30 / tmp22)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp43 + tmp46
    tmp48 = (tmp36 / tmp22)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp47 + tmp50
    tmp54 = tmp52 + tmp53
    tmp56 = tmp54 + tmp55
    tmp57 = tmp56 + tmp19
    tmp58 = tmp57 + tmp40
    tmp60 = -tmp59
    tmp61 = (tmp42 / tmp22)
    tmp62 = tmp60 * tmp61
    tmp64 = -tmp63
    tmp65 = (tmp45 / tmp22)
    tmp66 = tmp64 * tmp65
    tmp67 = tmp62 + tmp66
    tmp69 = -tmp68
    tmp70 = (tmp49 / tmp22)
    tmp71 = tmp69 * tmp70
    tmp72 = tmp67 + tmp71
    tmp73 = tmp58 + tmp72
    tmp74 = x0
    tmp75 = tl.full([1], 14, tl.int64)
    tmp76 = tmp74 < tmp75
    tmp77 = tl.load(in_ptr8 + (x0), tmp76 & xmask, other=0.0)
    tmp78 = tl.full([1], 0.0, tl.float32)
    tmp79 = tl.where(tmp76, tmp77, tmp78)
    tmp80 = tmp73 + tmp79
    tmp81 = tl.full([1], 1, tl.int64)
    tmp82 = tmp74 >= tmp81
    tmp83 = tl.load(in_ptr8 + ((-1) + x0), tmp82 & xmask, other=0.0)
    tmp84 = tl.where(tmp82, tmp83, tmp78)
    tmp85 = tmp80 + tmp84
    tmp87 = -tmp86
    tmp89 = (tmp88 / tmp22)
    tmp90 = tmp87 * tmp89
    tmp92 = -tmp91
    tmp94 = (tmp93 / tmp22)
    tmp95 = tmp92 * tmp94
    tmp96 = tmp90 + tmp95
    tmp98 = -tmp97
    tmp100 = (tmp99 / tmp22)
    tmp101 = tmp98 * tmp100
    tmp102 = tmp96 + tmp101
    tmp103 = tmp85 + tmp102
    tmp107 = tmp104 * tmp106
    tmp109 = tmp107 * tmp108
    tmp113 = tmp110 * tmp112
    tmp115 = tmp113 * tmp114
    tmp116 = tmp109 + tmp115
    tmp120 = tmp117 * tmp119
    tmp122 = tmp120 * tmp121
    tmp123 = tmp116 + tmp122
    tmp125 = -tmp124
    tmp128 = tmp126 - tmp127
    tmp129 = (tmp128 / tmp20)
    tmp130 = (tmp129 / tmp20)
    tmp131 = tmp125 * tmp130
    tmp133 = -tmp132
    tmp136 = tmp134 - tmp135
    tmp137 = (tmp136 / tmp20)
    tmp138 = (tmp137 / tmp20)
    tmp139 = tmp133 * tmp138
    tmp140 = tmp131 + tmp139
    tmp142 = -tmp141
    tmp145 = tmp143 - tmp144
    tmp146 = (tmp145 / tmp20)
    tmp147 = (tmp146 / tmp20)
    tmp148 = tmp142 * tmp147
    tmp149 = tmp140 + tmp148
    tmp150 = -tmp51
    tmp153 = (tmp151 / tmp152)
    tmp154 = tmp150 * tmp153
    tmp155 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp156 = tmp154 * tmp155
    tmp157 = tmp156 + tmp149
    tmp158 = tmp103 + tmp123
    tmp159 = tmp158 * tmp21
    tmp160 = tmp157 + tmp159
    tl.store(out_ptr1 + (x0), tmp51, xmask)
    tl.store(in_out_ptr1 + (x0), tmp160, xmask)
