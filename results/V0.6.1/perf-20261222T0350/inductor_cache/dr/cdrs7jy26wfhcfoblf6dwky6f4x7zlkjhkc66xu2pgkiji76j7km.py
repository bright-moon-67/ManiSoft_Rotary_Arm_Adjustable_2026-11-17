
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_40', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 41, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 592}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_slice_slice_backward_squeeze_sub_sum_view_40(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp7 = tl.load(in_ptr1 + (x0), xmask)
    tmp9 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr3 + (3*x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask)
    tmp17 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr3 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr3 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr6 + (3*x0), xmask, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr6 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp53 = tl.load(in_ptr6 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp60 = tl.load(in_ptr8 + (3*x0), xmask, eviction_policy='evict_last')
    tmp61 = tl.load(in_ptr9 + (0))
    tmp62 = tl.broadcast_to(tmp61, [XBLOCK])
    tmp64 = tl.load(in_ptr10 + (3*x0), xmask, eviction_policy='evict_last')
    tmp66 = tl.load(in_ptr8 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp67 = tl.load(in_ptr9 + (1))
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK])
    tmp70 = tl.load(in_ptr10 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp73 = tl.load(in_ptr8 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp74 = tl.load(in_ptr9 + (2))
    tmp75 = tl.broadcast_to(tmp74, [XBLOCK])
    tmp77 = tl.load(in_ptr10 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp80 = tl.load(in_ptr11 + (3*x0), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr12 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp83 = tl.load(in_ptr12 + (3*x0), xmask, eviction_policy='evict_last')
    tmp88 = tl.load(in_ptr11 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp90 = tl.load(in_ptr12 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp91 = tl.load(in_ptr12 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp97 = tl.load(in_ptr11 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr12 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp100 = tl.load(in_ptr12 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp106 = tl.load(in_ptr13 + (x0), xmask)
    tmp108 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp109 = tl.load(in_ptr14 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 + tmp7
    tmp10 = -tmp9
    tmp13 = tl.full([1], 50.76142131979695, tl.float32)
    tmp14 = tmp12 * tmp13
    tmp15 = (tmp11 / tmp14)
    tmp16 = tmp10 * tmp15
    tmp18 = -tmp17
    tmp20 = (tmp19 / tmp14)
    tmp21 = tmp18 * tmp20
    tmp22 = tmp16 + tmp21
    tmp24 = -tmp23
    tmp26 = (tmp25 / tmp14)
    tmp27 = tmp24 * tmp26
    tmp28 = tmp22 + tmp27
    tmp29 = tmp8 + tmp28
    tmp30 = x0
    tmp31 = tl.full([1], 14, tl.int64)
    tmp32 = tmp30 < tmp31
    tmp33 = tl.load(in_ptr5 + (x0), tmp32 & xmask, other=0.0)
    tmp34 = tl.full([1], 0.0, tl.float32)
    tmp35 = tl.where(tmp32, tmp33, tmp34)
    tmp36 = tmp29 + tmp35
    tmp37 = tl.full([1], 1, tl.int64)
    tmp38 = tmp30 >= tmp37
    tmp39 = tl.load(in_ptr5 + ((-1) + x0), tmp38 & xmask, other=0.0)
    tmp40 = tl.where(tmp38, tmp39, tmp34)
    tmp41 = tmp36 + tmp40
    tmp43 = -tmp42
    tmp45 = (tmp44 / tmp14)
    tmp46 = tmp43 * tmp45
    tmp48 = -tmp47
    tmp50 = (tmp49 / tmp14)
    tmp51 = tmp48 * tmp50
    tmp52 = tmp46 + tmp51
    tmp54 = -tmp53
    tmp56 = (tmp55 / tmp14)
    tmp57 = tmp54 * tmp56
    tmp58 = tmp52 + tmp57
    tmp59 = tmp41 + tmp58
    tmp63 = tmp60 * tmp62
    tmp65 = tmp63 * tmp64
    tmp69 = tmp66 * tmp68
    tmp71 = tmp69 * tmp70
    tmp72 = tmp65 + tmp71
    tmp76 = tmp73 * tmp75
    tmp78 = tmp76 * tmp77
    tmp79 = tmp72 + tmp78
    tmp81 = -tmp80
    tmp84 = tmp82 - tmp83
    tmp85 = (tmp84 / tmp12)
    tmp86 = (tmp85 / tmp12)
    tmp87 = tmp81 * tmp86
    tmp89 = -tmp88
    tmp92 = tmp90 - tmp91
    tmp93 = (tmp92 / tmp12)
    tmp94 = (tmp93 / tmp12)
    tmp95 = tmp89 * tmp94
    tmp96 = tmp87 + tmp95
    tmp98 = -tmp97
    tmp101 = tmp99 - tmp100
    tmp102 = (tmp101 / tmp12)
    tmp103 = (tmp102 / tmp12)
    tmp104 = tmp98 * tmp103
    tmp105 = tmp96 + tmp104
    tmp107 = -tmp106
    tmp110 = (tmp108 / tmp109)
    tmp111 = tmp107 * tmp110
    tmp112 = tl.full([1], 0.019700000000000002, tl.float32)
    tmp113 = tmp111 * tmp112
    tmp114 = tmp113 + tmp105
    tmp115 = tmp59 + tmp79
    tmp116 = tmp115 * tmp13
    tmp117 = tmp114 + tmp116
    tl.store(in_out_ptr1 + (x0), tmp117, xmask)
