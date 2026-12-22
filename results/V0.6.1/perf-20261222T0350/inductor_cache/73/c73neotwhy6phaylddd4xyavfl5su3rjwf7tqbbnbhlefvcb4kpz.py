
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 22, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2808}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_pow_scalar_tensor_select_backward_slice_slice_backward_squeeze_sub_view_41(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp6 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (3 + x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp7 = (tmp5 / tmp6)
    tmp8 = tmp4 + tmp7
    tmp10 = tl.full([1], 0.0, tl.float32)
    tmp11 = tmp6 == tmp10
    tmp14 = tmp12 - tmp13
    tmp15 = (tmp14 / tmp6)
    tmp16 = tl.where(tmp11, tmp10, tmp15)
    tmp17 = tmp9 * tmp16
    tmp18 = tmp8 + tmp17
    tmp19 = x1
    tmp20 = tl.full([1], 1, tl.int64)
    tmp21 = tmp19 >= tmp20
    tmp22 = x0
    tmp23 = tl.full([1], 1, tl.int64)
    tmp24 = tmp22 >= tmp23
    tmp25 = tmp24 & tmp21
    tmp26 = tl.load(in_ptr6 + ((-4) + x2), tmp25 & xmask, other=0.0)
    tmp27 = tl.load(in_ptr7 + (x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.full([1], 50.76142131979695, tl.float32)
    tmp29 = tmp27 * tmp28
    tmp30 = tl.load(in_ptr7 + ((-1) + x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp30 * tmp28
    tmp32 = tmp29 + tmp31
    tmp33 = tl.full([1], 0.5, tl.float32)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 * tmp34
    tmp36 = tmp35 * tmp34
    tmp37 = (tmp26 / tmp36)
    tmp38 = tl.load(in_ptr8 + ((-4) + x2), tmp25 & xmask, other=0.0)
    tmp39 = tmp37 * tmp38
    tmp40 = -tmp39
    tmp41 = tmp40 * tmp33
    tmp42 = tl.full(tmp41.shape, 0.0, tmp41.dtype)
    tmp43 = tl.where(tmp25, tmp41, tmp42)
    tmp44 = tl.full([1], 0.0, tl.float32)
    tmp45 = tl.where(tmp24, tmp43, tmp44)
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp21, tmp45, tmp46)
    tmp48 = tl.where(tmp21, tmp47, tmp10)
    tmp49 = tl.full([1], 14, tl.int64)
    tmp50 = tmp19 < tmp49
    tmp51 = x0
    tmp52 = tl.full([1], 1, tl.int64)
    tmp53 = tmp51 >= tmp52
    tmp54 = tmp53 & tmp50
    tmp55 = tl.load(in_ptr6 + ((-1) + x2), tmp54 & xmask, other=0.0)
    tmp56 = tl.load(in_ptr7 + (1 + x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp57 = tl.full([1], 50.76142131979695, tl.float32)
    tmp58 = tmp56 * tmp57
    tmp59 = tl.load(in_ptr7 + (x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp60 = tmp59 * tmp57
    tmp61 = tmp58 + tmp60
    tmp62 = tl.full([1], 0.5, tl.float32)
    tmp63 = tmp61 * tmp62
    tmp64 = tmp63 * tmp63
    tmp65 = tmp64 * tmp63
    tmp66 = (tmp55 / tmp65)
    tmp67 = tl.load(in_ptr8 + ((-1) + x2), tmp54 & xmask, other=0.0)
    tmp68 = tmp66 * tmp67
    tmp69 = -tmp68
    tmp70 = tmp69 * tmp62
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp54, tmp70, tmp71)
    tmp73 = tl.full([1], 0.0, tl.float32)
    tmp74 = tl.where(tmp53, tmp72, tmp73)
    tmp75 = tl.full(tmp74.shape, 0.0, tmp74.dtype)
    tmp76 = tl.where(tmp50, tmp74, tmp75)
    tmp77 = tl.where(tmp50, tmp76, tmp10)
    tmp78 = tmp48 + tmp77
    tmp79 = tl.load(in_ptr9 + ((-4) + x2), tmp25 & xmask, other=0.0)
    tmp80 = tl.load(in_ptr3 + (x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp81 = tmp80 * tmp28
    tmp82 = tl.load(in_ptr3 + ((-1) + x1), tmp25 & xmask, eviction_policy='evict_last', other=0.0)
    tmp83 = tmp82 * tmp28
    tmp84 = tmp81 + tmp83
    tmp85 = tmp84 * tmp33
    tmp86 = tmp85 * tmp85
    tmp87 = tmp86 * tmp85
    tmp88 = (tmp79 / tmp87)
    tmp89 = tmp88 * tmp38
    tmp90 = -tmp89
    tmp91 = tmp90 * tmp33
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp25, tmp91, tmp92)
    tmp94 = tl.where(tmp24, tmp93, tmp44)
    tmp95 = tl.full(tmp94.shape, 0.0, tmp94.dtype)
    tmp96 = tl.where(tmp21, tmp94, tmp95)
    tmp97 = tl.where(tmp21, tmp96, tmp10)
    tmp98 = tl.load(in_ptr9 + ((-1) + x2), tmp54 & xmask, other=0.0)
    tmp99 = tl.load(in_ptr3 + (1 + x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp100 = tmp99 * tmp57
    tmp101 = tl.load(in_ptr3 + (x1), tmp54 & xmask, eviction_policy='evict_last', other=0.0)
    tmp102 = tmp101 * tmp57
    tmp103 = tmp100 + tmp102
    tmp104 = tmp103 * tmp62
    tmp105 = tmp104 * tmp104
    tmp106 = tmp105 * tmp104
    tmp107 = (tmp98 / tmp106)
    tmp108 = tmp107 * tmp67
    tmp109 = -tmp108
    tmp110 = tmp109 * tmp62
    tmp111 = tl.full(tmp110.shape, 0.0, tmp110.dtype)
    tmp112 = tl.where(tmp54, tmp110, tmp111)
    tmp113 = tl.where(tmp53, tmp112, tmp73)
    tmp114 = tl.full(tmp113.shape, 0.0, tmp113.dtype)
    tmp115 = tl.where(tmp50, tmp113, tmp114)
    tmp116 = tl.where(tmp50, tmp115, tmp10)
    tmp117 = tmp97 + tmp116
    tl.store(in_out_ptr0 + (x2), tmp18, xmask)
    tl.store(out_ptr0 + (x2), tmp78, xmask)
    tl.store(out_ptr1 + (x2), tmp117, xmask)
