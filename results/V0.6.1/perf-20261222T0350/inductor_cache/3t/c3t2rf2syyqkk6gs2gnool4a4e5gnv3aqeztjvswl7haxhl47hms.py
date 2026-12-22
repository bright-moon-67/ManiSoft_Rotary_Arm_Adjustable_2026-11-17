
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 4, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3048}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_eq_expand_ge_log_logical_and_mul_neg_pow_scalar_tensor_slice_slice_backward_squeeze_unsqueeze_where_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp26 = tl.load(in_ptr4 + (x2), xmask)
    tmp28 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp30 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr1 + ((-1) + x1), tmp7 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr2 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp10 = tl.full([1], 2.0, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp8 * tmp11
    tmp13 = tl.load(in_ptr3 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp14 = tmp12 + tmp13
    tmp15 = tl.full([1], -4e-05, tl.float32)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp7, tmp16, tmp17)
    tmp19 = tl.full([1], 0.0, tl.float32)
    tmp20 = tl.where(tmp6, tmp18, tmp19)
    tmp21 = tmp3 + tmp20
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp2, tmp21, tmp22)
    tmp24 = tl.full([1], 0.0, tl.float32)
    tmp25 = tl.where(tmp2, tmp23, tmp24)
    tmp27 = tmp25 * tmp26
    tmp29 = tmp25 * tmp28
    tmp31 = tmp30 == tmp24
    tmp33 = tl.full([1], 50.76142131979695, tl.float32)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 >= tmp24
    tmp36 = tmp31 & tmp35
    tmp37 = tl_math.log(tmp30)
    tmp38 = tmp26 * tmp37
    tmp39 = tl.where(tmp36, tmp24, tmp38)
    tmp40 = tmp29 * tmp39
    tmp41 = 1 + x1
    tmp42 = tl.full([1], 0, tl.int64)
    tmp43 = tmp41 >= tmp42
    tmp44 = 1 + x1
    tmp45 = tl.full([1], 1, tl.int64)
    tmp46 = tmp44 >= tmp45
    tmp47 = tmp46 & tmp43
    tmp48 = tl.load(in_ptr7 + (3 + x2), tmp47 & xmask, other=0.0)
    tmp49 = 1 + x1
    tmp50 = tl.full([1], 1, tl.int64)
    tmp51 = tmp49 >= tmp50
    tmp52 = tmp51 & tmp47
    tmp53 = tl.load(in_ptr8 + (3 + x2), tmp52 & xmask, other=0.0)
    tmp54 = tl.full([1], 4e-05, tl.float32)
    tmp55 = tmp53 * tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp52, tmp55, tmp56)
    tmp58 = tl.full([1], 0.0, tl.float32)
    tmp59 = tl.where(tmp51, tmp57, tmp58)
    tmp60 = tmp48 + tmp59
    tmp61 = tl.full(tmp60.shape, 0.0, tmp60.dtype)
    tmp62 = tl.where(tmp47, tmp60, tmp61)
    tmp63 = tl.full([1], 0.0, tl.float32)
    tmp64 = tl.where(tmp46, tmp62, tmp63)
    tmp65 = tl.load(in_ptr9 + (0))
    tmp66 = tl.broadcast_to(tmp65, [XBLOCK])
    tmp67 = tl.where(tmp43, tmp66, 0.0)
    tmp68 = tmp64 * tmp67
    tmp69 = tl.full([1], 8e-05, tl.float32)
    tmp70 = tmp68 * tmp69
    tmp71 = tl.load(in_ptr10 + (1 + x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp72 = (tmp70 / tmp71)
    tmp73 = -tmp72
    tmp74 = tl.full(tmp73.shape, 0.0, tmp73.dtype)
    tmp75 = tl.where(tmp43, tmp73, tmp74)
    tmp76 = tl.full([1], 16, tl.int64)
    tmp77 = tmp0 < tmp76
    tmp78 = x1
    tmp79 = tl.full([1], 1, tl.int64)
    tmp80 = tmp78 >= tmp79
    tmp81 = tmp80 & tmp77
    tmp82 = tl.load(in_ptr7 + (x2), tmp81 & xmask, other=0.0)
    tmp83 = x1
    tmp84 = tl.full([1], 1, tl.int64)
    tmp85 = tmp83 >= tmp84
    tmp86 = tmp85 & tmp81
    tmp87 = tl.load(in_ptr8 + (x2), tmp86 & xmask, other=0.0)
    tmp88 = tl.full([1], 4e-05, tl.float32)
    tmp89 = tmp87 * tmp88
    tmp90 = tl.full(tmp89.shape, 0.0, tmp89.dtype)
    tmp91 = tl.where(tmp86, tmp89, tmp90)
    tmp92 = tl.full([1], 0.0, tl.float32)
    tmp93 = tl.where(tmp85, tmp91, tmp92)
    tmp94 = tmp82 + tmp93
    tmp95 = tl.full(tmp94.shape, 0.0, tmp94.dtype)
    tmp96 = tl.where(tmp81, tmp94, tmp95)
    tmp97 = tl.full([1], 0.0, tl.float32)
    tmp98 = tl.where(tmp80, tmp96, tmp97)
    tmp99 = tl.load(in_ptr9 + (0))
    tmp100 = tl.broadcast_to(tmp99, [XBLOCK])
    tmp101 = tl.where(tmp77, tmp100, 0.0)
    tmp102 = tmp98 * tmp101
    tmp103 = tl.full([1], 8e-05, tl.float32)
    tmp104 = tmp102 * tmp103
    tmp105 = tl.load(in_ptr10 + (x1), tmp77 & xmask, eviction_policy='evict_last', other=0.0)
    tmp106 = (tmp104 / tmp105)
    tmp107 = tl.full(tmp106.shape, 0.0, tmp106.dtype)
    tmp108 = tl.where(tmp77, tmp106, tmp107)
    tmp109 = tmp75 + tmp108
    tmp110 = (tmp109 / tmp34)
    tl.store(out_ptr0 + (x2), tmp27, xmask)
    tl.store(in_out_ptr0 + (x2), tmp40, xmask)
    tl.store(out_ptr1 + (x2), tmp109, xmask)
    tl.store(out_ptr2 + (x2), tmp110, xmask)
