
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*i1', 'in_ptr5': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_clamp_min_cos_div_ge_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_16', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 3, 'num_reduction': 4, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 574, 'r0_': 6048}}
)
@triton.jit
def triton_per_fused_add_clamp_min_cos_div_ge_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_16(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 14
    r0_numel = 9
    R0_BLOCK: tl.constexpr = 16
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp7 = tl.load(in_ptr2 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp13 = tl.load(in_ptr3 + (r0_1 + 9*x0), r0_mask & xmask, other=0.0)
    tmp24 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp25 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float64)
    tmp8 = tmp0 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float64)
    tmp14 = tmp13 * tmp1
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(r0_mask & xmask, tmp15, 0)
    tmp18 = tl.sum(tmp17, 1)[:, None].to(tl.float64)
    tmp19 = tmp13 * tmp7
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float64)
    tmp26 = tl.full([1, 1], 0.041666666666666664, tl.float64)
    tmp27 = tmp25 * tmp26
    tmp28 = tl.full([1, 1], 0.5, tl.float64)
    tmp29 = tmp28 - tmp27
    tmp30 = tmp25 * tmp25
    tmp31 = tl.full([1, 1], 0.001388888888888889, tl.float64)
    tmp32 = tmp30 * tmp31
    tmp33 = tmp29 + tmp32
    tmp34 = tl.full([1, 1], 1e-06, tl.float64)
    tmp35 = triton_helpers.maximum(tmp25, tmp34)
    tmp36 = libdevice.sqrt(tmp35)
    tmp37 = tmp36 * tmp28
    tmp38 = libdevice.sin(tmp37)
    tmp39 = (tmp38 / tmp36)
    tmp40 = tmp39 * tmp39
    tmp41 = tl.full([1, 1], 2.0, tl.float64)
    tmp42 = tmp40 * tmp41
    tmp43 = tl.where(tmp24, tmp33, tmp42)
    tmp44 = tmp0 * tmp43
    tmp45 = tl.full([1, 1], 0.0, tl.float64)
    tmp46 = tl.where(tmp24, tmp45, tmp6)
    tmp47 = tmp46 * tmp41
    tmp48 = tmp39 * tmp41
    tmp49 = tmp47 * tmp48
    tmp50 = -tmp49
    tmp51 = (tmp39 / tmp36)
    tmp52 = tmp50 * tmp51
    tmp53 = (tmp49 / tmp36)
    tmp54 = libdevice.cos(tmp37)
    tmp55 = tmp53 * tmp54
    tmp56 = tmp55 * tmp28
    tmp57 = tmp52 + tmp56
    tmp58 = tl.where(tmp24, tmp45, tmp12)
    tmp59 = -tmp58
    tmp60 = libdevice.sin(tmp36)
    tmp61 = (tmp60 / tmp36)
    tmp62 = (tmp61 / tmp36)
    tmp63 = tmp59 * tmp62
    tmp64 = tmp57 + tmp63
    tmp65 = tl.where(tmp24, tmp6, tmp45)
    tmp66 = tmp65 * tmp31
    tmp67 = tmp25 * tmp41
    tmp68 = tmp66 * tmp67
    tmp69 = -tmp65
    tmp70 = tmp69 * tmp26
    tmp71 = tmp68 + tmp70
    tmp72 = tl.where(tmp24, tmp12, tmp45)
    tmp73 = tl.full([1, 1], 0.008333333333333333, tl.float64)
    tmp74 = tmp72 * tmp73
    tmp75 = tmp74 * tmp67
    tmp76 = tmp71 + tmp75
    tmp77 = -tmp72
    tmp78 = tl.full([1, 1], 0.16666666666666666, tl.float64)
    tmp79 = tmp77 * tmp78
    tmp80 = tmp76 + tmp79
    tmp81 = tmp25 >= tmp34
    tmp82 = (tmp58 / tmp36)
    tmp83 = libdevice.cos(tmp36)
    tmp84 = tmp82 * tmp83
    tmp85 = tmp64 + tmp84
    tmp86 = tmp36 * tmp41
    tmp87 = (tmp85 / tmp86)
    tmp88 = tl.where(tmp81, tmp87, tmp45)
    tmp89 = tmp80 + tmp88
    tmp90 = tl.where(tmp24, tmp45, tmp18)
    tmp91 = tmp90 * tmp41
    tmp92 = tmp91 * tmp48
    tmp93 = -tmp92
    tmp94 = tmp93 * tmp51
    tmp95 = (tmp92 / tmp36)
    tmp96 = tmp95 * tmp54
    tmp97 = tmp96 * tmp28
    tmp98 = tmp94 + tmp97
    tmp99 = tl.where(tmp24, tmp45, tmp23)
    tmp100 = -tmp99
    tmp101 = tmp100 * tmp62
    tmp102 = tmp98 + tmp101
    tmp103 = tl.where(tmp24, tmp18, tmp45)
    tmp104 = tmp103 * tmp31
    tmp105 = tmp104 * tmp67
    tmp106 = -tmp103
    tmp107 = tmp106 * tmp26
    tmp108 = tmp105 + tmp107
    tmp109 = tl.where(tmp24, tmp23, tmp45)
    tmp110 = tmp109 * tmp73
    tmp111 = tmp110 * tmp67
    tmp112 = tmp108 + tmp111
    tmp113 = -tmp109
    tmp114 = tmp113 * tmp78
    tmp115 = tmp112 + tmp114
    tmp116 = (tmp99 / tmp36)
    tmp117 = tmp116 * tmp83
    tmp118 = tmp102 + tmp117
    tmp119 = (tmp118 / tmp86)
    tmp120 = tl.where(tmp81, tmp119, tmp45)
    tmp121 = tmp115 + tmp120
    tl.store(out_ptr2 + (r0_1 + 9*x0), tmp44, r0_mask & xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp89, xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr1 + (x0), tmp121, xmask)
