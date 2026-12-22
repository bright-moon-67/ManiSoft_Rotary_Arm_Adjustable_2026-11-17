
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 4, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 280, 'r0_': 4032}}
)
@triton.jit
def triton_per_fused_add_clamp_min_cos_div_ge_lt_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_18(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, out_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp24 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp0 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float32)
    tmp14 = tmp13 * tmp1
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(r0_mask & xmask, tmp15, 0)
    tmp18 = tl.sum(tmp17, 1)[:, None].to(tl.float32)
    tmp19 = tmp13 * tmp7
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 < tmp25
    tmp27 = tl.full([1, 1], 0.041666666666666664, tl.float32)
    tmp28 = tmp24 * tmp27
    tmp29 = tl.full([1, 1], 0.5, tl.float32)
    tmp30 = tmp29 - tmp28
    tmp31 = tmp24 * tmp24
    tmp32 = tl.full([1, 1], 0.001388888888888889, tl.float32)
    tmp33 = tmp31 * tmp32
    tmp34 = tmp30 + tmp33
    tmp35 = triton_helpers.maximum(tmp24, tmp25)
    tmp36 = tl.sqrt_rn(tmp35)
    tmp37 = tmp36 * tmp29
    tmp38 = tl_math.sin(tmp37)
    tmp39 = (tmp38 / tmp36)
    tmp40 = tmp39 * tmp39
    tmp41 = tl.full([1, 1], 2.0, tl.float32)
    tmp42 = tmp40 * tmp41
    tmp43 = tl.where(tmp26, tmp34, tmp42)
    tmp44 = tmp0 * tmp43
    tmp45 = tmp13 * tmp43
    tmp46 = tl.full([1, 1], 0.0, tl.float32)
    tmp47 = tl.where(tmp26, tmp46, tmp6)
    tmp48 = tmp47 * tmp41
    tmp49 = tmp39 * tmp41
    tmp50 = tmp48 * tmp49
    tmp51 = -tmp50
    tmp52 = (tmp39 / tmp36)
    tmp53 = tmp51 * tmp52
    tmp54 = (tmp50 / tmp36)
    tmp55 = tl_math.cos(tmp37)
    tmp56 = tmp54 * tmp55
    tmp57 = tmp56 * tmp29
    tmp58 = tmp53 + tmp57
    tmp59 = tl.where(tmp26, tmp46, tmp12)
    tmp60 = -tmp59
    tmp61 = tl_math.sin(tmp36)
    tmp62 = (tmp61 / tmp36)
    tmp63 = (tmp62 / tmp36)
    tmp64 = tmp60 * tmp63
    tmp65 = tmp58 + tmp64
    tmp66 = tl.where(tmp26, tmp6, tmp46)
    tmp67 = tmp66 * tmp32
    tmp68 = tmp24 * tmp41
    tmp69 = tmp67 * tmp68
    tmp70 = -tmp66
    tmp71 = tmp70 * tmp27
    tmp72 = tmp69 + tmp71
    tmp73 = tl.where(tmp26, tmp12, tmp46)
    tmp74 = tl.full([1, 1], 0.008333333333333333, tl.float32)
    tmp75 = tmp73 * tmp74
    tmp76 = tmp75 * tmp68
    tmp77 = tmp72 + tmp76
    tmp78 = -tmp73
    tmp79 = tl.full([1, 1], 0.16666666666666666, tl.float32)
    tmp80 = tmp78 * tmp79
    tmp81 = tmp77 + tmp80
    tmp82 = tmp24 >= tmp25
    tmp83 = (tmp59 / tmp36)
    tmp84 = tl_math.cos(tmp36)
    tmp85 = tmp83 * tmp84
    tmp86 = tmp65 + tmp85
    tmp87 = tmp36 * tmp41
    tmp88 = (tmp86 / tmp87)
    tmp89 = tl.where(tmp82, tmp88, tmp46)
    tmp90 = tmp81 + tmp89
    tmp91 = tl.where(tmp26, tmp46, tmp18)
    tmp92 = tmp91 * tmp41
    tmp93 = tmp92 * tmp49
    tmp94 = -tmp93
    tmp95 = tmp94 * tmp52
    tmp96 = (tmp93 / tmp36)
    tmp97 = tmp96 * tmp55
    tmp98 = tmp97 * tmp29
    tmp99 = tmp95 + tmp98
    tmp100 = tl.where(tmp26, tmp46, tmp23)
    tmp101 = -tmp100
    tmp102 = tmp101 * tmp63
    tmp103 = tmp99 + tmp102
    tmp104 = tl.where(tmp26, tmp18, tmp46)
    tmp105 = tmp104 * tmp32
    tmp106 = tmp105 * tmp68
    tmp107 = -tmp104
    tmp108 = tmp107 * tmp27
    tmp109 = tmp106 + tmp108
    tmp110 = tl.where(tmp26, tmp23, tmp46)
    tmp111 = tmp110 * tmp74
    tmp112 = tmp111 * tmp68
    tmp113 = tmp109 + tmp112
    tmp114 = -tmp110
    tmp115 = tmp114 * tmp79
    tmp116 = tmp113 + tmp115
    tmp117 = (tmp100 / tmp36)
    tmp118 = tmp117 * tmp84
    tmp119 = tmp103 + tmp118
    tmp120 = (tmp119 / tmp87)
    tmp121 = tl.where(tmp82, tmp120, tmp46)
    tmp122 = tmp116 + tmp121
    tl.store(out_ptr2 + (r0_1 + 9*x0), tmp44, r0_mask & xmask)
    tl.store(out_ptr3 + (r0_1 + 9*x0), tmp45, r0_mask & xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp90, xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr1 + (x0), tmp122, xmask)
