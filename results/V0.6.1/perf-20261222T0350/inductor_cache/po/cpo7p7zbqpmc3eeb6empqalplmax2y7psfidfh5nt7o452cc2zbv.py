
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
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*i1', 'in_ptr4': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_clamp_min_cos_div_ge_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_0', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 2, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 350, 'r0_': 5040}}
)
@triton.jit
def triton_per_fused_add_clamp_min_cos_div_ge_mul_neg_pow_rsub_scalar_tensor_sin_sqrt_sum_view_where_0(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp13 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp14 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float64)
    tmp8 = tmp0 * tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.sum(tmp11, 1)[:, None].to(tl.float64)
    tmp15 = tl.full([1, 1], 0.041666666666666664, tl.float64)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.full([1, 1], 0.5, tl.float64)
    tmp18 = tmp17 - tmp16
    tmp19 = tmp14 * tmp14
    tmp20 = tl.full([1, 1], 0.001388888888888889, tl.float64)
    tmp21 = tmp19 * tmp20
    tmp22 = tmp18 + tmp21
    tmp23 = tl.full([1, 1], 1e-06, tl.float64)
    tmp24 = triton_helpers.maximum(tmp14, tmp23)
    tmp25 = libdevice.sqrt(tmp24)
    tmp26 = tmp25 * tmp17
    tmp27 = libdevice.sin(tmp26)
    tmp28 = (tmp27 / tmp25)
    tmp29 = tmp28 * tmp28
    tmp30 = tl.full([1, 1], 2.0, tl.float64)
    tmp31 = tmp29 * tmp30
    tmp32 = tl.where(tmp13, tmp22, tmp31)
    tmp33 = tmp0 * tmp32
    tmp34 = tl.full([1, 1], 0.0, tl.float64)
    tmp35 = tl.where(tmp13, tmp34, tmp6)
    tmp36 = tmp35 * tmp30
    tmp37 = tmp28 * tmp30
    tmp38 = tmp36 * tmp37
    tmp39 = -tmp38
    tmp40 = (tmp28 / tmp25)
    tmp41 = tmp39 * tmp40
    tmp42 = (tmp38 / tmp25)
    tmp43 = libdevice.cos(tmp26)
    tmp44 = tmp42 * tmp43
    tmp45 = tmp44 * tmp17
    tmp46 = tmp41 + tmp45
    tmp47 = tl.where(tmp13, tmp34, tmp12)
    tmp48 = -tmp47
    tmp49 = libdevice.sin(tmp25)
    tmp50 = (tmp49 / tmp25)
    tmp51 = (tmp50 / tmp25)
    tmp52 = tmp48 * tmp51
    tmp53 = tmp46 + tmp52
    tmp54 = tl.where(tmp13, tmp6, tmp34)
    tmp55 = tmp54 * tmp20
    tmp56 = tmp14 * tmp30
    tmp57 = tmp55 * tmp56
    tmp58 = -tmp54
    tmp59 = tmp58 * tmp15
    tmp60 = tmp57 + tmp59
    tmp61 = tl.where(tmp13, tmp12, tmp34)
    tmp62 = tl.full([1, 1], 0.008333333333333333, tl.float64)
    tmp63 = tmp61 * tmp62
    tmp64 = tmp63 * tmp56
    tmp65 = tmp60 + tmp64
    tmp66 = -tmp61
    tmp67 = tl.full([1, 1], 0.16666666666666666, tl.float64)
    tmp68 = tmp66 * tmp67
    tmp69 = tmp65 + tmp68
    tmp70 = tmp14 >= tmp23
    tmp71 = (tmp47 / tmp25)
    tmp72 = libdevice.cos(tmp25)
    tmp73 = tmp71 * tmp72
    tmp74 = tmp53 + tmp73
    tmp75 = tmp25 * tmp30
    tmp76 = (tmp74 / tmp75)
    tmp77 = tl.where(tmp70, tmp76, tmp34)
    tmp78 = tmp69 + tmp77
    tl.store(out_ptr1 + (r0_1 + 9*x0), tmp33, r0_mask & xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x0), tmp78, xmask)
