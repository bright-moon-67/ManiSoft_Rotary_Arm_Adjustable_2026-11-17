
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i1', 'in_ptr3': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_clamp_min_div_eq_ge_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_52', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 574}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_clamp_min_div_eq_ge_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_52(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp27 = tl.load(in_ptr3 + (x0), xmask)
    tmp1 = -tmp0
    tmp3 = tmp1 * tmp2
    tmp5 = -tmp4
    tmp7 = tmp5 * tmp6
    tmp8 = tmp3 + tmp7
    tmp10 = -tmp9
    tmp12 = tmp10 * tmp11
    tmp13 = tmp8 + tmp12
    tmp15 = tl.full([1], 0.0, tl.float64)
    tmp16 = tl.where(tmp14, tmp15, tmp13)
    tmp17 = tmp2 * tmp2
    tmp18 = tmp6 * tmp6
    tmp19 = tmp17 + tmp18
    tmp20 = tmp11 * tmp11
    tmp21 = tmp19 + tmp20
    tmp22 = tl.full([1], 2.2250738585072014e-308, tl.float64)
    tmp23 = triton_helpers.maximum(tmp21, tmp22)
    tmp24 = libdevice.sqrt(tmp23)
    tmp25 = (tmp16 / tmp24)
    tmp26 = -tmp16
    tmp28 = libdevice.atan2(tmp24, tmp27)
    tmp29 = (tmp28 / tmp24)
    tmp30 = (tmp29 / tmp24)
    tmp31 = tmp26 * tmp30
    tmp32 = tmp25 * tmp27
    tmp33 = tmp24 * tmp24
    tmp34 = tmp27 * tmp27
    tmp35 = tmp33 + tmp34
    tmp36 = tmp35 == tmp15
    tmp37 = tl.full([1], 1.0, tl.float32)
    tmp38 = (tmp37 / tmp35)
    tmp39 = tl.where(tmp36, tmp15, tmp38)
    tmp40 = tmp32 * tmp39
    tmp41 = tmp31 + tmp40
    tmp42 = tl.where(tmp14, tmp13, tmp15)
    tmp43 = tl.full([1], 0.025, tl.float64)
    tmp44 = tmp42 * tmp43
    tmp45 = tl.full([1], 3.0, tl.float64)
    tmp46 = tmp44 * tmp45
    tmp47 = tl.full([1], 2.0, tl.float64)
    tmp48 = tmp21 * tmp47
    tmp49 = tmp46 * tmp48
    tmp50 = tl.full([1], 0.16666666666666666, tl.float64)
    tmp51 = tmp42 * tmp50
    tmp52 = tmp49 + tmp51
    tmp53 = tmp21 >= tmp22
    tmp54 = tmp24 * tmp47
    tmp55 = (tmp41 / tmp54)
    tmp56 = tl.where(tmp53, tmp55, tmp15)
    tmp57 = tmp52 + tmp56
    tmp58 = -tmp24
    tmp59 = tmp25 * tmp58
    tmp60 = tmp59 * tmp39
    tmp61 = tl.full([1], 0.5, tl.float64)
    tmp62 = tmp60 * tmp61
    tl.store(in_out_ptr0 + (x0), tmp57, xmask)
    tl.store(out_ptr2 + (x0), tmp62, xmask)
