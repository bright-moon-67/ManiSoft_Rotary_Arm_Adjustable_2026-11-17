
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*i1', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'out_ptr3': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_clamp_min_div_eq_ge_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 798}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_clamp_min_div_eq_ge_masked_fill_mul_neg_pow_reciprocal_scalar_tensor_sqrt_sum_where_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr3 + (x0), xmask).to(tl.int1)
    tmp43 = tl.load(in_ptr4 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 50.76142131979695, tl.float64)
    tmp4 = tmp2 * tmp3
    tmp5 = -tmp4
    tmp7 = tmp5 * tmp6
    tmp10 = tmp8 + tmp9
    tmp11 = tmp10 * tmp3
    tmp12 = -tmp11
    tmp14 = tmp12 * tmp13
    tmp15 = tmp7 + tmp14
    tmp18 = tmp16 + tmp17
    tmp19 = tmp18 * tmp3
    tmp20 = -tmp19
    tmp22 = tmp20 * tmp21
    tmp23 = tmp15 + tmp22
    tmp25 = tmp6 * tmp6
    tmp26 = tmp13 * tmp13
    tmp27 = tmp25 + tmp26
    tmp28 = tmp21 * tmp21
    tmp29 = tmp27 + tmp28
    tmp30 = tl.full([1], 0.16666666666666666, tl.float64)
    tmp31 = tmp29 * tmp30
    tmp32 = tl.full([1], 1.0, tl.float64)
    tmp33 = tmp31 + tmp32
    tmp34 = tmp29 * tmp29
    tmp35 = tl.full([1], 3.0, tl.float64)
    tmp36 = tmp34 * tmp35
    tmp37 = tl.full([1], 0.025, tl.float64)
    tmp38 = tmp36 * tmp37
    tmp39 = tmp33 + tmp38
    tmp40 = tl.full([1], 2.2250738585072014e-308, tl.float64)
    tmp41 = triton_helpers.maximum(tmp29, tmp40)
    tmp42 = libdevice.sqrt(tmp41)
    tmp44 = libdevice.atan2(tmp42, tmp43)
    tmp45 = (tmp44 / tmp42)
    tmp46 = tl.where(tmp24, tmp39, tmp45)
    tmp47 = tl.full([1], 0.0, tl.float64)
    tmp48 = tl.where(tmp24, tmp47, tmp23)
    tmp49 = (tmp48 / tmp42)
    tmp50 = -tmp48
    tmp51 = (tmp45 / tmp42)
    tmp52 = tmp50 * tmp51
    tmp53 = tmp49 * tmp43
    tmp54 = tmp42 * tmp42
    tmp55 = tmp43 * tmp43
    tmp56 = tmp54 + tmp55
    tmp57 = tmp56 == tmp47
    tmp58 = tl.full([1], 1.0, tl.float32)
    tmp59 = (tmp58 / tmp56)
    tmp60 = tl.where(tmp57, tmp47, tmp59)
    tmp61 = tmp53 * tmp60
    tmp62 = tmp52 + tmp61
    tmp63 = tl.where(tmp24, tmp23, tmp47)
    tmp64 = tmp63 * tmp37
    tmp65 = tmp64 * tmp35
    tmp66 = tl.full([1], 2.0, tl.float64)
    tmp67 = tmp29 * tmp66
    tmp68 = tmp65 * tmp67
    tmp69 = tmp63 * tmp30
    tmp70 = tmp68 + tmp69
    tmp71 = tmp29 >= tmp40
    tmp72 = tmp42 * tmp66
    tmp73 = (tmp62 / tmp72)
    tmp74 = tl.where(tmp71, tmp73, tmp47)
    tmp75 = tmp70 + tmp74
    tmp76 = -tmp42
    tmp77 = tmp49 * tmp76
    tmp78 = tmp77 * tmp60
    tmp79 = tl.full([1], 0.5, tl.float64)
    tmp80 = tmp78 * tmp79
    tl.store(out_ptr0 + (x0), tmp46, xmask)
    tl.store(in_out_ptr0 + (x0), tmp75, xmask)
    tl.store(out_ptr3 + (x0), tmp80, xmask)
