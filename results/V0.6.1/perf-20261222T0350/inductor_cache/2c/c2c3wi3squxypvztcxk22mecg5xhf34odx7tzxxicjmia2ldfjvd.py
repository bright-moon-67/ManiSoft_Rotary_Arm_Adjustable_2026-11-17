
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_div_eq_ge_linalg_vector_norm_log_logical_and_mul_neg_scalar_tensor_slice_sub_sum_where_41', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 30, 'num_store': 5, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1200}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_div_eq_ge_linalg_vector_norm_log_logical_and_mul_neg_scalar_tensor_slice_sub_sum_where_41(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr0 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr0 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr3 + (0))
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK])
    tmp21 = tl.load(in_ptr4 + (3*x0), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr3 + (1))
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK])
    tmp29 = tl.load(in_ptr4 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr3 + (2))
    tmp36 = tl.broadcast_to(tmp35, [XBLOCK])
    tmp38 = tl.load(in_ptr4 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr5 + (3*x0), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr6 + (0))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp55 = tl.load(in_ptr5 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr6 + (1))
    tmp58 = tl.broadcast_to(tmp57, [XBLOCK])
    tmp66 = tl.load(in_ptr5 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp68 = tl.load(in_ptr6 + (2))
    tmp69 = tl.broadcast_to(tmp68, [XBLOCK])
    tmp81 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp86 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp92 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp96 = tl.load(in_ptr8 + (3*x0), xmask, eviction_policy='evict_last')
    tmp99 = tl.load(in_ptr8 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp103 = tl.load(in_ptr8 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp3 = tmp2 * tmp2
    tmp6 = tmp4 - tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tmp3 + tmp7
    tmp11 = tmp9 - tmp10
    tmp12 = tmp11 * tmp11
    tmp13 = tmp8 + tmp12
    tmp14 = libdevice.sqrt(tmp13)
    tmp17 = tmp15 * tmp16
    tmp20 = (tmp17 / tmp19)
    tmp22 = tmp20 * tmp21
    tmp25 = tmp23 * tmp24
    tmp28 = (tmp25 / tmp27)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp22 + tmp30
    tmp34 = tmp32 * tmp33
    tmp37 = (tmp34 / tmp36)
    tmp39 = tmp37 * tmp38
    tmp40 = tmp31 + tmp39
    tmp42 = tmp15 * tmp41
    tmp45 = tl.full([1], 0.0, tl.float64)
    tmp46 = tmp44 == tmp45
    tmp47 = tl.full([1], 50.76142131979695, tl.float64)
    tmp48 = tmp14 * tmp47
    tmp49 = tmp48 >= tmp45
    tmp50 = tmp46 & tmp49
    tmp51 = libdevice.log(tmp44)
    tmp52 = tmp16 * tmp51
    tmp53 = tl.where(tmp50, tmp45, tmp52)
    tmp54 = tmp42 * tmp53
    tmp56 = tmp23 * tmp55
    tmp59 = tmp58 == tmp45
    tmp60 = tmp59 & tmp49
    tmp61 = libdevice.log(tmp58)
    tmp62 = tmp24 * tmp61
    tmp63 = tl.where(tmp60, tmp45, tmp62)
    tmp64 = tmp56 * tmp63
    tmp65 = tmp54 + tmp64
    tmp67 = tmp32 * tmp66
    tmp70 = tmp69 == tmp45
    tmp71 = tmp70 & tmp49
    tmp72 = libdevice.log(tmp69)
    tmp73 = tmp33 * tmp72
    tmp74 = tl.where(tmp71, tmp45, tmp73)
    tmp75 = tmp67 * tmp74
    tmp76 = tmp65 + tmp75
    tmp77 = tmp20 * tmp48
    tmp78 = tl.full([1], 8e-05, tl.float64)
    tmp79 = tmp77 * tmp78
    tmp80 = -tmp79
    tmp82 = tmp80 * tmp81
    tmp83 = tmp28 * tmp48
    tmp84 = tmp83 * tmp78
    tmp85 = -tmp84
    tmp87 = tmp85 * tmp86
    tmp88 = tmp82 + tmp87
    tmp89 = tmp37 * tmp48
    tmp90 = tmp89 * tmp78
    tmp91 = -tmp90
    tmp93 = tmp91 * tmp92
    tmp94 = tmp88 + tmp93
    tmp95 = (tmp79 / tmp48)
    tmp97 = tmp95 * tmp96
    tmp98 = (tmp84 / tmp48)
    tmp100 = tmp98 * tmp99
    tmp101 = tmp97 + tmp100
    tmp102 = (tmp90 / tmp48)
    tmp104 = tmp102 * tmp103
    tmp105 = tmp101 + tmp104
    tl.store(out_ptr0 + (x0), tmp14, xmask)
    tl.store(out_ptr1 + (x0), tmp40, xmask)
    tl.store(out_ptr2 + (x0), tmp76, xmask)
    tl.store(out_ptr3 + (x0), tmp94, xmask)
    tl.store(out_ptr4 + (x0), tmp105, xmask)
