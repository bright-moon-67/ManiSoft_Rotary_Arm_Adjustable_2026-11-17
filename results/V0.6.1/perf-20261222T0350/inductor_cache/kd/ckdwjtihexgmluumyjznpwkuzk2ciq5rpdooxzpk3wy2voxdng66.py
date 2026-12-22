
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_linalg_cross_mul_neg_select_select_backward_slice_backward_squeeze_sum_view_51', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 288}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_linalg_cross_mul_neg_select_select_backward_slice_backward_squeeze_sum_view_51(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp30 = tl.load(in_ptr1 + (2 + 15*x1), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr1 + (5 + 15*x1), xmask, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr1 + (8 + 15*x1), xmask, eviction_policy='evict_last')
    tmp113 = tl.load(in_ptr1 + (11 + 15*x1), xmask, eviction_policy='evict_last')
    tmp141 = tl.load(in_ptr1 + (14 + 15*x1), xmask, eviction_policy='evict_last')
    tmp0 = 5*x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = x0
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + ((-3) + x0 + 10*x1), tmp6 & xmask, other=0.0)
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.where(tmp5, tmp7, tmp8)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp2, tmp9, tmp10)
    tmp12 = tl.full([1], 0.0, tl.float32)
    tmp13 = tl.where(tmp2, tmp11, tmp12)
    tmp14 = tl.full([1], 14, tl.int64)
    tmp15 = tmp0 < tmp14
    tmp16 = x0
    tmp17 = tl.full([1], 1, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = tmp18 & tmp15
    tmp20 = tl.load(in_ptr0 + ((-1) + x0 + 10*x1), tmp19 & xmask, other=0.0)
    tmp21 = tl.full([1], 0.0, tl.float32)
    tmp22 = tl.where(tmp18, tmp20, tmp21)
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp15, tmp22, tmp23)
    tmp25 = tl.where(tmp15, tmp24, tmp12)
    tmp26 = tmp13 + tmp25
    tmp27 = x0
    tmp28 = tl.full([1], 0, tl.int32)
    tmp29 = tmp27 == tmp28
    tmp31 = tl.where(tmp29, tmp30, tmp12)
    tmp32 = tmp26 + tmp31
    tmp33 = 1 + 5*x1
    tmp34 = tmp33 >= tmp1
    tmp35 = x0
    tmp36 = tl.full([1], 1, tl.int64)
    tmp37 = tmp35 >= tmp36
    tmp38 = tmp37 & tmp34
    tmp39 = tl.load(in_ptr0 + ((-1) + x0 + 10*x1), tmp38 & xmask, other=0.0)
    tmp40 = tl.full([1], 0.0, tl.float32)
    tmp41 = tl.where(tmp37, tmp39, tmp40)
    tmp42 = tl.full(tmp41.shape, 0.0, tmp41.dtype)
    tmp43 = tl.where(tmp34, tmp41, tmp42)
    tmp44 = tl.where(tmp34, tmp43, tmp12)
    tmp45 = tmp33 < tmp14
    tmp46 = x0
    tmp47 = tl.full([1], 1, tl.int64)
    tmp48 = tmp46 >= tmp47
    tmp49 = tmp48 & tmp45
    tmp50 = tl.load(in_ptr0 + (1 + x0 + 10*x1), tmp49 & xmask, other=0.0)
    tmp51 = tl.full([1], 0.0, tl.float32)
    tmp52 = tl.where(tmp48, tmp50, tmp51)
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp45, tmp52, tmp53)
    tmp55 = tl.where(tmp45, tmp54, tmp12)
    tmp56 = tmp44 + tmp55
    tmp58 = tl.where(tmp29, tmp57, tmp12)
    tmp59 = tmp56 + tmp58
    tmp60 = tmp32 + tmp59
    tmp61 = 2 + 5*x1
    tmp62 = tmp61 >= tmp1
    tmp63 = x0
    tmp64 = tl.full([1], 1, tl.int64)
    tmp65 = tmp63 >= tmp64
    tmp66 = tmp65 & tmp62
    tmp67 = tl.load(in_ptr0 + (1 + x0 + 10*x1), tmp66 & xmask, other=0.0)
    tmp68 = tl.full([1], 0.0, tl.float32)
    tmp69 = tl.where(tmp65, tmp67, tmp68)
    tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
    tmp71 = tl.where(tmp62, tmp69, tmp70)
    tmp72 = tl.where(tmp62, tmp71, tmp12)
    tmp73 = tmp61 < tmp14
    tmp74 = x0
    tmp75 = tl.full([1], 1, tl.int64)
    tmp76 = tmp74 >= tmp75
    tmp77 = tmp76 & tmp73
    tmp78 = tl.load(in_ptr0 + (3 + x0 + 10*x1), tmp77 & xmask, other=0.0)
    tmp79 = tl.full([1], 0.0, tl.float32)
    tmp80 = tl.where(tmp76, tmp78, tmp79)
    tmp81 = tl.full(tmp80.shape, 0.0, tmp80.dtype)
    tmp82 = tl.where(tmp73, tmp80, tmp81)
    tmp83 = tl.where(tmp73, tmp82, tmp12)
    tmp84 = tmp72 + tmp83
    tmp86 = tl.where(tmp29, tmp85, tmp12)
    tmp87 = tmp84 + tmp86
    tmp88 = tmp60 + tmp87
    tmp89 = 3 + 5*x1
    tmp90 = tmp89 >= tmp1
    tmp91 = x0
    tmp92 = tl.full([1], 1, tl.int64)
    tmp93 = tmp91 >= tmp92
    tmp94 = tmp93 & tmp90
    tmp95 = tl.load(in_ptr0 + (3 + x0 + 10*x1), tmp94 & xmask, other=0.0)
    tmp96 = tl.full([1], 0.0, tl.float32)
    tmp97 = tl.where(tmp93, tmp95, tmp96)
    tmp98 = tl.full(tmp97.shape, 0.0, tmp97.dtype)
    tmp99 = tl.where(tmp90, tmp97, tmp98)
    tmp100 = tl.where(tmp90, tmp99, tmp12)
    tmp101 = tmp89 < tmp14
    tmp102 = x0
    tmp103 = tl.full([1], 1, tl.int64)
    tmp104 = tmp102 >= tmp103
    tmp105 = tmp104 & tmp101
    tmp106 = tl.load(in_ptr0 + (5 + x0 + 10*x1), tmp105 & xmask, other=0.0)
    tmp107 = tl.full([1], 0.0, tl.float32)
    tmp108 = tl.where(tmp104, tmp106, tmp107)
    tmp109 = tl.full(tmp108.shape, 0.0, tmp108.dtype)
    tmp110 = tl.where(tmp101, tmp108, tmp109)
    tmp111 = tl.where(tmp101, tmp110, tmp12)
    tmp112 = tmp100 + tmp111
    tmp114 = tl.where(tmp29, tmp113, tmp12)
    tmp115 = tmp112 + tmp114
    tmp116 = tmp88 + tmp115
    tmp117 = 4 + 5*x1
    tmp118 = tmp117 >= tmp1
    tmp119 = x0
    tmp120 = tl.full([1], 1, tl.int64)
    tmp121 = tmp119 >= tmp120
    tmp122 = tmp121 & tmp118
    tmp123 = tl.load(in_ptr0 + (5 + x0 + 10*x1), tmp122 & xmask, other=0.0)
    tmp124 = tl.full([1], 0.0, tl.float32)
    tmp125 = tl.where(tmp121, tmp123, tmp124)
    tmp126 = tl.full(tmp125.shape, 0.0, tmp125.dtype)
    tmp127 = tl.where(tmp118, tmp125, tmp126)
    tmp128 = tl.where(tmp118, tmp127, tmp12)
    tmp129 = tmp117 < tmp14
    tmp130 = x0
    tmp131 = tl.full([1], 1, tl.int64)
    tmp132 = tmp130 >= tmp131
    tmp133 = tmp132 & tmp129
    tmp134 = tl.load(in_ptr0 + (7 + x0 + 10*x1), tmp133 & xmask, other=0.0)
    tmp135 = tl.full([1], 0.0, tl.float32)
    tmp136 = tl.where(tmp132, tmp134, tmp135)
    tmp137 = tl.full(tmp136.shape, 0.0, tmp136.dtype)
    tmp138 = tl.where(tmp129, tmp136, tmp137)
    tmp139 = tl.where(tmp129, tmp138, tmp12)
    tmp140 = tmp128 + tmp139
    tmp142 = tl.where(tmp29, tmp141, tmp12)
    tmp143 = tmp140 + tmp142
    tmp144 = tmp116 + tmp143
    tl.store(out_ptr0 + (x2), tmp144, xmask)
