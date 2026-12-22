
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 21, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 336}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_lt_mul_neg_pow_rsub_select_sin_sqrt_stack_view_where_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr1 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tmp5 + tmp6
    tmp8 = tl.load(in_ptr2 + (7 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr3 + (x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.full([1], 1e-06, tl.float32)
    tmp11 = tmp9 < tmp10
    tmp12 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp13 = tmp9 * tmp12
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp14 - tmp13
    tmp16 = tmp9 * tmp9
    tmp17 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp18 = tmp16 * tmp17
    tmp19 = tmp15 + tmp18
    tmp20 = triton_helpers.maximum(tmp9, tmp10)
    tmp21 = tl.sqrt_rn(tmp20)
    tmp22 = tl_math.sin(tmp21)
    tmp23 = (tmp22 / tmp21)
    tmp24 = tl.where(tmp11, tmp19, tmp23)
    tmp25 = tmp8 * tmp24
    tmp26 = tmp7 + tmp25
    tmp27 = tl.load(in_ptr0 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tl.load(in_ptr1 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp27 + tmp28
    tmp30 = tl.load(in_ptr2 + (5 + 9*x1), tmp4 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tmp33 = -tmp32
    tmp34 = tmp26 + tmp33
    tmp35 = tl.full(tmp34.shape, 0.0, tmp34.dtype)
    tmp36 = tl.where(tmp4, tmp34, tmp35)
    tmp37 = tmp0 >= tmp3
    tmp38 = tl.full([1], 2, tl.int64)
    tmp39 = tmp0 < tmp38
    tmp40 = tmp37 & tmp39
    tmp41 = tl.load(in_ptr0 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.load(in_ptr1 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = tmp41 + tmp42
    tmp44 = tl.load(in_ptr2 + (2 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr3 + (x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tl.full([1], 1e-06, tl.float32)
    tmp47 = tmp45 < tmp46
    tmp48 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp49 = tmp45 * tmp48
    tmp50 = tl.full([1], 1.0, tl.float32)
    tmp51 = tmp50 - tmp49
    tmp52 = tmp45 * tmp45
    tmp53 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp54 = tmp52 * tmp53
    tmp55 = tmp51 + tmp54
    tmp56 = triton_helpers.maximum(tmp45, tmp46)
    tmp57 = tl.sqrt_rn(tmp56)
    tmp58 = tl_math.sin(tmp57)
    tmp59 = (tmp58 / tmp57)
    tmp60 = tl.where(tmp47, tmp55, tmp59)
    tmp61 = tmp44 * tmp60
    tmp62 = tmp43 + tmp61
    tmp63 = tl.load(in_ptr0 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp64 = tl.load(in_ptr1 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp65 = tmp63 + tmp64
    tmp66 = tl.load(in_ptr2 + (6 + 9*x1), tmp40 & xmask, eviction_policy='evict_last', other=0.0)
    tmp67 = tmp66 * tmp60
    tmp68 = tmp65 + tmp67
    tmp69 = -tmp68
    tmp70 = tmp62 + tmp69
    tmp71 = tl.full(tmp70.shape, 0.0, tmp70.dtype)
    tmp72 = tl.where(tmp40, tmp70, tmp71)
    tmp73 = tmp0 >= tmp38
    tmp74 = tl.full([1], 3, tl.int64)
    tmp75 = tmp0 < tmp74
    tmp76 = tl.load(in_ptr0 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp77 = tl.load(in_ptr1 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp78 = tmp76 + tmp77
    tmp79 = tl.load(in_ptr2 + (3 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp80 = tl.load(in_ptr3 + (x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp81 = tl.full([1], 1e-06, tl.float32)
    tmp82 = tmp80 < tmp81
    tmp83 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp84 = tmp80 * tmp83
    tmp85 = tl.full([1], 1.0, tl.float32)
    tmp86 = tmp85 - tmp84
    tmp87 = tmp80 * tmp80
    tmp88 = tl.full([1], 0.008333333333333333, tl.float32)
    tmp89 = tmp87 * tmp88
    tmp90 = tmp86 + tmp89
    tmp91 = triton_helpers.maximum(tmp80, tmp81)
    tmp92 = tl.sqrt_rn(tmp91)
    tmp93 = tl_math.sin(tmp92)
    tmp94 = (tmp93 / tmp92)
    tmp95 = tl.where(tmp82, tmp90, tmp94)
    tmp96 = tmp79 * tmp95
    tmp97 = tmp78 + tmp96
    tmp98 = tl.load(in_ptr0 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp99 = tl.load(in_ptr1 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp100 = tmp98 + tmp99
    tmp101 = tl.load(in_ptr2 + (1 + 9*x1), tmp73 & xmask, eviction_policy='evict_last', other=0.0)
    tmp102 = tmp101 * tmp95
    tmp103 = tmp100 + tmp102
    tmp104 = -tmp103
    tmp105 = tmp97 + tmp104
    tmp106 = tl.full(tmp105.shape, 0.0, tmp105.dtype)
    tmp107 = tl.where(tmp73, tmp105, tmp106)
    tmp108 = tl.where(tmp40, tmp72, tmp107)
    tmp109 = tl.where(tmp4, tmp36, tmp108)
    tl.store(out_ptr0 + (x2), tmp109, xmask)
