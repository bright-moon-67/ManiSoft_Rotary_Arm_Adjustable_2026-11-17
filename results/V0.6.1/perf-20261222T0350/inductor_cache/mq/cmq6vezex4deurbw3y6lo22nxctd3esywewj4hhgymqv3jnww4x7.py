
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3408}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_38(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp32 = tl.load(in_ptr1 + (0))
    tmp33 = tl.broadcast_to(tmp32, [XBLOCK])
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_out_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr0 + (x2), tmp7 & xmask, other=0.0)
    tmp9 = tl.full([1], 4e-05, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp7, tmp10, tmp11)
    tmp13 = tl.full([1], 0.0, tl.float64)
    tmp14 = tl.where(tmp6, tmp12, tmp13)
    tmp15 = tmp3 + tmp14
    tmp16 = x1
    tmp17 = tl.full([1], 1, tl.int64)
    tmp18 = tmp16 >= tmp17
    tmp19 = tmp18 & tmp7
    tmp20 = tl.load(in_ptr0 + (x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.full([1], 0.0, tl.float64)
    tmp22 = tl.where(tmp18, tmp20, tmp21)
    tmp23 = tmp22 * tmp9
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp7, tmp23, tmp24)
    tmp26 = tl.where(tmp6, tmp25, tmp13)
    tmp27 = tmp15 + tmp26
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp2, tmp27, tmp28)
    tmp30 = tl.full([1], 0.0, tl.float64)
    tmp31 = tl.where(tmp2, tmp29, tmp30)
    tmp34 = tmp31 * tmp33
    tmp35 = tl.full([1], 15, tl.int64)
    tmp36 = tmp0 < tmp35
    tmp37 = tl.load(in_ptr2 + (x1), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = tl.load(in_ptr3 + (x1), tmp36 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = (tmp37 / tmp38)
    tmp40 = tl.load(in_ptr4 + (3 + x2), tmp36 & xmask, other=0.0)
    tmp41 = tl.load(in_ptr4 + (x2), tmp36 & xmask, other=0.0)
    tmp42 = tmp40 - tmp41
    tmp43 = tmp39 * tmp42
    tmp44 = -tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp36, tmp44, tmp45)
    tmp47 = tl.where(tmp36, tmp46, tmp30)
    tmp48 = tmp34 + tmp47
    tmp49 = tl.load(in_ptr2 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp50 = tl.load(in_ptr3 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp51 = (tmp49 / tmp50)
    tmp52 = tl.load(in_ptr4 + (x2), tmp2 & xmask, other=0.0)
    tmp53 = tl.load(in_ptr4 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp54 = tmp52 - tmp53
    tmp55 = tmp51 * tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp2, tmp55, tmp56)
    tmp58 = tl.where(tmp2, tmp57, tmp30)
    tmp59 = tmp48 + tmp58
    tmp60 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp61 = tl.where(tmp7, tmp22, tmp60)
    tmp62 = tl.where(tmp6, tmp61, tmp13)
    tmp63 = tl.full([1], 15, tl.int64)
    tmp64 = tmp4 < tmp63
    tmp65 = tmp64 & tmp2
    tmp66 = tl.load(in_ptr5 + (x2), tmp65 & xmask, other=0.0)
    tmp67 = -tmp66
    tmp68 = tl.full(tmp67.shape, 0.0, tmp67.dtype)
    tmp69 = tl.where(tmp65, tmp67, tmp68)
    tmp70 = tl.where(tmp64, tmp69, tmp13)
    tmp71 = tmp62 + tmp70
    tmp72 = tl.load(in_ptr5 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp73 = tl.where(tmp6, tmp72, tmp13)
    tmp74 = tmp71 + tmp73
    tmp75 = tl.full([1], 4e-05, tl.float64)
    tmp76 = tmp74 * tmp75
    tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
    tmp78 = tl.where(tmp2, tmp76, tmp77)
    tmp79 = tl.where(tmp2, tmp78, tmp30)
    tmp80 = tmp59 + tmp79
    tmp81 = x1
    tmp82 = tl.full([1], 1, tl.int64)
    tmp83 = tmp81 >= tmp82
    tmp84 = tmp83 & tmp19
    tmp85 = x1
    tmp86 = tl.full([1], 1, tl.int64)
    tmp87 = tmp85 >= tmp86
    tmp88 = tmp87 & tmp84
    tmp89 = tl.load(in_ptr0 + (x2), tmp88 & xmask, other=0.0)
    tmp90 = tl.full([1], 0.0, tl.float64)
    tmp91 = tl.where(tmp87, tmp89, tmp90)
    tmp92 = tl.full(tmp91.shape, 0.0, tmp91.dtype)
    tmp93 = tl.where(tmp84, tmp91, tmp92)
    tmp94 = tl.full([1], 0.0, tl.float64)
    tmp95 = tl.where(tmp83, tmp93, tmp94)
    tmp96 = tl.full([1], 15, tl.int64)
    tmp97 = tmp81 < tmp96
    tmp98 = tmp97 & tmp19
    tmp99 = tl.load(in_ptr5 + (x2), tmp98 & xmask, other=0.0)
    tmp100 = -tmp99
    tmp101 = tl.full(tmp100.shape, 0.0, tmp100.dtype)
    tmp102 = tl.where(tmp98, tmp100, tmp101)
    tmp103 = tl.where(tmp97, tmp102, tmp94)
    tmp104 = tmp95 + tmp103
    tmp105 = tl.load(in_ptr5 + ((-3) + x2), tmp84 & xmask, other=0.0)
    tmp106 = tl.where(tmp83, tmp105, tmp94)
    tmp107 = tmp104 + tmp106
    tmp108 = tl.full(tmp107.shape, 0.0, tmp107.dtype)
    tmp109 = tl.where(tmp19, tmp107, tmp108)
    tmp110 = tl.where(tmp18, tmp109, tmp21)
    tmp111 = tmp110 * tmp9
    tmp112 = tl.full(tmp111.shape, 0.0, tmp111.dtype)
    tmp113 = tl.where(tmp7, tmp111, tmp112)
    tmp114 = tl.where(tmp6, tmp113, tmp13)
    tmp115 = tmp80 + tmp114
    tmp116 = tl.full(tmp115.shape, 0.0, tmp115.dtype)
    tmp117 = tl.where(tmp2, tmp115, tmp116)
    tmp118 = tl.where(tmp2, tmp117, tmp30)
    tmp119 = tmp118 * tmp33
    tl.store(in_out_ptr0 + (x2), tmp119, xmask)
