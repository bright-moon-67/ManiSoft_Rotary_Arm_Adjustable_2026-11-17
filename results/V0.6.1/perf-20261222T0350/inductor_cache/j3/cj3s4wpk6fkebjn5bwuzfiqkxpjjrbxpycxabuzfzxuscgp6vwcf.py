
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 13, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp20 = tl.load(in_ptr2 + (x2), xmask)
    tmp22 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr1 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp9 = tl.full([1], -4e-05, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp7, tmp10, tmp11)
    tmp13 = tl.full([1], 0.0, tl.float64)
    tmp14 = tl.where(tmp6, tmp12, tmp13)
    tmp15 = tmp3 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp2, tmp15, tmp16)
    tmp18 = tl.full([1], 0.0, tl.float64)
    tmp19 = tl.where(tmp2, tmp17, tmp18)
    tmp21 = tmp19 * tmp20
    tmp23 = (tmp21 / tmp22)
    tmp25 = tl.full([1], 50.76142131979695, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 * tmp26
    tmp28 = tl.full([1], 8e-05, tl.float64)
    tmp29 = tmp27 * tmp28
    tmp30 = 1 + x1
    tmp31 = tl.full([1], 0, tl.int64)
    tmp32 = tmp30 >= tmp31
    tmp33 = 1 + x1
    tmp34 = tl.full([1], 1, tl.int64)
    tmp35 = tmp33 >= tmp34
    tmp36 = tmp35 & tmp32
    tmp37 = tl.load(in_ptr5 + (3 + x2), tmp36 & xmask, other=0.0)
    tmp38 = 1 + x1
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 >= tmp39
    tmp41 = tmp40 & tmp36
    tmp42 = tl.load(in_ptr6 + (3 + x2), tmp41 & xmask, other=0.0)
    tmp43 = tl.full([1], 4e-05, tl.float64)
    tmp44 = tmp42 * tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp41, tmp44, tmp45)
    tmp47 = tl.full([1], 0.0, tl.float64)
    tmp48 = tl.where(tmp40, tmp46, tmp47)
    tmp49 = tmp37 + tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp36, tmp49, tmp50)
    tmp52 = tl.full([1], 0.0, tl.float64)
    tmp53 = tl.where(tmp35, tmp51, tmp52)
    tmp54 = tl.load(in_ptr7 + (0))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp56 = tl.where(tmp32, tmp55, 0.0)
    tmp57 = tmp53 * tmp56
    tmp58 = tl.full([1], 8e-05, tl.float64)
    tmp59 = tmp57 * tmp58
    tmp60 = tl.load(in_ptr8 + (1 + x1), tmp32 & xmask, eviction_policy='evict_last', other=0.0)
    tmp61 = (tmp59 / tmp60)
    tmp62 = -tmp61
    tmp63 = tl.full(tmp62.shape, 0.0, tmp62.dtype)
    tmp64 = tl.where(tmp32, tmp62, tmp63)
    tmp65 = tl.full([1], 16, tl.int64)
    tmp66 = tmp0 < tmp65
    tmp67 = x1
    tmp68 = tl.full([1], 1, tl.int64)
    tmp69 = tmp67 >= tmp68
    tmp70 = tmp69 & tmp66
    tmp71 = tl.load(in_ptr5 + (x2), tmp70 & xmask, other=0.0)
    tmp72 = x1
    tmp73 = tl.full([1], 1, tl.int64)
    tmp74 = tmp72 >= tmp73
    tmp75 = tmp74 & tmp70
    tmp76 = tl.load(in_ptr6 + (x2), tmp75 & xmask, other=0.0)
    tmp77 = tl.full([1], 4e-05, tl.float64)
    tmp78 = tmp76 * tmp77
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp75, tmp78, tmp79)
    tmp81 = tl.full([1], 0.0, tl.float64)
    tmp82 = tl.where(tmp74, tmp80, tmp81)
    tmp83 = tmp71 + tmp82
    tmp84 = tl.full(tmp83.shape, 0.0, tmp83.dtype)
    tmp85 = tl.where(tmp70, tmp83, tmp84)
    tmp86 = tl.full([1], 0.0, tl.float64)
    tmp87 = tl.where(tmp69, tmp85, tmp86)
    tmp88 = tl.load(in_ptr7 + (0))
    tmp89 = tl.broadcast_to(tmp88, [XBLOCK])
    tmp90 = tl.where(tmp66, tmp89, 0.0)
    tmp91 = tmp87 * tmp90
    tmp92 = tl.full([1], 8e-05, tl.float64)
    tmp93 = tmp91 * tmp92
    tmp94 = tl.load(in_ptr8 + (x1), tmp66 & xmask, eviction_policy='evict_last', other=0.0)
    tmp95 = (tmp93 / tmp94)
    tmp96 = tl.full(tmp95.shape, 0.0, tmp95.dtype)
    tmp97 = tl.where(tmp66, tmp95, tmp96)
    tmp98 = tmp64 + tmp97
    tmp99 = (tmp98 / tmp26)
    tl.store(out_ptr0 + (x2), tmp29, xmask)
    tl.store(out_ptr1 + (x2), tmp98, xmask)
    tl.store(out_ptr2 + (x2), tmp99, xmask)
