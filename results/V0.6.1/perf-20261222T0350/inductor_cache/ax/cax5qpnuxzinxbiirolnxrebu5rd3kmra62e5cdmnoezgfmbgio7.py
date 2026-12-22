
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3408}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_slice_slice_backward_sub_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp20 = tl.load(in_ptr2 + (0))
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK])
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp2
    tmp8 = tl.load(in_ptr1 + (x2), tmp7 & xmask, other=0.0)
    tmp9 = tl.full([1], 4e-05, tl.float64)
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
    tmp22 = tmp19 * tmp21
    tmp23 = tl.full([1], 15, tl.int64)
    tmp24 = tmp0 < tmp23
    tmp25 = tl.load(in_ptr3 + (x1), tmp24 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tl.load(in_ptr4 + (x1), tmp24 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = (tmp25 / tmp26)
    tmp28 = tl.load(in_ptr5 + (3 + x2), tmp24 & xmask, other=0.0)
    tmp29 = tl.load(in_ptr5 + (x2), tmp24 & xmask, other=0.0)
    tmp30 = tmp28 - tmp29
    tmp31 = tmp27 * tmp30
    tmp32 = -tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp24, tmp32, tmp33)
    tmp35 = tl.where(tmp24, tmp34, tmp18)
    tmp36 = tmp22 + tmp35
    tmp37 = tl.load(in_ptr3 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp38 = tl.load(in_ptr4 + ((-1) + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = (tmp37 / tmp38)
    tmp40 = tl.load(in_ptr5 + (x2), tmp2 & xmask, other=0.0)
    tmp41 = tl.load(in_ptr5 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp42 = tmp40 - tmp41
    tmp43 = tmp39 * tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp2, tmp43, tmp44)
    tmp46 = tl.where(tmp2, tmp45, tmp18)
    tmp47 = tmp36 + tmp46
    tmp48 = x1
    tmp49 = tl.full([1], 1, tl.int64)
    tmp50 = tmp48 >= tmp49
    tmp51 = tmp50 & tmp7
    tmp52 = tl.load(in_ptr1 + (x2), tmp51 & xmask, other=0.0)
    tmp53 = tl.full([1], 0.0, tl.float64)
    tmp54 = tl.where(tmp50, tmp52, tmp53)
    tmp55 = tl.full([1], 15, tl.int64)
    tmp56 = tmp48 < tmp55
    tmp57 = tmp56 & tmp7
    tmp58 = tl.load(in_ptr6 + (x2), tmp57 & xmask, other=0.0)
    tmp59 = -tmp58
    tmp60 = tl.full(tmp59.shape, 0.0, tmp59.dtype)
    tmp61 = tl.where(tmp57, tmp59, tmp60)
    tmp62 = tl.where(tmp56, tmp61, tmp53)
    tmp63 = tmp54 + tmp62
    tmp64 = tl.load(in_ptr6 + ((-3) + x2), tmp51 & xmask, other=0.0)
    tmp65 = tl.where(tmp50, tmp64, tmp53)
    tmp66 = tmp63 + tmp65
    tmp67 = tmp66 * tmp9
    tmp68 = tl.full(tmp67.shape, 0.0, tmp67.dtype)
    tmp69 = tl.where(tmp7, tmp67, tmp68)
    tmp70 = tl.where(tmp6, tmp69, tmp13)
    tmp71 = tmp47 + tmp70
    tmp72 = x1
    tmp73 = tl.full([1], 1, tl.int64)
    tmp74 = tmp72 >= tmp73
    tmp75 = tmp74 & tmp51
    tmp76 = tl.load(in_ptr1 + (x2), tmp75 & xmask, other=0.0)
    tmp77 = tl.full([1], 0.0, tl.float64)
    tmp78 = tl.where(tmp74, tmp76, tmp77)
    tmp79 = tl.full([1], 15, tl.int64)
    tmp80 = tmp72 < tmp79
    tmp81 = tmp80 & tmp51
    tmp82 = tl.load(in_ptr6 + (x2), tmp81 & xmask, other=0.0)
    tmp83 = -tmp82
    tmp84 = tl.full(tmp83.shape, 0.0, tmp83.dtype)
    tmp85 = tl.where(tmp81, tmp83, tmp84)
    tmp86 = tl.where(tmp80, tmp85, tmp77)
    tmp87 = tmp78 + tmp86
    tmp88 = tl.load(in_ptr6 + ((-3) + x2), tmp75 & xmask, other=0.0)
    tmp89 = tl.where(tmp74, tmp88, tmp77)
    tmp90 = tmp87 + tmp89
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp51, tmp90, tmp91)
    tmp93 = tl.where(tmp50, tmp92, tmp53)
    tmp94 = tmp93 * tmp9
    tmp95 = tl.full(tmp94.shape, 0.0, tmp94.dtype)
    tmp96 = tl.where(tmp7, tmp94, tmp95)
    tmp97 = tl.where(tmp6, tmp96, tmp13)
    tmp98 = tmp71 + tmp97
    tmp99 = tl.full(tmp98.shape, 0.0, tmp98.dtype)
    tmp100 = tl.where(tmp2, tmp98, tmp99)
    tmp101 = tl.where(tmp2, tmp100, tmp18)
    tl.store(in_out_ptr0 + (x2), tmp101, xmask)
