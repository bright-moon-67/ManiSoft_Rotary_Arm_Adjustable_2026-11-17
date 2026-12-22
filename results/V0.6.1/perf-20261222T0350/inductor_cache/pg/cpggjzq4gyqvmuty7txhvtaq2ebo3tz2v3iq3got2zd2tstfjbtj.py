
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_expand_mul_neg_pow_select_backward_slice_slice_backward_squeeze_unsqueeze_48', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2820}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_expand_mul_neg_pow_select_backward_slice_slice_backward_squeeze_unsqueeze_48(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 3)
    x1 = xindex // 3
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp16 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp2 = tmp0 * tmp1
    tmp4 = (tmp2 / tmp3)
    tmp6 = tl.full([1], 50.76142131979695, tl.float32)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp4 * tmp7
    tmp9 = tl.full([1], 8e-05, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = (tmp10 / tmp7)
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tmp17 = tmp2 + tmp16
    tmp18 = (tmp15 / tmp7)
    tmp19 = tmp18 * tmp3
    tmp20 = tmp17 + tmp19
    tmp21 = x1
    tmp22 = tl.full([1], 1, tl.int64)
    tmp23 = tmp21 >= tmp22
    tmp24 = tl.load(in_ptr5 + ((-1) + x1), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr6 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp26 = tl.full([1], 2.0, tl.float32)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 * tmp27
    tmp29 = tl.load(in_ptr7 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp30 = tmp28 + tmp29
    tmp31 = tl.full([1], -4e-05, tl.float32)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp23, tmp32, tmp33)
    tmp35 = tl.full([1], 0.0, tl.float32)
    tmp36 = tl.where(tmp23, tmp34, tmp35)
    tmp37 = tmp20 + tmp36
    tmp38 = x0
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 >= tmp39
    tmp41 = tmp40 & tmp23
    tmp42 = tl.load(in_ptr8 + ((-4) + x2), tmp41 & xmask, other=0.0)
    tmp43 = tl.load(in_ptr3 + (x1), tmp41 & xmask, eviction_policy='evict_last', other=0.0)
    tmp44 = tl.full([1], 50.76142131979695, tl.float32)
    tmp45 = tmp43 * tmp44
    tmp46 = tl.load(in_ptr3 + ((-1) + x1), tmp41 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tmp46 * tmp44
    tmp48 = tmp45 + tmp47
    tmp49 = tl.full([1], 0.5, tl.float32)
    tmp50 = tmp48 * tmp49
    tmp51 = tmp50 * tmp50
    tmp52 = tmp51 * tmp50
    tmp53 = (tmp42 / tmp52)
    tmp54 = tl.load(in_ptr9 + ((-4) + x2), tmp41 & xmask, other=0.0)
    tmp55 = tmp53 * tmp54
    tmp56 = -tmp55
    tmp57 = tmp56 * tmp49
    tmp58 = tl.full(tmp57.shape, 0.0, tmp57.dtype)
    tmp59 = tl.where(tmp41, tmp57, tmp58)
    tmp60 = tl.full([1], 0.0, tl.float32)
    tmp61 = tl.where(tmp40, tmp59, tmp60)
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp23, tmp61, tmp62)
    tmp64 = tl.where(tmp23, tmp63, tmp35)
    tmp65 = tl.full([1], 14, tl.int64)
    tmp66 = tmp21 < tmp65
    tmp67 = x0
    tmp68 = tl.full([1], 1, tl.int64)
    tmp69 = tmp67 >= tmp68
    tmp70 = tmp69 & tmp66
    tmp71 = tl.load(in_ptr8 + ((-1) + x2), tmp70 & xmask, other=0.0)
    tmp72 = tl.load(in_ptr3 + (1 + x1), tmp70 & xmask, eviction_policy='evict_last', other=0.0)
    tmp73 = tl.full([1], 50.76142131979695, tl.float32)
    tmp74 = tmp72 * tmp73
    tmp75 = tl.load(in_ptr3 + (x1), tmp70 & xmask, eviction_policy='evict_last', other=0.0)
    tmp76 = tmp75 * tmp73
    tmp77 = tmp74 + tmp76
    tmp78 = tl.full([1], 0.5, tl.float32)
    tmp79 = tmp77 * tmp78
    tmp80 = tmp79 * tmp79
    tmp81 = tmp80 * tmp79
    tmp82 = (tmp71 / tmp81)
    tmp83 = tl.load(in_ptr9 + ((-1) + x2), tmp70 & xmask, other=0.0)
    tmp84 = tmp82 * tmp83
    tmp85 = -tmp84
    tmp86 = tmp85 * tmp78
    tmp87 = tl.full(tmp86.shape, 0.0, tmp86.dtype)
    tmp88 = tl.where(tmp70, tmp86, tmp87)
    tmp89 = tl.full([1], 0.0, tl.float32)
    tmp90 = tl.where(tmp69, tmp88, tmp89)
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp66, tmp90, tmp91)
    tmp93 = tl.where(tmp66, tmp92, tmp35)
    tmp94 = tmp64 + tmp93
    tl.store(in_out_ptr0 + (x2), tmp15, xmask)
    tl.store(in_out_ptr1 + (x2), tmp37, xmask)
    tl.store(out_ptr0 + (x2), tmp94, xmask)
