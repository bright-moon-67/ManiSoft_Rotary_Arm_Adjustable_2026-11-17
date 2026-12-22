
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_view_19', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 14, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4296}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_eq_expand_masked_fill_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_view_19(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp6 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (3 + x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp7 = (tmp5 / tmp6)
    tmp8 = tmp4 + tmp7
    tmp10 = tl.full([1], 0.0, tl.float64)
    tmp11 = tmp6 == tmp10
    tmp14 = tmp12 - tmp13
    tmp15 = (tmp14 / tmp6)
    tmp16 = tl.where(tmp11, tmp10, tmp15)
    tmp17 = tmp9 * tmp16
    tmp18 = tmp8 + tmp17
    tmp19 = x1
    tmp20 = tl.full([1], 1, tl.int64)
    tmp21 = tmp19 >= tmp20
    tmp22 = tl.load(in_out_ptr1 + (x2), tmp21 & xmask, other=0.0)
    tmp23 = tl.load(in_ptr6 + (x2), tmp21 & xmask, other=0.0)
    tmp24 = tl.load(in_ptr3 + (x1), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.full([1], 50.76142131979695, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = (tmp23 / tmp26)
    tmp28 = tl.load(in_ptr7 + (x0), tmp21 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp27 * tmp28
    tmp30 = tmp22 + tmp29
    tmp31 = x1
    tmp32 = tl.full([1], 1, tl.int64)
    tmp33 = tmp31 >= tmp32
    tmp34 = tmp33 & tmp21
    tmp35 = tl.load(in_ptr8 + ((-3) + x2), tmp34 & xmask, other=0.0)
    tmp36 = tl.full([1], -4e-05, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp34, tmp37, tmp38)
    tmp40 = tl.full([1], 0.0, tl.float64)
    tmp41 = tl.where(tmp33, tmp39, tmp40)
    tmp42 = tmp30 + tmp41
    tmp43 = tl.load(in_ptr9 + ((-3) + x2), tmp34 & xmask, other=0.0)
    tmp44 = tmp43 * tmp36
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp34, tmp44, tmp45)
    tmp47 = tl.where(tmp33, tmp46, tmp40)
    tmp48 = tmp42 + tmp47
    tmp49 = tl.full(tmp48.shape, 0.0, tmp48.dtype)
    tmp50 = tl.where(tmp21, tmp48, tmp49)
    tmp51 = tl.where(tmp21, tmp50, tmp10)
    tl.store(in_out_ptr0 + (x2), tmp18, xmask)
    tl.store(in_out_ptr1 + (x2), tmp51, xmask)
