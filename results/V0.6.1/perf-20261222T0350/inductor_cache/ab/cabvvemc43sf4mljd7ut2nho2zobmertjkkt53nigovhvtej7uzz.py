
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_out_ptr2': '*fp64', 'in_out_ptr3': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_linalg_cross_mul_slice_slice_backward_squeeze_view_5', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 4, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 7560}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_linalg_cross_mul_slice_slice_backward_squeeze_view_5(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp8 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x2), xmask)
    tmp11 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp17 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp20 = tl.load(in_ptr4 + (x2), xmask)
    tmp23 = tl.load(in_ptr5 + (x2), xmask)
    tmp25 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_out_ptr2 + (x2), xmask)
    tmp29 = tl.load(in_ptr7 + (x2), xmask)
    tmp54 = tl.load(in_ptr10 + (x2), xmask)
    tmp56 = tl.load(in_out_ptr3 + (x2), xmask)
    tmp58 = tl.load(in_ptr11 + (x2), xmask)
    tmp2 = tl.full([1], 50.76142131979695, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = (tmp0 / tmp3)
    tmp6 = tmp4 * tmp5
    tmp9 = tmp7 * tmp8
    tmp12 = tmp10 * tmp11
    tmp13 = tmp9 - tmp12
    tmp14 = tmp6 + tmp13
    tmp15 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp16 = tmp11 * tmp15
    tmp18 = tmp16 * tmp17
    tmp19 = tmp8 * tmp15
    tmp21 = tmp19 * tmp20
    tmp22 = tmp18 - tmp21
    tmp24 = tmp22 + tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp27 * tmp19
    tmp30 = tmp29 * tmp16
    tmp31 = tmp28 - tmp30
    tmp32 = tmp26 * tmp3
    tmp33 = tmp31 + tmp32
    tmp34 = x1
    tmp35 = tl.full([1], 1, tl.int64)
    tmp36 = tmp34 >= tmp35
    tmp37 = tl.load(in_ptr8 + (x2), tmp36 & xmask, other=0.0)
    tmp38 = x1
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 >= tmp39
    tmp41 = tmp40 & tmp36
    tmp42 = tl.load(in_ptr9 + ((-3) + x2), tmp41 & xmask, other=0.0)
    tmp43 = tl.full([1], -4e-05, tl.float64)
    tmp44 = tmp42 * tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp41, tmp44, tmp45)
    tmp47 = tl.full([1], 0.0, tl.float64)
    tmp48 = tl.where(tmp40, tmp46, tmp47)
    tmp49 = tmp37 + tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp36, tmp49, tmp50)
    tmp52 = tl.full([1], 0.0, tl.float64)
    tmp53 = tl.where(tmp36, tmp51, tmp52)
    tmp55 = tmp53 * tmp54
    tmp57 = tmp11 * tmp56
    tmp59 = tmp8 * tmp58
    tmp60 = tmp57 - tmp59
    tmp61 = tmp55 + tmp60
    tl.store(in_out_ptr0 + (x2), tmp14, xmask)
    tl.store(in_out_ptr1 + (x2), tmp26, xmask)
    tl.store(in_out_ptr2 + (x2), tmp33, xmask)
    tl.store(in_out_ptr3 + (x2), tmp61, xmask)
