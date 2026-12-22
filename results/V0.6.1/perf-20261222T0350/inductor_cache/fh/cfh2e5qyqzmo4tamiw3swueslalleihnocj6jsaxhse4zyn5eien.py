
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 17, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3612672}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_linalg_vector_norm_mul_squeeze_sub_view_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x2 = xindex // 45
    x3 = (xindex % 45)
    x4 = xindex // 3
    x5 = xindex
    tmp22 = tl.load(in_ptr2 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp23 = tl.load(in_ptr3 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr2 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr3 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp32 = tl.load(in_ptr4 + (3*x2 + (((1 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (3*x4 + (((1 + x0) % 3))), xmask)
    tmp35 = tl.load(in_ptr6 + (x4), xmask, eviction_policy='evict_last')
    tmp40 = tl.load(in_ptr5 + (3*x4 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr4 + (3*x2 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr4 + (x0 + 3*x2), xmask, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr5 + (x5), xmask)
    tmp52 = tl.load(in_ptr7 + (x4), xmask, eviction_policy='evict_last')
    tmp58 = tl.load(in_ptr8 + (x5), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 14, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 3*(x1) + 42*x2), tmp4 & xmask, other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 15, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tl.full([1], 0.0, tl.float64)
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp6, tmp9, tmp10)
    tmp12 = tl.where(tmp4, tmp5, tmp11)
    tmp13 = (-1) + x1
    tmp14 = tmp13 >= tmp1
    tmp15 = tl.load(in_ptr0 + ((-3) + x3 + 42*x2), tmp14 & xmask, other=0.0)
    tmp16 = tmp12 - tmp15
    tmp17 = tl.load(in_ptr1 + ((-3) + x3 + 42*x2), tmp14 & xmask, other=0.0)
    tmp18 = tmp16 + tmp17
    tmp19 = tl.load(in_ptr1 + (x0 + 3*(x1) + 42*x2), tmp4 & xmask, other=0.0)
    tmp20 = tl.where(tmp4, tmp19, tmp11)
    tmp21 = tmp18 + tmp20
    tmp24 = tmp22 * tmp23
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 - tmp27
    tmp29 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tmp21 + tmp30
    tmp34 = tmp32 * tmp33
    tmp36 = libdevice.sqrt(tmp35)
    tmp37 = tl.full([1], 50.76142131979695, tl.float64)
    tmp38 = tmp36 * tmp37
    tmp39 = (tmp34 / tmp38)
    tmp41 = tmp39 * tmp40
    tmp43 = tmp42 * tmp40
    tmp44 = (tmp43 / tmp38)
    tmp45 = tmp44 * tmp33
    tmp46 = tmp41 - tmp45
    tmp47 = tmp31 + tmp46
    tmp50 = tmp48 * tmp49
    tmp51 = (tmp50 / tmp38)
    tmp53 = tmp36 * tmp29
    tmp54 = (tmp52 / tmp53)
    tmp55 = tmp51 * tmp54
    tmp56 = (tmp55 / tmp38)
    tmp57 = tmp47 + tmp56
    tmp59 = (tmp58 / tmp38)
    tl.store(in_out_ptr0 + (x5), tmp57, xmask)
    tl.store(out_ptr0 + (x3 + 48*x2), tmp59, xmask)
