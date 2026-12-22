
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr8': '*fp64', 'out_ptr9': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_pow_squeeze_sub_view_22', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 19, 'num_store': 12, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 11112}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_pow_squeeze_sub_view_22(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    x0 = (xindex % 3)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr1 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp6 = tl.load(in_ptr2 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr1 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp37 = tl.load(in_ptr5 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp38 = tl.load(in_ptr6 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr5 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp40 = tl.load(in_ptr6 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp45 = tl.load(in_ptr5 + (x2), xmask)
    tmp46 = tl.load(in_ptr7 + (x1), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr6 + (x2), xmask)
    tmp54 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], 50.76142131979695, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = (tmp0 / tmp3)
    tmp9 = x1
    tmp10 = tl.full([1], 0, tl.int64)
    tmp11 = tmp9 >= tmp10
    tmp12 = tl.full([1], 14, tl.int64)
    tmp13 = tmp9 < tmp12
    tmp14 = tl.load(in_ptr3 + (x0 + 3*(x1)), tmp13 & xmask, other=0.0)
    tmp15 = tmp9 >= tmp12
    tmp16 = tl.full([1], 15, tl.int64)
    tmp17 = tmp9 < tmp16
    tmp18 = tl.full([1], 0.0, tl.float64)
    tmp19 = tl.full(tmp18.shape, 0.0, tmp18.dtype)
    tmp20 = tl.where(tmp15, tmp18, tmp19)
    tmp21 = tl.where(tmp13, tmp14, tmp20)
    tmp22 = (-1) + x1
    tmp23 = tmp22 >= tmp10
    tmp24 = tl.load(in_ptr3 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp25 = tmp21 - tmp24
    tmp26 = tl.load(in_ptr4 + ((-3) + x2), tmp23 & xmask, other=0.0)
    tmp27 = tmp25 + tmp26
    tmp28 = tl.load(in_ptr4 + (x0 + 3*(x1)), tmp13 & xmask, other=0.0)
    tmp29 = tl.where(tmp13, tmp28, tmp20)
    tmp30 = tmp27 + tmp29
    tmp31 = tmp5 * tmp6
    tmp32 = tmp7 * tmp8
    tmp33 = tmp31 - tmp32
    tmp34 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp35 = tmp33 * tmp34
    tmp36 = tmp30 + tmp35
    tmp41 = tmp37 * tmp38
    tmp42 = tmp39 * tmp40
    tmp43 = tmp41 - tmp42
    tmp44 = tmp36 + tmp43
    tmp47 = tmp45 * tmp46
    tmp48 = (tmp47 / tmp3)
    tmp49 = tmp44 + tmp48
    tmp50 = tl.full([1], 8e-05, tl.float64)
    tmp51 = tmp49 * tmp50
    tmp53 = tmp51 * tmp3
    tmp55 = (tmp53 / tmp54)
    tmp56 = tmp52 + tmp55
    tmp58 = libdevice.pow(tmp57, tmp3)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
    tl.store(out_ptr0 + (x2), tmp5, xmask)
    tl.store(out_ptr1 + (x2), tmp6, xmask)
    tl.store(out_ptr2 + (x2), tmp7, xmask)
    tl.store(out_ptr3 + (x2), tmp8, xmask)
    tl.store(out_ptr4 + (x2), tmp37, xmask)
    tl.store(out_ptr5 + (x2), tmp38, xmask)
    tl.store(out_ptr6 + (x2), tmp39, xmask)
    tl.store(out_ptr7 + (x2), tmp40, xmask)
    tl.store(in_out_ptr1 + (x2), tmp51, xmask)
    tl.store(out_ptr8 + (x2), tmp56, xmask)
    tl.store(out_ptr9 + (x2), tmp58, xmask)
