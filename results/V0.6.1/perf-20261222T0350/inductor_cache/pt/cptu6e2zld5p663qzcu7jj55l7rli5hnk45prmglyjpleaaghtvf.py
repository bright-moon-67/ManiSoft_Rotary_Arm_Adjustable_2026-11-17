
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_neg_pow_slice_6', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 13, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 4368}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_neg_pow_slice_6(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp11 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp17 = tl.load(in_ptr1 + (x2), xmask)
    tmp20 = tl.load(in_out_ptr1 + (x2), xmask)
    tmp22 = tl.load(in_ptr2 + (x2), xmask)
    tmp32 = tl.load(in_ptr3 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp35 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr4 + (x2), xmask)
    tmp0 = x1
    tmp1 = tl.full([1], 15, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = tl.load(in_ptr0 + (3*x1 + (((1 + x0) % 3))), tmp2 & xmask, other=0.0)
    tmp4 = 1 + x1
    tmp5 = tl.full([1], 0, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tl.load(in_ptr0 + (3 + 3*x1 + (((1 + x0) % 3))), tmp6 & xmask, other=0.0)
    tmp8 = tmp3 + tmp7
    tmp9 = tl.full([1], 0.009850000000000001, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 * tmp11
    tmp13 = tl.load(in_ptr0 + (3*x1 + (((2 + x0) % 3))), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp14 = tl.load(in_ptr0 + (3 + 3*x1 + (((2 + x0) % 3))), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp13 + tmp14
    tmp16 = tmp15 * tmp9
    tmp18 = tmp16 * tmp17
    tmp19 = tmp12 - tmp18
    tmp21 = tmp20 * tmp16
    tmp23 = tmp22 * tmp10
    tmp24 = tmp21 - tmp23
    tmp25 = tl.load(in_ptr0 + (3 + x2), tmp6 & xmask, other=0.0)
    tmp26 = -tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp6, tmp26, tmp27)
    tmp29 = tl.load(in_ptr0 + (x2), tmp2 & xmask, other=0.0)
    tmp30 = tmp28 + tmp29
    tmp31 = tmp30 + tmp19
    tmp33 = tl.full([1], 50.76142131979695, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp36 = tmp35 * tmp33
    tmp37 = tmp34 + tmp36
    tmp38 = tl.full([1], 0.5, tl.float64)
    tmp39 = tmp37 * tmp38
    tmp40 = tmp39 * tmp39
    tmp41 = tmp40 * tmp39
    tmp42 = (tmp31 / tmp41)
    tmp44 = tmp42 * tmp43
    tl.store(in_out_ptr0 + (x2), tmp19, xmask)
    tl.store(in_out_ptr1 + (x2), tmp24, xmask)
    tl.store(out_ptr0 + (x2), tmp44, xmask)
