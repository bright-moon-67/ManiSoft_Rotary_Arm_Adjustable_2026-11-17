
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 3, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3366912}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_div_linalg_vector_norm_mul_pow_slice_zeros_like_43(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x4 = xindex
    x1 = xindex // 3
    x2 = ((xindex // 3) % 15)
    x0 = (xindex % 3)
    x3 = xindex // 45
    tmp0 = tl.load(in_ptr0 + (x4), xmask)
    tmp1 = tl.load(in_ptr0 + (3*x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (1 + 3*x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr0 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr4 + (x0 + 3*x3), xmask, eviction_policy='evict_last')
    tmp2 = tmp1 * tmp1
    tmp4 = tmp3 * tmp3
    tmp5 = tmp2 + tmp4
    tmp7 = tmp6 * tmp6
    tmp8 = tmp5 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = (tmp0 / tmp9)
    tmp11 = x2
    tmp12 = tl.full([1], 0, tl.int64)
    tmp13 = tmp11 >= tmp12
    tmp14 = tl.full([1], 1, tl.int64)
    tmp15 = tmp11 < tmp14
    tmp16 = tl.full([1], 0.0, tl.float64)
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp15, tmp16, tmp17)
    tmp19 = tmp11 >= tmp14
    tmp20 = tl.full([1], 15, tl.int64)
    tmp21 = tmp11 < tmp20
    tmp22 = tl.load(in_ptr1 + (3 + x0 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, other=0.0)
    tmp23 = tl.load(in_ptr2 + (3 + x0 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, other=0.0)
    tmp24 = tl.full([1], 8e-05, tl.float64)
    tmp25 = tmp23 * tmp24
    tmp26 = tl.load(in_ptr3 + (3 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp27 = tmp26 * tmp26
    tmp28 = tl.load(in_ptr3 + (4 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tmp28 * tmp28
    tmp30 = tmp27 + tmp29
    tmp31 = tl.load(in_ptr3 + (5 + 3*((-1) + x2) + 45*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp32 = tmp31 * tmp31
    tmp33 = tmp30 + tmp32
    tmp34 = libdevice.sqrt(tmp33)
    tmp35 = tl.full([1], 50.76142131979695, tl.float64)
    tmp36 = tmp34 * tmp35
    tmp37 = tmp25 * tmp36
    tmp38 = tl.load(in_ptr4 + (x0 + 3*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp39 = (tmp37 / tmp38)
    tmp40 = tmp22 + tmp39
    tmp41 = tl.load(in_ptr5 + (x0 + 3*x3), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = libdevice.pow(tmp41, tmp36)
    tmp43 = tmp40 * tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp19, tmp43, tmp44)
    tmp46 = tl.where(tmp15, tmp18, tmp45)
    tmp48 = tmp47 * tmp46
    tmp49 = tl.full([1], 50.76142131979695, tl.float64)
    tmp50 = tmp9 * tmp49
    tmp51 = (tmp48 / tmp50)
    tl.store(out_ptr0 + (x4), tmp10, xmask)
    tl.store(out_ptr1 + (x4), tmp46, xmask)
    tl.store(out_ptr2 + (x4), tmp51, xmask)
