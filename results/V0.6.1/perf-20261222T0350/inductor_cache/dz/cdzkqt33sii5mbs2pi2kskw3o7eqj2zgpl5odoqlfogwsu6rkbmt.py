
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_neg_pow_slice_51', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 3048}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_linalg_cross_mul_neg_pow_slice_51(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp34 = tl.load(in_ptr4 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp35 = tl.load(in_ptr5 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp42 = tl.load(in_ptr4 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp50 = tl.load(in_ptr7 + (3*x1 + (((1 + x0) % 3))), xmask)
    tmp52 = tl.load(in_ptr7 + (3*x1 + (((2 + x0) % 3))), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr3 + (1 + x1), xmask, eviction_policy='evict_last')
    tmp57 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp65 = tl.load(in_ptr8 + (x2), xmask)
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (3 + x2), tmp2 & xmask, other=0.0)
    tmp4 = tl.load(in_ptr1 + (3 + x2), tmp2 & xmask, other=0.0)
    tmp5 = tmp3 * tmp4
    tmp6 = tl.load(in_ptr2 + (x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tl.load(in_ptr3 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.full([1], 50.76142131979695, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp7 * tmp10
    tmp12 = tl.full([1], 8e-05, tl.float64)
    tmp13 = tmp11 * tmp12
    tmp14 = -tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp2, tmp14, tmp15)
    tmp17 = x1
    tmp18 = tl.full([1], 15, tl.int64)
    tmp19 = tmp17 < tmp18
    tmp20 = tl.load(in_ptr0 + (x2), tmp19 & xmask, other=0.0)
    tmp21 = tl.load(in_ptr1 + (x2), tmp19 & xmask, other=0.0)
    tmp22 = tmp20 * tmp21
    tmp23 = tl.load(in_ptr2 + (x0), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp24 = (tmp22 / tmp23)
    tmp25 = tl.load(in_ptr3 + (x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp26 = tl.full([1], 50.76142131979695, tl.float64)
    tmp27 = tmp25 * tmp26
    tmp28 = tmp24 * tmp27
    tmp29 = tl.full([1], 8e-05, tl.float64)
    tmp30 = tmp28 * tmp29
    tmp31 = tl.full(tmp30.shape, 0.0, tmp30.dtype)
    tmp32 = tl.where(tmp19, tmp30, tmp31)
    tmp33 = tmp16 + tmp32
    tmp37 = tmp35 * tmp36
    tmp38 = -tmp37
    tmp39 = tl.full([1], 50.76142131979695, tl.float64)
    tmp40 = tmp38 * tmp39
    tmp41 = tmp34 * tmp40
    tmp44 = tmp43 * tmp36
    tmp45 = -tmp44
    tmp46 = tmp45 * tmp39
    tmp47 = tmp42 * tmp46
    tmp48 = tmp41 - tmp47
    tmp49 = tmp33 + tmp48
    tmp51 = tmp50 * tmp42
    tmp53 = tmp52 * tmp34
    tmp54 = tmp51 - tmp53
    tmp56 = tmp55 * tmp39
    tmp58 = tmp57 * tmp39
    tmp59 = tmp56 + tmp58
    tmp60 = tl.full([1], 0.5, tl.float64)
    tmp61 = tmp59 * tmp60
    tmp62 = tmp61 * tmp61
    tmp63 = tmp62 * tmp61
    tmp64 = (tmp49 / tmp63)
    tmp66 = tmp64 * tmp65
    tmp67 = tmp54 + tmp66
    tmp68 = tmp67 * tmp39
    tl.store(out_ptr0 + (x2), tmp49, xmask)
    tl.store(out_ptr1 + (x2), tmp68, xmask)
