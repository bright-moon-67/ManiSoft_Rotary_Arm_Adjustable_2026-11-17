
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_pow_slice_sum_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 14, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 448}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_pow_slice_sum_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp12 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr2 + (3*x0), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr3 + (1 + x0), xmask)
    tmp19 = tl.load(in_ptr3 + (x0), xmask)
    tmp34 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr2 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp50 = tl.load(in_ptr2 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.load(in_ptr0 + (3 + 3*x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp4 = -tmp3
    tmp5 = tl.full(tmp4.shape, 0.0, tmp4.dtype)
    tmp6 = tl.where(tmp2, tmp4, tmp5)
    tmp7 = x0
    tmp8 = tl.full([1], 15, tl.int64)
    tmp9 = tmp7 < tmp8
    tmp10 = tl.load(in_ptr0 + (3*x0), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tmp6 + tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = -tmp13
    tmp17 = tl.full([1], 50.76142131979695, tl.float64)
    tmp18 = tmp16 * tmp17
    tmp20 = tmp19 * tmp17
    tmp21 = tmp18 + tmp20
    tmp22 = tl.full([1], 0.5, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp23 * tmp23
    tmp25 = tmp24 * tmp23
    tmp26 = (tmp15 / tmp25)
    tmp27 = tmp14 * tmp26
    tmp28 = tl.load(in_ptr0 + (4 + 3*x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = -tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp2, tmp29, tmp30)
    tmp32 = tl.load(in_ptr0 + (1 + 3*x0), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp33 = tmp31 + tmp32
    tmp35 = tmp33 + tmp34
    tmp36 = -tmp35
    tmp38 = (tmp37 / tmp25)
    tmp39 = tmp36 * tmp38
    tmp40 = tmp27 + tmp39
    tmp41 = tl.load(in_ptr0 + (5 + 3*x0), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = -tmp41
    tmp43 = tl.full(tmp42.shape, 0.0, tmp42.dtype)
    tmp44 = tl.where(tmp2, tmp42, tmp43)
    tmp45 = tl.load(in_ptr0 + (2 + 3*x0), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp46 = tmp44 + tmp45
    tmp48 = tmp46 + tmp47
    tmp49 = -tmp48
    tmp51 = (tmp50 / tmp25)
    tmp52 = tmp49 * tmp51
    tmp53 = tmp40 + tmp52
    tl.store(out_ptr0 + (x0), tmp53, xmask)
