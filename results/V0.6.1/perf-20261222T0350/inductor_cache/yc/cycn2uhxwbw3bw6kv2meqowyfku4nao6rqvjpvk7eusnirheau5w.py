
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_expand_mul_neg_pow_rsub_select_sin_sqrt_squeeze_stack_unsqueeze_view_where_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1680}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_expand_mul_neg_pow_rsub_select_sin_sqrt_squeeze_stack_unsqueeze_view_where_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 42
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    x0 = (xindex % 3)
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), xmask)
    tmp38 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.full([1], 2.0, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp0 * tmp3
    tmp5 = x0
    tmp6 = tl.full([1], 0, tl.int64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp5 < tmp8
    tmp10 = tl.load(in_ptr2 + (7 + 9*x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.load(in_ptr2 + (5 + 9*x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = -tmp11
    tmp13 = tmp10 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp9, tmp13, tmp14)
    tmp16 = tmp5 >= tmp8
    tmp17 = tl.full([1], 2, tl.int64)
    tmp18 = tmp5 < tmp17
    tmp19 = tmp16 & tmp18
    tmp20 = tl.load(in_ptr2 + (2 + 9*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp21 = tl.load(in_ptr2 + (6 + 9*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = -tmp21
    tmp23 = tmp20 + tmp22
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp19, tmp23, tmp24)
    tmp26 = tmp5 >= tmp17
    tmp27 = tl.full([1], 3, tl.int64)
    tmp28 = tmp5 < tmp27
    tmp29 = tl.load(in_ptr2 + (3 + 9*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.load(in_ptr2 + (1 + 9*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp31 = -tmp30
    tmp32 = tmp29 + tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp26, tmp32, tmp33)
    tmp35 = tl.where(tmp19, tmp25, tmp34)
    tmp36 = tl.where(tmp9, tmp15, tmp35)
    tmp37 = tmp4 + tmp36
    tmp39 = tmp38 * tmp3
    tmp40 = tl.load(in_ptr4 + (7 + 9*x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp41 = tl.load(in_ptr4 + (5 + 9*x1), tmp9 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = -tmp41
    tmp43 = tmp40 + tmp42
    tmp44 = tl.full(tmp43.shape, 0.0, tmp43.dtype)
    tmp45 = tl.where(tmp9, tmp43, tmp44)
    tmp46 = tl.load(in_ptr4 + (2 + 9*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tl.load(in_ptr4 + (6 + 9*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp48 = -tmp47
    tmp49 = tmp46 + tmp48
    tmp50 = tl.full(tmp49.shape, 0.0, tmp49.dtype)
    tmp51 = tl.where(tmp19, tmp49, tmp50)
    tmp52 = tl.load(in_ptr4 + (3 + 9*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp53 = tl.load(in_ptr4 + (1 + 9*x1), tmp26 & xmask, eviction_policy='evict_last', other=0.0)
    tmp54 = -tmp53
    tmp55 = tmp52 + tmp54
    tmp56 = tl.full(tmp55.shape, 0.0, tmp55.dtype)
    tmp57 = tl.where(tmp26, tmp55, tmp56)
    tmp58 = tl.where(tmp19, tmp51, tmp57)
    tmp59 = tl.where(tmp9, tmp45, tmp58)
    tmp60 = tmp39 + tmp59
    tl.store(out_ptr0 + (x2), tmp37, xmask)
    tl.store(out_ptr1 + (x2), tmp60, xmask)
