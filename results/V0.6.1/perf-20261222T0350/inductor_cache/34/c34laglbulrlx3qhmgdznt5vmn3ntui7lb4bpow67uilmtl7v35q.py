
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_expand_linalg_vector_norm_mul_slice_sub_sum_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 491520}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_expand_linalg_vector_norm_mul_slice_sub_sum_25(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 15)
    x1 = xindex // 15
    x2 = xindex
    tmp51 = tl.load(in_ptr2 + (3 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp52 = tl.load(in_ptr2 + (3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp55 = tl.load(in_ptr2 + (4 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp56 = tl.load(in_ptr2 + (1 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp60 = tl.load(in_ptr2 + (5 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp61 = tl.load(in_ptr2 + (2 + 3*x0 + 48*x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x0
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp7 = tl.where(tmp4, tmp6, 0.0)
    tmp8 = tmp0 >= tmp3
    tmp9 = tl.full([1], 16, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (3*(x0) + 45*x1), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.where(tmp4, tmp7, tmp11)
    tmp13 = x0
    tmp14 = tmp13 >= tmp1
    tmp15 = tmp13 < tmp3
    tmp16 = tl.load(in_ptr0 + (0))
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK])
    tmp18 = tl.where(tmp15, tmp17, 0.0)
    tmp19 = tmp13 >= tmp3
    tmp20 = tmp13 < tmp9
    tmp21 = tl.load(in_ptr1 + (3*((-1) + x0) + 45*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp15, tmp18, tmp21)
    tmp23 = tmp12 - tmp22
    tmp24 = tmp23 * tmp23
    tmp25 = tl.load(in_ptr0 + (1))
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK])
    tmp27 = tl.where(tmp4, tmp26, 0.0)
    tmp28 = tl.load(in_ptr1 + (1 + 3*(x0) + 45*x1), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.where(tmp4, tmp27, tmp28)
    tmp30 = tl.load(in_ptr0 + (1))
    tmp31 = tl.broadcast_to(tmp30, [XBLOCK])
    tmp32 = tl.where(tmp15, tmp31, 0.0)
    tmp33 = tl.load(in_ptr1 + (1 + 3*((-1) + x0) + 45*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp34 = tl.where(tmp15, tmp32, tmp33)
    tmp35 = tmp29 - tmp34
    tmp36 = tmp35 * tmp35
    tmp37 = tmp24 + tmp36
    tmp38 = tl.load(in_ptr0 + (2))
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK])
    tmp40 = tl.where(tmp4, tmp39, 0.0)
    tmp41 = tl.load(in_ptr1 + (2 + 3*(x0) + 45*x1), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp42 = tl.where(tmp4, tmp40, tmp41)
    tmp43 = tl.load(in_ptr0 + (2))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp45 = tl.where(tmp15, tmp44, 0.0)
    tmp46 = tl.load(in_ptr1 + (2 + 3*((-1) + x0) + 45*x1), tmp19 & xmask, eviction_policy='evict_last', other=0.0)
    tmp47 = tl.where(tmp15, tmp45, tmp46)
    tmp48 = tmp42 - tmp47
    tmp49 = tmp48 * tmp48
    tmp50 = tmp37 + tmp49
    tmp53 = tmp51 - tmp52
    tmp54 = tmp23 * tmp53
    tmp57 = tmp55 - tmp56
    tmp58 = tmp35 * tmp57
    tmp59 = tmp54 + tmp58
    tmp62 = tmp60 - tmp61
    tmp63 = tmp48 * tmp62
    tmp64 = tmp59 + tmp63
    tl.store(out_ptr0 + (x2), tmp50, xmask)
    tl.store(out_ptr1 + (x2), tmp64, xmask)
