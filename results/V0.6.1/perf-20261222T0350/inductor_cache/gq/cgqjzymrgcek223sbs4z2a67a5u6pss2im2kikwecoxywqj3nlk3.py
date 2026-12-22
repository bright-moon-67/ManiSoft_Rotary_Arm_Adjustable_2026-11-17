
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_atan2_clamp_min_diagonal_backward_div_expand_mul_neg_pow_select_select_backward_sqrt_sum_where_28', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 224, 'x': 2016}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_atan2_clamp_min_diagonal_backward_div_expand_mul_neg_pow_select_select_backward_sqrt_sum_where_28(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 3
    x1 = (xindex % 3)
    y0 = yindex
    x3 = xindex
    tmp6 = tl.load(in_ptr0 + (2 + 3*y0), ymask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr3 + (2 + 3*y0), ymask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr0 + (1 + 3*y0), ymask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr3 + (1 + 3*y0), ymask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr0 + (3*y0), ymask, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr3 + (3*y0), ymask, eviction_policy='evict_last')
    tmp0 = x2
    tmp1 = tl.full([1, 1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp3 = x1
    tmp4 = tl.full([1, 1], 0, tl.int32)
    tmp5 = tmp3 == tmp4
    tmp7 = -tmp6
    tmp9 = tmp7 * tmp8
    tmp12 = tl.full([1, 1], 2.0, tl.float64)
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 * tmp13
    tmp15 = tmp9 + tmp14
    tmp16 = tl.full([1, 1], 0.0, tl.float64)
    tmp17 = tl.where(tmp5, tmp15, tmp16)
    tmp18 = tl.where(tmp2, tmp17, tmp16)
    tmp19 = tmp0 == tmp4
    tmp20 = tl.full([1, 1], 2, tl.int32)
    tmp21 = tmp3 == tmp20
    tmp23 = -tmp22
    tmp24 = tmp23 * tmp8
    tmp26 = tmp25 * tmp12
    tmp27 = tmp10 * tmp26
    tmp28 = tmp24 + tmp27
    tmp29 = tl.where(tmp21, tmp28, tmp16)
    tmp30 = tl.where(tmp19, tmp29, tmp16)
    tmp31 = tmp18 + tmp30
    tmp32 = tmp0 == tmp20
    tmp33 = tmp3 == tmp1
    tmp35 = -tmp34
    tmp36 = tmp35 * tmp8
    tmp38 = tmp37 * tmp12
    tmp39 = tmp10 * tmp38
    tmp40 = tmp36 + tmp39
    tmp41 = tl.where(tmp33, tmp40, tmp16)
    tmp42 = tl.where(tmp32, tmp41, tmp16)
    tmp43 = tmp31 + tmp42
    tmp44 = tl.full([1, 1], 0.5, tl.float64)
    tmp45 = tmp43 * tmp44
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x3 + 9*y0), tmp45, xmask & ymask)
