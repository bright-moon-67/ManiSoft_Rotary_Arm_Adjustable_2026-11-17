
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 56, 'x': 1008}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_diagonal_backward_div_expand_ge_mul_pow_scalar_tensor_select_select_backward_sum_where_14(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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
    tmp7 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (2 + 3*y0), ymask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr0 + (1 + 3*y0), ymask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr2 + (1 + 3*y0), ymask, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr0 + (3*y0), ymask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr2 + (3*y0), ymask, eviction_policy='evict_last')
    tmp0 = x2
    tmp1 = tl.full([1, 1], 1, tl.int32)
    tmp2 = tmp0 == tmp1
    tmp3 = x1
    tmp4 = tl.full([1, 1], 0, tl.int32)
    tmp5 = tmp3 == tmp4
    tmp9 = tl.full([1, 1], 2.0, tl.float32)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp7 * tmp10
    tmp12 = tmp6 + tmp11
    tmp13 = tl.full([1, 1], 0.0, tl.float32)
    tmp14 = tl.where(tmp5, tmp12, tmp13)
    tmp15 = tl.where(tmp2, tmp14, tmp13)
    tmp16 = tmp0 == tmp4
    tmp17 = tl.full([1, 1], 2, tl.int32)
    tmp18 = tmp3 == tmp17
    tmp21 = tmp20 * tmp9
    tmp22 = tmp7 * tmp21
    tmp23 = tmp19 + tmp22
    tmp24 = tl.where(tmp18, tmp23, tmp13)
    tmp25 = tl.where(tmp16, tmp24, tmp13)
    tmp26 = tmp15 + tmp25
    tmp27 = tmp0 == tmp17
    tmp28 = tmp3 == tmp1
    tmp31 = tmp30 * tmp9
    tmp32 = tmp7 * tmp31
    tmp33 = tmp29 + tmp32
    tmp34 = tl.where(tmp28, tmp33, tmp13)
    tmp35 = tl.where(tmp27, tmp34, tmp13)
    tmp36 = tmp26 + tmp35
    tl.store(out_ptr0 + (x3 + 9*y0), tmp36, xmask & ymask)
