
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 126, 'x': 4032}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_eye_mul_pow_rsub_sin_sqrt_sum_unsqueeze_view_where_25(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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
    tmp6 = tl.load(in_ptr0 + (y0), ymask, eviction_policy='evict_last').to(tl.int1)
    tmp7 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr2 + (x3 + 9*y0), xmask & ymask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr3 + (x3 + 9*y0), xmask & ymask, eviction_policy='evict_last')
    tmp0 = x2
    tmp1 = tmp0.to(tl.int16).to(tl.uint8)
    tmp2 = x1
    tmp3 = tmp2.to(tl.int16).to(tl.uint8)
    tmp4 = tmp1 == tmp3
    tmp5 = tmp4.to(tl.float64)
    tmp8 = tl.full([1, 1], 0.16666666666666666, tl.float64)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.full([1, 1], 1.0, tl.float64)
    tmp11 = tmp10 - tmp9
    tmp12 = tmp7 * tmp7
    tmp13 = tl.full([1, 1], 0.008333333333333333, tl.float64)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp11 + tmp14
    tmp16 = tl.full([1, 1], 1e-06, tl.float64)
    tmp17 = triton_helpers.maximum(tmp7, tmp16)
    tmp18 = libdevice.sqrt(tmp17)
    tmp19 = libdevice.sin(tmp18)
    tmp20 = (tmp19 / tmp18)
    tmp21 = tl.where(tmp6, tmp15, tmp20)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp5 + tmp23
    tmp25 = tl.full([1, 1], 0.041666666666666664, tl.float64)
    tmp26 = tmp7 * tmp25
    tmp27 = tl.full([1, 1], 0.5, tl.float64)
    tmp28 = tmp27 - tmp26
    tmp29 = tl.full([1, 1], 0.001388888888888889, tl.float64)
    tmp30 = tmp12 * tmp29
    tmp31 = tmp28 + tmp30
    tmp32 = tmp18 * tmp27
    tmp33 = libdevice.sin(tmp32)
    tmp34 = (tmp33 / tmp18)
    tmp35 = tmp34 * tmp34
    tmp36 = tl.full([1, 1], 2.0, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tl.where(tmp6, tmp31, tmp37)
    tmp40 = tmp38 * tmp39
    tmp41 = tmp24 + tmp40
    tl.store(out_ptr0 + (x3 + 9*y0), tmp41, xmask & ymask)
