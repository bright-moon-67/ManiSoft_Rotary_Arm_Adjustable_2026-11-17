
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16384, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 229376, 'x': 8257536}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_eye_lt_mul_pow_rsub_sin_slice_sqrt_sum_unsqueeze_view_where_20(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14336
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex // 3
    x2 = (xindex % 3)
    y0 = (yindex % 14)
    y1 = yindex // 14
    x5 = xindex
    y4 = yindex
    tmp6 = tl.load(in_ptr0 + (3 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr0 + (4 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr0 + (5 + 3*y0 + 45*y1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr1 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr2 + (y4), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr3 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp40 = tl.load(in_ptr4 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (y4), None, eviction_policy='evict_last')
    tmp44 = tl.load(in_ptr6 + (x5 + 9*y4), xmask, eviction_policy='evict_last')
    tmp0 = x3
    tmp1 = tmp0.to(tl.int16).to(tl.uint8)
    tmp2 = x2
    tmp3 = tmp2.to(tl.int16).to(tl.uint8)
    tmp4 = tmp1 == tmp3
    tmp5 = tmp4.to(tl.float64)
    tmp7 = tl.full([1, 1], -4e-05, tl.float64)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp8 * tmp8
    tmp11 = tmp10 * tmp7
    tmp12 = tmp11 * tmp11
    tmp13 = tmp9 + tmp12
    tmp15 = tmp14 * tmp7
    tmp16 = tmp15 * tmp15
    tmp17 = tmp13 + tmp16
    tmp18 = tl.full([1, 1], 1e-06, tl.float64)
    tmp19 = tmp17 < tmp18
    tmp20 = tl.full([1, 1], 0.16666666666666666, tl.float64)
    tmp21 = tmp17 * tmp20
    tmp22 = tl.full([1, 1], 1.0, tl.float64)
    tmp23 = tmp22 - tmp21
    tmp24 = tmp17 * tmp17
    tmp25 = tl.full([1, 1], 0.008333333333333333, tl.float64)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp23 + tmp26
    tmp28 = triton_helpers.maximum(tmp17, tmp18)
    tmp29 = libdevice.sqrt(tmp28)
    tmp30 = libdevice.sin(tmp29)
    tmp31 = (tmp30 / tmp29)
    tmp32 = tl.where(tmp19, tmp27, tmp31)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp5 + tmp34
    tmp38 = tmp36 * tmp37
    tmp39 = tmp35 + tmp38
    tmp41 = tmp32 * tmp40
    tmp42 = tmp5 + tmp41
    tmp45 = tmp43 * tmp44
    tmp46 = tmp42 + tmp45
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x5 + 9*y4), tmp39, xmask)
    tl.debug_barrier()
    tl.store(in_out_ptr1 + (x5 + 9*y4), tmp46, xmask)
