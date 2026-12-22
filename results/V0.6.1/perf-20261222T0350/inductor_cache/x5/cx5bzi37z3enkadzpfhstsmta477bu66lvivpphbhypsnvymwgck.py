
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 16}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_sub_48', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'y': 16384, 'x': 589824}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sub_48(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 12
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1 + 12*y0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (y0), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr3 + (y0), None, eviction_policy='evict_last')
    tmp3 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp5 = tmp1 + tmp4
    tmp6 = tmp0 - tmp5
    tmp7 = tmp2 * tmp6
    tmp8 = tmp5 + tmp7
    tmp9 = tmp0 - tmp8
    tmp10 = tmp2 * tmp9
    tmp11 = tmp8 + tmp10
    tmp12 = tmp0 - tmp11
    tmp13 = tmp2 * tmp12
    tmp14 = tmp11 + tmp13
    tmp15 = tmp0 - tmp14
    tmp16 = tmp2 * tmp15
    tmp17 = tmp14 + tmp16
    tmp18 = tmp0 - tmp17
    tmp19 = tmp2 * tmp18
    tmp20 = tmp17 + tmp19
    tmp21 = tmp0 - tmp20
    tmp22 = tmp2 * tmp21
    tmp23 = tmp20 + tmp22
    tmp24 = tmp0 - tmp23
    tmp25 = tmp2 * tmp24
    tmp26 = tmp23 + tmp25
    tmp27 = tmp0 - tmp26
    tmp28 = tmp2 * tmp27
    tmp29 = tmp26 + tmp28
    tmp30 = tmp0 - tmp29
    tmp31 = tmp2 * tmp30
    tmp32 = tmp29 + tmp31
    tmp34 = tl.full([1, 1], 1.0, tl.float64)
    tmp35 = tmp33 - tmp34
    tmp36 = tmp35 * tmp32
    tl.debug_barrier()
    tl.store(in_out_ptr0 + (x1 + 12*y0), tmp32, xmask)
    tl.store(out_ptr0 + (x1 + 12*y0), tmp36, xmask)
