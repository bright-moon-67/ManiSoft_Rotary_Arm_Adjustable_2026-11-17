
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i1', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_clamp_min_div_mul_pow_rsub_sin_sqrt_view_where_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 8064}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_clamp_min_div_mul_pow_rsub_sin_sqrt_view_where_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 126
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 9
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp3 = tl.load(in_ptr1 + (x2), xmask)
    tmp4 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last').to(tl.int1)
    tmp5 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr4 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp6 = tl.full([1], 0.16666666666666666, tl.float64)
    tmp7 = tmp5 * tmp6
    tmp8 = tl.full([1], 1.0, tl.float64)
    tmp9 = tmp8 - tmp7
    tmp10 = tmp5 * tmp5
    tmp11 = tl.full([1], 0.008333333333333333, tl.float64)
    tmp12 = tmp10 * tmp11
    tmp13 = tmp9 + tmp12
    tmp14 = tl.full([1], 1e-06, tl.float64)
    tmp15 = triton_helpers.maximum(tmp5, tmp14)
    tmp16 = libdevice.sqrt(tmp15)
    tmp17 = libdevice.sin(tmp16)
    tmp18 = (tmp17 / tmp16)
    tmp19 = tl.where(tmp4, tmp13, tmp18)
    tmp20 = tmp3 * tmp19
    tmp21 = tmp2 + tmp20
    tmp23 = tl.full([1], 0.041666666666666664, tl.float64)
    tmp24 = tmp5 * tmp23
    tmp25 = tl.full([1], 0.5, tl.float64)
    tmp26 = tmp25 - tmp24
    tmp27 = tl.full([1], 0.001388888888888889, tl.float64)
    tmp28 = tmp10 * tmp27
    tmp29 = tmp26 + tmp28
    tmp30 = tmp16 * tmp25
    tmp31 = libdevice.sin(tmp30)
    tmp32 = (tmp31 / tmp16)
    tmp33 = tmp32 * tmp32
    tmp34 = tl.full([1], 2.0, tl.float64)
    tmp35 = tmp33 * tmp34
    tmp36 = tl.where(tmp4, tmp29, tmp35)
    tmp37 = tmp22 * tmp36
    tl.store(in_out_ptr0 + (x2), tmp21, xmask)
    tl.store(out_ptr0 + (x2), tmp37, xmask)
