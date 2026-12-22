
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_div_mul_neg_pow_slice_sum_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 448}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_div_mul_neg_pow_slice_sum_31(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 14
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (1 + x0), xmask)
    tmp6 = tl.load(in_ptr2 + (x0), xmask)
    tmp15 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp1 = -tmp0
    tmp4 = tl.full([1], 50.76142131979695, tl.float64)
    tmp5 = tmp3 * tmp4
    tmp7 = tmp6 * tmp4
    tmp8 = tmp5 + tmp7
    tmp9 = tl.full([1], 0.5, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tmp11 * tmp10
    tmp13 = (tmp2 / tmp12)
    tmp14 = tmp1 * tmp13
    tmp16 = -tmp15
    tmp18 = (tmp17 / tmp12)
    tmp19 = tmp16 * tmp18
    tmp20 = tmp14 + tmp19
    tmp22 = -tmp21
    tmp24 = (tmp23 / tmp12)
    tmp25 = tmp22 * tmp24
    tmp26 = tmp20 + tmp25
    tmp27 = tl.full([1], 3.0, tl.float64)
    tmp28 = tmp11 * tmp27
    tmp29 = tmp26 * tmp28
    tmp30 = tmp29 * tmp9
    tl.store(out_ptr0 + (x0), tmp30, xmask)
