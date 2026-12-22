
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 252}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_select_slice_backward_sum_view_20(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 15*x1), xmask)
    tmp4 = tl.load(in_ptr1 + (2 + 15*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (2))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp12 = tl.load(in_ptr0 + (3 + x0 + 15*x1), xmask)
    tmp13 = tl.load(in_ptr1 + (5 + 15*x1), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr0 + (6 + x0 + 15*x1), xmask)
    tmp20 = tl.load(in_ptr1 + (8 + 15*x1), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr0 + (9 + x0 + 15*x1), xmask)
    tmp27 = tl.load(in_ptr1 + (11 + 15*x1), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr0 + (12 + x0 + 15*x1), xmask)
    tmp34 = tl.load(in_ptr1 + (14 + 15*x1), xmask, eviction_policy='evict_last')
    tmp1 = x0
    tmp2 = tl.full([1], 0, tl.int32)
    tmp3 = tmp1 == tmp2
    tmp7 = tmp4 * tmp6
    tmp8 = -tmp7
    tmp9 = tl.full([1], 0.0, tl.float32)
    tmp10 = tl.where(tmp3, tmp8, tmp9)
    tmp11 = tmp0 + tmp10
    tmp14 = tmp13 * tmp6
    tmp15 = -tmp14
    tmp16 = tl.where(tmp3, tmp15, tmp9)
    tmp17 = tmp12 + tmp16
    tmp18 = tmp11 + tmp17
    tmp21 = tmp20 * tmp6
    tmp22 = -tmp21
    tmp23 = tl.where(tmp3, tmp22, tmp9)
    tmp24 = tmp19 + tmp23
    tmp25 = tmp18 + tmp24
    tmp28 = tmp27 * tmp6
    tmp29 = -tmp28
    tmp30 = tl.where(tmp3, tmp29, tmp9)
    tmp31 = tmp26 + tmp30
    tmp32 = tmp25 + tmp31
    tmp35 = tmp34 * tmp6
    tmp36 = -tmp35
    tmp37 = tl.where(tmp3, tmp36, tmp9)
    tmp38 = tmp33 + tmp37
    tmp39 = tmp32 + tmp38
    tl.store(out_ptr0 + (x2), tmp39, xmask)
