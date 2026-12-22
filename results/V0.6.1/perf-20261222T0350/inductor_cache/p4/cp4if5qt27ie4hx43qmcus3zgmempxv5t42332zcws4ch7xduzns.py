
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 16, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 504}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_select_slice_backward_squeeze_sum_view_36(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3)
    x1 = xindex // 3
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 15*x1), xmask)
    tmp4 = tl.load(in_ptr1 + (2 + 15*x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (2 + 15*x1), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr3 + (2))
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK])
    tmp14 = tl.load(in_ptr0 + (3 + x0 + 15*x1), xmask)
    tmp15 = tl.load(in_ptr1 + (5 + 15*x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr2 + (5 + 15*x1), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr0 + (6 + x0 + 15*x1), xmask)
    tmp24 = tl.load(in_ptr1 + (8 + 15*x1), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr2 + (8 + 15*x1), xmask, eviction_policy='evict_last')
    tmp32 = tl.load(in_ptr0 + (9 + x0 + 15*x1), xmask)
    tmp33 = tl.load(in_ptr1 + (11 + 15*x1), xmask, eviction_policy='evict_last')
    tmp34 = tl.load(in_ptr2 + (11 + 15*x1), xmask, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr0 + (12 + x0 + 15*x1), xmask)
    tmp42 = tl.load(in_ptr1 + (14 + 15*x1), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr2 + (14 + 15*x1), xmask, eviction_policy='evict_last')
    tmp1 = x0
    tmp2 = tl.full([1], 0, tl.int32)
    tmp3 = tmp1 == tmp2
    tmp6 = tmp4 + tmp5
    tmp9 = tmp6 * tmp8
    tmp10 = -tmp9
    tmp11 = tl.full([1], 0.0, tl.float64)
    tmp12 = tl.where(tmp3, tmp10, tmp11)
    tmp13 = tmp0 + tmp12
    tmp17 = tmp15 + tmp16
    tmp18 = tmp17 * tmp8
    tmp19 = -tmp18
    tmp20 = tl.where(tmp3, tmp19, tmp11)
    tmp21 = tmp14 + tmp20
    tmp22 = tmp13 + tmp21
    tmp26 = tmp24 + tmp25
    tmp27 = tmp26 * tmp8
    tmp28 = -tmp27
    tmp29 = tl.where(tmp3, tmp28, tmp11)
    tmp30 = tmp23 + tmp29
    tmp31 = tmp22 + tmp30
    tmp35 = tmp33 + tmp34
    tmp36 = tmp35 * tmp8
    tmp37 = -tmp36
    tmp38 = tl.where(tmp3, tmp37, tmp11)
    tmp39 = tmp32 + tmp38
    tmp40 = tmp31 + tmp39
    tmp44 = tmp42 + tmp43
    tmp45 = tmp44 * tmp8
    tmp46 = -tmp45
    tmp47 = tl.where(tmp3, tmp46, tmp11)
    tmp48 = tmp41 + tmp47
    tmp49 = tmp40 + tmp48
    tl.store(out_ptr0 + (x2), tmp49, xmask)
