
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr0': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_select_select_backward_slice_slice_backward_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1392}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_select_select_backward_slice_slice_backward_21(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x0 = (xindex % 3)
    x2 = xindex
    tmp40 = tl.load(in_ptr1 + (2 + 3*x1), xmask, eviction_policy='evict_last')
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = x0
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + ((-4) + x2), tmp6 & xmask, other=0.0)
    tmp8 = -tmp7
    tmp9 = tl.full([1], 0.5, tl.float64)
    tmp10 = tmp8 * tmp9
    tmp11 = tl.full(tmp10.shape, 0.0, tmp10.dtype)
    tmp12 = tl.where(tmp6, tmp10, tmp11)
    tmp13 = tl.full([1], 0.0, tl.float64)
    tmp14 = tl.where(tmp5, tmp12, tmp13)
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp2, tmp14, tmp15)
    tmp17 = tl.full([1], 0.0, tl.float64)
    tmp18 = tl.where(tmp2, tmp16, tmp17)
    tmp19 = tl.full([1], 14, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = x0
    tmp22 = tl.full([1], 1, tl.int64)
    tmp23 = tmp21 >= tmp22
    tmp24 = tmp23 & tmp20
    tmp25 = tl.load(in_ptr0 + ((-1) + x2), tmp24 & xmask, other=0.0)
    tmp26 = -tmp25
    tmp27 = tl.full([1], 0.5, tl.float64)
    tmp28 = tmp26 * tmp27
    tmp29 = tl.full(tmp28.shape, 0.0, tmp28.dtype)
    tmp30 = tl.where(tmp24, tmp28, tmp29)
    tmp31 = tl.full([1], 0.0, tl.float64)
    tmp32 = tl.where(tmp23, tmp30, tmp31)
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp20, tmp32, tmp33)
    tmp35 = tl.where(tmp20, tmp34, tmp17)
    tmp36 = tmp18 + tmp35
    tmp37 = x0
    tmp38 = tl.full([1], 0, tl.int32)
    tmp39 = tmp37 == tmp38
    tmp41 = -tmp40
    tmp42 = tl.where(tmp39, tmp41, tmp17)
    tmp43 = tmp36 + tmp42
    tl.store(out_ptr0 + (x2), tmp43, xmask)
