
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_neg_slice_slice_backward_49', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2592}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_neg_slice_slice_backward_49(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = x1
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tmp9 & tmp6
    tmp11 = x1
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 >= tmp12
    tmp14 = tmp13 & tmp10
    tmp15 = tl.load(in_out_ptr0 + (x2), tmp14 & xmask, other=0.0)
    tmp16 = tl.full([1], 0.0, tl.float64)
    tmp17 = tl.where(tmp13, tmp15, tmp16)
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp10, tmp17, tmp18)
    tmp20 = tl.full([1], 0.0, tl.float64)
    tmp21 = tl.where(tmp9, tmp19, tmp20)
    tmp22 = tl.full([1], 15, tl.int64)
    tmp23 = tmp7 < tmp22
    tmp24 = tmp23 & tmp6
    tmp25 = tl.load(in_ptr0 + (x2), tmp24 & xmask, other=0.0)
    tmp26 = -tmp25
    tmp27 = tl.full(tmp26.shape, 0.0, tmp26.dtype)
    tmp28 = tl.where(tmp24, tmp26, tmp27)
    tmp29 = tl.where(tmp23, tmp28, tmp20)
    tmp30 = tmp21 + tmp29
    tmp31 = tl.load(in_ptr0 + ((-3) + x2), tmp10 & xmask, other=0.0)
    tmp32 = tl.where(tmp9, tmp31, tmp20)
    tmp33 = tmp30 + tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp6, tmp33, tmp34)
    tmp36 = tl.full([1], 0.0, tl.float64)
    tmp37 = tl.where(tmp5, tmp35, tmp36)
    tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
    tmp39 = tl.where(tmp2, tmp37, tmp38)
    tmp40 = tl.full([1], 0.0, tl.float64)
    tmp41 = tl.where(tmp2, tmp39, tmp40)
    tmp42 = tl.full([1], 15, tl.int64)
    tmp43 = tmp0 < tmp42
    tmp44 = tl.load(in_ptr1 + (x2), tmp43 & xmask, other=0.0)
    tmp45 = -tmp44
    tmp46 = tl.full(tmp45.shape, 0.0, tmp45.dtype)
    tmp47 = tl.where(tmp43, tmp45, tmp46)
    tmp48 = tl.where(tmp43, tmp47, tmp40)
    tmp49 = tmp41 + tmp48
    tmp50 = tl.load(in_ptr1 + ((-3) + x2), tmp2 & xmask, other=0.0)
    tmp51 = tl.where(tmp2, tmp50, tmp40)
    tmp52 = tmp49 + tmp51
    tl.store(in_out_ptr0 + (x2), tmp52, xmask)
