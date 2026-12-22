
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
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_neg_slice_slice_backward_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2256}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_neg_slice_slice_backward_46(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 3
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = x1
    tmp2 = tl.full([1], 1, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = x1
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 >= tmp5
    tmp7 = tmp6 & tmp3
    tmp8 = x1
    tmp9 = tl.full([1], 1, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = tmp10 & tmp7
    tmp12 = tl.load(in_ptr0 + (x2), tmp11 & xmask, other=0.0)
    tmp13 = tl.full([1], 0.0, tl.float64)
    tmp14 = tl.where(tmp10, tmp12, tmp13)
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp7, tmp14, tmp15)
    tmp17 = tl.full([1], 0.0, tl.float64)
    tmp18 = tl.where(tmp6, tmp16, tmp17)
    tmp19 = tl.full([1], 15, tl.int64)
    tmp20 = tmp4 < tmp19
    tmp21 = tmp20 & tmp3
    tmp22 = tl.load(in_ptr1 + (x2), tmp21 & xmask, other=0.0)
    tmp23 = -tmp22
    tmp24 = tl.full(tmp23.shape, 0.0, tmp23.dtype)
    tmp25 = tl.where(tmp21, tmp23, tmp24)
    tmp26 = tl.where(tmp20, tmp25, tmp17)
    tmp27 = tmp18 + tmp26
    tmp28 = tl.load(in_ptr1 + ((-3) + x2), tmp7 & xmask, other=0.0)
    tmp29 = tl.where(tmp6, tmp28, tmp17)
    tmp30 = tmp27 + tmp29
    tmp31 = tl.full([1], 4e-05, tl.float64)
    tmp32 = tmp30 * tmp31
    tmp33 = tl.full(tmp32.shape, 0.0, tmp32.dtype)
    tmp34 = tl.where(tmp3, tmp32, tmp33)
    tmp35 = tl.full([1], 0.0, tl.float64)
    tmp36 = tl.where(tmp3, tmp34, tmp35)
    tmp37 = tmp0 + tmp36
    tmp38 = x1
    tmp39 = tl.full([1], 1, tl.int64)
    tmp40 = tmp38 >= tmp39
    tmp41 = tmp40 & tmp11
    tmp42 = tl.load(in_ptr0 + (x2), tmp41 & xmask, other=0.0)
    tmp43 = tl.full([1], 0.0, tl.float64)
    tmp44 = tl.where(tmp40, tmp42, tmp43)
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp11, tmp44, tmp45)
    tmp47 = tl.where(tmp10, tmp46, tmp13)
    tmp48 = tl.full([1], 15, tl.int64)
    tmp49 = tmp8 < tmp48
    tmp50 = tmp49 & tmp7
    tmp51 = tl.load(in_ptr1 + (x2), tmp50 & xmask, other=0.0)
    tmp52 = -tmp51
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp50, tmp52, tmp53)
    tmp55 = tl.where(tmp49, tmp54, tmp13)
    tmp56 = tmp47 + tmp55
    tmp57 = tl.load(in_ptr1 + ((-3) + x2), tmp11 & xmask, other=0.0)
    tmp58 = tl.where(tmp10, tmp57, tmp13)
    tmp59 = tmp56 + tmp58
    tmp60 = tl.full(tmp59.shape, 0.0, tmp59.dtype)
    tmp61 = tl.where(tmp7, tmp59, tmp60)
    tmp62 = tl.where(tmp6, tmp61, tmp17)
    tmp63 = tmp62 * tmp31
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp3, tmp63, tmp64)
    tmp66 = tl.where(tmp3, tmp65, tmp35)
    tmp67 = tmp37 + tmp66
    tl.store(in_out_ptr0 + (x2), tmp67, xmask)
