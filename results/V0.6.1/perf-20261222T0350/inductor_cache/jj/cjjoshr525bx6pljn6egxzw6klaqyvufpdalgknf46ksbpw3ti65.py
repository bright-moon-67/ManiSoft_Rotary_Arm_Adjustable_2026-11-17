
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 2880}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_43(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp82 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp0 = 1 + x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = 1 + x1
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = tmp5 & tmp2
    tmp7 = tl.load(in_ptr0 + (3 + x2), tmp6 & xmask, other=0.0)
    tmp8 = 1 + x1
    tmp9 = tl.full([1], 1, tl.int64)
    tmp10 = tmp8 >= tmp9
    tmp11 = tmp10 & tmp6
    tmp12 = 1 + x1
    tmp13 = tl.full([1], 1, tl.int64)
    tmp14 = tmp12 >= tmp13
    tmp15 = tmp14 & tmp11
    tmp16 = tl.load(in_ptr1 + (3 + x2), tmp15 & xmask, other=0.0)
    tmp17 = tl.full([1], 0.0, tl.float64)
    tmp18 = tl.where(tmp14, tmp16, tmp17)
    tmp19 = tl.full([1], 4e-05, tl.float64)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp11, tmp20, tmp21)
    tmp23 = tl.full([1], 0.0, tl.float64)
    tmp24 = tl.where(tmp10, tmp22, tmp23)
    tmp25 = tmp7 + tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp6, tmp25, tmp26)
    tmp28 = tl.full([1], 0.0, tl.float64)
    tmp29 = tl.where(tmp5, tmp27, tmp28)
    tmp30 = tl.load(in_ptr2 + (0))
    tmp31 = tl.broadcast_to(tmp30, [XBLOCK])
    tmp32 = tl.where(tmp2, tmp31, 0.0)
    tmp33 = tmp29 * tmp32
    tmp34 = tl.full([1], 8e-05, tl.float64)
    tmp35 = tmp33 * tmp34
    tmp36 = tl.load(in_ptr3 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = (tmp35 / tmp36)
    tmp38 = -tmp37
    tmp39 = tl.full(tmp38.shape, 0.0, tmp38.dtype)
    tmp40 = tl.where(tmp2, tmp38, tmp39)
    tmp41 = x1
    tmp42 = tl.full([1], 16, tl.int64)
    tmp43 = tmp41 < tmp42
    tmp44 = x1
    tmp45 = tl.full([1], 1, tl.int64)
    tmp46 = tmp44 >= tmp45
    tmp47 = tmp46 & tmp43
    tmp48 = tl.load(in_ptr0 + (x2), tmp47 & xmask, other=0.0)
    tmp49 = x1
    tmp50 = tl.full([1], 1, tl.int64)
    tmp51 = tmp49 >= tmp50
    tmp52 = tmp51 & tmp47
    tmp53 = x1
    tmp54 = tl.full([1], 1, tl.int64)
    tmp55 = tmp53 >= tmp54
    tmp56 = tmp55 & tmp52
    tmp57 = tl.load(in_ptr1 + (x2), tmp56 & xmask, other=0.0)
    tmp58 = tl.full([1], 0.0, tl.float64)
    tmp59 = tl.where(tmp55, tmp57, tmp58)
    tmp60 = tl.full([1], 4e-05, tl.float64)
    tmp61 = tmp59 * tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp52, tmp61, tmp62)
    tmp64 = tl.full([1], 0.0, tl.float64)
    tmp65 = tl.where(tmp51, tmp63, tmp64)
    tmp66 = tmp48 + tmp65
    tmp67 = tl.full(tmp66.shape, 0.0, tmp66.dtype)
    tmp68 = tl.where(tmp47, tmp66, tmp67)
    tmp69 = tl.full([1], 0.0, tl.float64)
    tmp70 = tl.where(tmp46, tmp68, tmp69)
    tmp71 = tl.load(in_ptr2 + (0))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp73 = tl.where(tmp43, tmp72, 0.0)
    tmp74 = tmp70 * tmp73
    tmp75 = tl.full([1], 8e-05, tl.float64)
    tmp76 = tmp74 * tmp75
    tmp77 = tl.load(in_ptr3 + (x1), tmp43 & xmask, eviction_policy='evict_last', other=0.0)
    tmp78 = (tmp76 / tmp77)
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp43, tmp78, tmp79)
    tmp81 = tmp40 + tmp80
    tmp83 = tl.full([1], 50.76142131979695, tl.float64)
    tmp84 = tmp82 * tmp83
    tmp85 = (tmp81 / tmp84)
    tl.store(out_ptr0 + (x2), tmp81, xmask)
    tl.store(out_ptr1 + (x2), tmp85, xmask)
