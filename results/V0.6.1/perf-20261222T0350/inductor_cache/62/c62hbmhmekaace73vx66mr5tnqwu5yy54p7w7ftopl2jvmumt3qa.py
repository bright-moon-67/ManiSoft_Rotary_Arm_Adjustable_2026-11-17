
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1440}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_mul_neg_slice_slice_backward_32(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 3
    x2 = xindex
    tmp94 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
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
    tmp12 = tl.load(in_ptr1 + (3 + x2), tmp11 & xmask, other=0.0)
    tmp13 = tl.full([1], 4e-05, tl.float32)
    tmp14 = tmp12 * tmp13
    tmp15 = tl.full(tmp14.shape, 0.0, tmp14.dtype)
    tmp16 = tl.where(tmp11, tmp14, tmp15)
    tmp17 = tl.full([1], 0.0, tl.float32)
    tmp18 = tl.where(tmp10, tmp16, tmp17)
    tmp19 = tmp7 + tmp18
    tmp20 = 1 + x1
    tmp21 = tl.full([1], 1, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tmp22 & tmp11
    tmp24 = tl.load(in_ptr1 + (3 + x2), tmp23 & xmask, other=0.0)
    tmp25 = tl.full([1], 0.0, tl.float32)
    tmp26 = tl.where(tmp22, tmp24, tmp25)
    tmp27 = tmp26 * tmp13
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp11, tmp27, tmp28)
    tmp30 = tl.where(tmp10, tmp29, tmp17)
    tmp31 = tmp19 + tmp30
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp6, tmp31, tmp32)
    tmp34 = tl.full([1], 0.0, tl.float32)
    tmp35 = tl.where(tmp5, tmp33, tmp34)
    tmp36 = tl.load(in_ptr2 + (0))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp38 = tl.where(tmp2, tmp37, 0.0)
    tmp39 = tmp35 * tmp38
    tmp40 = tl.full([1], 8e-05, tl.float32)
    tmp41 = tmp39 * tmp40
    tmp42 = tl.load(in_ptr3 + (1 + x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp43 = (tmp41 / tmp42)
    tmp44 = -tmp43
    tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
    tmp46 = tl.where(tmp2, tmp44, tmp45)
    tmp47 = x1
    tmp48 = tl.full([1], 16, tl.int64)
    tmp49 = tmp47 < tmp48
    tmp50 = x1
    tmp51 = tl.full([1], 1, tl.int64)
    tmp52 = tmp50 >= tmp51
    tmp53 = tmp52 & tmp49
    tmp54 = tl.load(in_ptr0 + (x2), tmp53 & xmask, other=0.0)
    tmp55 = x1
    tmp56 = tl.full([1], 1, tl.int64)
    tmp57 = tmp55 >= tmp56
    tmp58 = tmp57 & tmp53
    tmp59 = tl.load(in_ptr1 + (x2), tmp58 & xmask, other=0.0)
    tmp60 = tl.full([1], 4e-05, tl.float32)
    tmp61 = tmp59 * tmp60
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp58, tmp61, tmp62)
    tmp64 = tl.full([1], 0.0, tl.float32)
    tmp65 = tl.where(tmp57, tmp63, tmp64)
    tmp66 = tmp54 + tmp65
    tmp67 = x1
    tmp68 = tl.full([1], 1, tl.int64)
    tmp69 = tmp67 >= tmp68
    tmp70 = tmp69 & tmp58
    tmp71 = tl.load(in_ptr1 + (x2), tmp70 & xmask, other=0.0)
    tmp72 = tl.full([1], 0.0, tl.float32)
    tmp73 = tl.where(tmp69, tmp71, tmp72)
    tmp74 = tmp73 * tmp60
    tmp75 = tl.full(tmp74.shape, 0.0, tmp74.dtype)
    tmp76 = tl.where(tmp58, tmp74, tmp75)
    tmp77 = tl.where(tmp57, tmp76, tmp64)
    tmp78 = tmp66 + tmp77
    tmp79 = tl.full(tmp78.shape, 0.0, tmp78.dtype)
    tmp80 = tl.where(tmp53, tmp78, tmp79)
    tmp81 = tl.full([1], 0.0, tl.float32)
    tmp82 = tl.where(tmp52, tmp80, tmp81)
    tmp83 = tl.load(in_ptr2 + (0))
    tmp84 = tl.broadcast_to(tmp83, [XBLOCK])
    tmp85 = tl.where(tmp49, tmp84, 0.0)
    tmp86 = tmp82 * tmp85
    tmp87 = tl.full([1], 8e-05, tl.float32)
    tmp88 = tmp86 * tmp87
    tmp89 = tl.load(in_ptr3 + (x1), tmp49 & xmask, eviction_policy='evict_last', other=0.0)
    tmp90 = (tmp88 / tmp89)
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp49, tmp90, tmp91)
    tmp93 = tmp46 + tmp92
    tmp95 = tl.full([1], 50.76142131979695, tl.float32)
    tmp96 = tmp94 * tmp95
    tmp97 = (tmp93 / tmp96)
    tl.store(out_ptr0 + (x2), tmp93, xmask)
    tl.store(out_ptr1 + (x2), tmp97, xmask)
