
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr1': '*fp64', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*fp64', 'in_ptr14': '*fp64', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'in_ptr17': '*fp64', 'in_ptr18': '*fp64', 'in_ptr19': '*fp64', 'in_ptr20': '*fp64', 'out_ptr2': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=114, cc=89, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_constant_pad_nd_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_40', 'mutated_arg_names': ['in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 64, 'num_store': 2, 'num_reduction': 0, 'backend_hash': 'B2C00AD225F1945839503C666727F7E33E52219DAB5FB3E9C1893C177F82CD58', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': False, 'are_deterministic_algorithms_enabled': False, 'tiling_scores': {'x': 1304}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_constant_pad_nd_div_eq_ge_log_logical_and_mul_neg_scalar_tensor_slice_slice_backward_squeeze_sub_sum_view_where_40(in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, out_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (3*x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (3*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (0))
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
    tmp6 = tl.load(in_ptr3 + (3*x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr0 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr1 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr2 + (1))
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK])
    tmp14 = tl.load(in_ptr3 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr0 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr1 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr2 + (2))
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK])
    tmp23 = tl.load(in_ptr3 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr4 + (3*x0), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr5 + (0))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp32 = tl.load(in_ptr6 + (x0), xmask)
    tmp41 = tl.load(in_ptr4 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (1))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp52 = tl.load(in_ptr4 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp54 = tl.load(in_ptr5 + (2))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp67 = tl.load(in_ptr7 + (3*x0), xmask, eviction_policy='evict_last')
    tmp72 = tl.load(in_ptr7 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp78 = tl.load(in_ptr7 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp82 = tl.load(in_ptr8 + (3*x0), xmask, eviction_policy='evict_last')
    tmp85 = tl.load(in_ptr8 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp89 = tl.load(in_ptr8 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp94 = tl.load(in_ptr9 + (3*x0), xmask, eviction_policy='evict_last')
    tmp98 = tl.load(in_ptr9 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp103 = tl.load(in_ptr9 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp132 = tl.load(in_ptr12 + (3*x0), xmask, eviction_policy='evict_last')
    tmp148 = tl.load(in_ptr12 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp165 = tl.load(in_ptr12 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp169 = tl.load(in_ptr13 + (3*x0), xmask, eviction_policy='evict_last')
    tmp170 = tl.load(in_ptr14 + (3*x0), xmask, eviction_policy='evict_last')
    tmp172 = tl.load(in_ptr15 + (0))
    tmp173 = tl.broadcast_to(tmp172, [XBLOCK])
    tmp175 = tl.load(in_ptr16 + (3*x0), xmask, eviction_policy='evict_last')
    tmp177 = tl.load(in_ptr13 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp178 = tl.load(in_ptr14 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp180 = tl.load(in_ptr15 + (1))
    tmp181 = tl.broadcast_to(tmp180, [XBLOCK])
    tmp183 = tl.load(in_ptr16 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp186 = tl.load(in_ptr13 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp187 = tl.load(in_ptr14 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp189 = tl.load(in_ptr15 + (2))
    tmp190 = tl.broadcast_to(tmp189, [XBLOCK])
    tmp192 = tl.load(in_ptr16 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp195 = tl.load(in_ptr17 + (3*x0), xmask, eviction_policy='evict_last')
    tmp197 = tl.load(in_ptr18 + (3 + 3*x0), xmask, eviction_policy='evict_last')
    tmp198 = tl.load(in_ptr18 + (3*x0), xmask, eviction_policy='evict_last')
    tmp203 = tl.load(in_ptr17 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp205 = tl.load(in_ptr18 + (4 + 3*x0), xmask, eviction_policy='evict_last')
    tmp206 = tl.load(in_ptr18 + (1 + 3*x0), xmask, eviction_policy='evict_last')
    tmp212 = tl.load(in_ptr17 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp214 = tl.load(in_ptr18 + (5 + 3*x0), xmask, eviction_policy='evict_last')
    tmp215 = tl.load(in_ptr18 + (2 + 3*x0), xmask, eviction_policy='evict_last')
    tmp222 = tl.load(in_out_ptr1 + (x0), xmask)
    tmp223 = tl.load(in_ptr19 + (x0), xmask)
    tmp2 = tmp0 * tmp1
    tmp5 = (tmp2 / tmp4)
    tmp7 = tmp5 * tmp6
    tmp10 = tmp8 * tmp9
    tmp13 = (tmp10 / tmp12)
    tmp15 = tmp13 * tmp14
    tmp16 = tmp7 + tmp15
    tmp19 = tmp17 * tmp18
    tmp22 = (tmp19 / tmp21)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp16 + tmp24
    tmp27 = tmp0 * tmp26
    tmp30 = tl.full([1], 0.0, tl.float64)
    tmp31 = tmp29 == tmp30
    tmp33 = tl.full([1], 50.76142131979695, tl.float64)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp34 >= tmp30
    tmp36 = tmp31 & tmp35
    tmp37 = libdevice.log(tmp29)
    tmp38 = tmp1 * tmp37
    tmp39 = tl.where(tmp36, tmp30, tmp38)
    tmp40 = tmp27 * tmp39
    tmp42 = tmp8 * tmp41
    tmp45 = tmp44 == tmp30
    tmp46 = tmp45 & tmp35
    tmp47 = libdevice.log(tmp44)
    tmp48 = tmp9 * tmp47
    tmp49 = tl.where(tmp46, tmp30, tmp48)
    tmp50 = tmp42 * tmp49
    tmp51 = tmp40 + tmp50
    tmp53 = tmp17 * tmp52
    tmp56 = tmp55 == tmp30
    tmp57 = tmp56 & tmp35
    tmp58 = libdevice.log(tmp55)
    tmp59 = tmp18 * tmp58
    tmp60 = tl.where(tmp57, tmp30, tmp59)
    tmp61 = tmp53 * tmp60
    tmp62 = tmp51 + tmp61
    tmp63 = tmp5 * tmp34
    tmp64 = tl.full([1], 8e-05, tl.float64)
    tmp65 = tmp63 * tmp64
    tmp66 = -tmp65
    tmp68 = tmp66 * tmp67
    tmp69 = tmp13 * tmp34
    tmp70 = tmp69 * tmp64
    tmp71 = -tmp70
    tmp73 = tmp71 * tmp72
    tmp74 = tmp68 + tmp73
    tmp75 = tmp22 * tmp34
    tmp76 = tmp75 * tmp64
    tmp77 = -tmp76
    tmp79 = tmp77 * tmp78
    tmp80 = tmp74 + tmp79
    tmp81 = (tmp65 / tmp34)
    tmp83 = tmp81 * tmp82
    tmp84 = (tmp70 / tmp34)
    tmp86 = tmp84 * tmp85
    tmp87 = tmp83 + tmp86
    tmp88 = (tmp76 / tmp34)
    tmp90 = tmp88 * tmp89
    tmp91 = tmp87 + tmp90
    tmp92 = tmp62 + tmp25
    tmp93 = tmp92 + tmp80
    tmp95 = -tmp94
    tmp96 = (tmp82 / tmp34)
    tmp97 = tmp95 * tmp96
    tmp99 = -tmp98
    tmp100 = (tmp85 / tmp34)
    tmp101 = tmp99 * tmp100
    tmp102 = tmp97 + tmp101
    tmp104 = -tmp103
    tmp105 = (tmp89 / tmp34)
    tmp106 = tmp104 * tmp105
    tmp107 = tmp102 + tmp106
    tmp108 = tmp93 + tmp107
    tmp109 = 1 + x0
    tmp110 = tl.full([1], 0, tl.int64)
    tmp111 = tmp109 >= tmp110
    tmp112 = tl.load(in_ptr10 + (3 + 3*x0), tmp111 & xmask, eviction_policy='evict_last', other=0.0)
    tmp113 = tl.full([1], 8e-05, tl.float64)
    tmp114 = tmp112 * tmp113
    tmp115 = tl.load(in_ptr11 + (1 + x0), tmp111 & xmask, other=0.0)
    tmp116 = (tmp114 / tmp115)
    tmp117 = -tmp116
    tmp118 = tl.full(tmp117.shape, 0.0, tmp117.dtype)
    tmp119 = tl.where(tmp111, tmp117, tmp118)
    tmp120 = x0
    tmp121 = tl.full([1], 16, tl.int64)
    tmp122 = tmp120 < tmp121
    tmp123 = tl.load(in_ptr10 + (3*x0), tmp122 & xmask, eviction_policy='evict_last', other=0.0)
    tmp124 = tl.full([1], 8e-05, tl.float64)
    tmp125 = tmp123 * tmp124
    tmp126 = tl.load(in_ptr11 + (x0), tmp122 & xmask, other=0.0)
    tmp127 = (tmp125 / tmp126)
    tmp128 = tl.full(tmp127.shape, 0.0, tmp127.dtype)
    tmp129 = tl.where(tmp122, tmp127, tmp128)
    tmp130 = tmp119 + tmp129
    tmp131 = -tmp130
    tmp133 = (tmp132 / tmp34)
    tmp134 = tmp131 * tmp133
    tmp135 = tl.load(in_ptr10 + (4 + 3*x0), tmp111 & xmask, eviction_policy='evict_last', other=0.0)
    tmp136 = tmp135 * tmp113
    tmp137 = (tmp136 / tmp115)
    tmp138 = -tmp137
    tmp139 = tl.full(tmp138.shape, 0.0, tmp138.dtype)
    tmp140 = tl.where(tmp111, tmp138, tmp139)
    tmp141 = tl.load(in_ptr10 + (1 + 3*x0), tmp122 & xmask, eviction_policy='evict_last', other=0.0)
    tmp142 = tmp141 * tmp124
    tmp143 = (tmp142 / tmp126)
    tmp144 = tl.full(tmp143.shape, 0.0, tmp143.dtype)
    tmp145 = tl.where(tmp122, tmp143, tmp144)
    tmp146 = tmp140 + tmp145
    tmp147 = -tmp146
    tmp149 = (tmp148 / tmp34)
    tmp150 = tmp147 * tmp149
    tmp151 = tmp134 + tmp150
    tmp152 = tl.load(in_ptr10 + (5 + 3*x0), tmp111 & xmask, eviction_policy='evict_last', other=0.0)
    tmp153 = tmp152 * tmp113
    tmp154 = (tmp153 / tmp115)
    tmp155 = -tmp154
    tmp156 = tl.full(tmp155.shape, 0.0, tmp155.dtype)
    tmp157 = tl.where(tmp111, tmp155, tmp156)
    tmp158 = tl.load(in_ptr10 + (2 + 3*x0), tmp122 & xmask, eviction_policy='evict_last', other=0.0)
    tmp159 = tmp158 * tmp124
    tmp160 = (tmp159 / tmp126)
    tmp161 = tl.full(tmp160.shape, 0.0, tmp160.dtype)
    tmp162 = tl.where(tmp122, tmp160, tmp161)
    tmp163 = tmp157 + tmp162
    tmp164 = -tmp163
    tmp166 = (tmp165 / tmp34)
    tmp167 = tmp164 * tmp166
    tmp168 = tmp151 + tmp167
    tmp171 = tmp169 + tmp170
    tmp174 = tmp171 * tmp173
    tmp176 = tmp174 * tmp175
    tmp179 = tmp177 + tmp178
    tmp182 = tmp179 * tmp181
    tmp184 = tmp182 * tmp183
    tmp185 = tmp176 + tmp184
    tmp188 = tmp186 + tmp187
    tmp191 = tmp188 * tmp190
    tmp193 = tmp191 * tmp192
    tmp194 = tmp185 + tmp193
    tmp196 = -tmp195
    tmp199 = tmp197 - tmp198
    tmp200 = (tmp199 / tmp32)
    tmp201 = (tmp200 / tmp32)
    tmp202 = tmp196 * tmp201
    tmp204 = -tmp203
    tmp207 = tmp205 - tmp206
    tmp208 = (tmp207 / tmp32)
    tmp209 = (tmp208 / tmp32)
    tmp210 = tmp204 * tmp209
    tmp211 = tmp202 + tmp210
    tmp213 = -tmp212
    tmp216 = tmp214 - tmp215
    tmp217 = (tmp216 / tmp32)
    tmp218 = (tmp217 / tmp32)
    tmp219 = tmp213 * tmp218
    tmp220 = tmp211 + tmp219
    tmp221 = -tmp91
    tmp224 = (tmp222 / tmp223)
    tmp225 = tmp221 * tmp224
    tmp226 = tl.full([1], 0.019700000000000002, tl.float64)
    tmp227 = tmp225 * tmp226
    tmp228 = tmp227 + tmp220
    tmp229 = tl.full([1], 14, tl.int64)
    tmp230 = tmp120 < tmp229
    tmp231 = tl.load(in_ptr20 + (x0), tmp230 & xmask, other=0.0)
    tmp232 = tl.where(tmp230, tmp231, tmp30)
    tmp233 = tmp108 + tmp232
    tmp234 = tl.full([1], 1, tl.int64)
    tmp235 = tmp120 >= tmp234
    tmp236 = tl.load(in_ptr20 + ((-1) + x0), tmp235 & xmask, other=0.0)
    tmp237 = tl.where(tmp235, tmp236, tmp30)
    tmp238 = tmp233 + tmp237
    tmp239 = tmp238 + tmp168
    tmp240 = tmp239 + tmp194
    tmp241 = tmp240 * tmp33
    tmp242 = tmp228 + tmp241
    tl.store(out_ptr2 + (x0), tmp91, xmask)
    tl.store(in_out_ptr1 + (x0), tmp242, xmask)
