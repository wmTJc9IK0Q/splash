#pragma once

#include "metal/abi/Trellis.h"

// moe_trellis_lora_t's threadgroup size: the shared expert's t = A x runs a warp per value of a shared row, so the
// launch and the kernel's warp count agree on this one number.
#define MOE_TRELLIS_LORA_THREADS 256u
// The decode-only t kernel splits the width across this many simdgroups, 32 lanes each.
#define MOE_TRELLIS_LORA_KSPLITS 32u

// The oQh expert passes of a MoE block (ops/MoE.cpp addTrellisExperts, kernels/shared/trellis_moe.metal). A routed
// expert's tensor of projection z (0 gate, 1 up, 2 down) lies in its slot of the chunk region z
// (kernels/common/moe_expert_chunk.h), rows local * output_size on: the 16 x 16 tiles of those rows, the slot's
// signs, (input_size + output_size) / 32 words of input bits then output bits, and its fp32 row scales. The shared
// expert's tensors, the expert ids from `experts` on, bind their own planes in the same layout.

// moe_trellis_rotate_b<Block>: each grouped row of the pass's tiles, H (D x) / sqrt(Block) of its input in the input
// signs of its tile's expert's projection, into the row of the output rows and its block sums. Its input is its
// route's row of the step (MOE_TRELLIS_GATHER, the gate/up pass's) or silu(gate) * up of its gate/up outputs
// (MOE_TRELLIS_SWIGLU, the down pass's: [grouped row][gate, then up], in bf16 as the GGUF passes round them).
#define MOE_TRELLIS_SWIGLU 0u
#define MOE_TRELLIS_GATHER 1u
struct MoeTrellisRotateParams {
  uint32_t width;          // K of the rows
  uint32_t output_size;    // the projection's outputs per expert, whose sign bits follow the K input bits of a slot
  uint32_t experts;        // routed experts; the ids from here on name the shared expert
  uint32_t shared_lora;    // an adapter's shared expert: the shared rows' t = A x is stored in lora_t for the passes
  uint32_t rank;           // its updates' rank: the shared rows' t values, the gate's and up's side by side
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t projection;     // the chunk region whose signs it reads: 0 the gate's, which the up shares, or 2 the down's
  uint32_t tiles;          // MOE_TILES_*
  uint32_t routes_per_row; // routes a row of the step takes
  uint32_t source;         // MOE_TRELLIS_*
  uint32_t sums_offset;    // bytes from the output rows to their block sums
};
static_assert(sizeof(MoeTrellisRotateParams) == 48, "MoE trellis rotation parameters are 48 bytes on both sides");

// moe_trellis_pass_m<rows> (moe_trellis_pass_sm<rows> staged): the pass's tiles' experts' tensors of projection `projection` over their rotated grouped
// rows (moe_trellis_rotate's): the gate's and up's (0) into [grouped row][gate, then up], or the down's (2). A
// shared tile of an adapter's shared expert adds B t of its tensor's columns to its outputs (MoeTrellisPassParams:
// shared_lora, rank; lora_b0/lora_b1 the gate's and up's B, lora_t the rotations' t).
struct MoeTrellisPassParams {
  uint32_t input_size;   // K
  uint32_t output_size;  // per expert and tensor
  uint32_t experts;
  uint32_t shared_lora;  // an adapter's shared expert: the passes add B t to their shared tiles
  uint32_t rank;         // its updates' rank: the t values of a shared row, and of a B row
  uint32_t routed_code;  // TrellisCode of the routed experts' tensors (the gate's and up's alike)
  uint32_t shared_code;  // and of the shared expert's
  uint32_t floor_slots;
  uint32_t chunk_slots;
  uint32_t tiles;        // MOE_TILES_*
  uint32_t block;        // the input rotation's block
  uint32_t sums_offset;  // bytes from the input rows to their block sums
  uint32_t projection;   // 0 the gate and up, 2 the down
};
static_assert(sizeof(MoeTrellisPassParams) == 52, "MoE trellis pass parameters are 52 bytes on both sides");
