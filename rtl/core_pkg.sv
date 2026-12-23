// What crosses the ports of the core on every target. Written by hand, unlike the other packages.

package core_pkg;
  import isa_pkg::*;

  localparam int unsigned WARP_SIZE = 8;  // the same on every target (ARCH-008)

  // Kernel descriptor (ARCH-050)
  typedef struct packed {
    logic [31:0] entry_pc;
    logic [31:0] grid_x;
    logic [31:0] grid_y;
    logic [31:0] block_x;
    logic [31:0] block_y;
    logic [31:0] vgpr_count;
    logic [31:0] lds_bytes;
    logic [31:0] const_base;
    logic [31:0] const_size;
  } kernel_t;

  // Where the third operand comes from: a read port that the first two leave free, or an extra read
  // before them (TGT-004).
  typedef enum logic [1:0] {
    RS3_PORT_A,
    RS3_PORT_B,
    RS3_EXTRA
  } rs3_source_e;

  // What `multiply_add` does. Shifts are in units of 8 bits.
  typedef struct packed {
    logic is_signed;  // factors
    logic convert;  // `CVT`: the second factor is a power of 2
    logic from_f16;  // the source is f16
    logic [1:0] left;  // shift of a source that is not f16
    logic add;  // the third operand
    logic [2:0] shift;  // to the right: S of ISA-061
    logic round;
    logic saturate;
    logic to_unsigned;  // limits of u32 instead of i32
  } multiply_t;

  // What `f16_fma` does
  typedef struct packed {
    logic add;  // instead of multiplying first
    logic subtract;
    logic from_fixed;  // `CVT` to f16
    logic value_signed;
    logic [1:0] fraction;  // bits of the source behind the point, in units of 8
  } f16_control_t;

  // Which unit computes the result
  typedef enum logic [2:0] {
    UNIT_INTEGER,  // also moves, comparisons and predicates
    UNIT_MULTIPLY,
    UNIT_F16,
    UNIT_SFU,
    UNIT_SHUFFLE
  } unit_e;

  // What the core has to know about an instruction besides its fields
  typedef struct packed {
    logic scalar;  // runs once per warp
    logic writes_rd;
    logic writes_pd;
    logic [2:0] reads;  // {rs3, rs2, rs1}
    logic [2:0] preds;  // predicates that it reads: {second source, first source, guard}
    logic [2:0] pred_a;  // number of the first source
    logic is_load;
    logic is_store;
    logic is_atomic;
    logic is_branch;  // the warp waits until the next pc is known
    logic is_jump;  // the next pc is known in decode
    logic is_last;  // finishes behind everything before it in its warp
    rs3_source_e rs3_source;
    unit_e unit;
    multiply_t multiply;
    f16_control_t f16;
    logic [2:0] high;  // use the high half of an operand as the low one: {rs3, rs2, rs1}
    logic [1:0] halves;  // of rd to write: {high, low}
  } decoded_t;

  // What the memory pipeline has to know about an instruction
  typedef struct packed {
    logic store;
    logic atomic;
    logic wide;  // the result goes to a vGPR, beat by beat
    ld_space_e space;
    mem_type_e element;
    logic [15:0] lds_base;  // of the workgroup
  } access_t;

  // Why a core has stopped (ISS-043)
  typedef enum logic [2:0] {
    FAULT_NONE,
    FAULT_ILLEGAL,  // instruction word
    FAULT_MISALIGNED,
    FAULT_CONST_BOUNDS,
    FAULT_LDS_BOUNDS
  } fault_e;

  typedef struct packed {
    fault_e cause;
    logic [31:0] pc;
    logic [2:0] warp_id;
    logic [31:0] bid_x;
    logic [31:0] bid_y;
  } fault_t;

  // One finished instruction, for co-simulation only (SIM-015). A scalar instruction uses lane 0.
  // Fields of a group mean nothing unless its `_en` bit is set.
  typedef struct packed {
    logic [31:0] bid_x;  // workgroup
    logic [31:0] bid_y;
    logic [2:0] warp_id;  // within the workgroup, not the warp slot
    logic [31:0] seq;  // counts the instructions of the warp in program order
    logic [31:0] pc;
    instr_t instr;  // the word that was executed
    logic [WARP_SIZE-1:0] exec_mask;  // before the instruction
    logic [31:0] clock;  // the value of sr_clock that the instruction saw (SIM-008)
    // vGPR or sGPR
    logic rd_en;  // the instruction has a destination, even if no lane is active, but not sr_zero
    logic [7:0] rd_id;
    logic [WARP_SIZE-1:0] rd_lanes;  // lanes written
    logic [1:0] rd_halves;  // halves written: {high, low}. The same if no lane is active
    logic [WARP_SIZE-1:0][31:0] rd_data;  // an f16 result is in the half that is written
    // Predicate
    logic pd_en;
    logic [2:0] pd_id;
    logic [WARP_SIZE-1:0] pd_lanes;
    logic [WARP_SIZE-1:0] pd_data;
    // EXEC
    logic exec_en;
    logic [WARP_SIZE-1:0] exec_data;
    // Memory
    logic [WARP_SIZE-1:0] mem_lanes;  // lanes that made an access, 0 for other instructions
    logic [WARP_SIZE-1:0][31:0] mem_addr;  // CONST offsets as addresses in global memory
    logic [WARP_SIZE-1:0][31:0] mem_data;  // LD: extended result. ST: bits stored. ATOM_ADD: the sum
  } commit_t;
endpackage
