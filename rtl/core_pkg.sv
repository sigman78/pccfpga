// What crosses the ports of the core on every target. Written by hand, unlike the other packages.

package core_pkg;
  import isa_pkg::instr_t;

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

  // What the core has to know about an instruction besides its fields
  typedef struct packed {
    logic implemented;
    logic scalar;  // runs once per warp
    logic writes_rd;
    logic [2:0] reads;  // {rs3, rs2, rs1}
    logic is_load;
    logic is_store;
    logic is_branch;
    logic is_exit;
    rs3_source_e rs3_source;
  } decoded_t;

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
