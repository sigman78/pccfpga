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

  // What `multiply_add` does
  typedef struct packed {
    logic is_signed;  // factors
    logic from_f16;  // `FTOI`: the first operand is an f16, and there is no second one
    logic add;  // the third operand
    logic [5:0] shift;  // to the right, up to 32
    logic round;
    // Only for FTOI
    logic to_unsigned;
    logic [2:0] extra;  // fraction bits above 24, which shift to the left
    logic [5:0] limit;  // numbers with this exponent, or a higher one, are too large
  } multiply_t;

  // Which result the integer unit of `execute_lane` takes. Known one stage in advance, because the
  // choice comes behind a carry chain or a shifter.
  typedef struct packed {
    logic sum;
    logic minus;
    // A result bit is 1 for these values of the operand bits. None of them: the result is not here.
    logic both;
    logic only_a;
    logic only_b;
    logic by_predicate;  // `a` if the first predicate is set, or else `b`
    logic other;  // from outside of the lane
    // Of the results that join one stage later
    logic left;
    logic right;
    logic pack;
    logic unpack;
  } integer_pick_t;

  function automatic integer_pick_t integer_pick(op_e op);
    integer_pick_t p;
    p = '0;
    case (op)
      OP_ADD: p.sum = 1'b1;
      OP_SUB: {p.sum, p.minus} = 2'b11;
      OP_AND: p.both = 1'b1;
      OP_OR: {p.both, p.only_a, p.only_b} = 3'b111;
      OP_XOR: {p.only_a, p.only_b} = 2'b11;
      OP_SEL: {p.both, p.by_predicate} = 2'b11;
      OP_VOTE, OP_SAVEXEC: p.other = 1'b1;
      OP_SHL: p.left = 1'b1;
      OP_SHR: p.right = 1'b1;
      OP_PACK: p.pack = 1'b1;
      OP_UNPACK: p.unpack = 1'b1;
      default: {p.both, p.only_b} = 2'b11;  // `b`, for MOVI and CALL
    endcase
    return p;
  endfunction

  // What `f16_fma` does
  typedef struct packed {
    logic add;  // instead of multiplying first
    logic subtract;
    logic from_integer;  // `ITOF`, and bytes that stand for 0.0 to 1.0
    logic value_signed;
    logic [5:0] top;  // exponent that the integer would have if its highest bit were 1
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
    logic is_launch;  // LAUNCH, which is also a store
    logic is_branch;  // the warp waits until the next pc is known
    logic is_jump;  // the next pc is known in decode
    logic is_last;  // finishes behind everything before it in its warp
    rs3_source_e rs3_source;
    unit_e unit;
    multiply_t multiply;
    f16_control_t f16;
    logic two_beats;  // each physical lane computes two threads at once, so it needs half the beats (DEC-100)
    logic half;  // of the other units, this one gives an f16, so bits 31:16 become 0 (ISA-070)
  } decoded_t;

  // What the memory pipeline has to know about an instruction
  typedef struct packed {
    logic store;
    logic atomic;
    logic launch;  // a store that goes to the command processor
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
    FAULT_LDS_BOUNDS,
    // These come from the command processor (ARCH-055)
    FAULT_NO_KERNEL,  // LAUNCH of a kernel that is not in the table
    FAULT_NO_ROOM  // too many launches of kernels wait
  } fault_e;

  typedef struct packed {
    fault_e cause;
    logic [31:0] pc;
    logic [2:0] warp_id;
    logic [31:0] bid_x;
    logic [31:0] bid_y;
  } fault_t;

  // What a launch does in each cycle, for the performance counters (rtl/event_unit.sv). Every cycle
  // is of one kind. shader/counters.py has the same lists in the same order.
  typedef enum logic [4:0] {
    // An instruction has a beat, and this unit computes its result
    CYCLE_INTEGER,
    CYCLE_MULTIPLY,
    CYCLE_F16,
    CYCLE_SFU,  // or SHFL
    CYCLE_CONTROL,  // branches, EXEC, BAR, EXIT
    CYCLE_MEMORY,
    CYCLE_OPERAND,  // the third operand is read in advance
    // None has one
    CYCLE_WRITE,  // the lanes are held, so that results of the memory unit can be written
    CYCLE_WAIT_MATH,  // a warp waits for a product, an f16 or the SFU
    CYCLE_WAIT_INTEGER,  // or for another result that does not come from memory
    CYCLE_SLOTS,  // or for one of the SLOTS, to access memory
    CYCLE_WAIT_BRANCH,  // or for the instruction behind a branch
    CYCLE_WAIT_FETCH,  // or for its next instruction
    CYCLE_WAIT_MEMORY,  // the warps wait for results of the memory unit
    CYCLE_WAIT_BARRIER,  // or for each other
    CYCLE_ISSUE,  // no warp had to wait, but it takes some cycles from the choice to the first beat
    CYCLE_EMPTY  // no warp is there, or only such that have ended
  } cycle_e;

  // What the oldest access in the memory unit does
  typedef enum logic [2:0] {
    ACCESS_STAGES,  // it passes the stages before or after the unit, which take a fixed time
    ACCESS_LOAD,  // it reads the data of a lane
    ACCESS_STORE,  // it writes the data of a lane
    ACCESS_ATOMIC,  // it is an ATOM_ADD
    ACCESS_COPY,  // a word of its line is copied into the cache
    ACCESS_LINE,  // it waits for the next word of its line
    ACCESS_QUEUE,  // requests leave only as fast as memory takes them
    ACCESS_WRITE  // its result is there, but the pipeline writes now
  } access_state_e;

  typedef struct packed {
    logic atomic;
    logic copying;
    logic line_ready;  // the next word of the line is there
    logic reading;
    logic storing;
    logic queue_full;
    logic [3:0] lanes;  // that are served
    logic line;  // a line is requested
    logic write;  // a write is requested
    logic bus_busy;  // a request waits, and the bus does not take it
    logic refetched;  // the line requested just before is the one that its set has lost last
  } lsu_events_t;

  typedef struct packed {
    logic start;  // of a launch
    logic running;
    cycle_e kind;
    logic in_memory;  // this cycle is idle because of the memory unit, and `state` says why
    access_state_e state;
    // These begin in this cycle
    logic instruction;
    logic scalar;  // one that runs once per warp
    logic load;
    logic store;
    logic atomic;
    logic [3:0] lanes;  // how many
    logic line;
    logic write;
    logic bus_busy;
    logic refetched;
  } events_t;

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
    logic [WARP_SIZE-1:0][31:0] rd_data;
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
