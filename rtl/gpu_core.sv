// One SIMT core with up to MAX_WARPS resident warps, for all stages of the ISA.
//
// Every instruction passes the same stages, so results leave in the order of issue. Only accesses to
// memory finish later, in cycles in which no other instruction writes (rtl/lsu.sv).
//
//   select  a warp that can fetch                    read1  read the registers and predicates
//   fetch   read the word at its pc                  read2  select the operands
//   word    register behind the instruction memory   x1     add, shift, multiply, resolve branches
//   decode  what the instruction does                x2     address to memory; x2 to x5 finish what
//   enter   put it into the scoreboard                      takes longer (rtl/execute_lane.sv)
//   choose  a warp whose next instruction can run    x6     round or saturate
//   load    read that instruction from its buffer    x7     select the result
//   beat    one beat per cycle: register addresses   write  write the registers, commit
//
// Between enter and choose, the scoreboard needs one more cycle to see that a warp is ready.
//
// A warp has one instruction between fetch and enter, and none while a branch is unresolved. So
// nothing is ever fetched in vain, and no stage has to be flushed. An instruction that writes EXEC
// counts as a branch (ISA-044), so everything behind it sees the new value.
//

module gpu_core
  import isa_pkg::*, core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET,
    parameter int unsigned ENTRIES = 4,  // of each warp in the scoreboard
    parameter bit SHARED = 1'b0  // other cores use the same memory, so that adds for ATOM_ADD
) (
    input logic clk,
    input logic rst,
    input logic imem_we,
    input logic [$clog2(T.imem_depth)-1:0] imem_addr,
    input logic [63:0] imem_data,
    input logic launch_valid,
    output logic launch_ready,
    input kernel_t kernel,
    // Which core takes the next workgroup (rtl/dispatcher.sv). A single core has `turn` = 1 and
    // `advance` = `claim`.
    input logic turn,
    output logic claim,
    input logic advance,
    output logic mem_req_valid,
    input logic mem_req_ready,
    output logic mem_req_write,
    output logic mem_req_atomic,  // a read after which memory adds `mem_req_data`
    output logic mem_req_launch,  // a write that is a LAUNCH (ISA-077) and not for memory
    output logic [31:0] mem_req_addr,
    output logic [T.mem_bus_width-1:0] mem_req_data,
    output logic [T.mem_bus_width/8-1:0] mem_req_strobe,
    input logic mem_resp_valid,
    output logic mem_resp_ready,
    input logic [T.mem_bus_width-1:0] mem_resp_data,
    output logic fault_valid,  // until the next reset (ISS-043)
    output fault_t fault,
    output events_t events,  // for performance counters
    // Two instructions can finish in one cycle: 1 is one that accessed memory and writes no register.
    output logic [1:0] commit_valid,
    output commit_t [1:0] commit
);
  localparam int unsigned LANES = T.phys_lanes;
  localparam int unsigned BEATS = WARP_SIZE / LANES;
  localparam int unsigned WARPS = T.max_warps;
  localparam int unsigned WARP_BITS = $clog2(WARPS);
  localparam int unsigned ENTRY_BITS = $clog2(ENTRIES);
  localparam int unsigned PC_BITS = $clog2(T.imem_depth);
  localparam int unsigned BASE_BITS = $clog2(T.vgpr_pool_per_lane);
  // The vGPRs of even and odd beats are in different memories. So an instruction with `two_beats`
  // reads and writes the registers of two beats in one cycle (DEC-100).
  localparam int unsigned BANKS = BEATS == 1 ? 1 : 2;
  localparam int unsigned ROWS = BEATS / BANKS;  // of a register in each bank
  localparam int unsigned VGPR_WORDS = T.vgpr_pool_per_lane * ROWS;  // per physical lane and bank
  localparam int unsigned VGPR_BITS = $clog2(VGPR_WORDS);
  localparam int unsigned SGPR_BITS = $clog2(32'(SGPR_LAST) - 32'(SGPR_FIRST) + 1);

  localparam int unsigned STAGES = 7;  // x1 to x7
  localparam int unsigned SLOTS = 8;  // memory instructions that are issued and not finished
  localparam int unsigned SLOT_BITS = $clog2(SLOTS);

  if (BEATS > 4) begin : g_unsupported
    $error("gpu_core: unsupported target");
  end
  if (ENTRIES != 1 << ENTRY_BITS) begin : g_entries
    $error("gpu_core: ENTRIES must be a power of 2");
  end

  // An instruction on its way through the stages
  typedef struct packed {
    instr_t instr;
    decoded_t decoded;
    logic [WARP_BITS-1:0] warp;  // slot
    logic [ENTRY_BITS-1:0] entry;  // of the scoreboard
    logic [PC_BITS-1:0] pc;
    logic [BASE_BITS-1:0] base;  // of its vGPRs
    logic extra;  // this cycle reads rs3 in advance, for two beats
    logic [2:0] beat;  // the first of two with `two_beats`
    logic last;  // beat
    logic [31:0] clock;  // sr_clock as this instruction sees it, in all lanes
    logic [31:0] seq;
    logic [WARP_SIZE-1:0] exec;
    logic [WARP_SIZE-1:0] lanes;  // that take part: EXEC and the guard, or lane 0
    logic [WARP_SIZE-1:0] exec_next;  // what SAVEXEC and SETEXEC write
  } op_t;

  logic [31:0] cycle;  // sr_clock
  always_ff @(posedge clk) cycle <= rst ? '0 : cycle + 1;

  // Warps ---------------------------------------------------------------------------------------

  logic start, stop;
  logic [WARP_BITS-1:0] start_slot, stop_slot;
  logic [2:0] start_warp_id, tid_warp_id, tid_beat;
  logic [31:0] start_bid_x, start_bid_y;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [31:0] start_pc;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [6:0] block_x, block_y;
  logic [WARPS-1:0][BASE_BITS-1:0] vgpr_base;
  logic [WARPS-1:0] resident;
  logic [LANES-1:0][5:0] tid_x, tid_y;
  logic [$clog2(T.lds_bytes)-1:0] lds_base;
  logic arrive, release_group, memory_idle;
  logic [WARP_BITS-1:0] arrive_slot, lds_slot;
  logic [WARPS-1:0] release_slots;

  dispatcher #(.T(T)) dispatch (.*);

  logic launched;
  logic [31:0] const_base, const_size, lds_bytes;
  assign launched = launch_valid && launch_ready;
  always_ff @(posedge clk)
    if (launched) begin
      const_base <= kernel.const_base;
      const_size <= kernel.const_size;
      lds_bytes  <= kernel.lds_bytes;
    end

  typedef struct packed {
    logic [2:0] warp_id;
    logic [31:0] bid_x;
    logic [31:0] bid_y;
  } position_t;

  position_t positions[WARPS];
  always_ff @(posedge clk)
    if (start)
      positions[start_slot] <= '{warp_id: start_warp_id, bid_x: start_bid_x, bid_y: start_bid_y};

  // Fetch and decode ----------------------------------------------------------------------------

  logic [WARPS-1:0][PC_BITS-1:0] pc;
  logic [WARPS-1:0] paused;  // an instruction is on its way, or a branch or EXIT was fetched
  logic [WARPS-1:0] has_room, can_fetch;
  logic select_valid, fetch_valid, word_valid, decode_valid;
  logic [WARP_BITS-1:0] select_warp, fetch_warp, word_warp, decode_warp;
  logic [PC_BITS-1:0] word_pc, decode_pc;
  logic [63:0] word;
  instr_t decode_instr;
  decoded_t decoded, raw_decoded;
  logic legal, raw_legal;
  logic raw_valid;
  logic [WARP_BITS-1:0] raw_warp;
  logic [PC_BITS-1:0] raw_pc;
  instr_t raw_instr;

  (* no_rw_check *) logic [63:0] imem[T.imem_depth];

  round_robin #(
      .N(WARPS)
  ) fetch_choice (
      .requests(can_fetch),
      .take(1'b1),
      .valid(select_valid),
      .choice(select_warp),
      .*
  );

  // From a register, like `ready` of the scoreboard. `paused` is late by two cycles, so a warp that was
  // chosen in one of the last two must be left out.
  always_ff @(posedge clk)
    for (int w = 0; w < WARPS; w++)
      can_fetch[w] <= resident[w] && !paused[w] && has_room[w] && !rst
          && !(select_valid && select_warp == WARP_BITS'(w))
          && !(fetch_valid && fetch_warp == WARP_BITS'(w));

  always_ff @(posedge clk) begin
    if (imem_we) imem[imem_addr] <= imem_data;
    fetch_warp <= select_warp;
    word <= imem[pc[fetch_warp]];
    word_warp <= fetch_warp;
    word_pc <= pc[fetch_warp];
    raw_instr <= word;
    raw_warp <= word_warp;
    raw_pc <= word_pc;
    decode_instr <= raw_instr;
    decode_warp <= raw_warp;
    decode_pc <= raw_pc;
    decoded <= raw_decoded;
    legal <= raw_legal;
    fetch_valid <= select_valid && !rst;
    word_valid <= fetch_valid && !rst;
    raw_valid <= word_valid && !rst;
    decode_valid <= raw_valid && !rst;
  end

  decode_unit decoder (
      .instr(raw_instr),
      .decoded(raw_decoded),
      .legal(raw_legal)
  );

  // Issue ---------------------------------------------------------------------------------------

  logic [WARPS-1:0] ready;
  logic [WARPS-1:0][ENTRY_BITS-1:0] next;
  logic [ENTRY_BITS-1:0] decode_entry;
  logic choice_valid, issue, hold, memory_busy;
  logic [WARP_BITS-1:0] choice;
  logic [WARPS-1:0] is_memory, wrong;  // the next instruction of each warp
  logic [WARPS-1:0] has_next, next_is_memory, waits_memory, waits_math, waits_other;
  logic [1:0] done;
  op_t [STAGES:1] x;  // stage registers, further below
  /* verilator lint_off UNUSEDSIGNAL */
  op_t write;  // what leaves the pipeline
  op_t finished;  // what leaves the memory unit
  op_t vgpr_write, sgpr_write;  // what writes each kind of register: one of these two
  /* verilator lint_on UNUSEDSIGNAL */

  scoreboard #(
      .WARPS(WARPS),
      .ENTRIES(ENTRIES)
  ) scores (
      .early_warp(raw_warp),
      .early_instr(raw_instr),
      .early_pred_a(raw_decoded.pred_a),
      .add(decode_valid),
      .add_warp(decode_warp),
      .add_instr(decode_instr),
      .add_decoded(decoded),
      .add_legal(legal),
      .add_entry(decode_entry),
      .issue_warp(choice),
      .done_warp({finished.warp, x[STAGES-2].warp}),
      .done_entry({finished.entry, x[STAGES-2].entry}),
      .*
  );

  round_robin #(
      .N(WARPS)
  ) issue_choice (
      .requests(ready),
      .take(issue),
      .valid(choice_valid),
      .*
  );

  // Instructions that wait to be issued
  logic [$bits(instr_t)+$bits(decoded_t)+PC_BITS-1:0] buffer[WARPS * ENTRIES];
  always_ff @(posedge clk)
    if (decode_valid) buffer[{decode_warp, decode_entry}] <= {decode_instr, decoded, decode_pc};

  logic [WARPS-1:0][31:0] seq;  // for the commit port only
  logic load, load_valid, beat_valid, beat_last;
  logic [WARP_BITS-1:0] load_warp;
  logic [ENTRY_BITS-1:0] load_entry;
  op_t loaded, beat;

  assign issue = choice_valid && (!load_valid || load);
  always_ff @(posedge clk) begin
    if (issue) begin
      load_warp  <= choice;
      load_entry <= next[choice];
    end
    load_valid <= !rst && (issue || load_valid && !load);
  end

  always_comb begin
    loaded = '0;
    {loaded.instr, loaded.decoded, loaded.pc} = buffer[{load_warp, load_entry}];
    loaded.warp = load_warp;
    loaded.entry = load_entry;
    loaded.base = vgpr_base[load_warp];
    loaded.extra = loaded.decoded.rs3_source == RS3_EXTRA;
    loaded.clock = cycle;
    loaded.seq = seq[load_warp];
  end

  // `beat_last` comes from a register, because the choice of the next instruction waits for it.
  localparam logic [2:0] LAST_EXTRA = BEATS == 1 ? 3'd0 : 3'(BEATS / 2 - 1);
  logic extra_ends;
  assign extra_ends = beat.decoded.scalar || beat.beat == LAST_EXTRA;

  function automatic logic is_double(logic two_beats);
    return two_beats && BANKS == 2;
  endfunction

  function automatic logic has_one_beat(logic scalar, logic two_beats);
    return scalar || BEATS == 1 || BEATS == 2 && two_beats;
  endfunction

  logic [2:0] stride;
  assign stride = is_double(beat.decoded.two_beats) ? 3'd2 : 3'd1;
  assign load = load_valid && !hold && (!beat_valid || beat_last);

  always_ff @(posedge clk) begin
    if (load) begin
      beat <= loaded;
      seq[load_warp] <= seq[load_warp] + 1;
      beat_last <= !loaded.extra
          && has_one_beat(loaded.decoded.scalar, loaded.decoded.two_beats);
    end else if (beat.extra) begin
      beat.beat  <= extra_ends ? '0 : beat.beat + 1;
      beat.extra <= !extra_ends;
      beat_last  <= extra_ends && has_one_beat(beat.decoded.scalar, beat.decoded.two_beats);
    end else begin
      beat.beat <= beat.beat + stride;
      beat_last <= beat.beat + stride == 3'(BEATS) - stride;
    end
    beat_valid <= !rst && (load || beat_valid && !beat_last);
    if (start) seq[start_slot] <= '0;
  end

  // Operands ------------------------------------------------------------------------------------
  //
  // Port A reads rs1 and port B reads rs2. A port that they leave free reads rs3. In an extra cycle
  // port A reads rs3. Each port reads the vGPRs of beats 2n and 2n + 1 together, one from each bank.

  logic [7:0] vgpr_a, vgpr_b;
  logic [SGPR_BITS-1:0] sgpr_a, sgpr_b;
  logic [2:0] row;

  function automatic logic [VGPR_BITS-1:0] vgpr_address(logic [BASE_BITS-1:0] base, logic [7:0] id,
                                                        logic [2:0] at_row);
    return VGPR_BITS'(32'(BASE_BITS'(base + BASE_BITS'(id))) * ROWS + 32'(at_row));
  endfunction

  always_comb begin
    vgpr_a = beat.extra || !is_vgpr(beat.instr.rs1) ? beat.instr.rs3 : beat.instr.rs1;
    vgpr_b = !is_vgpr(beat.instr.rs2) ? beat.instr.rs3 : beat.instr.rs2;
    sgpr_a = SGPR_BITS'(beat.extra || !is_sgpr(beat.instr.rs1) ? beat.instr.rs3 : beat.instr.rs1);
    sgpr_b = SGPR_BITS'(!is_sgpr(beat.instr.rs2) ? beat.instr.rs3 : beat.instr.rs2);
    row = beat.extra ? beat.beat : beat.beat >> 1;
  end

  // Stage registers
  logic read1_valid, read2_valid;
  logic [STAGES:1] x_valid;
  /* verilator lint_off UNUSEDSIGNAL */
  op_t read1, read2, x1;
  /* verilator lint_on UNUSEDSIGNAL */
  position_t read1_position;
  logic [WARPS-1:0][WARP_SIZE-1:0] exec;
  logic [WARP_SIZE-1:0] exec_next, guard;
  logic x2_is_memory;

  assign x1 = x[1];
  always_ff @(posedge clk) begin
    read1_valid <= beat_valid && !rst;
    read1 <= beat;
    read1.last <= beat_last;
    read1.exec <= exec[beat.warp];
    read1_position <= positions[beat.warp];
    read2_valid <= read1_valid && !rst;
    read2 <= read1;
    read2.lanes <= read1.decoded.scalar ? WARP_SIZE'(1) : read1.exec & guard;
    x_valid[1] <= read2_valid && !read2.extra && !rst;
    x[1] <= read2;
    for (int n = 2; n <= STAGES; n++) begin
      x_valid[n] <= x_valid[n-1] && !rst && !(n == 3 && x2_is_memory);
      x[n] <= x[n-1];
    end
    x[2].exec_next <= exec_next;
  end

  // Predicates, one memory for each lane and read port. p0 is true, so nobody writes it.
  logic [WARP_SIZE-1:0] source_a, source_b, read2_a, read2_b, x1_a, x1_b;
  logic [WARP_SIZE-1:0] pred_we, pred_data;
  logic [WARP_BITS+2:0] pred_waddr;

  for (genvar n = 0; n < WARP_SIZE; n++) begin : g_preds
    logic guards[WARPS*8], first[WARPS*8], second[WARPS*8];
    always_ff @(posedge clk)
      if (pred_we[n]) begin
        guards[pred_waddr] <= pred_data[n];
        first[pred_waddr]  <= pred_data[n];
        second[pred_waddr] <= pred_data[n];
      end
    assign guard[n] = read1.instr.pred[2:0] == '0
        || guards[{read1.warp, read1.instr.pred[2:0]}] != read1.instr.pred[3];
    assign source_a[n] = (read1.decoded.pred_a == '0 || first[{read1.warp, read1.decoded.pred_a}])
        != (read1.instr.op == OP_SEL ? read1.instr.rs3[3] : read1.instr.rs1[3]);
    assign source_b[n] = (read1.instr.rs2[2:0] == '0 || second[{read1.warp, read1.instr.rs2[2:0]}])
        != read1.instr.rs2[3];
  end
  always_ff @(posedge clk) begin
    {read2_a, read2_b} <= {source_a, source_b};
    {x1_a, x1_b} <= {read2_a, read2_b};
  end

  assign tid_warp_id = read1_position.warp_id;
  assign tid_beat = read1.beat;

  // Value of an operand that is in no register file
  function automatic logic [31:0] special(logic [7:0] id, logic [2:0] lane, logic [5:0] tx,
                                          logic [5:0] ty);
    case (id)
      SR_LANE_ID: return 32'(lane);
      SR_WARP_ID: return 32'(read1_position.warp_id);
      SR_TID_X: return 32'(tx);
      SR_TID_Y: return 32'(ty);
      SR_BID_X: return read1_position.bid_x;
      SR_BID_Y: return read1_position.bid_y;
      SR_BDIM_X: return 32'(block_x);
      SR_BDIM_Y: return 32'(block_y);
      SR_EXEC: return 32'(read1.exec);
      SR_CLOCK: return read1.clock;
      default: return constant_bits(id);  // also 0 for sr_zero
    endcase
  endfunction

  function automatic logic [31:0] operand(logic [7:0] id, logic [31:0] vgpr, logic [31:0] sgpr,
                                          logic [31:0] other);
    return is_vgpr(id) ? vgpr : is_sgpr(id) ? sgpr : other;
  endfunction

  // Lanes that take part in a beat
  function automatic logic [LANES-1:0] of_beat(logic [WARP_SIZE-1:0] mask, logic [2:0] at_beat);
    return LANES'(mask >> 32'(at_beat) * LANES);
  endfunction

  logic [LANES-1:0][31:0] result, address, store_data, x1_a_data, x1_b_data, shuffled;
  logic [LANES-1:0] pred_result;
  logic [LANES-1:0][15:0] high_result, x1_high_data;  // of the next beat, with `two_beats`
  logic [LANES-1:0][1:0][15:0] looked_up;  // for this beat and the next one
  logic [31:0] warp_value;  // the result of VOTE and SAVEXEC

  // Writeback, further below
  logic write_valid;
  logic [LANES-1:0] write_lanes, write_preds;
  logic [LANES-1:0] vgpr_lanes;  // 0 if no vGPR is written
  logic [LANES-1:0] high_vgpr_lanes;  // of the next beat. 0 without `two_beats`
  logic [LANES-1:0][31:0] vgpr_data;
  logic [LANES-1:0][15:0] high_vgpr_data;
  logic sgpr_valid;
  logic [31:0] sgpr_data;
  logic [31:0] sgpr_data_a, sgpr_data_b;

  for (genvar n = 0; n < LANES; n++) begin : g_lane
    logic [BANKS-1:0][31:0] banks_a, banks_b;
    logic [31:0] data_a, data_b, a, b, c, third, extra_data, other_a, other_b, other_c;
    logic [15:0] high_a, high_b, high_c, high_third;
    (* keep *) logic is_odd;  // beat
    always_ff @(posedge clk) is_odd <= read1.beat[0] && BANKS == 2;
    assign data_a = banks_a[is_odd&&BANKS==2];
    assign data_b = banks_b[is_odd&&BANKS==2];

    always_ff @(posedge clk) begin
      other_a <= special(read1.instr.rs1, 3'(32'(read1.beat) * LANES + n), tid_x[n], tid_y[n]);
      other_b <= special(read1.instr.rs2, 3'(32'(read1.beat) * LANES + n), tid_x[n], tid_y[n]);
      other_c <= special(read1.instr.rs3, 3'(32'(read1.beat) * LANES + n), tid_x[n], tid_y[n]);
      // A number is extended with its sign, but an f16 with 0 (ISA-090). A MOVI may have any rs2.
      if (read1.instr.rs2 == C_IMM)
        other_b <= {{16{read1.instr.imm16[15] && read1.instr.type_code != TYPE_F16}}, read1.instr.imm16};
      if (read1.instr.op == OP_MOVI) other_b <= imm32(read1.instr);
      if (read1.instr.op == OP_CALL) other_b <= 32'(read1.pc) + 1;
    end

    // rs3 of two beats is read at once, and used in the order of the beats.
    logic [31:0] extra_even[4], extra_odd[4];
    always_ff @(posedge clk)
      if (read2_valid && read2.extra) begin
        extra_even[read2.beat[1:0]] <= is_vgpr(read2.instr.rs3) ? banks_a[0] : sgpr_data_a;
        extra_odd[read2.beat[1:0]]  <= is_vgpr(read2.instr.rs3) ? banks_a[BANKS-1] : sgpr_data_a;
      end
    assign extra_data = read2.beat[0] ? extra_odd[read2.beat[2:1]] : extra_even[read2.beat[2:1]];

    always_comb
      case (read2.decoded.rs3_source)
        RS3_PORT_A: third = operand(read2.instr.rs3, data_a, sgpr_data_a, other_c);
        RS3_PORT_B: third = operand(read2.instr.rs3, data_b, sgpr_data_b, other_c);
        default: third = extra_data;
      endcase

    // The same for the f16 of the next beat. The operands that differ between threads and are in no
    // register, sr_lane_id and sr_tid_*, are below 1024. As an f16 they all count as 0 (ISA-071), so
    // those of this beat will do.
    always_comb
      case (read2.decoded.rs3_source)
        RS3_PORT_A:
        high_third = 16'(operand(read2.instr.rs3, banks_a[BANKS-1], sgpr_data_a, other_c));
        RS3_PORT_B:
        high_third = 16'(operand(read2.instr.rs3, banks_b[BANKS-1], sgpr_data_b, other_c));
        default: high_third = 16'(extra_odd[read2.beat[2:1]]);
      endcase
    always_ff @(posedge clk) begin
      high_a <= 16'(operand(read2.instr.rs1, banks_a[BANKS-1], sgpr_data_a, other_a));
      high_b <= 16'(operand(read2.instr.rs2, banks_b[BANKS-1], sgpr_data_b, other_b));
      high_c <= high_third;
    end
    assign x1_high_data[n] = high_a;

    always_ff @(posedge clk) begin
      a <= operand(read2.instr.rs1, data_a, sgpr_data_a, other_a);
      b <= read2.instr.op inside {OP_MOVI, OP_CALL} ? other_b
          : operand(read2.instr.rs2, data_b, sgpr_data_b, other_b);
      c <= third;
      address[n] <= a + b + 32'(signed'(x1.instr.imm16));  // ISA-030
      store_data[n] <= c;
    end
    assign x1_a_data[n] = a;
    assign x1_b_data[n] = b;

    // Copies of x1 for this lane alone. One register for all lanes would need the longest wires.
    // tools/synth.py tells Yosys not to merge them.
    /* verilator lint_off UNUSEDSIGNAL */
    (* keep *) instr_t lane_instr;
    (* keep *) decoded_t lane_decoded;
    (* keep *) integer_pick_t lane_pick;
    /* verilator lint_on UNUSEDSIGNAL */
    always_ff @(posedge clk) begin
      lane_instr <= read2.instr;
      lane_decoded <= read2.decoded;
      lane_pick <= integer_pick(read2.instr.op);
    end

    execute_lane lane (
        .instr(lane_instr),
        .decoded(lane_decoded),
        .preds({x1_b[3'(32'(x1.beat)*LANES+n)], x1_a[3'(32'(x1.beat)*LANES+n)]}),
        .pick(lane_pick),
        .other(n == 0 ? warp_value : '0),
        .s6_decoded(x[STAGES-1].decoded),
        .looked_up(looked_up[n][0]),
        .high_looked_up(looked_up[n][1]),
        .shuffled(shuffled[n]),
        .result(result[n]),
        .high_result(high_result[n]),
        .pred_result(pred_result[n]),
        .*
    );

    // Two copies give two read ports (TGT-004).
    for (genvar m = 0; m < BANKS; m++) begin : g_bank
      logic [3:0] we;
      logic [31:0] wdata;
      assign we = {4{vgpr_lanes[n] && (BANKS == 1 || vgpr_write.beat[0] == 1'(m))
          || m == 1 && high_vgpr_lanes[n]}};
      assign wdata = m == 1 && vgpr_write.decoded.two_beats ? 32'(high_vgpr_data[n]) : vgpr_data[n];
      ram_1r1w #(
          .DEPTH(VGPR_WORDS)
      ) vgprs_a (
          .waddr(vgpr_address(vgpr_write.base, vgpr_write.instr.rd, 3'(32'(vgpr_write.beat) / BANKS))),
          .raddr(vgpr_address(beat.base, vgpr_a, row)),
          .rdata(banks_a[m]),
          .*
      );
      ram_1r1w #(
          .DEPTH(VGPR_WORDS)
      ) vgprs_b (
          .waddr(vgpr_address(vgpr_write.base, vgpr_write.instr.rd, 3'(32'(vgpr_write.beat) / BANKS))),
          .raddr(vgpr_address(beat.base, vgpr_b, row)),
          .rdata(banks_b[m]),
          .*
      );
    end
  end

  logic [3:0] sgpr_we;
  assign sgpr_we = {4{sgpr_valid}};
  ram_1r1w #(
      .DEPTH(WARPS << SGPR_BITS)
  ) sgprs_a (
      .we(sgpr_we),
      .waddr({sgpr_write.warp, SGPR_BITS'(sgpr_write.instr.rd)}),
      .wdata(sgpr_data),
      .raddr({beat.warp, sgpr_a}),
      .rdata(sgpr_data_a),
      .*
  );
  ram_1r1w #(
      .DEPTH(WARPS << SGPR_BITS)
  ) sgprs_b (
      .we(sgpr_we),
      .waddr({sgpr_write.warp, SGPR_BITS'(sgpr_write.instr.rd)}),
      .wdata(sgpr_data),
      .raddr({beat.warp, sgpr_b}),
      .rdata(sgpr_data_b),
      .*
  );

  // The two threads of a physical lane share a table.
  logic [LANES-1:0][1:0][15:0] angles;
  for (genvar n = 0; n < LANES; n++) begin : g_angle
    assign angles[n] = {x1_high_data[n], 16'(x1_a_data[n])};
  end
  sfu #(
      .LANES(2 * LANES)
  ) functions (
      .clk,
      .fn(sfu_space_e'(x1.instr.space)),
      .x(angles),
      .result(looked_up)
  );

  shuffle #(
      .LANES(LANES)
  ) exchange (
      .put(x_valid[1] && x1.instr.op == OP_SHFL),
      .put_beat(x1.beat),
      .put_last(x1.last),
      .put_data(x1_a_data),
      .put_choice(x1_b_data),
      .put_xor(x1.instr.space == SHFL_XOR),
      .result(shuffled),
      .*
  );

  // Program counters, branches and EXEC (ISA-040 to ISA-044) -------------------------------------

  logic resolve, taken, first_is_zero;
  logic [WARP_SIZE-1:0] ballot;
  // The decision goes into registers before it goes to the warp, because the way from the lanes to
  // `pc` is long. This costs no cycle: fetch reads `pc` 3 cycles after `resolve` at the earliest.
  logic resolved, jumps, returns;
  logic [WARP_BITS-1:0] resolved_warp;
  logic [WARP_SIZE-1:0] resolved_exec;
  logic [PC_BITS-1:0] branch_pc, return_pc;
  assign resolve = x_valid[1] && x1.last && x1.decoded.is_branch;
  assign first_is_zero = x1_a_data[0] == '0;
  assign ballot = x1.exec & x1_a;
  assign arrive_slot = x1.warp;

  always_comb begin
    case (x1.instr.op)
      OP_SAVEXEC: exec_next = ballot;
      OP_SETEXEC: exec_next = 8'(x1_a_data[0]) ^ (x1.instr.space == SETEXEC_XOR ? x1.exec : '0);
      default: exec_next = x1.exec;
    endcase
    case (x1.instr.op)
      OP_SAVEXEC, OP_SETEXEC: taken = exec_next == '0;
      OP_BRA: taken = first_is_zero == (x1.instr.space == BRA_Z);
      default: taken = 1'b0;
    endcase
    warp_value = 32'(x1.exec);
    if (x1.instr.op == OP_VOTE)
      case (x1.instr.space)
        VOTE_BALLOT: warp_value = 32'(ballot);
        VOTE_ANY: warp_value = 32'(ballot != '0);
        default: warp_value = 32'(ballot == x1.exec);
      endcase
  end

  always_ff @(posedge clk) begin
    arrive <= resolve && x1.instr.op == OP_BAR && !rst;
    if (fetch_valid) paused[fetch_warp] <= 1'b1;
    if (decode_valid) begin
      // At an illegal word the pc stays, for the report.
      if (legal)
        pc[decode_warp] <= decode_pc + 1 + (decoded.is_jump ? PC_BITS'(decode_instr.imm16) : '0);
      if (legal && !decoded.is_branch && decode_instr.op != OP_EXIT)
        paused[decode_warp] <= 1'b0;
    end
    if (resolve && x1.instr.op != OP_BAR) paused[x1.warp] <= 1'b0;
    resolved <= resolve && !rst;
    jumps <= taken || x1.instr.op == OP_RET;
    returns <= x1.instr.op == OP_RET;
    resolved_warp <= x1.warp;
    resolved_exec <= exec_next;
    branch_pc <= x1.pc + 1 + PC_BITS'(x1.instr.imm16);
    return_pc <= PC_BITS'(x1_a_data[0]);
    if (resolved) begin
      if (jumps) pc[resolved_warp] <= returns ? return_pc : branch_pc;
      exec[resolved_warp] <= resolved_exec;
    end
    for (int n = 0; n < WARPS; n++) if (release_group && release_slots[n]) paused[n] <= 1'b0;
    if (start) begin
      pc[start_slot] <= PC_BITS'(start_pc);
      paused[start_slot] <= 1'b0;
      exec[start_slot] <= '1;
    end
  end

  // Memory --------------------------------------------------------------------------------------
  //
  // A finished beat is written in a cycle in which the pipeline writes no register of the same kind,
  // vGPR or sGPR (DEC-125). If none comes for 8 cycles, `hold` makes one. A store, or an atomic
  // addition without a destination, writes nothing and does not wait.

  op_t accesses[SLOTS];
  /* verilator lint_off UNUSEDSIGNAL */
  op_t x2, access, failed;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [SLOT_BITS-1:0] push_slot, lsu_slot, lsu_fault_slot;
  logic [SLOT_BITS:0] issued, next_issued;  // memory instructions that are not finished
  logic lsu_valid, lsu_take, lsu_write, lsu_last, x2_push;
  logic writes_vgpr, writes_sgpr;  // the last stage of the pipeline does
  logic [2:0] lsu_beat;
  logic [3:0] lsu_age;
  logic [WARP_SIZE-1:0] lsu_lanes;
  logic [LANES-1:0][31:0] lsu_data;
  logic [WARP_SIZE-1:0][31:0] lsu_all_addr, lsu_all_data;
  access_t push_access;
  lsu_events_t lsu_events;
  fault_e lsu_fault;

  assign x2 = x[2];
  assign x2_is_memory = x2.decoded.is_load || x2.decoded.is_store || x2.decoded.is_atomic;
  assign x2_push = x_valid[2] && x2_is_memory;
  assign next_issued = issued + (SLOT_BITS + 1)'(issue && is_memory[choice])
      - (SLOT_BITS + 1)'(done[1]);
  assign hold = lsu_age[3];
  assign lsu_write = lsu_valid && access.decoded.writes_rd
      && !(is_vgpr(access.instr.rd) ? writes_vgpr : writes_sgpr);
  assign lsu_take = lsu_write || lsu_valid && !access.decoded.writes_rd;
  assign lds_slot = x2.warp;
  assign push_access = '{
      store: x2.decoded.is_store,
      atomic: x2.decoded.is_atomic,
      launch: x2.decoded.is_launch,
      wide: x2.decoded.writes_rd && !x2.decoded.scalar,
      space: ld_space_e'(x2.instr.space),
      element: mem_type_e'(x2.instr.type_code),
      lds_base: 16'(lds_base)
  };

  lsu #(
      .T(T),
      .SLOTS(SLOTS),
      .SHARED(SHARED)
  ) memory (
      .flush(launched),
      .push(x2_push),
      .push_beat(x2.beat),
      .push_last(x2.last),
      .push_lanes(x2.lanes),
      .push_addr(address),
      .push_data(store_data),
      .valid(lsu_valid),
      .take(lsu_take),
      .slot(lsu_slot),
      .beat(lsu_beat),
      .last(lsu_last),
      .lanes(lsu_lanes),
      .data(lsu_data),
      .all_addr(lsu_all_addr),
      .all_data(lsu_all_data),
      .fault(lsu_fault),
      .fault_slot(lsu_fault_slot),
      .idle(memory_idle),
      .*
  );

  assign access = accesses[lsu_slot];
  assign failed = accesses[lsu_fault_slot];

  always_ff @(posedge clk) begin
    if (x2_push && x2.beat == '0) accesses[push_slot] <= x2;
    if (x2_push && x2.last) push_slot <= push_slot + 1;
    issued <= next_issued;
    memory_busy <= next_issued == (SLOT_BITS + 1)'(SLOTS) && !rst;
    lsu_age <= !lsu_valid || lsu_take ? '0 : hold ? lsu_age : lsu_age + 1;
    if (rst) begin
      push_slot <= '0;
      issued <= '0;
      lsu_age <= '0;
    end
  end

  // Faults --------------------------------------------------------------------------------------
  //
  // The warp of a wrong instruction stops, and so does the memory pipeline at a wrong access. The
  // launch then never ends, and only a reset helps. An illegal word counts when all instructions
  // before it have finished, so the first wrong instruction of a warp is the one that is reported.

  logic illegal;
  logic [WARP_BITS-1:0] wrong_warp, illegal_warp, fault_warp;
  logic [PC_BITS-1:0] illegal_pc;
  always_comb begin
    wrong_warp = '0;
    for (int n = WARPS - 1; n >= 0; n--) if (wrong[n]) wrong_warp = WARP_BITS'(n);
  end
  assign fault_warp = lsu_fault != FAULT_NONE ? failed.warp : illegal_warp;

  always_ff @(posedge clk) begin
    illegal <= wrong != '0 && !rst;
    illegal_warp <= wrong_warp;
    illegal_pc <= pc[wrong_warp];
    if (!fault_valid) begin
      fault_valid <= illegal || lsu_fault != FAULT_NONE;
      fault <= '{
          cause: lsu_fault != FAULT_NONE ? lsu_fault : FAULT_ILLEGAL,
          pc: 32'(lsu_fault != FAULT_NONE ? failed.pc : illegal_pc),
          warp_id: positions[fault_warp].warp_id,
          bid_x: positions[fault_warp].bid_x,
          bid_y: positions[fault_warp].bid_y
      };
    end
    if (rst) fault_valid <= 1'b0;
  end

  // Writeback -----------------------------------------------------------------------------------

  assign done[0] = x_valid[STAGES-2] && x[STAGES-2].last;

  // The last stage and the memory unit can write in the same cycle, if one writes a vGPR and the other
  // an sGPR, or if the last stage writes no register: a branch, or a CMP, which writes predicates.
  always_ff @(posedge clk) begin
    writes_vgpr <= x_valid[STAGES-1] && x[STAGES-1].decoded.writes_rd
        && is_vgpr(x[STAGES-1].instr.rd) && !rst;
    writes_sgpr <= x_valid[STAGES-1] && x[STAGES-1].decoded.writes_rd
        && is_sgpr(x[STAGES-1].instr.rd) && !rst;

    write <= x[STAGES];
    write_valid <= x_valid[STAGES] && !rst;
    write_lanes <= of_beat(x[STAGES].lanes, x[STAGES].beat);
    write_preds <= pred_result;
    finished <= access;
    finished.beat <= lsu_beat;
    done[1] <= lsu_take && lsu_last && !rst;  // one cycle late, because `lsu_last` is

    vgpr_write <= x[STAGES];
    vgpr_lanes <= of_beat(x[STAGES].lanes, x[STAGES].beat);
    vgpr_data <= result;
    high_vgpr_lanes <= is_double(x[STAGES].decoded.two_beats)
        ? of_beat(x[STAGES].lanes, x[STAGES].beat + 1) : '0;
    high_vgpr_data <= high_result;
    if (!writes_vgpr) begin
      vgpr_write <= access;
      vgpr_write.beat <= lsu_beat;
      vgpr_lanes <= lsu_write && is_vgpr(access.instr.rd) ? of_beat(lsu_lanes, lsu_beat) : '0;
      vgpr_data <= lsu_data;
      high_vgpr_lanes <= '0;
    end
    sgpr_write <= writes_sgpr ? x[STAGES] : access;
    sgpr_valid <= writes_sgpr ? x[STAGES].lanes[0]
        : lsu_write && is_sgpr(access.instr.rd) && lsu_lanes[0];
    sgpr_data <= writes_sgpr ? result[0] : lsu_data[0];
    if (rst) begin
      vgpr_lanes <= '0;
      high_vgpr_lanes <= '0;
      sgpr_valid <= 1'b0;
    end
  end

  assign pred_waddr = {write.warp, write.instr.rd[2:0]};
  for (genvar n = 0; n < WARP_SIZE; n++) begin : g_pred_write
    assign pred_we[n] = write_valid && write.decoded.writes_pd && write_lanes[n%LANES]
        && 32'(write.beat) == n / LANES;
    assign pred_data[n] = write_preds[n%LANES];
  end

  always_ff @(posedge clk)
    stop <= x_valid[STAGES] && x[STAGES].last && x[STAGES].instr.op == OP_EXIT && !rst;
  assign stop_slot = x[STAGES].warp;

  // Performance counters ------------------------------------------------------------------------

  event_unit #(
      .WARPS(WARPS)
  ) observer (
      .running(!launch_ready),
      .beat_extra(beat.extra),
      .beat_op(beat.instr.op),
      .beat_decoded(beat.decoded),
      .blocked(lsu_valid && !lsu_take),
      .decode_legal(legal),
      .decode_op(decode_instr.op),
      .decode_is_branch(decoded.is_branch),
      .*
  );

  // Commit port ---------------------------------------------------------------------------------
  //
  // Assembled over the beats, and removed by synthesis if nobody reads it. The pipeline and the memory
  // unit can finish an instruction in the same cycle, so each has its own record.

  commit_t [1:0] partial;
  commit_t record, access_record;
  logic access_taken;
  logic [WARP_SIZE-1:0] access_lanes;
  logic [LANES-1:0][31:0] pipeline_data, access_beat;
  logic [LANES-1:0] high_lanes;
  logic [WARP_SIZE-1:0][31:0] access_addr, access_data;

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic commit_t header(op_t op, position_t position);
    /* verilator lint_on UNUSEDSIGNAL */
    header = '0;
    header.bid_x = position.bid_x;
    header.bid_y = position.bid_y;
    header.warp_id = position.warp_id;
    header.seq = op.seq;
    header.pc = 32'(op.pc);
    header.instr = op.instr;
    header.exec_mask = op.exec;
    header.clock = op.clock;
    header.rd_en = op.decoded.writes_rd;
    header.rd_id = op.instr.rd;
    header.pd_en = op.decoded.writes_pd;
    header.pd_id = op.instr.rd[2:0];
    header.exec_en = op.instr.op inside {OP_SAVEXEC, OP_SETEXEC};
    header.exec_data = op.exec_next;
  endfunction

  always_comb begin
    record = write.beat == '0 ? header(write, positions[write.warp]) : partial[0];
    for (int n = 0; n < LANES; n++) begin
      if (write_lanes[n] && write.decoded.writes_rd) begin
        record.rd_lanes[3'(32'(write.beat)*LANES+n)] = 1'b1;
        record.rd_data[3'(32'(write.beat)*LANES+n)]  = pipeline_data[n];
      end
      if (write_lanes[n] && write.decoded.writes_pd) begin
        record.pd_lanes[3'(32'(write.beat)*LANES+n)] = 1'b1;
        record.pd_data[3'(32'(write.beat)*LANES+n)]  = write_preds[n];
      end
      if (high_lanes[n] && write.decoded.writes_rd) begin
        record.rd_lanes[3'((32'(write.beat)+1)*LANES+n)] = 1'b1;
        record.rd_data[3'((32'(write.beat)+1)*LANES+n)]  = 32'(high_vgpr_data[n]);
      end
    end
    access_record = finished.beat == '0 ? header(finished, positions[finished.warp]) : partial[1];
    for (int n = 0; n < LANES; n++)
      if (finished.decoded.writes_rd && access_lanes[3'(32'(finished.beat)*LANES+n)]) begin
        access_record.rd_lanes[3'(32'(finished.beat)*LANES+n)] = 1'b1;
        access_record.rd_data[3'(32'(finished.beat)*LANES+n)]  = access_beat[n];
      end
    access_record.mem_lanes = access_lanes;
    access_record.mem_addr = access_addr;
    access_record.mem_data = access_data;
  end

  always_ff @(posedge clk) begin
    pipeline_data <= result;
    high_lanes <= is_double(x[STAGES].decoded.two_beats)
        ? of_beat(x[STAGES].lanes, x[STAGES].beat + 1) : '0;
    access_taken <= lsu_take && !rst;
    access_beat <= lsu_data;
    access_lanes <= lsu_lanes;
    access_addr <= lsu_all_addr;
    access_data <= lsu_all_data;
    if (write_valid) partial[0] <= record;
    if (access_taken) partial[1] <= access_record;
    commit <= {access_record, record};
    commit_valid <= {done[1], write_valid && write.last} & {2{!rst}};
  end
endmodule
