// One SIMT core. This version (milestone M3) runs Stage 0 with up to MAX_WARPS resident warps.
//
// Every instruction passes the same stages, so results leave in the order of issue. Only accesses to
// global memory finish later, in cycles in which no other instruction writes.
//
//   select  a warp that can fetch                    beat   one beat per cycle: register addresses
//   fetch   read the word at its pc                  read1  read the register files
//   word    register behind the instruction memory   read2  select the operands
//   decode  enter it into the scoreboard             x1     add, shift, multiply, resolve branches
//   choose  a warp whose next instruction can run    x2     select or add up the result
//   load    read that instruction from its buffer    write  write the registers, commit
//
// Between decode and choose, the scoreboard needs one more cycle to see that a warp is ready.
//
// A warp has one instruction between fetch and decode, and none while a branch is unresolved. So
// nothing is ever fetched in vain, and no stage has to be flushed.
//
// Fixed for now: REG_RAM_OUTREG = 1 and VGPR_READ_PORTS = 2.

module gpu_core
  import isa_pkg::*, core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET,
    // To measure the choices of ISS-037
    parameter int unsigned SCALAR_BEATS = 1,  // cycles that a scalar instruction occupies
    parameter int unsigned EARLY_JUMP = 1,  // BRA without a condition is resolved in decode
    parameter int unsigned ENTRIES = 4  // of each warp in the scoreboard
) (
    input logic clk,
    input logic rst,
    input logic imem_we,
    input logic [$clog2(T.imem_depth)-1:0] imem_addr,
    input logic [63:0] imem_data,
    input logic launch_valid,
    output logic launch_ready,
    input kernel_t kernel,
    output logic mem_req_valid,
    input logic mem_req_ready,
    output logic mem_req_write,
    output logic [31:0] mem_req_addr,
    output logic [T.mem_bus_width-1:0] mem_req_data,
    output logic [T.mem_bus_width/8-1:0] mem_req_strobe,
    input logic mem_resp_valid,
    output logic mem_resp_ready,
    input logic [T.mem_bus_width-1:0] mem_resp_data,
    output logic commit_valid,
    output commit_t commit
);
  localparam int unsigned LANES = T.phys_lanes;
  localparam int unsigned BEATS = WARP_SIZE / LANES;
  localparam int unsigned WARPS = T.max_warps;
  localparam int unsigned WARP_BITS = $clog2(WARPS);
  localparam int unsigned ENTRY_BITS = $clog2(ENTRIES);
  localparam int unsigned PC_BITS = $clog2(T.imem_depth);
  localparam int unsigned BASE_BITS = $clog2(T.vgpr_pool_per_lane);
  localparam int unsigned VGPR_WORDS = T.vgpr_pool_per_lane * BEATS;  // per physical lane
  localparam int unsigned VGPR_BITS = $clog2(VGPR_WORDS);
  localparam int unsigned SGPR_BITS = $clog2(32'(SGPR_LAST) - 32'(SGPR_FIRST) + 1);

  if (T.reg_ram_outreg != 1 || T.vgpr_read_ports != 2) begin : g_unsupported
    $error("gpu_core: unsupported target");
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
    logic [2:0] beat;
    logic last;  // beat
    logic [31:0] clock;  // sr_clock as this instruction sees it, in all lanes
    logic [31:0] seq;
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

  dispatcher #(.T(T)) dispatch (.*);

  typedef struct packed {
    logic [2:0] warp_id;
    logic [31:0] bid_x;
    logic [31:0] bid_y;
  } position_t;

  position_t positions[WARPS];
  logic [WARPS-1:0][WARP_SIZE-1:0] exec;
  always_ff @(posedge clk)
    if (start) begin
      positions[start_slot] <= '{warp_id: start_warp_id, bid_x: start_bid_x, bid_y: start_bid_y};
      exec[start_slot] <= '1;
    end

  // Fetch and decode ----------------------------------------------------------------------------

  logic [WARPS-1:0][PC_BITS-1:0] pc;
  logic [WARPS-1:0] paused;  // an instruction is on its way, or a branch or EXIT was fetched
  logic [WARPS-1:0] has_room;
  logic select_valid, fetch_valid, word_valid, decode_valid;
  logic [WARP_BITS-1:0] select_warp, fetch_warp, word_warp, decode_warp;
  logic [PC_BITS-1:0] word_pc, decode_pc;
  logic [63:0] word;
  instr_t decode_instr;
  decoded_t decoded;
  logic jump;

  (* no_rw_check *) logic [63:0] imem[T.imem_depth];

  round_robin #(
      .N(WARPS)
  ) fetch_choice (
      .requests(resident & ~paused & has_room),
      .take(1'b1),
      .valid(select_valid),
      .choice(select_warp),
      .*
  );

  always_ff @(posedge clk) begin
    if (imem_we) imem[imem_addr] <= imem_data;
    fetch_warp <= select_warp;
    word <= imem[pc[fetch_warp]];
    word_warp <= fetch_warp;
    word_pc <= pc[fetch_warp];
    decode_instr <= word;
    decode_warp <= word_warp;
    decode_pc <= word_pc;
    fetch_valid <= select_valid && !rst;
    word_valid <= fetch_valid && !rst;
    decode_valid <= word_valid && !rst;
  end

  decode_unit decoder (
      .instr(decode_instr),
      .decoded
  );
  assign jump = EARLY_JUMP != 0 && decoded.is_branch && decode_instr.space == BRA_ALWAYS;

  // Issue ---------------------------------------------------------------------------------------

  logic [WARPS-1:0] ready;
  logic [WARPS-1:0][ENTRY_BITS-1:0] next;
  logic [ENTRY_BITS-1:0] decode_entry;
  logic choice_valid, issue, hold, memory_busy;
  logic [WARP_BITS-1:0] choice;
  logic [WARPS-1:0] is_memory;  // the next instruction of each warp
  logic [1:0] done;
  op_t read2;  // stage register, further below
  op_t written;  // `write` in the next cycle

  scoreboard #(
      .WARPS(WARPS),
      .ENTRIES(ENTRIES)
  ) scores (
      .add(decode_valid),
      .add_warp(decode_warp),
      .add_instr(decode_instr),
      .add_decoded(decoded),
      .add_entry(decode_entry),
      .issue_warp(choice),
      .done_warp({written.warp, read2.warp}),
      .done_entry({written.entry, read2.entry}),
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

  logic [2:0] final_beat;
  assign final_beat = beat.extra ? (beat.decoded.scalar || BEATS == 1 ? '0 : 3'(BEATS / 2 - 1))
      : beat.decoded.scalar ? 3'(SCALAR_BEATS - 1) : 3'(BEATS - 1);
  assign beat_last = beat.beat == final_beat && !beat.extra;
  assign load = load_valid && !hold && (!beat_valid || beat_last);

  always_ff @(posedge clk) begin
    if (load) begin
      beat <= loaded;
      seq[load_warp] <= seq[load_warp] + 1;
    end else if (beat.beat == final_beat) begin
      beat.beat  <= '0;
      beat.extra <= 1'b0;
    end else beat.beat <= beat.beat + 1;
    beat_valid <= !rst && (load || beat_valid && !beat_last);
    if (start) seq[start_slot] <= '0;
  end

  // Operands ------------------------------------------------------------------------------------
  //
  // Port A reads rs1 and port B reads rs2. A port that they leave free reads rs3. In an extra cycle
  // both read rs3, for beats 2n and 2n + 1.

  logic [7:0] vgpr_a, vgpr_b;
  logic [SGPR_BITS-1:0] sgpr_a, sgpr_b;
  logic [2:0] beat_a, beat_b;

  function automatic logic [VGPR_BITS-1:0] vgpr_address(logic [BASE_BITS-1:0] base, logic [7:0] id,
                                                        logic [2:0] at_beat);
    return VGPR_BITS'(32'(BASE_BITS'(base + BASE_BITS'(id))) * BEATS + 32'(at_beat));
  endfunction

  always_comb begin
    vgpr_a = beat.extra || !is_vgpr(beat.instr.rs1) ? beat.instr.rs3 : beat.instr.rs1;
    vgpr_b = beat.extra || !is_vgpr(beat.instr.rs2) ? beat.instr.rs3 : beat.instr.rs2;
    sgpr_a = SGPR_BITS'(beat.extra || !is_sgpr(beat.instr.rs1) ? beat.instr.rs3 : beat.instr.rs1);
    sgpr_b = SGPR_BITS'(beat.extra || !is_sgpr(beat.instr.rs2) ? beat.instr.rs3 : beat.instr.rs2);
    beat_a = beat.extra ? 3'(beat.beat << 1) : beat.beat;
    beat_b = beat.extra ? 3'(beat.beat << 1 | 1) : beat.beat;
  end

  // Stage registers
  logic read1_valid, read2_valid, x1_valid, x2_valid;
  op_t read1, x1, x2;
  position_t read1_position;
  logic [WARP_SIZE-1:0] read1_exec;

  always_ff @(posedge clk) begin
    read1_valid <= beat_valid && !rst;
    read1 <= beat;
    read1.last <= beat_last;
    read1_position <= positions[beat.warp];
    read1_exec <= exec[beat.warp];
    read2_valid <= read1_valid && !rst;
    read2 <= read1;
    x1_valid <= read2_valid && !read2.extra && !rst;
    x1 <= read2;
    x2_valid <= x1_valid && !rst;
    x2 <= x1;
  end

  assign tid_warp_id = read1_position.warp_id;
  assign tid_beat = read1.beat;

  // Value of an operand that is in no register file
  function automatic logic [31:0] special(logic [7:0] id, logic [2:0] lane, logic [5:0] x,
                                          logic [5:0] y);
    case (id)
      SR_LANE_ID: return 32'(lane);
      SR_WARP_ID: return 32'(read1_position.warp_id);
      SR_TID_X: return 32'(x);
      SR_TID_Y: return 32'(y);
      SR_BID_X: return read1_position.bid_x;
      SR_BID_Y: return read1_position.bid_y;
      SR_BDIM_X: return 32'(block_x);
      SR_BDIM_Y: return 32'(block_y);
      SR_EXEC: return 32'(read1_exec);
      SR_CLOCK: return read1.clock;
      default: return constant_bits(id);  // also 0 for sr_zero
    endcase
  endfunction

  function automatic logic [31:0] operand(logic [7:0] id, logic [31:0] vgpr, logic [31:0] sgpr,
                                          logic [31:0] other);
    return is_vgpr(id) ? vgpr : is_sgpr(id) ? sgpr : other;
  endfunction

  // Lanes that take part in a beat
  function automatic logic [LANES-1:0] active(logic scalar, logic [2:0] at_beat,
                                                 logic [WARP_SIZE-1:0] mask);
    if (scalar) return LANES'(at_beat == '0);
    return LANES'(mask >> 32'(at_beat) * LANES);
  endfunction

  logic [LANES-1:0][31:0] result, address, store_data;
  logic first_is_zero;  // rs1 of lane 0

  // Writeback, further below
  /* verilator lint_off UNUSEDSIGNAL */
  op_t write;
  /* verilator lint_on UNUSEDSIGNAL */
  logic write_valid;
  logic [LANES-1:0] write_lanes;
  logic [LANES-1:0][31:0] write_data;
  logic [31:0] sgpr_data_a, sgpr_data_b;

  for (genvar n = 0; n < LANES; n++) begin : g_lane
    logic [31:0] data_a, data_b, a, b, c, extra_data, other_a, other_b, other_c;

    always_ff @(posedge clk) begin
      other_a <= special(read1.instr.rs1, 3'(32'(read1.beat) * LANES + n), tid_x[n], tid_y[n]);
      other_b <= special(read1.instr.rs2, 3'(32'(read1.beat) * LANES + n), tid_x[n], tid_y[n]);
      other_c <= special(read1.instr.rs3, 3'(32'(read1.beat) * LANES + n), tid_x[n], tid_y[n]);
      if (read1.instr.op == OP_MOVI) other_b <= imm32(read1.instr);
    end

    // rs3 of two beats is read at once, and used in the order of the beats.
    logic [31:0] extra_even[4], extra_odd[4];
    always_ff @(posedge clk)
      if (read2_valid && read2.extra) begin
        extra_even[read2.beat[1:0]] <= is_vgpr(read2.instr.rs3) ? data_a : sgpr_data_a;
        extra_odd[read2.beat[1:0]]  <= is_vgpr(read2.instr.rs3) ? data_b : sgpr_data_b;
      end
    assign extra_data = read2.beat[0] ? extra_odd[read2.beat[2:1]] : extra_even[read2.beat[2:1]];

    always_ff @(posedge clk) begin
      a <= operand(read2.instr.rs1, data_a, sgpr_data_a, other_a);
      b <= read2.instr.op == OP_MOVI ? other_b
          : operand(read2.instr.rs2, data_b, sgpr_data_b, other_b);
      case (read2.decoded.rs3_source)
        RS3_PORT_A: c <= operand(read2.instr.rs3, data_a, sgpr_data_a, other_c);
        RS3_PORT_B: c <= operand(read2.instr.rs3, data_b, sgpr_data_b, other_c);
        default: c <= extra_data;
      endcase
      address[n] <= a + b + 32'(signed'(x1.instr.imm16));  // ISA-030
      store_data[n] <= c;
    end
    if (n == 0) begin : g_first
      assign first_is_zero = a == '0;
    end

    int_alu alu (
        .op(x1.instr.op),
        .is_signed(x1.instr.type_code == TYPE_I32),
        .result(result[n]),
        .*
    );

    // Two copies give two read ports (TGT-004).
    logic [3:0] we;
    assign we = {4{write_valid && write.decoded.writes_rd && is_vgpr(write.instr.rd)
        && write_lanes[n]}};
    ram_1r1w #(
        .DEPTH(VGPR_WORDS)
    ) vgprs_a (
        .waddr(vgpr_address(write.base, write.instr.rd, write.beat)),
        .wdata(write_data[n]),
        .raddr(vgpr_address(beat.base, vgpr_a, beat_a)),
        .rdata(data_a),
        .*
    );
    ram_1r1w #(
        .DEPTH(VGPR_WORDS)
    ) vgprs_b (
        .waddr(vgpr_address(write.base, write.instr.rd, write.beat)),
        .wdata(write_data[n]),
        .raddr(vgpr_address(beat.base, vgpr_b, beat_b)),
        .rdata(data_b),
        .*
    );
  end

  logic [3:0] sgpr_we;
  assign sgpr_we = {4{write_valid && write.decoded.writes_rd && is_sgpr(write.instr.rd)
      && write_lanes[0]}};
  ram_1r1w #(
      .DEPTH(WARPS << SGPR_BITS)
  ) sgprs_a (
      .we(sgpr_we),
      .waddr({write.warp, SGPR_BITS'(write.instr.rd)}),
      .wdata(write_data[0]),
      .raddr({beat.warp, sgpr_a}),
      .rdata(sgpr_data_a),
      .*
  );
  ram_1r1w #(
      .DEPTH(WARPS << SGPR_BITS)
  ) sgprs_b (
      .we(sgpr_we),
      .waddr({write.warp, SGPR_BITS'(write.instr.rd)}),
      .wdata(write_data[0]),
      .raddr({beat.warp, sgpr_b}),
      .rdata(sgpr_data_b),
      .*
  );

  // Program counters and branches (ISA-040, ISA-041) ---------------------------------------------

  logic resolve, taken;
  assign resolve = x1_valid && x1.last && x1.decoded.is_branch;
  assign taken = x1.instr.space == BRA_ALWAYS || first_is_zero == (x1.instr.space == BRA_Z);

  always_ff @(posedge clk) begin
    if (select_valid) paused[select_warp] <= 1'b1;
    if (decode_valid) begin
      pc[decode_warp] <= decode_pc + 1 + (jump ? PC_BITS'(decode_instr.imm16) : '0);
      if (decoded.implemented && !decoded.is_exit && (!decoded.is_branch || jump))
        paused[decode_warp] <= 1'b0;
    end
    if (resolve && !(EARLY_JUMP != 0 && x1.instr.space == BRA_ALWAYS)) begin
      paused[x1.warp] <= 1'b0;
      if (taken) pc[x1.warp] <= x1.pc + 1 + PC_BITS'(x1.instr.imm16);
    end
    if (start) begin
      pc[start_slot] <= PC_BITS'(start_pc);
      paused[start_slot] <= 1'b0;
    end
  end

  // Global memory -------------------------------------------------------------------------------
  //
  // One instruction at a time. Its finished beats are written when the pipeline leaves a gap. If
  // none comes for 8 cycles, `hold` makes one.

  logic x2_is_memory, lsu_valid, lsu_take;
  op_t access;
  logic [2:0] access_beat;
  logic [3:0] lsu_age;
  logic [LANES-1:0] lsu_lanes, x2_lanes;
  logic [LANES-1:0][31:0] lsu_addr, lsu_data;

  assign x2_is_memory = x2.decoded.is_load || x2.decoded.is_store;
  assign x2_lanes = active(x2.decoded.scalar, x2.beat, exec[x2.warp]);
  assign hold = lsu_age[3];
  assign lsu_take = lsu_valid && !(x2_valid && !x2_is_memory);

  lsu_blocking #(
      .LANES(LANES),
      .BEATS(SCALAR_BEATS > BEATS ? SCALAR_BEATS : BEATS),
      .BUS_WIDTH(T.mem_bus_width)
  ) lsu (
      .write(access.decoded.is_store),
      .element(mem_type_e'(access.instr.type_code)),
      .push(x2_valid && x2_is_memory),
      .push_lanes(x2_lanes),
      .push_addr(address),
      .push_data(store_data),
      .valid(lsu_valid),
      .take(lsu_take),
      .lanes(lsu_lanes),
      .addr(lsu_addr),
      .data(lsu_data),
      .*
  );

  always_ff @(posedge clk) begin
    if (x2_valid && x2_is_memory && x2.beat == '0) begin
      access <= x2;
      access_beat <= '0;
    end
    if (lsu_take) access_beat <= access_beat + 1;
    lsu_age <= !lsu_valid || lsu_take ? '0 : hold ? lsu_age : lsu_age + 1;
    if (issue && is_memory[choice]) memory_busy <= 1'b1;
    if (lsu_take && written.last) memory_busy <= 1'b0;
    if (rst) begin
      lsu_age <= '0;
      memory_busy <= 1'b0;
    end
  end

  // Writeback -----------------------------------------------------------------------------------

  logic written_valid;
  assign written_valid = lsu_take || x2_valid && !x2_is_memory;
  assign done[0] = read2_valid && read2.last && !(read2.decoded.is_load || read2.decoded.is_store);
  assign done[1] = lsu_take && written.last;

  always_comb begin
    written = x2;
    if (lsu_take) begin
      written = access;
      written.beat = access_beat;
      written.last = access_beat == (access.decoded.scalar ? 3'(SCALAR_BEATS - 1) : 3'(BEATS - 1));
    end
  end

  always_ff @(posedge clk) begin
    write <= written;
    write_valid <= written_valid && !rst;
    write_lanes <= lsu_take ? lsu_lanes : x2_lanes;
    write_data <= lsu_take ? lsu_data : result;
  end

  assign stop = write_valid && write.last && write.decoded.is_exit;
  assign stop_slot = write.warp;

  // Commit port ---------------------------------------------------------------------------------
  //
  // Assembled over the beats, and removed by synthesis if nobody reads it. The beats of an access can
  // lie between those of another instruction, so each kind has its own record.

  commit_t [1:0] partial;
  commit_t record;
  logic write_is_access;
  logic [LANES-1:0][31:0] write_addr;

  always_comb begin
    record = partial[write_is_access];
    if (write.beat == '0) begin
      record = '0;
      record.bid_x = positions[write.warp].bid_x;
      record.bid_y = positions[write.warp].bid_y;
      record.warp_id = positions[write.warp].warp_id;
      record.seq = write.seq;
      record.pc = 32'(write.pc);
      record.instr = write.instr;
      record.exec_mask = exec[write.warp];
      record.clock = write.clock;
      record.rd_en = write.decoded.writes_rd;
      record.rd_id = write.instr.rd;
      record.rd_halves = '1;
    end
    for (int n = 0; n < LANES; n++)
      if (write_lanes[n]) begin
        if (write.decoded.writes_rd) begin
          record.rd_lanes[3'(32'(write.beat)*LANES+n)] = 1'b1;
          record.rd_data[3'(32'(write.beat)*LANES+n)]  = write_data[n];
        end
        if (write_is_access) begin
          record.mem_lanes[3'(32'(write.beat)*LANES+n)] = 1'b1;
          record.mem_addr[3'(32'(write.beat)*LANES+n)]  = write_addr[n];
          record.mem_data[3'(32'(write.beat)*LANES+n)]  = write_data[n];
        end
      end
  end

  always_ff @(posedge clk) begin
    write_is_access <= lsu_take;
    write_addr <= lsu_addr;
    if (write_valid) partial[write_is_access] <= record;
    commit <= record;
    commit_valid <= write_valid && write.last && !rst;
  end
endmodule
