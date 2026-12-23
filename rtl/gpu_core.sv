// One SIMT core. This version (milestone M2) runs Stage 0 with one resident warp and one instruction
// at a time: the warps of a launch run one after another, in the order of SIM-010.
//
// A vector instruction takes WARP_SIZE / PHYS_LANES beats, and a scalar one takes 1. Each beat reads
// rs1 and rs2, then rs3 (TGT-004), then executes and writes its result.
//
// Left for M3: REG_RAM_OUTREG, because the register files have no output register yet, and
// VGPR_READ_PORTS = 3, because there are always 2 read ports.

module gpu_core
  import isa_pkg::*, core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET
) (
    input logic clk,
    input logic rst,
    input logic imem_we,
    input logic [$clog2(T.imem_depth)-1:0] imem_addr,
    input logic [63:0] imem_data,
    input logic launch_valid,
    output logic launch_ready,
    /* verilator lint_off UNUSEDSIGNAL */
    input kernel_t kernel,  // Stage 0 has no LDS or CONST, and one warp owns all vGPRs
    /* verilator lint_on UNUSEDSIGNAL */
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
  localparam int unsigned PC_BITS = $clog2(T.imem_depth);
  localparam int unsigned VGPR_WORDS = T.vgpr_pool_per_lane * BEATS;  // per physical lane
  localparam int unsigned VGPR_BITS = $clog2(VGPR_WORDS);
  localparam int unsigned SGPRS = 32'(SGPR_LAST) - 32'(SGPR_FIRST) + 1;

  typedef enum logic [3:0] {
    IDLE,
    NUMBER,  // give each lane its thread position
    FETCH,
    DECODE,
    READ_AB,
    READ_C,
    EXECUTE,
    MEMORY,
    COMMIT,
    STOPPED  // at an instruction that this core does not implement (ISS-043)
  } state_e;

  state_e state;
  logic [31:0] cycle;  // sr_clock

  // Launch
  logic [PC_BITS-1:0] entry_pc;
  logic [31:0] grid_x, grid_y;
  logic [6:0] block_x, block_y;  // at most 64 threads (ARCH-010)

  // The resident warp
  logic [31:0] bid_x, bid_y;
  logic [2:0] warp_id;
  logic [6:0] next_x, next_y;  // position of the next thread to be numbered
  logic [WARP_SIZE-1:0][5:0] tid_x, tid_y;
  logic [PC_BITS-1:0] pc;
  logic [31:0] seq;
  logic [WARP_SIZE-1:0] exec;

  // The instruction
  logic [63:0] imem[T.imem_depth];
  instr_t fetched, instr;
  logic [31:0] clock;  // sr_clock as this instruction sees it, in all lanes
  logic [3:0] beat;
  logic implemented, scalar, writes_rd, is_load, is_store;
  logic last_beat, last_warp;

  always_ff @(posedge clk) begin
    if (imem_we) imem[imem_addr] <= imem_data;
    fetched <= imem[pc];
  end

  decode_unit decode (
      .instr(state == DECODE ? fetched : instr),
      .*
  );

  assign last_beat = scalar || 32'(beat) == BEATS - 1;
  assign last_warp = next_y == block_y;
  assign launch_ready = state == IDLE;

  // Operands

  logic [6:0] index_a;  // rs3 follows rs1 on the same read port
  logic [31:0] sgpr_a, sgpr_b;
  logic [LANES-1:0][31:0] vgpr_a, vgpr_b, read_a, read_b, a, b;

  assign index_a = state == READ_AB ? instr.rs1[6:0] : instr.rs3[6:0];

  function automatic logic [VGPR_BITS-1:0] vgpr_address(logic [6:0] index, logic [3:0] at_beat);
    return VGPR_BITS'(32'(index) * BEATS + 32'(at_beat));
  endfunction

  // Value of a register that `lane` reads, given what the register files returned
  function automatic logic [31:0] operand(logic [7:0] id, logic [31:0] vgpr, logic [31:0] sgpr,
                                          logic [2:0] lane);
    if (is_vgpr(id)) return vgpr;
    if (is_sgpr(id)) return sgpr;
    case (id)
      SR_LANE_ID: return 32'(lane);
      SR_WARP_ID: return 32'(warp_id);
      SR_TID_X: return 32'(tid_x[lane]);
      SR_TID_Y: return 32'(tid_y[lane]);
      SR_BID_X: return bid_x;
      SR_BID_Y: return bid_y;
      SR_BDIM_X: return 32'(block_x);
      SR_BDIM_Y: return 32'(block_y);
      SR_EXEC: return 32'(exec);
      SR_CLOCK: return clock;
      default: return constant_bits(id);  // also 0 for sr_zero
    endcase
  endfunction

  // Results

  logic write_result, lsu_start, lsu_done;
  logic [LANES-1:0] active;  // in this beat
  logic [LANES-1:0][31:0] alu_result, result, address, lsu_addr, lsu_data;

  assign write_result = writes_rd && (is_load ? lsu_done : state == EXECUTE);
  assign lsu_start = state == EXECUTE && (is_load || is_store);

  lsu_blocking #(
      .LANES(LANES),
      .BUS_WIDTH(T.mem_bus_width)
  ) lsu (
      .start(lsu_start),
      .write(is_store),
      .element(mem_type_e'(instr.type_code)),
      .lanes(active),
      .start_addr(address),
      .start_data(read_a),  // rs3
      .done(lsu_done),
      .addr(lsu_addr),
      .data(lsu_data),
      .*
  );

  for (genvar n = 0; n < LANES; n++) begin : g_lane
    logic [2:0] lane;
    assign lane = 3'(32'(beat) * LANES + n);
    assign active[n] = scalar ? n == 0 : exec[lane];
    assign read_a[n] = operand(state == READ_C ? instr.rs1 : instr.rs3, vgpr_a[n], sgpr_a, lane);
    assign read_b[n] = operand(instr.rs2, vgpr_b[n], sgpr_b, lane);
    assign address[n] = a[n] + b[n] + 32'(signed'(instr.imm16));  // ISA-030

    int_alu alu (
        .op(instr.op),
        .is_signed(instr.type_code == TYPE_I32),
        .a(a[n]),
        .b(b[n]),
        .result(alu_result[n])
    );
    assign result[n] = is_load ? lsu_data[n] : instr.op == OP_MOVI ? imm32(instr) : alu_result[n];

    // Two copies give two read ports (TGT-004).
    logic [3:0] we;
    assign we = {4{write_result && is_vgpr(instr.rd) && active[n]}};
    ram_1r1w #(
        .DEPTH(VGPR_WORDS)
    ) vgprs_a (
        .waddr(vgpr_address(instr.rd[6:0], beat)),
        .wdata(result[n]),
        .raddr(vgpr_address(index_a, beat)),
        .rdata(vgpr_a[n]),
        .*
    );
    ram_1r1w #(
        .DEPTH(VGPR_WORDS)
    ) vgprs_b (
        .waddr(vgpr_address(instr.rd[6:0], beat)),
        .wdata(result[n]),
        .raddr(vgpr_address(instr.rs2[6:0], beat)),
        .rdata(vgpr_b[n]),
        .*
    );
  end

  logic [3:0] sgpr_we;
  assign sgpr_we = {4{write_result && is_sgpr(instr.rd)}};
  ram_1r1w #(
      .DEPTH(SGPRS)
  ) sgprs_a (
      .we(sgpr_we),
      .waddr(instr.rd[5:0]),
      .wdata(result[0]),
      .raddr(index_a[5:0]),
      .rdata(sgpr_a),
      .*
  );
  ram_1r1w #(
      .DEPTH(SGPRS)
  ) sgprs_b (
      .we(sgpr_we),
      .waddr(instr.rd[5:0]),
      .wdata(result[0]),
      .raddr(instr.rs2[5:0]),
      .rdata(sgpr_b),
      .*
  );

  // Branches (ISA-040, ISA-041)

  logic taken;
  assign taken = instr.op == OP_BRA
      && (instr.space == BRA_ALWAYS || (a[0] == 0) == (instr.space == BRA_Z));

  // Control

  always_ff @(posedge clk) begin
    cycle <= cycle + 1;
    case (state)
      IDLE:
      if (launch_valid) begin
        entry_pc <= PC_BITS'(kernel.entry_pc);
        grid_x <= kernel.grid_x;
        grid_y <= kernel.grid_y;
        block_x <= 7'(kernel.block_x);
        block_y <= 7'(kernel.block_y);
        bid_x <= '0;
        bid_y <= '0;
        warp_id <= '0;
        next_x <= '0;
        next_y <= '0;
        beat <= '0;
        state <= NUMBER;
      end
      NUMBER: begin  // `beat` counts lanes here
        tid_x[beat[2:0]] <= 6'(next_x);
        tid_y[beat[2:0]] <= 6'(next_y);
        next_x <= next_x + 1;
        if (next_x + 1 == block_x) begin
          next_x <= '0;
          next_y <= next_y + 1;
        end
        beat <= beat + 1;
        pc <= entry_pc;
        seq <= '0;
        exec <= '1;
        if (beat == 4'(WARP_SIZE - 1)) state <= FETCH;
      end
      FETCH: state <= DECODE;
      DECODE: begin
        instr <= fetched;
        clock <= cycle;
        beat  <= '0;
        state <= implemented ? READ_AB : STOPPED;
      end
      READ_AB: state <= READ_C;
      READ_C: begin
        a <= read_a;
        b <= read_b;
        state <= EXECUTE;
      end
      EXECUTE, MEMORY:
      if (lsu_start) state <= MEMORY;
      else if (state == EXECUTE || lsu_done) begin
        beat  <= beat + 1;
        state <= last_beat ? COMMIT : READ_AB;
      end
      COMMIT: begin
        pc <= pc + 1 + (taken ? PC_BITS'(instr.imm16) : '0);
        seq <= seq + 1;
        beat <= '0;
        state <= FETCH;
        if (instr.op == OP_EXIT) begin
          state   <= NUMBER;
          warp_id <= warp_id + 1;
          if (last_warp) begin
            warp_id <= '0;
            next_x <= '0;
            next_y <= '0;
            bid_x <= bid_x + 1;
            if (bid_x + 1 == grid_x) begin
              bid_x <= '0;
              bid_y <= bid_y + 1;
              if (bid_y + 1 == grid_y) state <= IDLE;
            end
          end
        end
      end
      default: ;
    endcase
    if (rst) begin
      state <= IDLE;
      cycle <= '0;
    end
  end

  // Commit port. It is assembled over the beats, and costs nothing if nobody reads it.

  assign commit_valid = state == COMMIT;

  always_ff @(posedge clk) begin
    if (state == DECODE) begin
      commit <= '0;
      commit.bid_x <= bid_x;
      commit.bid_y <= bid_y;
      commit.warp_id <= warp_id;
      commit.seq <= seq;
      commit.pc <= 32'(pc);
      commit.instr <= fetched;
      commit.exec_mask <= exec;
      commit.clock <= cycle;
      commit.rd_en <= writes_rd;
      commit.rd_id <= fetched.rd;
      commit.rd_halves <= '1;
    end
    for (int n = 0; n < LANES; n++) begin
      if (write_result && active[n]) begin
        commit.rd_lanes[3'(32'(beat)*LANES+n)] <= 1'b1;
        commit.rd_data[3'(32'(beat)*LANES+n)]  <= result[n];
      end
      if (lsu_done && active[n]) begin
        commit.mem_lanes[3'(32'(beat)*LANES+n)] <= 1'b1;
        commit.mem_addr[3'(32'(beat)*LANES+n)]  <= lsu_addr[n];
        commit.mem_data[3'(32'(beat)*LANES+n)]  <= lsu_data[n];
      end
    end
  end
endmodule
