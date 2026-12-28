// The memory side of the memory: 32-bit requests from another clock become accesses to the 16-bit
// SDRAM, which the display shares.
//
// The display cannot wait for long, but it does not need its whole line at once either. So it reads
// PIECE halves of words at a time. A piece goes first if it is due, one every EVERY cycles, and
// earlier if the cores want nothing. So the cores wait for one piece, and not for a whole line.

module sdram_port #(
    parameter int unsigned CLK_HZ = 100_000_000,
    parameter int unsigned CAS_LATENCY = 2,
    parameter int unsigned READ_DELAY = 6,
    parameter int unsigned DEPTH = 64,  // reads on their way, at least DEPTH of memory_port
    parameter int unsigned PIECE = 64,  // a power of two that divides the halves of a line
    // The last piece of a line must be due well before the next line is asked for.
    parameter int unsigned EVERY = 512
) (
    input logic clk_core,
    input logic rst_core,
    input logic req_valid,
    output logic req_ready,
    input logic req_write,
    input logic [22:0] req_word,
    input logic [31:0] req_data,
    input logic [3:0] req_strobe,
    output logic resp_valid,
    input logic resp_ready,
    output logic [31:0] resp_data,

    input logic clk,
    input logic rst,
    output logic init_done,
    input logic display_valid,  // reads only
    output logic display_ready,
    input logic [23:0] display_half,  // address / 2
    output logic display_resp_valid,
    output logic [15:0] display_resp_data,

    output logic sdram_csn,
    output logic sdram_rasn,
    output logic sdram_casn,
    output logic sdram_wen,
    output logic [1:0] sdram_ba,
    output logic [12:0] sdram_a,
    output logic [1:0] sdram_dqm,
    output logic [15:0] sdram_dq_out,
    output logic sdram_dq_oe,
    input logic [15:0] sdram_dq_in
);
  typedef struct packed {
    logic write;
    logic [22:0] word;
    logic [31:0] data;
    logic [3:0] strobe;
  } request_t;

  request_t arrived, request;
  logic arrived_valid, arrived_ready, request_valid, request_ready;

  /* verilator lint_off PINCONNECTEMPTY */
  fifo_async #(
      .WIDTH($bits(request_t)),
      .DEPTH(16)
  ) requests (
      .wr_clk(clk_core),
      .wr_rst(rst_core),
      .in_data({req_write, req_word, req_data, req_strobe}),
      .in_valid(req_valid),
      .in_ready(req_ready),
      .in_room(),
      .rd_clk(clk),
      .rd_rst(rst),
      .out_data(arrived),
      .out_valid(arrived_valid),
      .out_ready(arrived_ready)
  );

  // The output of the memory in LUTs comes late, so it goes into a register first.
  pipe_reg #(
      .WIDTH($bits(request_t)),
      .REGISTER_READY(1'b1)
  ) arrival (
      .in_data(arrived),
      .in_valid(arrived_valid),
      .in_ready(arrived_ready),
      .out_data(request),
      .out_valid(request_valid),
      .out_ready(request_ready),
      .*
  );

  // Two halves of a word. A write leaves out a half that it does not store.
  logic second, high, is_last, half_ready;
  assign high = second || request.write && request.strobe[1:0] == '0;
  assign is_last = high || request.write && request.strobe[3:2] == '0;
  assign request_ready = half_ready && is_last;
  always_ff @(posedge clk)
    if (rst) second <= 1'b0;
    else if (request_valid && half_ready) second <= !is_last;

  typedef struct packed {
    logic write;
    logic [23:0] half;
    logic [1:0] mask;
    logic [15:0] data;
  } access_t;

  // `due` is how many pieces should have started by now, minus those that have.
  localparam int unsigned PIECE_BITS = $clog2(PIECE), EVERY_BITS = $clog2(EVERY);
  logic display_turn, tick, starts;
  logic [PIECE_BITS-1:0] display_left;
  logic [EVERY_BITS-1:0] timer;
  logic signed [5:0] due;
  assign tick = timer == '0;
  assign starts = !display_turn && (due > 0 || !request_valid);
  always_ff @(posedge clk) begin
    if (rst || !display_valid) begin  // also between two lines
      display_turn <= 1'b0;
      due <= 6'sd1;
      timer <= EVERY_BITS'(EVERY - 1);
    end else begin
      timer <= tick ? EVERY_BITS'(EVERY - 1) : timer - 1;
      due   <= due + 6'(tick) - 6'(starts);
      if (starts) display_turn <= 1'b1;
      else if (display_ready && display_left == '0) display_turn <= 1'b0;
    end
    if (!display_turn) display_left <= PIECE_BITS'(PIECE - 1);
    else if (display_ready) display_left <= display_left - 1;
  end

  access_t chosen, access;
  logic chosen_valid, chosen_ready, same_row, access_valid, access_ready, access_same;
  logic read_valid, core_resp_valid;
  logic [15:0] read_data, half_data;

  mem_arbiter #(
      .PORTS(2),
      .DW(18)
  ) arbiter (
      .req_valid({request_valid, display_valid && display_turn}),
      .req_ready({half_ready, display_ready}),
      .req_write({request.write, 1'b0}),
      .req_addr({{request.word, high}, display_half}),
      .req_wdata({
        high ? {request.strobe[3:2], request.data[31:16]} : {request.strobe[1:0], request.data[15:0]},
        18'd0
      }),
      .rsp_valid({core_resp_valid, display_resp_valid}),
      .rsp_rdata(half_data),
      .out_valid(chosen_valid),
      .out_ready(chosen_ready),
      .out_write(chosen.write),
      .out_addr(chosen.half),
      .out_wdata({chosen.mask, chosen.data}),
      .in_rsp_valid(read_valid),
      .in_rsp_rdata(read_data),
      .*
  );
  assign display_resp_data = half_data;

  mem_same_row row_check (
      .valid(chosen_valid),
      .ready(chosen_ready),
      .row(chosen.half[23:9]),
      .same(same_row),
      .*
  );

  pipe_reg #(
      .WIDTH(1 + $bits(access_t)),
      .REGISTER_READY(1'b1)
  ) stage (
      .in_data({same_row, chosen}),
      .in_valid(chosen_valid),
      .in_ready(chosen_ready),
      .out_data({access_same, access}),
      .out_valid(access_valid),
      .out_ready(access_ready),
      .*
  );

  sdram_ctrl #(
      .CLK_HZ(CLK_HZ),
      .CAS_LATENCY(CAS_LATENCY),
      .READ_DELAY(READ_DELAY)
  ) controller (
      .req_valid(access_valid),
      .req_ready(access_ready),
      .req_write(access.write),
      .req_addr(access.half),
      .req_same(access_same),
      .req_wdata(access.data),
      .req_mask(access.mask),
      .rsp_valid(read_valid),
      .rsp_rdata(read_data),
      .*
  );

  // The answers. There is room for all of them.
  logic have_low, word_valid, got;
  logic [15:0] low_half, got_data;
  logic [31:0] word;
  always_ff @(posedge clk) begin
    got <= core_resp_valid && !rst;
    got_data <= half_data;
    word_valid <= got && have_low && !rst;
    if (got) begin
      have_low <= !have_low;
      low_half <= got_data;
      word <= {got_data, low_half};
    end
    if (rst) have_low <= 1'b0;
  end

  fifo_async #(
      .WIDTH(32),
      .DEPTH(DEPTH)
  ) answers (
      .wr_clk(clk),
      .wr_rst(rst),
      .in_data(word),
      .in_valid(word_valid),
      .in_ready(),
      .in_room(),
      .rd_clk(clk_core),
      .rd_rst(rst_core),
      .out_data(resp_data),
      .out_valid(resp_valid),
      .out_ready(resp_ready)
  );
  /* verilator lint_on PINCONNECTEMPTY */
endmodule
