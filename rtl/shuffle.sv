// Gives each lane a value of another lane of its warp (`SHFL`, ISA-075).
//
// The beats of an instruction are stored as they pass x1. In x6 the last beat has been stored, and
// every lane reads the one that it wants. Several instructions can be on their way, so each has its own
// part of the memory.

module shuffle
  import core_pkg::*;
#(
    parameter int unsigned LANES = 2
) (
    input logic clk,
    input logic rst,
    input logic put,  // in x1
    input logic [2:0] put_beat,
    input logic put_last,
    input logic [LANES-1:0][31:0] put_data,
    /* verilator lint_off UNUSEDSIGNAL */
    input logic [LANES-1:0][31:0] put_choice,  // rs2
    /* verilator lint_on UNUSEDSIGNAL */
    input logic put_xor,
    output logic [LANES-1:0][31:0] result  // in x6
);
  localparam int unsigned BEATS = WARP_SIZE / LANES;
  localparam int unsigned PARTS = 16 / BEATS;
  localparam int unsigned PART_BITS = $clog2(PARTS);

  logic [PART_BITS-1:0] part;
  logic [3:0] put_addr;
  assign put_addr = 4'(32'(part) * BEATS + 32'(put_beat));
  always_ff @(posedge clk)
    if (rst) part <= '0;
    else if (put && put_last) part <= part + 1;

  logic [6:2][PART_BITS-1:0] parts;
  always_ff @(posedge clk) parts <= {parts[5:2], part};

  for (genvar n = 0; n < LANES; n++) begin : g_lane
    logic [6:2][2:0] sources;
    logic [2:0] source;
    assign source = put_choice[n][2:0] ^ (put_xor ? 3'(32'(put_beat) * LANES + n) : 3'd0);
    always_ff @(posedge clk) sources <= {sources[5:2], source};

    logic [LANES-1:0][31:0] columns;
    for (genvar m = 0; m < LANES; m++) begin : g_column
      logic [31:0] values[16];
      always_ff @(posedge clk) if (put) values[put_addr] <= put_data[m];
      assign columns[m] = values[4'(32'(parts[6])*BEATS+32'(sources[6])/LANES)];
    end
    assign result[n] = columns[32'(sources[6])%LANES];
  end
endmodule
