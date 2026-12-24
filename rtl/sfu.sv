// `rcp`, `rsq`, `sin` and `cos` on f16 by table lookup (ISA-074), in 5 stages. `result` is a
// register, so it is there in stage 6.
//
// Every one of the LANES can look up a value in each cycle. Two of them share one block RAM table. A
// physical lane has two, for the threads of two beats (DEC-100).

module sfu
  import isa_pkg::*, sfu_pkg::*;
#(
    parameter int unsigned LANES = 2
) (
    input logic clk,
    // Stage 1
    input sfu_space_e fn,
    input logic [LANES-1:0][15:0] x,
    // Stage 6
    output logic [LANES-1:0][15:0] result
);
  localparam logic [15:0] NAN = 16'h7E00;
  localparam logic [14:0] INFINITY = 15'h7C00;
  localparam logic [15:0] ONE = 16'h3C00;

  logic [LANES-1:0][11:0] address;
  logic [LANES-1:0][15:0] entry, found;
  sfu_space_e s2_fn;

  always_ff @(posedge clk) begin
    s2_fn <= fn;
    result <= found;
  end

  for (genvar n = 0; n < LANES; n += 2) begin : g_table
    localparam int unsigned OTHER = n + 1 < LANES ? n + 1 : n;
    logic [15:0] rom[4096];
    logic [15:0] read_a, read_b;
    initial rom = SFU_TABLES;
    always_ff @(posedge clk) begin
      read_a <= rom[address[n]];
      read_b <= rom[address[OTHER]];
      entry[n] <= read_a;
    end
    if (OTHER != n) begin : g_other
      always_ff @(posedge clk) entry[OTHER] <= read_b;
    end
  end

  for (genvar n = 0; n < LANES; n++) begin : g_lane
    // Stage 1: the angle in units of 1/8192 of a turn. Only its lowest 13 bits matter.
    logic [4:0] exponent;
    logic [12:0] s2_angle;
    logic [15:0] s2_x, s3_x, s4_x;
    assign exponent = x[n][14:10];

    always_ff @(posedge clk) begin
      s2_angle <= exponent == '0 ? '0 : 13'((41'({1'b1, x[n][9:0]}) << exponent) >> 12);
      s2_x <= x[n];
    end

    // Stage 2: round the angle, and use the symmetry of the sine
    logic [11:0] phase;
    logic [10:0] step;
    logic odd;
    assign phase = s2_angle[12:1] + 12'(s2_angle[0]) + (s2_fn == SFU_COS ? 12'd1024 : 12'd0);
    assign step = phase[10] ? 11'd1024 - 11'(phase[9:0]) : 11'(phase[9:0]);
    assign odd = !s2_x[10];  // the exponent without its bias of 15

    always_comb
      case (s2_fn)
        SFU_RCP: address[n] = {2'd0, s2_x[9:0]};
        SFU_RSQ: address[n] = {odd ? 2'd2 : 2'd1, s2_x[9:0]};
        default: address[n] = {2'd3, step[9:0]};
      endcase

    // Stages 2 and 3: read the table
    sfu_space_e s3_fn, s4_fn;
    logic s3_minus, s4_minus, s3_top, s4_top;
    always_ff @(posedge clk) begin
      s3_fn <= s2_fn;
      s4_fn <= s3_fn;
      s3_x <= s2_x;
      s4_x <= s3_x;
      s3_minus <= phase[11] != (s2_x[15] && s2_fn == SFU_SIN);
      s4_minus <= s3_minus;
      s3_top <= step[10];  // the sine of a quarter turn, which is not in the table
      s4_top <= s3_top;
    end

    // Stage 4: correct the exponent
    logic sign, is_zero, is_nan, is_infinite;
    logic signed [6:0] rcp_exponent;
    logic signed [5:0] halved;
    logic [15:0] magnitude;
    assign sign = s4_x[15];
    assign is_zero = s4_x[14:10] == '0;
    assign is_nan = s4_x[14:0] > INFINITY;
    assign is_infinite = s4_x[14:0] == INFINITY;
    assign rcp_exponent = 7'(entry[n][14:10]) + 7'd15 - 7'(s4_x[14:10]);
    assign halved = (6'(s4_x[14:10]) - 6'd15) >>> 1;  // rounds down
    assign magnitude = s4_top ? ONE : entry[n];

    always_ff @(posedge clk)
      case (s4_fn)
        SFU_RCP:
        if (is_nan) found[n] <= NAN;
        else if (is_zero) found[n] <= {sign, INFINITY};
        else if (is_infinite || rcp_exponent <= 0) found[n] <= {sign, 15'd0};
        else found[n] <= {sign, rcp_exponent[4:0], entry[n][9:0]};
        SFU_RSQ:
        if (is_zero) found[n] <= {sign, INFINITY};
        else if (sign || is_nan) found[n] <= NAN;
        else if (is_infinite) found[n] <= '0;
        else found[n] <= {1'b0, 5'(6'(entry[n][14:10]) - halved), entry[n][9:0]};
        default:
        if (is_nan || is_infinite) found[n] <= NAN;
        else found[n] <= {s4_minus && magnitude != '0, magnitude[14:0]};
      endcase
  end
endmodule
