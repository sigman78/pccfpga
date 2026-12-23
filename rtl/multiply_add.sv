// The multiplier of one lane, with its 65-bit accumulator (ISA-061), in 6 stages. The last one is
// behind the last register, so `result` still has to be registered.
//
// `MUL`, `MULHI` and the conversions of `CVT` are products too: a shift to the left multiplies by a
// power of 2, and a shift to the right is the same as in `FMA`.

module multiply_add
  import core_pkg::*;
(
    input logic clk,
    // Stage 1
    input multiply_t control,
    input logic [31:0] a,
    input logic [31:0] b,
    input logic [31:0] c,
    // Stage 6
    output logic [31:0] result
);
  // Stage 1: choose the factors --------------------------------------------------------------------

  logic [32:0] x, y, p2_x, p2_y;
  multiply_t p2;
  logic [2:0] p2_special;
  logic [31:0] p2_c;
  logic zero, infinite, negative;
  logic [10:0] mantissa;

  assign mantissa = {1'b1, a[9:0]};
  assign negative = a[15];

  always_comb begin
    zero = 1'b0;
    infinite = 1'b0;
    x = {control.is_signed && a[31], a};
    y = {control.is_signed && b[31], b};
    if (control.from_f16) begin
      // The number is mantissa * 2**(exponent - 1) in units of 2**-24.
      x = negative ? -33'(mantissa) : 33'(mantissa);
      y = 33'd1 << 5'(a[14:10] - 5'd1);
      zero = a[14:10] == '0 || a[14:10] == '1 && (a[9:0] != '0 || !control.saturate);
      infinite = a[14:10] == '1 && !zero;
    end else if (control.convert) y = 33'd1 << {control.left, 3'd0};
  end

  always_ff @(posedge clk) begin
    p2 <= control;
    p2_x <= x;
    p2_y <= y;
    p2_c <= control.add ? c : '0;
    p2_special <= {negative, infinite, zero};
  end

  // Stage 2: four products of 17-bit numbers ------------------------------------------------------

  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [33:0] high, low_high, high_low;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [31:0] low;
  /* verilator lint_off UNUSEDSIGNAL */
  multiply_t s2, s3, s4;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [2:0] s2_special, s3_special, s4_special;
  logic [31:0] s2_c;

  always_ff @(posedge clk) begin
    low <= p2_x[15:0] * p2_y[15:0];
    low_high <= signed'({1'b0, p2_x[15:0]}) * signed'(p2_y[32:16]);
    high_low <= signed'(p2_x[32:16]) * signed'({1'b0, p2_y[15:0]});
    high <= signed'(p2_x[32:16]) * signed'(p2_y[32:16]);
    s2_c <= p2_c;
    s2 <= p2;
    s2_special <= p2_special;
  end

  // Stage 3: join the middle products, and shift the third operand --------------------------------

  logic signed [34:0] s3_middle;
  logic [64:0] s3_outer, s3_addend;

  always_ff @(posedge clk) begin
    s3_middle <= 35'(low_high) + 35'(high_low);
    s3_outer <= {high[32:0], low};
    // The bits below the third operand are 0, so rounding needs no adder of its own.
    s3_addend <= 65'(signed'(s2_c)) << {s2.shift, 3'd0}
        | (s2.round && s2.shift != '0 ? 65'd1 << ({s2.shift, 3'd0} - 6'd1) : '0);
    s3 <= s2;
    s3_special <= s2_special;
  end

  // Stage 4: add all three, with a carry-save step in front of one long adder ---------------------

  /* verilator lint_off UNUSEDSIGNAL */
  logic [64:0] middle, sums, carries, s4_total;
  /* verilator lint_on UNUSEDSIGNAL */
  assign middle = 65'(s3_middle) << 16;
  assign sums = s3_outer ^ middle ^ s3_addend;
  assign carries = s3_outer & middle | s3_outer & s3_addend | middle & s3_addend;

  always_ff @(posedge clk) begin
    s4_total <= sums + {carries[63:0], 1'b0};
    s4 <= s3;
    s4_special <= s3_special;
  end

  // Stage 5: take the result, and see whether it fits ----------------------------------------------

  typedef enum logic [1:0] {
    KEEP,
    ZERO,
    LARGEST,
    SMALLEST
  } choice_e;

  logic [31:0] taken, s5_taken;
  logic [33:0] above;  // the highest bit of the result and what is above it
  logic fits;
  choice_e choice, s5_choice;
  logic s5_unsigned;

  always_comb begin
    taken = 32'(s4_total >> {s4.shift, 3'd0});
    above = 34'(signed'(s4_total[64:31]) >>> {s4.shift, 3'd0});
    fits = s4.to_unsigned ? above[33:1] == '0 : above == '0 || above == '1;
    choice = KEEP;
    if (s4_special[0]) choice = ZERO;
    else if (s4.saturate && (!fits || s4_special[1])) begin
      if (!(s4_special[1] ? s4_special[2] : s4_total[64])) choice = LARGEST;
      else choice = s4.to_unsigned ? ZERO : SMALLEST;
    end
  end

  always_ff @(posedge clk) begin
    s5_taken <= taken;
    s5_choice <= choice;
    s5_unsigned <= s4.to_unsigned;
  end

  // Stage 6: saturate -----------------------------------------------------------------------------

  always_comb
    case (s5_choice)
      ZERO: result = '0;
      LARGEST: result = {s5_unsigned, 31'h7FFFFFFF};
      SMALLEST: result = 32'h80000000;
      default: result = s5_taken;
    endcase
endmodule
