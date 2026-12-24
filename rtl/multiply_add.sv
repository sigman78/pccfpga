// The multiplier of one lane: `((a * b + round) >> S) + c` (ISA-061), in 6 stages. The last one is
// behind the last register, so `result` still has to be registered.
//
// `FTOI` is a product too: an f16 is a mantissa of 11 bits times a power of 2, and the shift to the
// right rounds it as in `FMA`.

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

  typedef enum logic [1:0] {
    KEEP,
    ZERO,
    LARGEST,
    SMALLEST
  } choice_e;

  // What the stages behind the first still have to know
  typedef struct packed {
    logic [5:0] shift;
    logic round;
    logic to_unsigned;
    choice_e choice;
    logic [31:0] c;
  } rest_t;

  logic [32:0] x, y, p2_x, p2_y;
  choice_e choice;
  logic negative;
  logic [4:0] exponent;
  logic [10:0] mantissa;
  rest_t p2, s2, s3, s4;

  assign negative = a[15];
  assign exponent = a[14:10];
  assign mantissa = {1'b1, a[9:0]};

  always_comb begin
    choice = KEEP;
    x = {control.is_signed && a[31], a};
    y = {control.is_signed && b[31], b};
    if (control.from_f16) begin
      // The number is mantissa * 2**(exponent - 1) in units of 2**-24. Its exponent alone says whether
      // it is too large, because no f16 rounds up to a limit.
      x = negative ? -33'(mantissa) : 33'(mantissa);
      y = 33'd1 << 5'(exponent - 5'd1 + 5'(control.extra));
      if (exponent == '0 || exponent == '1 && a[9:0] != '0) choice = ZERO;
      else if (negative && control.to_unsigned) choice = ZERO;
      else if (exponent == '1 || 6'(exponent) >= control.limit) choice = negative ? SMALLEST : LARGEST;
    end
  end

  always_ff @(posedge clk) begin
    p2_x <= x;
    p2_y <= y;
    p2 <= '{
        shift: control.shift,
        round: control.round,
        to_unsigned: control.to_unsigned,
        choice: choice,
        c: control.add ? c : '0
    };
  end

  // Stage 2: four products of 17-bit numbers ------------------------------------------------------

  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [33:0] high, low_high, high_low;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [31:0] low;

  always_ff @(posedge clk) begin
    low <= p2_x[15:0] * p2_y[15:0];
    low_high <= signed'({1'b0, p2_x[15:0]}) * signed'(p2_y[32:16]);
    high_low <= signed'(p2_x[32:16]) * signed'({1'b0, p2_y[15:0]});
    high <= signed'(p2_x[32:16]) * signed'(p2_y[32:16]);
    s2 <= p2;
  end

  // Stage 3: join the middle products ---------------------------------------------------------------

  logic signed [34:0] s3_middle;
  logic [63:0] s3_outer;

  always_ff @(posedge clk) begin
    s3_middle <= 35'(low_high) + 35'(high_low);
    s3_outer <= {high[31:0], low};
    s3 <= s2;
  end

  // Stage 4: the whole product ----------------------------------------------------------------------

  logic [63:0] s4_product;

  always_ff @(posedge clk) begin
    s4_product <= {s3_outer[63:16] + 48'(s3_middle), s3_outer[15:0]};
    s4 <= s3;
  end

  // Stage 5: shift. The last bit that falls out says whether to round up -----------------------------

  logic [32:0] taken;
  logic [31:0] s5_taken, s5_c;
  logic s5_up, s5_unsigned;
  choice_e s5_choice;
  assign taken = 33'({s4_product, 1'b0} >> s4.shift);

  always_ff @(posedge clk) begin
    s5_taken <= taken[32:1];
    s5_up <= taken[0] && s4.round;
    s5_c <= s4.c;
    s5_choice <= s4.choice;
    s5_unsigned <= s4.to_unsigned;
  end

  // Stage 6: round and add --------------------------------------------------------------------------

  always_comb
    case (s5_choice)
      ZERO: result = '0;
      LARGEST: result = {s5_unsigned, 31'h7FFFFFFF};
      SMALLEST: result = 32'h80000000;
      default: result = s5_taken + s5_c + 32'(s5_up);
    endcase
endmodule
