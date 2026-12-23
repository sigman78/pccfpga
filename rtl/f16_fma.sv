// `a * b + c` on f16, rounded once (ISA-071, ISA-072), in 6 stages. The last one is behind the last
// register, so `result` still has to be registered.
//
// It also does `a + b` and `a - b`, and rounds the integer or fixed-point number `value` to f16
// (ISA-073).

module f16_fma
  import core_pkg::*;
(
    input logic clk,
    // Stage 1
    input f16_control_t control,
    input logic [15:0] a,
    input logic [15:0] b,
    input logic [15:0] c,
    input logic [31:0] value,
    // Stage 6
    output logic [15:0] result
);
  localparam logic [15:0] ONE = 16'h3C00;
  localparam logic [15:0] NAN = 16'h7E00;

  // Stage 1: choose the operands, and take them apart ---------------------------------------------
  //
  // a + b is a * 1 + b. Both terms are counted in units of 2**(exponent - 35), so 1.0 is bit 20 of a
  // mantissa.

  logic [15:0] y, z;
  logic a_zero, y_zero, z_zero, a_inf, y_inf, z_inf, any_nan, p_sign;
  assign y = control.add ? ONE : b;
  assign z = control.add ? {b[15] ^ control.subtract, b[14:0]} : c;
  assign a_zero = a[14:10] == '0;  // a denormal counts as zero
  assign y_zero = y[14:10] == '0;
  assign z_zero = z[14:10] == '0;
  assign a_inf = a[14:0] == 15'h7C00;
  assign y_inf = y[14:0] == 15'h7C00;
  assign z_inf = z[14:0] == 15'h7C00;
  assign any_nan = a[14:0] > 15'h7C00 || y[14:0] > 15'h7C00 || z[14:0] > 15'h7C00;
  assign p_sign = a[15] ^ y[15];

  logic [10:0] p2_a, p2_y, p2_z;
  logic [4:0] p2_fraction_bits;
  logic signed [7:0] p_exponent, z_exponent, distance;
  logic p2_p_sign, p2_z_sign, p2_nan, p2_inf, p2_inf_sign, p2_fixed, p2_fixed_sign;
  logic [31:0] p2_value;

  always_ff @(posedge clk) begin
    p2_a <= {!a_zero, a[9:0]} & {11{!a_zero}};
    p2_y <= {!y_zero, y[9:0]} & {11{!y_zero}};
    p2_z <= {!z_zero, z[9:0]} & {11{!z_zero}};
    // A product of 0 must not count as the larger term.
    p_exponent <= a_zero || y_zero ? '0 : 8'(a[14:10]) + 8'(y[14:10]) - 8'd15;
    z_exponent <= 8'(z[14:10]);
    p2_p_sign <= p_sign;
    p2_z_sign <= z[15];
    p2_nan <= !control.from_fixed && (any_nan || a_inf && y_zero || y_inf && a_zero
        || (a_inf || y_inf) && z_inf && p_sign != z[15]);
    p2_inf <= !control.from_fixed && (a_inf || y_inf || z_inf);
    p2_inf_sign <= z_inf ? z[15] : p_sign;
    p2_fixed <= control.from_fixed;
    p2_fixed_sign <= control.value_signed && value[31];
    p2_fraction_bits <= {control.fraction, 3'd0};
    p2_value <= value;
  end

  // Stage 2: multiply, and compare the exponents --------------------------------------------------

  logic s2_p_small, s2_far, s2_p_sign, s2_c_sign, s2_nan, s2_inf, s2_inf_sign;
  logic s2_fixed, s2_fixed_sign;
  logic [4:0] s2_shift, s2_fraction_bits;
  logic signed [7:0] s2_exponent;
  logic [21:0] s2_p;
  logic [10:0] s2_c;
  logic [31:0] s2_value;
  assign distance = p_exponent - z_exponent;

  always_ff @(posedge clk) begin
    s2_p <= 22'(p2_a) * 22'(p2_y);
    s2_c <= p2_z;
    s2_p_small <= distance < 0;
    s2_far <= distance > 31 || distance < -31;
    s2_shift <= distance < 0 ? 5'(-distance) : 5'(distance);
    s2_exponent <= distance < 0 ? z_exponent : p_exponent;
    s2_p_sign <= p2_p_sign;
    s2_c_sign <= p2_z_sign;
    s2_nan <= p2_nan;
    s2_inf <= p2_inf;
    s2_inf_sign <= p2_inf_sign;
    s2_fixed <= p2_fixed;
    s2_fixed_sign <= p2_fixed_sign;
    s2_fraction_bits <= p2_fraction_bits;
    s2_value <= p2_value;
  end

  // Stage 3: align the smaller term. 3 more bits and a sticky one are enough to round correctly.

  logic [24:0] small_term, s3_big, s3_small;
  logic [55:0] aligned;
  logic s3_big_sign, s3_small_sign, s3_nan, s3_inf, s3_inf_sign, s3_fixed, s3_fixed_sign;
  logic signed [7:0] s3_top;  // exponent of a result whose highest bit is bit 31
  logic [31:0] s3_value;

  assign small_term = s2_p_small ? {s2_p, 3'd0} : {1'b0, s2_c, 13'd0};
  assign aligned = {small_term, 31'd0} >> (s2_far ? 5'd31 : s2_shift);

  always_ff @(posedge clk) begin
    s3_big <= s2_p_small ? {1'b0, s2_c, 13'd0} : {s2_p, 3'd0};
    s3_small <= {aligned[55:32], aligned[31:0] != '0};
    s3_big_sign <= s2_p_small ? s2_c_sign : s2_p_sign;
    s3_small_sign <= s2_p_small ? s2_p_sign : s2_c_sign;
    s3_nan <= s2_nan;
    s3_inf <= s2_inf;
    s3_inf_sign <= s2_inf_sign;
    s3_fixed <= s2_fixed;
    s3_fixed_sign <= s2_fixed_sign;
    s3_top <= s2_fixed ? 8'd46 - 8'(s2_fraction_bits) : s2_exponent + 8'd2;
    s3_value <= s2_fixed_sign ? -s2_value : s2_value;
  end

  // Stage 4: add, and make the result positive

  logic subtract;
  logic [25:0] sum, difference, opposite;
  logic [31:0] s4_size;
  logic signed [7:0] s4_top;
  logic s4_sign, s4_nan, s4_inf;

  assign subtract = s3_big_sign != s3_small_sign;
  assign sum = {1'b0, s3_big} + {1'b0, s3_small};
  assign difference = {1'b0, s3_big} - {1'b0, s3_small};
  assign opposite = {1'b0, s3_small} - {1'b0, s3_big};

  always_ff @(posedge clk) begin
    s4_size <= s3_fixed ? s3_value : {!subtract ? sum : difference[25] ? opposite : difference, 6'd0};
    s4_top <= s3_top;
    if (s3_inf) s4_sign <= s3_inf_sign;
    else if (s3_fixed) s4_sign <= s3_fixed_sign;
    else if (!subtract) s4_sign <= s3_big_sign;
    else if (difference == '0) s4_sign <= 1'b0;  // an exact 0
    else s4_sign <= difference[25] ? s3_small_sign : s3_big_sign;
    s4_nan <= s3_nan;
    s4_inf <= s3_inf;
  end

  // Stage 5: shift out the leading zeros

  logic [4:0] zeros;
  logic [31:0] normal;
  logic s5_sign, s5_nan, s5_inf, s5_zero;
  logic signed [7:0] s5_exponent;
  logic [10:0] s5_mantissa;  // 10 bits behind the leading one, and the next one
  logic s5_sticky;

  always_comb begin
    normal = s4_size;
    zeros  = '0;
    for (int bits = 16; bits > 0; bits >>= 1)
      if ((normal >> (32 - bits)) == '0) begin
        normal = normal << bits;
        zeros  = zeros | 5'(bits);
      end
  end

  always_ff @(posedge clk) begin
    s5_exponent <= s4_top - 8'(zeros);
    s5_mantissa <= normal[30:20];
    s5_sticky <= normal[19:0] != '0;
    s5_zero <= !normal[31];
    s5_sign <= s4_sign;
    s5_nan <= s4_nan;
    s5_inf <= s4_inf;
  end

  // Stage 6: round to nearest even

  logic signed [7:0] exponent;
  logic [9:0] fraction;

  always_comb begin
    {exponent, fraction} = {s5_exponent, s5_mantissa[10:1]}
        + 18'(s5_mantissa[0] && (s5_sticky || s5_mantissa[1]));
    if (s5_nan) result = NAN;
    else if (s5_inf || !s5_zero && exponent > 30) result = {s5_sign, 15'h7C00};
    else if (s5_zero || exponent < 1) result = {s5_sign, 15'd0};
    else result = {s5_sign, exponent[4:0], fraction};
  end
endmodule
