// The byte nearest to `255 * x` for an f16 `x` from 0.0 to 1.0, clamped (ISA-063), in 3 stages. The last
// one is behind the last register.

module f16_to_byte (
    input logic clk,
    // Stage 1
    input logic [15:0] x,
    // Stage 3
    output logic [7:0] result
);
  // Stage 1: multiply the mantissa by 255. 1.0 is 255 * 2**10 here.

  logic [18:0] s2_size;
  logic [4:0] s2_exponent;
  logic s2_large, s2_zero;

  always_ff @(posedge clk) begin
    s2_size <= {1'b1, x[9:0], 8'd0} - 19'({1'b1, x[9:0]});
    s2_exponent <= x[14:10];
    s2_large <= x[14:10] >= 5'd15;
    s2_zero <= x[15] || x[14:10] < 5'd6 || x[14:0] > 15'h7C00;  // below 1 / 512, or NaN
  end

  // Stage 2: shift, but keep one more bit to round

  logic [8:0] s3_size;
  logic s3_large, s3_zero;

  always_ff @(posedge clk) begin
    s3_size <= 9'(s2_size >> (5'd24 - s2_exponent));
    s3_large <= s2_large;
    s3_zero <= s2_zero;
  end

  // Stage 3: round

  always_comb
    if (s3_zero) result = '0;
    else if (s3_large) result = 8'hFF;
    else result = s3_size[8:1] + 8'(s3_size[0]);
endmodule
