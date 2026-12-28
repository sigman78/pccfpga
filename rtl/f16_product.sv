// The product of two mantissas, one cycle after them. Its input registers are a part of it, so that they can be
// those inside of the multiplier. For the ECP5, synth/f16_product.sv takes the place of this file.

module f16_product (
    input logic clk,
    input logic [10:0] a,
    input logic [10:0] b,
    output logic [21:0] product  // still has to be registered
);
  logic [10:0] a_q, b_q;
  always_ff @(posedge clk) {a_q, b_q} <= {a, b};
  assign product = 22'(a_q) * 22'(b_q);
endmodule
