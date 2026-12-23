// Integer arithmetic of one physical lane, for Stage 0. The result comes one clock edge after the
// operands, for every operation. `MUL` needs only the low 32 bits: three 16x16 products, added behind
// the register.

module int_alu
  import isa_pkg::*;
(
    input logic clk,
    input op_e op,
    input logic is_signed,
    input logic [31:0] a,
    input logic [31:0] b,
    output logic [31:0] result
);
  logic [31:0] simple, simple_q, low;
  logic [15:0] cross_a, cross_b;
  logic multiply;

  always_comb
    case (op)
      OP_ADD: simple = a + b;
      OP_SUB: simple = a - b;
      OP_AND: simple = a & b;
      OP_OR: simple = a | b;
      OP_XOR: simple = a ^ b;
      OP_SHL: simple = a << b[4:0];  // ISA-023
      OP_SHR: simple = is_signed ? 32'(signed'(a) >>> b[4:0]) : a >> b[4:0];
      default: simple = b;  // MOVI
    endcase

  always_ff @(posedge clk) begin
    simple_q <= simple;
    multiply <= op == OP_MUL;
    low <= a[15:0] * b[15:0];
    cross_a <= a[31:16] * b[15:0];
    cross_b <= a[15:0] * b[31:16];
  end

  assign result = multiply ? {low[31:16] + cross_a + cross_b, low[15:0]} : simple_q;
endmodule
