// Integer arithmetic of one physical lane, for Stage 0.

module int_alu
  import isa_pkg::*;
(
    input op_e op,
    input logic is_signed,
    input logic [31:0] a,
    input logic [31:0] b,
    output logic [31:0] result
);
  always_comb
    case (op)
      OP_ADD: result = a + b;
      OP_SUB: result = a - b;
      OP_MUL: result = a * b;
      OP_AND: result = a & b;
      OP_OR: result = a | b;
      OP_XOR: result = a ^ b;
      OP_SHL: result = a << b[4:0];  // ISA-023
      OP_SHR: result = is_signed ? 32'(signed'(a) >>> b[4:0]) : a >> b[4:0];
      default: result = '0;
    endcase
endmodule
