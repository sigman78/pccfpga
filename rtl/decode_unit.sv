// Says what an instruction does, and whether this core implements it. So far that is Stage 0.

module decode_unit
  import isa_pkg::*;
(
    /* verilator lint_off UNUSEDSIGNAL */
    input instr_t instr,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic implemented,
    output logic scalar,  // runs once per warp
    output logic writes_rd,
    output logic is_load,
    output logic is_store
);
  logic int_type, has_rd, known;
  assign int_type = instr.type_code inside {TYPE_U32, TYPE_I32};

  always_comb begin
    has_rd = 1'b0;
    case (instr.op)
      OP_NOP, OP_EXIT: known = 1'b1;
      OP_BRA: known = instr.space inside {BRA_ALWAYS, BRA_Z, BRA_NZ};
      OP_ADD, OP_SUB, OP_MUL, OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR, OP_MOVI: begin
        known  = int_type;
        has_rd = 1'b1;
      end
      OP_LD: begin
        known = instr.space == LD_GLOB
            && instr.type_code inside {MEM_B32, MEM_U8, MEM_I8, MEM_U16, MEM_I16};
        has_rd = 1'b1;
      end
      OP_ST: known = instr.space == ST_GLOB && instr.type_code inside {MEM_B32, MEM_U8, MEM_U16};
      default: known = 1'b0;
    endcase
  end

  assign implemented = known && instr.pred == '0;  // guards need Stage 1
  assign scalar = is_scalar(instr);
  assign writes_rd = has_rd && instr.rd != SR_ZERO;
  assign is_load = instr.op == OP_LD;
  assign is_store = instr.op == OP_ST;
endmodule
