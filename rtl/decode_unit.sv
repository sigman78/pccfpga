// Says what an instruction does, and whether this core implements it. So far that is Stage 0.

module decode_unit
  import isa_pkg::*, core_pkg::*;
(
    /* verilator lint_off UNUSEDSIGNAL */
    input instr_t instr,
    /* verilator lint_on UNUSEDSIGNAL */
    output decoded_t decoded
);
  logic int_type, has_rd, known, free_a, free_b;
  logic [2:0] reads;
  assign int_type = instr.type_code inside {TYPE_U32, TYPE_I32};

  always_comb begin
    has_rd = 1'b0;
    reads  = 3'b000;
    case (instr.op)
      OP_NOP, OP_EXIT: known = 1'b1;
      OP_BRA: begin
        known = instr.space inside {BRA_ALWAYS, BRA_Z, BRA_NZ};
        reads = instr.space == BRA_ALWAYS ? 3'b000 : 3'b001;
      end
      OP_MOVI: begin
        known  = int_type;
        has_rd = 1'b1;
      end
      OP_ADD, OP_SUB, OP_MUL, OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR: begin
        known  = int_type;
        has_rd = 1'b1;
        reads  = 3'b011;
      end
      OP_LD: begin
        known = instr.space == LD_GLOB
            && instr.type_code inside {MEM_B32, MEM_U8, MEM_I8, MEM_U16, MEM_I16};
        has_rd = 1'b1;
        reads = 3'b011;
      end
      OP_ST: begin
        known = instr.space == ST_GLOB && instr.type_code inside {MEM_B32, MEM_U8, MEM_U16};
        reads = 3'b111;
      end
      default: known = 1'b0;
    endcase
  end

  // vGPRs and sGPRs have their own ports, so rs3 only competes with operands of its own kind. One
  // register that is read twice needs one port.
  assign free_a = {is_vgpr(instr.rs1), is_sgpr(instr.rs1)} != {is_vgpr(instr.rs3), is_sgpr(instr.rs3)}
      || instr.rs1 == instr.rs3;
  assign free_b = {is_vgpr(instr.rs2), is_sgpr(instr.rs2)} != {is_vgpr(instr.rs3), is_sgpr(instr.rs3)}
      || instr.rs2 == instr.rs3;

  always_comb begin
    decoded.implemented = known && instr.pred == '0;  // guards need Stage 1
    decoded.scalar = is_scalar(instr);
    decoded.writes_rd = has_rd && instr.rd != SR_ZERO;
    decoded.reads = reads;
    decoded.is_load = instr.op == OP_LD;
    decoded.is_store = instr.op == OP_ST;
    decoded.is_branch = instr.op == OP_BRA;
    decoded.is_exit = instr.op == OP_EXIT;
    decoded.rs3_source = RS3_PORT_A;
    if (reads[2] && !free_a && (is_vgpr(instr.rs3) || is_sgpr(instr.rs3)))
      decoded.rs3_source = free_b ? RS3_PORT_B : RS3_EXTRA;
  end
endmodule
