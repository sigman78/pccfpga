// Says what an instruction does, and which unit computes its result.

module decode_unit
  import isa_pkg::*, core_pkg::*;
(
    input instr_t instr,
    output decoded_t decoded,
    output logic legal  // the core knows it, and every bit outside the used fields is 0 (ISA-003)
);
  type_e kind, source;
  logic is_int, is_fixed, is_f16, is_pair, from_f16, element, half_word;
  assign kind = type_e'(instr.type_code);
  assign source = type_e'(instr.imm16[2:0]);  // of CVT
  assign is_int = kind inside {TYPE_U32, TYPE_I32};
  assign is_fixed = kind inside {TYPE_U32, TYPE_I32, TYPE_Q16_16, TYPE_Q8_24};
  assign is_f16 = kind == TYPE_F16;
  assign is_pair = kind == TYPE_F16X2;
  assign from_f16 = source == TYPE_F16;
  assign element = instr.type_code inside {MEM_B32, MEM_U8, MEM_I8, MEM_U16, MEM_I16};
  assign half_word = instr.type_code inside {MEM_U16, MEM_I16};

  // Fraction bits in units of 8
  function automatic logic [1:0] fraction(type_e of);
    return of == TYPE_Q16_16 ? 2'd2 : of == TYPE_Q8_24 ? 2'd3 : 2'd0;
  endfunction

  logic known, has_rd, has_pd;
  logic [2:0] reads, high;
  logic [1:0] pred_reads;  // {second source, first source}
  logic [2:0] pred_first, pred_second;
  logic [15:0] imm_used;
  unit_e unit;
  multiply_t multiply;
  logic signed [2:0] left;

  always_comb begin
    known = 1'b0;
    has_rd = 1'b0;
    has_pd = 1'b0;
    reads = 3'b000;
    high = 3'b000;
    pred_reads = 2'b00;
    imm_used = '0;
    unit = UNIT_INTEGER;
    multiply = '0;
    left = 3'(fraction(kind)) - 3'(fraction(source));
    case (instr.op)
      OP_NOP, OP_EXIT, OP_BAR: known = instr.space == '0;
      OP_BRA: begin
        known = instr.space inside {BRA_ALWAYS, BRA_Z, BRA_NZ};
        reads[0] = instr.space != BRA_ALWAYS;
        imm_used = '1;
      end
      OP_CALL: begin
        known = instr.space == '0;
        has_rd = 1'b1;
        imm_used = '1;
      end
      OP_RET: begin
        known = instr.space == '0;
        reads = 3'b001;
      end
      OP_SAVEXEC: begin
        known = instr.space == '0;
        has_rd = 1'b1;
        pred_reads = 2'b01;
        imm_used = '1;
      end
      OP_SETEXEC: begin
        known = instr.space inside {SETEXEC_SET, SETEXEC_XOR};
        reads = 3'b001;
        imm_used = '1;
      end
      OP_MOVI: begin
        known = instr.space == '0;
        has_rd = 1'b1;
        imm_used = '1;
      end
      OP_AND, OP_OR, OP_XOR, OP_SHL, OP_SHR: begin
        known = instr.space == '0 && (kind == TYPE_U32 || kind == TYPE_I32 && instr.op == OP_SHR);
        has_rd = 1'b1;
        reads = 3'b011;
      end
      OP_ADD, OP_SUB, OP_MIN, OP_MAX: begin
        known = instr.space == '0 && (is_fixed || is_f16 || is_pair);
        has_rd = 1'b1;
        reads = 3'b011;
        if (is_f16) imm_used = 16'h0007;
        if ((is_f16 || is_pair) && instr.op inside {OP_ADD, OP_SUB}) unit = UNIT_F16;
      end
      OP_MUL, OP_MULHI: begin
        known = instr.space == '0 && is_int;
        has_rd = 1'b1;
        reads = 3'b011;
        unit = UNIT_MULTIPLY;
        multiply.is_signed = kind == TYPE_I32;
        multiply.shift = instr.op == OP_MULHI ? 3'd4 : 3'd0;
      end
      OP_FMA: begin
        has_rd = 1'b1;
        reads = 3'b111;
        if (is_f16 || is_pair) begin
          known = instr.space == '0;
          imm_used = is_f16 ? 16'h000F : '0;
          unit = UNIT_F16;
        end else begin
          known = is_fixed && kind != TYPE_U32 && instr.imm16[2:0] == '0 && instr.imm16[5:3] <= 3'd4;
          imm_used = 16'h0038;
          unit = UNIT_MULTIPLY;
          multiply.is_signed = 1'b1;
          multiply.add = 1'b1;
          multiply.shift = instr.imm16[5:3];
          {multiply.saturate, multiply.round} = instr.space;
        end
      end
      OP_CVT: begin
        known = (is_fixed || is_f16 && instr.space == '0) && instr.imm16[2:0] <= 3'(TYPE_F16)
            && kind != source;
        has_rd = 1'b1;
        reads = 3'b001;
        imm_used = 16'h0007;
        if (from_f16) imm_used = 16'h000F;
        if (is_f16) imm_used = 16'h0017;
        high[0] = from_f16 && instr.imm16[3];
        unit = is_f16 ? UNIT_F16 : UNIT_MULTIPLY;
        multiply.is_signed = from_f16 || source != TYPE_U32;
        multiply.convert = 1'b1;
        multiply.from_f16 = from_f16;
        if (from_f16) multiply.shift = 3'd3 - 3'(fraction(kind));
        else if (left < 0) multiply.shift = -left;
        else multiply.left = 2'(left);
        {multiply.saturate, multiply.round} = instr.space;
        multiply.to_unsigned = kind == TYPE_U32;
      end
      OP_PACK: begin
        known = instr.space == PACK_RGB8_SAT ? is_int
            : kind == TYPE_U32 && instr.space inside {PACK_RGB8, PACK_H16};
        has_rd = 1'b1;
        reads = instr.space == PACK_H16 ? 3'b011 : 3'b111;
        imm_used = instr.space == PACK_H16 ? '0 : 16'h00FF;
      end
      OP_UNPACK: begin
        known = instr.space == '0 && element && instr.type_code != MEM_B32
            && !(half_word && instr.imm16[1]);
        has_rd = 1'b1;
        reads = 3'b001;
        imm_used = 16'h0003;
      end
      OP_SEL: begin
        known = instr.space == '0 && (is_fixed || is_f16 || is_pair) && !is_sgpr(instr.rd);
        has_rd = 1'b1;
        reads = 3'b011;
        pred_reads = 2'b01;
      end
      OP_SHFL: begin
        known = instr.space inside {SHFL_IDX, SHFL_XOR} && (is_fixed || is_f16 || is_pair)
            && !is_sgpr(instr.rd);
        has_rd = 1'b1;
        reads = 3'b011;
        unit = UNIT_SHUFFLE;
      end
      OP_CMP: begin
        known = is_fixed || is_f16;
        has_pd = 1'b1;
        reads = 3'b011;
        if (is_f16) imm_used = 16'h0006;
      end
      OP_PLOG: begin
        known = instr.space inside {PLOG_AND, PLOG_OR, PLOG_XOR};
        has_pd = 1'b1;
        pred_reads = 2'b11;
      end
      OP_VOTE: begin
        known = instr.space inside {VOTE_BALLOT, VOTE_ANY, VOTE_ALL};
        has_rd = 1'b1;
        pred_reads = 2'b01;
      end
      OP_LD: begin
        known = instr.space inside {LD_GLOB, LD_LDS, LD_CONST} && element;
        has_rd = 1'b1;
        reads = 3'b011;
        imm_used = '1;
      end
      OP_ST: begin
        known = instr.space inside {ST_GLOB, ST_LDS}
            && instr.type_code inside {MEM_B32, MEM_U8, MEM_U16};
        reads = 3'b111;
        imm_used = '1;
      end
      OP_ATOM_ADD: begin
        known = instr.space inside {ATOM_ADD_GLOB, ATOM_ADD_LDS} && kind == TYPE_U32;
        has_rd = 1'b1;
        reads = 3'b111;
        imm_used = '1;
      end
      OP_SFU: begin
        known = is_f16;
        has_rd = 1'b1;
        reads = 3'b001;
        imm_used = 16'h0003;
        unit = UNIT_SFU;
      end
      default: ;
    endcase
    if (is_f16 && instr.op inside {OP_ADD, OP_SUB, OP_MIN, OP_MAX, OP_FMA, OP_CMP, OP_SFU})
      high = instr.imm16[3:1];
  end

  // vGPRs and sGPRs have their own ports, so rs3 only competes with operands of its own kind. One
  // register that is read twice needs one port.
  logic free_a, free_b;
  assign free_a = {is_vgpr(instr.rs1), is_sgpr(instr.rs1)} != {is_vgpr(instr.rs3), is_sgpr(instr.rs3)}
      || instr.rs1 == instr.rs3;
  assign free_b = {is_vgpr(instr.rs2), is_sgpr(instr.rs2)} != {is_vgpr(instr.rs3), is_sgpr(instr.rs3)}
      || instr.rs2 == instr.rs3;

  assign pred_first = instr.op == OP_SEL ? instr.rs3[2:0] : instr.rs1[2:0];
  assign pred_second = instr.rs2[2:0];

  logic control;  // runs once per warp and has no guard (ISA-043)
  assign control = instr.op inside {OP_NOP, OP_EXIT, OP_BRA, OP_CALL, OP_RET, OP_BAR, OP_SAVEXEC,
      OP_SETEXEC, OP_VOTE};

  always_comb begin
    decoded.scalar = is_scalar(instr);
    decoded.writes_rd = has_rd && instr.rd != SR_ZERO;
    decoded.writes_pd = has_pd;
    decoded.reads = reads;
    decoded.preds = {pred_reads[1] && pred_second != '0, pred_reads[0] && pred_first != '0,
        instr.pred[2:0] != '0};
    decoded.pred_a = pred_first;
    decoded.is_load = instr.op == OP_LD;
    decoded.is_store = instr.op == OP_ST;
    decoded.is_atomic = instr.op == OP_ATOM_ADD;
    decoded.is_jump = instr.op == OP_CALL || instr.op == OP_BRA && instr.space == BRA_ALWAYS;
    decoded.is_branch = instr.op inside {OP_RET, OP_SAVEXEC, OP_SETEXEC, OP_BAR}
        || instr.op == OP_BRA && instr.space != BRA_ALWAYS;
    decoded.is_last = instr.op inside {OP_EXIT, OP_BAR};
    decoded.rs3_source = RS3_PORT_A;
    if (reads[2] && !free_a && (is_vgpr(instr.rs3) || is_sgpr(instr.rs3)))
      decoded.rs3_source = free_b ? RS3_PORT_B : RS3_EXTRA;
    decoded.unit = unit;
    decoded.multiply = multiply;
    decoded.f16 = '{
        add: instr.op != OP_FMA,
        subtract: instr.op == OP_SUB,
        from_fixed: instr.op == OP_CVT,
        value_signed: source != TYPE_U32,
        fraction: fraction(source)
    };
    decoded.high = high;
    decoded.halves = 2'b11;
    if (is_f16 && instr.op inside {OP_ADD, OP_SUB, OP_MIN, OP_MAX, OP_FMA, OP_SFU, OP_CVT})
      decoded.halves = (instr.op == OP_CVT ? instr.imm16[4] : instr.imm16[0]) ? 2'b10 : 2'b01;
  end

  // Reserved bits and registers -------------------------------------------------------------------

  function automatic logic readable(logic [7:0] id);
    return id <= SR_CLOCK || id >= C_ONE && id <= C_F16X2_NEG_ONE;
  endfunction

  function automatic logic varies(logic [7:0] id);
    return is_vgpr(id) || id inside {SR_LANE_ID, SR_TID_X, SR_TID_Y};
  endfunction

  logic [2:0] zero, defined, varying;  // {rs3, rs2, rs1}
  logic rd_ok, is_movi;
  assign is_movi = instr.op == OP_MOVI;
  always_comb begin
    zero = {instr.rs3 == '0, instr.rs2 == '0, instr.rs1 == '0};
    defined = {readable(instr.rs3), readable(instr.rs2), readable(instr.rs1)};
    varying = {varies(instr.rs3), varies(instr.rs2), varies(instr.rs1)};
    if (pred_reads[0]) begin
      if (instr.op == OP_SEL) zero[2] = instr.rs3[7:4] == '0;
      else zero[0] = instr.rs1[7:4] == '0;
    end
    if (pred_reads[1]) zero[1] = instr.rs2[7:4] == '0;
    if (has_pd) rd_ok = instr.rd[7:3] == '0 && instr.rd[2:0] != '0;
    else if (!has_rd) rd_ok = instr.rd == '0;
    else if (control) rd_ok = is_sgpr(instr.rd);
    else rd_ok = instr.rd <= SR_ZERO;
    legal = known && rd_ok && (reads & ~defined) == '0
        && (reads | zero | {is_movi, is_movi, 1'b0}) == '1
        && !(decoded.scalar && (reads & varying) != '0)
        && (instr.imm16 & ~imm_used) == '0
        && instr.pred != 4'b1000 && !(decoded.scalar && instr.pred != '0)
        && !((control || is_movi || instr.op == OP_PLOG) && instr.type_code != '0);
  end
endmodule
