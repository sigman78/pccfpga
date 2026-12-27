// Says what an instruction does, and which unit computes its result.

module decode_unit
  import isa_pkg::*, core_pkg::*;
(
    input instr_t instr,
    output decoded_t decoded,
    output logic legal  // the core knows it, and every bit outside the used fields is 0 (ISA-003)
);
  type_e kind;
  mem_type_e element;
  logic is_int, is_f16, is_type, is_element, half_word;
  assign kind = type_e'(instr.type_code);
  assign element = mem_type_e'(instr.type_code);
  assign is_int = kind inside {TYPE_U32, TYPE_I32};
  assign is_f16 = kind == TYPE_F16;
  assign is_type = is_int || is_f16;
  assign is_element = element inside {MEM_B32, MEM_U8, MEM_I8, MEM_U16, MEM_I16, MEM_F16};
  assign half_word = element inside {MEM_U16, MEM_I16, MEM_F16};

  logic known, has_rd, has_pd;
  logic [2:0] reads;
  logic [1:0] pred_reads;  // {second source, first source}
  logic [2:0] pred_first, pred_second;
  logic [15:0] imm_used;
  unit_e unit;
  multiply_t multiply;
  f16_control_t half_control;
  logic [5:0] fraction;
  assign fraction = {1'b0, instr.imm16[4:0]};  // of ITOF and FTOI

  always_comb begin
    known = 1'b0;
    has_rd = 1'b0;
    has_pd = 1'b0;
    reads = 3'b000;
    pred_reads = 2'b00;
    imm_used = '0;
    unit = UNIT_INTEGER;
    multiply = '0;
    half_control = '{
        add: instr.op != OP_FMA,
        subtract: instr.op == OP_SUB,
        from_integer: 1'b0,
        value_signed: kind == TYPE_I32,
        top: 6'd46 - fraction
    };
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
        known = instr.space == '0 && is_type;
        has_rd = 1'b1;
        reads = 3'b011;
        if (is_f16 && instr.op inside {OP_ADD, OP_SUB}) unit = UNIT_F16;
      end
      OP_MUL: begin
        known = instr.space == '0 && is_int;
        has_rd = 1'b1;
        reads = 3'b011;
        unit = UNIT_MULTIPLY;
        multiply.is_signed = kind == TYPE_I32;
      end
      OP_FMA: begin
        has_rd = 1'b1;
        reads = 3'b111;
        if (is_f16) begin
          known = instr.space == FMA_PLAIN;
          unit = UNIT_F16;
        end else begin
          known = is_int && instr.space inside {FMA_PLAIN, FMA_RND} && instr.imm16[5:0] <= 6'd32;
          imm_used = 16'h003F;
          unit = UNIT_MULTIPLY;
          multiply.is_signed = kind == TYPE_I32;
          multiply.add = 1'b1;
          multiply.shift = instr.imm16[5:0];
          multiply.round = instr.space[0];
        end
      end
      OP_ITOF: begin
        known = instr.space == '0 && is_int;
        has_rd = 1'b1;
        reads = 3'b001;
        imm_used = 16'h001F;
        unit = UNIT_F16;
        half_control.from_integer = 1'b1;
      end
      OP_FTOI: begin
        known = instr.space inside {FTOI_PLAIN, FTOI_RND} && is_int;
        has_rd = 1'b1;
        reads = 3'b001;
        imm_used = 16'h001F;
        unit = UNIT_MULTIPLY;
        multiply.is_signed = 1'b1;
        multiply.from_f16 = 1'b1;
        multiply.round = instr.space[0];
        // An f16 is an integer in units of 2**-24.
        if (fraction[4:3] == 2'd3) multiply.extra = fraction[2:0];
        else multiply.shift = 6'd24 - fraction;
        multiply.to_unsigned = kind == TYPE_U32;
        multiply.limit = (kind == TYPE_U32 ? 6'd47 : 6'd46) - fraction;
      end
      OP_PACK: begin
        known = instr.space == PACK_H16 ? kind == TYPE_U32 || is_f16
            : is_type && instr.space inside {PACK_RGB8, PACK_PUT8};
        has_rd = 1'b1;
        reads = instr.space == PACK_RGB8 ? 3'b111 : 3'b011;
        if (instr.space == PACK_RGB8) imm_used = 16'h00FF;
        if (instr.space == PACK_PUT8) imm_used = 16'h0003;
      end
      OP_UNPACK: begin
        known = instr.space == '0 && (is_element && element != MEM_B32 || element == MEM_UNORM8)
            && !(half_word && instr.imm16[1]);
        has_rd = 1'b1;
        reads = 3'b001;
        imm_used = 16'h0003;
        if (element == MEM_UNORM8) begin
          unit = UNIT_F16;
          // Four copies of the byte are x * (2**32 - 1) / 255. That is near enough to x / 255.
          half_control.from_integer = 1'b1;
          half_control.value_signed = 1'b0;
          half_control.top = 6'd14;
        end
      end
      OP_SEL: begin
        known = instr.space == '0 && is_type && !is_sgpr(instr.rd);
        has_rd = 1'b1;
        reads = 3'b011;
        pred_reads = 2'b01;
      end
      OP_SHFL: begin
        known = instr.space inside {SHFL_IDX, SHFL_XOR} && is_type
            && !is_sgpr(instr.rd);
        has_rd = 1'b1;
        reads = 3'b011;
        unit = UNIT_SHUFFLE;
      end
      OP_CMP: begin
        known = is_type;
        has_pd = 1'b1;
        reads = 3'b011;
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
        known = instr.space inside {LD_GLOB, LD_LDS, LD_CONST} && is_element;
        has_rd = 1'b1;
        reads = 3'b011;
        imm_used = '1;
      end
      OP_ST: begin
        known = instr.space inside {ST_GLOB, ST_LDS}
            && element inside {MEM_B32, MEM_U8, MEM_U16, MEM_F16};
        reads = 3'b111;
        imm_used = '1;
      end
      OP_ATOM_ADD: begin
        known = instr.space inside {ATOM_ADD_GLOB, ATOM_ADD_LDS} && kind == TYPE_U32;
        has_rd = 1'b1;
        reads = 3'b111;
        imm_used = '1;
      end
      OP_LAUNCH: begin
        known = instr.space == '0;
        reads = 3'b111;
        imm_used = '1;
      end
      OP_SFU: begin
        known = is_f16;
        has_rd = 1'b1;
        reads = 3'b001;
        unit = UNIT_SFU;
      end
      default: ;
    endcase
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
      OP_SETEXEC, OP_VOTE, OP_LAUNCH};

  always_comb begin
    decoded.scalar = is_scalar(instr);
    decoded.writes_rd = has_rd && instr.rd != SR_ZERO;
    decoded.writes_pd = has_pd;
    decoded.reads = reads;
    decoded.preds = {pred_reads[1] && pred_second != '0, pred_reads[0] && pred_first != '0,
        instr.pred[2:0] != '0};
    decoded.pred_a = pred_first;
    decoded.is_load = instr.op == OP_LD;
    decoded.is_store = instr.op inside {OP_ST, OP_LAUNCH};
    decoded.is_launch = instr.op == OP_LAUNCH;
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
    decoded.f16 = half_control;
    // The second f16 unit of a lane has no way from a whole word, so conversions do not use it.
    decoded.two_beats = !decoded.scalar && (unit == UNIT_SFU || unit == UNIT_F16 && !half_control.from_integer);
    decoded.half = is_f16 && instr.op inside {OP_MIN, OP_MAX, OP_SEL, OP_SHFL};
  end

  // Reserved bits and registers -------------------------------------------------------------------

  function automatic logic readable(logic [7:0] id);
    return id <= SR_CLOCK || id >= C_ONE && id <= C_F16_NEG_ONE;
  endfunction

  function automatic logic varies(logic [7:0] id);
    return is_vgpr(id) || id inside {SR_LANE_ID, SR_TID_X, SR_TID_Y};
  endfunction

  logic [2:0] zero, defined, varying;  // {rs3, rs2, rs1}
  logic rd_ok, is_movi;
  logic takes_number;  // rs2 is the number in imm16, which has no other use (ISA-090)
  assign takes_number = reads[1] && instr.rs2 == C_IMM && imm_used == '0;
  assign is_movi = instr.op == OP_MOVI;
  always_comb begin
    zero = {instr.rs3 == '0, instr.rs2 == '0, instr.rs1 == '0};
    defined = {readable(instr.rs3), readable(instr.rs2) || takes_number, readable(instr.rs1)};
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
        && (takes_number || (instr.imm16 & ~imm_used) == '0)
        && instr.pred != 4'b1000 && !(decoded.scalar && instr.pred != '0)
        && !((control || is_movi || instr.op == OP_PLOG) && instr.type_code != '0);
  end
endmodule
