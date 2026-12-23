// All arithmetic of one physical lane, in 7 stages with the same latency for every operation. The last
// stage is behind the last register, so `result` still has to be registered. It only chooses, because
// the caller adds the results of memory, and the registers of the warps are far away.

module execute_lane
  import isa_pkg::*, core_pkg::*;
#(
    parameter int unsigned HAS_FP16 = 1
) (
    input logic clk,
    // Stage 1
    /* verilator lint_off UNUSEDSIGNAL */
    input instr_t instr,
    input decoded_t decoded,
    /* verilator lint_on UNUSEDSIGNAL */
    input logic [31:0] a,  // with the high half in place of the low one, if `decoded.high` says so
    input logic [31:0] b,
    input logic [31:0] c,
    input logic [1:0] preds,  // {second source, first source} in this lane
    input logic use_other,
    input logic [31:0] other,  // in place of the result of UNIT_INTEGER
    // Stage 6
    /* verilator lint_off UNUSEDSIGNAL */
    input decoded_t s6_decoded,
    /* verilator lint_on UNUSEDSIGNAL */
    input logic [15:0] looked_up,  // by the SFU
    input logic [31:0] shuffled,
    // Stage 7
    output logic [31:0] result,
    output logic pred_result
);
  type_e kind;
  logic is_half, is_pair, is_signed;
  assign kind = type_e'(instr.type_code);
  assign is_half = kind == TYPE_F16;
  assign is_pair = kind == TYPE_F16X2;
  assign is_signed = kind != TYPE_U32;

  // Integers --------------------------------------------------------------------------------------

  function automatic logic [7:0] clamp(logic [31:0] value, logic negative_possible);
    if (negative_possible && value[31]) return '0;
    return value[31:8] != '0 ? 8'hFF : value[7:0];
  endfunction

  logic [31:0] simple, s2_simple, s3_simple, s4_simple, s5_simple, s6_simple;
  logic [15:0] part_16;
  logic [7:0] part_8;
  logic logic_pred;
  assign part_16 = instr.imm16[0] ? a[31:16] : a[15:0];
  assign part_8 = 8'(a >> {instr.imm16[1:0], 3'd0});

  always_comb begin
    case (instr.op)
      OP_ADD: simple = a + b;
      OP_SUB: simple = a - b;
      OP_AND: simple = a & b;
      OP_OR: simple = a | b;
      OP_XOR: simple = a ^ b;
      OP_SHL: simple = a << b[4:0];  // ISA-023
      OP_SHR: simple = is_signed ? 32'(signed'(a) >>> b[4:0]) : a >> b[4:0];
      OP_PACK:
      case (instr.space)
        PACK_RGB8: simple = {instr.imm16[7:0], c[7:0], b[7:0], a[7:0]};
        PACK_RGB8_SAT:
        simple = {instr.imm16[7:0], clamp(c, is_signed), clamp(b, is_signed), clamp(a, is_signed)};
        default: simple = {b[15:0], a[15:0]};
      endcase
      OP_UNPACK:
      case (instr.type_code)
        MEM_U8: simple = 32'(part_8);
        MEM_I8: simple = 32'(signed'(part_8));
        MEM_U16: simple = 32'(part_16);
        default: simple = 32'(signed'(part_16));
      endcase
      OP_SEL: simple = preds[0] ? a : b;
      default: simple = b;  // MOVI and CALL
    endcase
    if (use_other) simple = other;
    case (instr.space)
      PLOG_AND: logic_pred = &preds;
      PLOG_OR: logic_pred = |preds;
      default: logic_pred = ^preds;
    endcase
  end

  // MIN, MAX and CMP ------------------------------------------------------------------------------
  //
  // f16 numbers compare like integers if the bits of a negative one are inverted. Then -0 is just
  // below +0 (ISA-072).

  function automatic logic [15:0] flush(logic [15:0] x);
    return x[14:10] == '0 ? {x[15], 15'd0} : x;
  endfunction

  function automatic logic is_nan(logic [14:0] x);
    return x > 15'h7C00;
  endfunction

  function automatic logic [15:0] order(logic [15:0] x);
    return {!x[15], x[14:0] ^ {15{x[15]}}};
  endfunction

  op_e s2_op;
  cmp_space_e s2_form;
  logic [31:0] s2_a, s2_b;
  logic s2_less, s2_equal, s2_f16, s2_both_zero, s2_pred, s3_pred, s4_pred, s5_pred, s6_pred, s7_pred;
  logic s2_low_equal;
  logic [1:0] s2_half_less, s2_a_nan, s2_b_nan;

  always_ff @(posedge clk) begin
    s2_op <= instr.op;
    s2_form <= cmp_space_e'(instr.space);
    s2_f16 <= is_half || is_pair;
    s2_less <= {is_signed ^ a[31], a[30:0]} < {is_signed ^ b[31], b[30:0]};
    s2_equal <= a == b;
    s2_low_equal <= a[15:0] == b[15:0];
    s2_both_zero <= a[14:10] == '0 && b[14:10] == '0;
    s2_a <= is_half || is_pair ? {flush(a[31:16]), flush(a[15:0])} : a;
    s2_b <= is_half || is_pair ? {flush(b[31:16]), flush(b[15:0])} : b;
    for (int h = 0; h < 2; h++) begin
      s2_half_less[h] <= order(flush(a[h*16+:16])) < order(flush(b[h*16+:16]));
      s2_a_nan[h] <= is_nan(a[h*16+:15]);
      s2_b_nan[h] <= is_nan(b[h*16+:15]);
    end
    s2_pred <= logic_pred;
  end

  logic [31:0] picked;
  logic [1:0] pick_a;
  logic less, equal, unordered, compared;
  always_comb begin
    for (int h = 0; h < 2; h++) begin
      pick_a[h] = (s2_op == OP_MIN) == (s2_f16 ? s2_half_less[h] : s2_less);
      if (s2_f16 && s2_a_nan[h]) pick_a[h] = 1'b0;
      if (s2_f16 && s2_b_nan[h]) pick_a[h] = 1'b1;
      picked[h*16+:16] = pick_a[h] ? s2_a[h*16+:16] : s2_b[h*16+:16];
      if (s2_f16 && s2_a_nan[h] && s2_b_nan[h]) picked[h*16+:16] = 16'h7E00;
    end
    unordered = s2_f16 && (s2_a_nan[0] || s2_b_nan[0]);
    equal = s2_f16 ? s2_low_equal || s2_both_zero : s2_equal;
    less = s2_f16 ? s2_half_less[0] && !s2_both_zero : s2_less;
    case (s2_form)
      CMP_EQ: compared = equal && !unordered;
      CMP_NE: compared = !equal || unordered;
      CMP_LT: compared = less && !unordered;
      default: compared = (less || equal) && !unordered;
    endcase
  end

  always_ff @(posedge clk) begin
    s2_simple <= simple;
    s3_simple <= s2_op inside {OP_MIN, OP_MAX} ? picked : s2_simple;
    s4_simple <= s3_simple;
    s5_simple <= s4_simple;
    s6_simple <= s5_simple;
    s3_pred <= s2_op == OP_CMP ? compared : s2_pred;
    s4_pred <= s3_pred;
    s5_pred <= s4_pred;
    s6_pred <= s5_pred;
    s7_pred <= s6_pred;
  end

  // Multiplication and f16 ------------------------------------------------------------------------

  logic [31:0] product, f16_result;

  multiply_add fixed (
      .clk,
      .control(decoded.multiply),
      .a,
      .b,
      .c,
      .result(product)
  );

  if (HAS_FP16 != 0) begin : g_f16
    for (genvar h = 0; h < 2; h++) begin : g_half
      f16_control_t control;
      always_comb begin
        control = decoded.f16;
        control.from_fixed &= h == 0;
      end
      f16_fma unit (
          .clk,
          .control,
          .a(a[h*16+:16]),
          .b(b[h*16+:16]),
          .c(c[h*16+:16]),
          .value(a),
          .result(f16_result[h*16+:16])
      );
    end
  end else begin : g_no_f16
    assign f16_result = '0;
  end

  // Stage 6 ---------------------------------------------------------------------------------------
  //
  // Rounding an f16 takes most of the cycle, so it does not join the other results here.

  logic [31:0] other_result, s7_other, s7_f16;
  logic s7_is_f16, s7_only_high;
  always_comb
    case (s6_decoded.unit)
      UNIT_MULTIPLY: other_result = product;
      UNIT_SFU: other_result = 32'(looked_up);
      UNIT_SHUFFLE: other_result = shuffled;
      default: other_result = s6_simple;
    endcase

  always_ff @(posedge clk) begin
    s7_other <= other_result;
    s7_f16 <= f16_result;
    s7_is_f16 <= s6_decoded.unit == UNIT_F16;
    s7_only_high <= s6_decoded.halves == 2'b10;
  end

  // Stage 7 ---------------------------------------------------------------------------------------

  always_comb begin
    result = s7_is_f16 ? s7_f16 : s7_other;
    // One half goes to both, and the byte enables choose.
    if (s7_only_high) result[31:16] = result[15:0];
  end
  assign pred_result = s7_pred;
endmodule
