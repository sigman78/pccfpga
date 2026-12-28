// All arithmetic of one physical lane, in 7 stages with the same latency for every operation. The last
// stage is behind the last register, so `result` still has to be registered. It only chooses, because
// the caller adds the results of memory, and the registers of the warps are far away.

module execute_lane
  import isa_pkg::*, core_pkg::*;
(
    input logic clk,
    // Stage 1
    /* verilator lint_off UNUSEDSIGNAL */
    input instr_t instr,
    input decoded_t decoded,
    /* verilator lint_on UNUSEDSIGNAL */
    input logic [31:0] a,
    input logic [31:0] b,
    input logic [31:0] c,
    input logic [15:0] high_a,  // operands of the thread in the next beat (DEC-100)
    input logic [15:0] high_b,
    input logic [15:0] high_c,
    input logic [1:0] preds,  // {second source, first source} in this lane
    input integer_pick_t pick,  // for `instr`
    input logic [31:0] other,
    // Stage 6
    /* verilator lint_off UNUSEDSIGNAL */
    input decoded_t s6_decoded,
    /* verilator lint_on UNUSEDSIGNAL */
    input logic [15:0] looked_up,  // by the SFU
    input logic [15:0] high_looked_up,
    input logic [31:0] shuffled,
    // Stage 7
    output logic [31:0] result,
    output logic [15:0] high_result,
    output logic pred_result
);
  type_e kind;
  logic is_f16, is_signed;
  assign kind = type_e'(instr.type_code);
  assign is_f16 = kind == TYPE_F16;
  assign is_signed = kind != TYPE_U32;

  // Integers --------------------------------------------------------------------------------------

  logic [31:0] simple, late, s2_simple, s2_late, s3_simple, s4_simple, s5_simple, s6_simple;
  logic [15:0] part_16;
  logic [7:0] part_8;
  logic [31:0] unpacked;
  logic logic_pred, only_a, only_b;
  assign part_16 = instr.imm16[0] ? a[31:16] : a[15:0];
  assign part_8 = 8'(a >> {instr.imm16[1:0], 3'd0});

  // PACK.rgb8 and PACK.put8 (ISA-063): bytes from three channels. The one of `put8` takes the places of
  // all, and `s2_put` says which byte of the word it replaces. The bytes of an f16 come 2 stages later.

  logic is_put, color_f16, s2_color_f16, s3_color_f16, color, s2_color, s3_color;
  assign color = instr.op == OP_PACK && instr.space != PACK_H16;
  logic [3:0] put, s2_put, s3_put;
  logic [2:0][31:0] channels;
  logic [2:0][7:0] bytes, half_bytes;
  logic [31:0] packed_word, s3_colored;
  assign is_put = instr.space == PACK_PUT8;
  assign color_f16 = instr.op == OP_PACK && is_f16 && instr.space != PACK_H16;
  assign put = is_put ? 4'd1 << instr.imm16[1:0] : 4'b0111;
  assign channels = {is_put ? b : c, b, is_put ? b : a};

  for (genvar n = 0; n < 3; n++) begin : g_channel
    f16_to_byte convert (
        .clk,
        .x(channels[n][15:0]),
        .result(half_bytes[n])
    );
    logic negative, high_large, low_large;
    logic [7:0] low;
    always_ff @(posedge clk) begin
      negative <= is_signed && channels[n][31];
      high_large <= channels[n][31:20] != '0;
      low_large <= channels[n][19:8] != '0;
      low <= channels[n][7:0];
      bytes[n] <= negative ? '0 : low | {8{high_large || low_large}};
    end
  end

  always_comb begin
    packed_word = is_put ? a : {instr.imm16[7:0], 24'd0};
    s3_colored  = s3_simple;
    for (int n = 0; n < 4; n++) begin
      if (s3_color && s3_put[n])
        s3_colored[n*8+:8] = s3_color_f16 ? half_bytes[n%3+32'(n==3)] : bytes[n%3+32'(n==3)];
    end
  end

  always_comb begin
    // The results of `simple` and `late` that `pick` does not name are 0, so that stage 3 can take
    // both together.
    only_a = pick.only_a || pick.by_predicate && preds[0];
    only_b = pick.only_b || pick.by_predicate && !preds[0];
    simple = {32{pick.both}} & a & b | {32{only_a}} & a & ~b | {32{only_b}} & ~a & b;
    if (pick.sum) simple = pick.minus ? a - b : a + b;
    if (pick.other) simple = other;
    case (instr.type_code)
      MEM_U8: unpacked = 32'(part_8);
      MEM_I8: unpacked = 32'(signed'(part_8));
      MEM_U16, MEM_F16: unpacked = 32'(part_16);
      default: unpacked = 32'(signed'(part_16));
    endcase
    late = '0;
    if (pick.left) late = a << b[4:0];  // ISA-023
    if (pick.right) late = is_signed ? 32'(signed'(a) >>> b[4:0]) : a >> b[4:0];
    if (pick.pack) late = instr.space == PACK_H16 ? {b[15:0], a[15:0]} : packed_word;
    if (pick.unpack) late = unpacked;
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
  logic s2_low_equal, s2_half_less, s2_a_nan, s2_b_nan;

  always_ff @(posedge clk) begin
    s2_op <= instr.op;
    s2_form <= cmp_space_e'(instr.space);
    s2_f16 <= is_f16;
    s2_less <= {is_signed ^ a[31], a[30:0]} < {is_signed ^ b[31], b[30:0]};
    s2_equal <= a == b;
    s2_low_equal <= a[15:0] == b[15:0];
    s2_both_zero <= a[14:10] == '0 && b[14:10] == '0;
    s2_a <= is_f16 ? 32'(flush(a[15:0])) : a;
    s2_b <= is_f16 ? 32'(flush(b[15:0])) : b;
    s2_half_less <= order(flush(a[15:0])) < order(flush(b[15:0]));
    s2_a_nan <= is_nan(a[14:0]);
    s2_b_nan <= is_nan(b[14:0]);
    s2_pred <= logic_pred;
  end

  logic [31:0] picked;
  logic pick_a, less, equal, unordered, compared;
  always_comb begin
    pick_a = (s2_op == OP_MIN) == (s2_f16 ? s2_half_less : s2_less);
    if (s2_f16 && s2_a_nan) pick_a = 1'b0;
    if (s2_f16 && s2_b_nan) pick_a = 1'b1;
    picked = pick_a ? s2_a : s2_b;
    if (s2_f16 && s2_a_nan && s2_b_nan) picked = 32'h7E00;
    unordered = s2_f16 && (s2_a_nan || s2_b_nan);
    equal = s2_f16 ? s2_low_equal || s2_both_zero : s2_equal;
    less = s2_f16 ? s2_half_less && !s2_both_zero : s2_less;
    case (s2_form)
      CMP_EQ: compared = equal && !unordered;
      CMP_NE: compared = !equal || unordered;
      CMP_LT: compared = less && !unordered;
      default: compared = (less || equal) && !unordered;
    endcase
  end

  always_ff @(posedge clk) begin
    s2_simple <= simple;
    s2_late <= late;
    s3_simple <= s2_op inside {OP_MIN, OP_MAX} ? picked : s2_simple | s2_late;
    s4_simple <= s3_colored;
    s2_color_f16 <= color_f16;
    s3_color_f16 <= s2_color_f16;
    s2_color <= color;
    s3_color <= s2_color;
    s2_put <= put;
    s3_put <= s2_put;
    s5_simple <= s4_simple;
    s6_simple <= s5_simple;
    s3_pred <= s2_op == OP_CMP ? compared : s2_pred;
    s4_pred <= s3_pred;
    s5_pred <= s4_pred;
    s6_pred <= s5_pred;
    s7_pred <= s6_pred;
  end

  // Multiplication and f16 ------------------------------------------------------------------------

  logic [31:0] product;
  logic [15:0] f16_result, high_f16_result;

  multiply_add multiplier (
      .clk,
      .control(decoded.multiply),
      .a,
      .b,
      .c,
      .result(product)
  );

  f16_fma half_unit (
      .clk,
      .control(decoded.f16),
      .a(a[15:0]),
      .b(b[15:0]),
      .c(c[15:0]),
      .value(instr.op == OP_UNPACK ? {4{part_8}} : a),
      .result(f16_result)
  );

  f16_control_t high_control;
  always_comb begin
    high_control = decoded.f16;
    high_control.from_integer = 1'b0;
  end
  f16_fma high_unit (
      .clk,
      .control(high_control),
      .a(high_a),
      .b(high_b),
      .c(high_c),
      .value('0),
      .result(high_f16_result)
  );

  // Stage 6 ---------------------------------------------------------------------------------------
  //
  // Rounding an f16 takes most of the cycle, so it does not join the other results here.

  logic [31:0] other_result, s7_other;
  logic [15:0] s7_f16, s7_high_f16, s7_high_other;
  logic s7_is_f16;
  always_comb begin
    case (s6_decoded.unit)
      UNIT_MULTIPLY: other_result = product;
      UNIT_SFU: other_result = 32'(looked_up);
      UNIT_SHUFFLE: other_result = shuffled;
      default: other_result = s6_simple;
    endcase
    if (s6_decoded.half) other_result[31:16] = '0;
  end

  always_ff @(posedge clk) begin
    s7_other <= other_result;
    s7_f16 <= f16_result;
    s7_high_f16 <= high_f16_result;
    s7_high_other <= high_looked_up;
    s7_is_f16 <= s6_decoded.unit == UNIT_F16;
  end

  // Stage 7 ---------------------------------------------------------------------------------------

  assign result = s7_is_f16 ? 32'(s7_f16) : s7_other;
  assign high_result = s7_is_f16 ? s7_high_f16 : s7_high_other;
  assign pred_result = s7_pred;
endmodule
