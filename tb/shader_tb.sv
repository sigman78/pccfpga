// The shader unit with a model of its SDRAM (tb/shader_bench.py). Like synth/sdram_pads.sv, it puts
// two registers in front of the pins and one behind them. The pins themselves have no delay here, so
// the read delay is 5 instead of 6.

`timescale 1ns / 1ps

module shader_tb;
  import target_pkg::*;
  parameter int unsigned LANES = 4;
  parameter int unsigned SCALE = 2;
  parameter int unsigned CORE_HZ = 80_000_000;

  function automatic target_t build();
    target_t t = ECP5_85F;
    t.phys_lanes = LANES;
    t.fma_units  = LANES;
    return t;
  endfunction

  /* verilator lint_off PROCASSINIT */
  /* verilator lint_off UNUSEDSIGNAL */
  /* verilator public_flat_rw_on */
  logic rst = 1, rxd = 1;
  logic [6:0] buttons = '0;
  logic txd, vsync;
  int unsigned model_errors;
  // The bench sets `save` to copy memory to a file, one 16-bit half per line.
  logic save = 0;
  // It sets these to fill memory from such a file, and the program from a .hex file.
  logic fill = 0, fill_program = 0;
  int unsigned from = 0, count = 0;  // halves of words
  int unsigned images = 0;  // that were shown completely
  int unsigned lates = 0;
  // Where the cycles of the last launch went. Each cycle counts once, in the first line that fits.
  int unsigned spent_scalar = 0;  // a beat of a scalar instruction was read
  int unsigned spent_vector = 0;
  int unsigned spent_extra = 0;  // the third operand was read in advance
  int unsigned spent_hold = 0;  // results of the memory pipeline needed a gap
  int unsigned spent_memory = 0;  // a warp was ready, but too many accesses were on their way
  int unsigned spent_warps = 0;  // fewer than half of the warps were there
  int unsigned spent_waiting = 0;  // every warp waited for its own results, or for a fetch
  /* verilator public_off */
  logic clk_core = 0, clk_memory = 0, clk_pixel = 0;
  always #(500_000_000.0 / CORE_HZ) clk_core = !clk_core;
  always #5 clk_memory = !clk_memory;
  always #20 clk_pixel = !clk_pixel;

  logic [7:0] status, red, green, blue;
  logic de, hsync;
  logic sdram_csn, sdram_rasn, sdram_casn, sdram_wen, sdram_dq_oe;
  logic [1:0] sdram_ba, sdram_dqm;
  logic [12:0] sdram_a;
  logic [15:0] sdram_dq_out, sdram_dq_in, dq_pin;
  logic chip_drives;

  shader_unit #(
      .T(build()),
      .CORE_HZ(CORE_HZ),
      .SCALE(SCALE),
      .READ_DELAY(5)
  ) unit (
      .rst_core(rst),
      .rst_memory(rst),
      .rst_pixel(rst),
      .*
  );

  always_ff @(posedge clk_core)
    if (unit.launch_valid) begin
      {spent_scalar, spent_vector, spent_extra, spent_hold} <= '0;
      {spent_memory, spent_warps, spent_waiting} <= '0;
    end else if (!unit.launch_ready) begin
      if (unit.core.beat_valid && unit.core.beat.extra) spent_extra <= spent_extra + 1;
      else if (unit.core.beat_valid && unit.core.beat.decoded.scalar)
        spent_scalar <= spent_scalar + 1;
      else if (unit.core.beat_valid) spent_vector <= spent_vector + 1;
      else if (unit.core.hold) spent_hold <= spent_hold + 1;
      else if (unit.core.memory_busy && unit.core.scores.free != '0)
        spent_memory <= spent_memory + 1;
      else if ($countones(unit.core.resident) < 4) spent_warps <= spent_warps + 1;
      else spent_waiting <= spent_waiting + 1;
    end

  typedef struct packed {
    logic [3:0] command;
    logic [1:0] ba;
    logic [12:0] a;
    logic [1:0] dqm;
    logic [15:0] dq;
  } pins_t;
  pins_t inner = '{command: 4'b0111, default: '0}, outer = '{command: 4'b0111, default: '0};
  logic oe_inner, oe_outer;
  always_ff @(posedge clk_memory) begin
    inner <= '{
        {sdram_csn, sdram_rasn, sdram_casn, sdram_wen},
        sdram_ba,
        sdram_a,
        sdram_dqm,
        sdram_dq_out
    };
    outer <= inner;
    oe_inner <= sdram_dq_oe;
    oe_outer <= sdram_dq_oe || oe_inner;
    sdram_dq_in <= dq_pin;
  end

  sdram_model #(
      .REF_WINDOW(32),
      .T_REF_NS(250_000.0)
  ) sdram (
      .clk(~clk_memory),
      .power_off(rst),
      .cke(1'b1),
      .csn(outer.command[3]),
      .rasn(outer.command[2]),
      .casn(outer.command[1]),
      .wen(outer.command[0]),
      .ba(outer.ba),
      .a(outer.a),
      .dqm(outer.dqm),
      .dq_i(outer.dq),
      .dq_i_oe(oe_outer),
      .dq_o(dq_pin),
      .dq_o_oe(chip_drives),
      .errors(model_errors)
  );

  always @(posedge save) $writememh("save.hex", sdram.mem, from, from + count - 1);
  always @(posedge fill) $readmemh("fill.hex", sdram.mem, from, from + count - 1);
  always @(posedge fill_program) $readmemh("program.hex", unit.core.imem, 0, count - 1);

  // With +show, the display reads buffer 0 from the start, and not only when an image is finished.
  initial if ($test$plusargs("show")) force unit.sequencer.show = 1'b1;

  // Counted with this clock: the pixel clock is slower, and sees such a short pulse only at some
  // phases.
  always_ff @(posedge clk_core) if (unit.late_core) lates <= lates + 1;

  // What the display gets: the top left of every group of SCALE x SCALE pixels
  logic [23:0] seen[640*480];
  int unsigned at = 0;
  logic vsync_before = 0;
  always @(posedge clk_pixel) begin
    vsync_before <= vsync;
    if (de && at < 640 * 480) begin
      seen[at] <= {blue, green, red};
      at <= at + 1;
    end
    if (vsync && !vsync_before) begin
      if (at == 640 * 480 && unit.show) begin
        $writememh("display.hex", seen);
        images <= images + 1;
      end
      at <= 0;
    end
  end
endmodule
