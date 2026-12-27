// The shader unit with a model of its SDRAM (tb/shader_bench.py). Like synth/sdram_pads.sv, it puts
// two registers in front of the pins and one behind them. The pins themselves have no delay here, so
// the read delay is 5 instead of 6.

`timescale 1ns / 1ps

module shader_tb;
  import target_pkg::*;
  parameter int unsigned LANES = 4;
  parameter int unsigned SCALE = 2;
  parameter int unsigned CORES = 1;
  parameter int unsigned CORE_HZ = 80_000_000;
  parameter int unsigned MEMORY_HZ = 100_000_000;
  parameter int unsigned CAS_LATENCY = 2;

  function automatic target_t build();
    target_t t = ECP5_85F;
    t.phys_lanes = LANES;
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
  /* verilator public_off */
  logic clk_core = 0, clk_memory = 0, clk_pixel = 0;
  always #(500_000_000.0 / CORE_HZ) clk_core = !clk_core;
  always #(500_000_000.0 / MEMORY_HZ) clk_memory = !clk_memory;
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
      .MEMORY_HZ(MEMORY_HZ),
      .SCALE(SCALE),
      .CORES(CORES),
      .CAS_LATENCY(CAS_LATENCY),
      .READ_DELAY(CAS_LATENCY + 3)
  ) unit (
      .rst_core(rst),
      .rst_memory(rst),
      .rst_pixel(rst),
      .*
  );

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
  for (genvar n = 0; n < CORES; n++) begin : g_program
    always @(posedge fill_program)
      $readmemh("program.hex", unit.g_core[n].core.imem, 0, count - 1);
  end

  // With +show=ADDRESS, the display reads an image there from the start, and not only when one is finished.
  logic [31:0] shown;
  initial
    if ($value$plusargs("show=%d", shown)) begin
      force unit.processor.show = 1'b1;
      force unit.processor.show_word = shown[24:2];
    end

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
