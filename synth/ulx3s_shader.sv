// The shader unit on the ULX3S: clocks, resets and pins around rtl/shader/shader_unit.sv.
//
// The button FIRE1 resets everything. The others are a uniform of the shaders.

module ulx3s_shader
  import target_pkg::*;
#(
    parameter target_t TARGET = DEFAULT_TARGET,
    parameter int unsigned PHYS_LANES = 0,  // instead of that of the target, if it is not 0
    parameter int unsigned SCALE = 2,
    parameter int unsigned CORES = 2,
    parameter int unsigned COUNTERS = 1,  // 2: also refetched lines
    parameter int unsigned CORE_HZ = 80_000_000,
    // Clock of the SDRAM: 500 MHz / MEMORY_DIV. The phase is that of the clock at its pin, and the delay is
    // counted from a command to its data. Both have to be measured on the board for each clock. The delay is
    // that of synth/sdram_pads.sv, 4 clocks more than the CAS latency.
    parameter int unsigned MEMORY_DIV = 5,
    parameter int unsigned MEMORY_PHASE = 234,
    parameter int unsigned MEMORY_CAS = 2,
    parameter int unsigned PLL_REFERENCE = 1,
    parameter int unsigned PLL_FEEDBACK = 4,
    parameter int unsigned PLL_SECOND = 8,
    parameter int unsigned PLL_OUTPUT = 10
) (
    input logic clk_25mhz,
    input logic [6:0] btn,  // btn[0] is low when pressed
    output logic [7:0] led,
    output logic [3:0] gpdi_dp,
    input logic ftdi_txd,  // named by the other side: from the computer
    output logic ftdi_rxd,
    output logic sdram_clk,
    output logic sdram_cke,
    output logic sdram_csn,
    output logic sdram_rasn,
    output logic sdram_casn,
    output logic sdram_wen,
    output logic [1:0] sdram_ba,
    output logic [12:0] sdram_a,
    output logic [1:0] sdram_dqm,
    inout wire [15:0] sdram_d,
    output logic wifi_gpio0
);
  function automatic target_t build(target_t t, int unsigned lanes);
    if (lanes != 0) begin
      t.phys_lanes = lanes;
    end
    return t;
  endfunction

  assign wifi_gpio0 = 1'b1;  // or the ESP32 takes the board over

  logic clk_core, clk_memory, clk_shift, clk_pixel, clk_sdram, locked, core_locked;
  pll_sys #(
      .SYS_DIV(MEMORY_DIV),
      .SDRAM_PHASE_DEG(MEMORY_PHASE)
  ) memory_pll (
      .clk_25mhz,
      .clk_sys(clk_memory),
      .clk_shift,
      .clk_pix(clk_pixel),
      .clk_sdram,
      .locked
  );
  pll_core #(
      .REFERENCE(PLL_REFERENCE),
      .FEEDBACK(PLL_FEEDBACK),
      .SECOND(PLL_SECOND),
      .OUTPUT(PLL_OUTPUT)
  ) core_pll (
      .clk_25mhz,
      .clk(clk_core),
      .locked(core_locked)
  );

  logic arst, rst_core, rst_memory, rst_shift, rst_pixel;
  assign arst = !locked || !core_locked || btn[1];
  reset_sync core_reset (
      .clk(clk_core),
      .arst,
      .rst(rst_core)
  );
  reset_sync memory_reset (
      .clk(clk_memory),
      .arst,
      .rst(rst_memory)
  );
  reset_sync shift_reset (
      .clk(clk_shift),
      .arst,
      .rst(rst_shift)
  );
  reset_sync pixel_reset (
      .clk(clk_pixel),
      .arst,
      .rst(rst_pixel)
  );

  logic [7:0] red, green, blue;
  logic de, hsync, vsync, csn, rasn, casn, wen, dq_oe;
  logic [1:0] ba, dqm;
  logic [12:0] a;
  logic [15:0] dq_out, dq_in;

  shader_unit #(
      .T(build(TARGET, PHYS_LANES)),
      .CORE_HZ(CORE_HZ),
      .MEMORY_HZ(500_000_000 / MEMORY_DIV),
      .CAS_LATENCY(MEMORY_CAS),
      .READ_DELAY(MEMORY_CAS + 4),
      .SCALE(SCALE),
      .CORES(CORES),
      .COUNTERS(COUNTERS)
  ) unit (
      .rxd(ftdi_txd),
      .txd(ftdi_rxd),
      .buttons({btn[6:2], 1'b0, !btn[0]}),
      .status(led),
      .sdram_csn(csn),
      .sdram_rasn(rasn),
      .sdram_casn(casn),
      .sdram_wen(wen),
      .sdram_ba(ba),
      .sdram_a(a),
      .sdram_dqm(dqm),
      .sdram_dq_out(dq_out),
      .sdram_dq_oe(dq_oe),
      .sdram_dq_in(dq_in),
      .*
  );

  sdram_pads pads (
      .clk(clk_memory),
      .*
  );

  // Both sync pulses of this video mode are low.
  logic [3:0][1:0] ddr;
  dvi_out encoder (
      .clk_pix(clk_pixel),
      .rst_pix(rst_pixel),
      .clk_shift,
      .rst_shift,
      .r(red),
      .g(green),
      .b(blue),
      .de,
      .hsync(!hsync),
      .vsync(!vsync),
      .ddr
  );
  gpdi_out video (
      .clk_shift,
      .ddr,
      .gpdi_dp
  );
endmodule
