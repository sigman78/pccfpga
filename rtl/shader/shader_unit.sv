// A complete machine for screen-space shaders: the core, a display, memory and a serial port to a
// computer. It has everything except what depends on the board (synth/ulx3s_shader.sv).
//
// Three clocks need no fixed relation: that of the core, that of the SDRAM and that of the pixels.

module shader_unit
  import core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET,
    parameter int unsigned CORE_HZ = 75_000_000,
    parameter int unsigned MEMORY_HZ = 100_000_000,
    parameter int unsigned BAUD = 3_000_000,
    parameter int unsigned READ_DELAY = 6,
    parameter int unsigned SCALE = 2,  // display pixels per pixel, in both directions
    parameter int unsigned COUNTERS = 1  // 0: without performance counters, for a faster clock
) (
    input logic clk_core,
    input logic rst_core,
    input logic clk_memory,
    input logic rst_memory,
    input logic clk_pixel,
    input logic rst_pixel,
    input logic rxd,
    output logic txd,
    input logic [6:0] buttons,  // not synchronous
    output logic [7:0] status,  // for the LEDs
    output logic [7:0] red,
    output logic [7:0] green,
    output logic [7:0] blue,
    output logic de,
    output logic hsync,
    output logic vsync,
    output logic sdram_csn,
    output logic sdram_rasn,
    output logic sdram_casn,
    output logic sdram_wen,
    output logic [1:0] sdram_ba,
    output logic [12:0] sdram_a,
    output logic [1:0] sdram_dqm,
    output logic [15:0] sdram_dq_out,
    output logic sdram_dq_oe,
    input logic [15:0] sdram_dq_in
);
  localparam int unsigned HOST = 0, SEQUENCER = 1, CORE = 2;

  if (T.mem_bus_width != 32) begin : g_unsupported
    $error("shader_unit: the memory bus must have 32 bits");
  end

  // The core and what it talks to -----------------------------------------------------------------

  logic core_rst, core_reset;
  logic [2:0] req_valid, req_ready, req_write, resp_valid, pending;
  logic [2:0][22:0] req_word;
  logic [2:0][31:0] req_data;
  logic [2:0][3:0] req_strobe;
  logic [31:0] resp_data;

  logic imem_we, launch_valid, launch_ready, fault_valid, core_req_valid;
  logic [63:0] imem_data;
  kernel_t kernel;
  fault_t fault;
  events_t events;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [11:0] imem_addr;
  logic [31:0] core_addr;  // memory repeats after 32 MB
  logic mem_resp_ready;
  logic [1:0] commit_valid;
  commit_t [1:0] commit;
  /* verilator lint_on UNUSEDSIGNAL */

  // After a reset in the middle of a launch, the core waits for the answers it no longer wants.
  always_ff @(posedge clk_core) core_rst <= rst_core || core_reset || core_rst && pending[CORE];
  assign req_valid[CORE] = core_req_valid && !core_rst;
  assign req_word[CORE] = core_addr[24:2];

  gpu_core #(
      .T(T)
  ) core (
      .clk(clk_core),
      .rst(core_rst),
      .imem_addr($clog2(T.imem_depth)'(imem_addr)),
      .mem_req_valid(core_req_valid),
      .mem_req_ready(req_ready[CORE]),
      .mem_req_write(req_write[CORE]),
      .mem_req_addr(core_addr),
      .mem_req_data(req_data[CORE]),
      .mem_req_strobe(req_strobe[CORE]),
      .mem_resp_valid(resp_valid[CORE] && !core_rst),
      .mem_resp_data(resp_data),
      .*
  );

  logic reg_we;
  logic [5:0] reg_index;
  logic [31:0] reg_data, setting, count;
  assign reg_data = setting | (COUNTERS != 0 ? count : '0);  // the one that does not have this register gives 0
  assign req_strobe[HOST] = '1;
  host_port #(
      .CLK_HZ(CORE_HZ),
      .BAUD(BAUD)
  ) host (
      .clk(clk_core),
      .rst(rst_core),
      .mem_valid(req_valid[HOST]),
      .mem_ready(req_ready[HOST]),
      .mem_write(req_write[HOST]),
      .mem_word(req_word[HOST]),
      .data(req_data[HOST]),
      .mem_resp_valid(resp_valid[HOST]),
      .mem_resp_data(resp_data),
      .*
  );

  logic memory_ready, init_done, frame_end, frame_end_core, late, late_core, show, show_memory;
  logic [22:0] show_word;
  logic [6:0] buttons_core;
  assign req_write[SEQUENCER] = 1'b1;
  assign req_strobe[SEQUENCER] = '1;
  frame_sequencer #(
      .CLK_HZ(CORE_HZ),
      .WIDTH(640 / SCALE),
      .HEIGHT(480 / SCALE)
  ) sequencer (
      .clk(clk_core),
      .rst(rst_core),
      .reg_in(req_data[HOST]),
      .reg_data(setting),
      .buttons(buttons_core),
      .mem_valid(req_valid[SEQUENCER]),
      .mem_ready(req_ready[SEQUENCER]),
      .mem_word(req_word[SEQUENCER]),
      .mem_data(req_data[SEQUENCER]),
      .launch_ready(launch_ready && !core_rst),
      .frame_end(frame_end_core),
      .late(late_core),
      .*
  );

  perf_counters counters (
      .clk(clk_core),
      .rst(rst_core),
      .events(COUNTERS != 0 ? events : '0),  // synthesis then removes all that belongs to them
      .reg_data(count),
      .*
  );

  // Between the clocks ----------------------------------------------------------------------------

  sync_ff #(
      .WIDTH(8)
  ) to_core (
      .clk(clk_core),
      .d({init_done, buttons}),
      .q({memory_ready, buttons_core})
  );
  sync_ff to_memory (
      .clk(clk_memory),
      .d(show),
      .q(show_memory)
  );
  /* verilator lint_off PINCONNECTEMPTY */
  cdc_event #(
      .WIDTH(1)
  ) frame_event (
      .src_clk(clk_pixel),
      .src_send(frame_end),
      .src_data(1'b0),
      .dst_clk(clk_core),
      .dst_valid(frame_end_core),
      .dst_data()
  );
  cdc_event #(
      .WIDTH(1)
  ) late_event (
      .src_clk(clk_memory),
      .src_send(late),
      .src_data(1'b0),
      .dst_clk(clk_core),
      .dst_valid(late_core),
      .dst_data()
  );
  /* verilator lint_on PINCONNECTEMPTY */

  // Memory and display ----------------------------------------------------------------------------

  logic out_valid, out_ready, out_write, in_valid, in_ready;
  logic [22:0] out_word;
  logic [31:0] out_data, in_data;
  logic [3:0] out_strobe;
  memory_port shared (
      .clk(clk_core),
      .rst(rst_core),
      .*
  );

  logic display_valid, display_ready, display_resp_valid;
  logic [23:0] display_half;
  logic [15:0] display_resp_data;
  sdram_port #(
      .CLK_HZ(MEMORY_HZ),
      .READ_DELAY(READ_DELAY)
  ) memory (
      .req_valid(out_valid),
      .req_ready(out_ready),
      .req_write(out_write),
      .req_word(out_word),
      .req_data(out_data),
      .req_strobe(out_strobe),
      .resp_valid(in_valid),
      .resp_ready(in_ready),
      .resp_data(in_data),
      .clk(clk_memory),
      .rst(rst_memory),
      .*
  );

  // `show_word` changes at the end of an image and is read before the next one, 1 ms later.
  scanout #(
      .SCALE(SCALE)
  ) display (
      .clk(clk_memory),
      .rst(rst_memory),
      .show(show_memory),
      .base(show_word),
      .req_valid(display_valid),
      .req_ready(display_ready),
      .req_half(display_half),
      .resp_valid(display_resp_valid),
      .resp_data(display_resp_data),
      .*
  );

  assign status = {
    fault_valid, core_rst, late_core, show, pending[CORE], !launch_ready, memory_ready, 1'b1
  };
endmodule
