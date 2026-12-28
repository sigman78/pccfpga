// A complete machine for screen-space shaders: one core or more, a display, memory and a serial port to a
// computer. It has everything except what depends on the board (synth/ulx3s_shader.sv).
//
// Several cores run the workgroups of the same launch, each with its own copy of the program and its own
// caches. A workgroup sees what others have written only in the next launch (ARCH-043), and every
// launch starts with empty caches, so these need nothing to agree. rtl/shader/memory_port.sv does the
// atomic additions, because those of all cores count.
//
// Three clocks need no fixed relation: that of the core, that of the SDRAM and that of the pixels.

module shader_unit
  import core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET,
    parameter int unsigned CORE_HZ = 80_000_000,
    parameter int unsigned MEMORY_HZ = 100_000_000,
    parameter int unsigned BAUD = 3_000_000,
    parameter int unsigned CAS_LATENCY = 2,
    parameter int unsigned READ_DELAY = 6,
    parameter int unsigned SCALE = 2,  // display pixels per pixel, in both directions
    parameter int unsigned CORES = 1,  // up to 4
    // 0: no performance counters, 1: all but that of refetched lines, which needs a second memory of tags,
    // 2: all
    parameter int unsigned COUNTERS = 2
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
  localparam int unsigned HOST = 0, PROCESSOR = 1, CORE = 2;  // and the ones after it
  localparam int unsigned USERS = CORE + CORES;

  if (T.mem_bus_width != 32) begin : g_unsupported
    $error("shader_unit: the memory bus must have 32 bits");
  end

  // The cores and what they talk to ---------------------------------------------------------------

  logic core_rst, core_reset;
  logic [USERS-1:0] req_valid, req_ready, req_write, req_atomic, req_launch, resp_valid;
  logic [USERS-1:0][22:0] req_word;
  logic [USERS-1:0][31:0] req_data;
  logic [USERS-1:0][3:0] req_strobe;
  logic [31:0] resp_data;

  logic imem_we, launch_valid, launch_ready, fault_valid;
  logic [63:0] imem_data;
  kernel_t kernel;
  fault_t fault;
  logic [CORES-1:0] ready, turn, claim, core_fault_valid;
  fault_t [CORES-1:0] core_fault;
  events_t [CORES-1:0] events;
  logic advance, running, is_child;
  logic launch_taken;  // a LAUNCH of a kernel
  logic [22:0] launch_word;
  logic [31:0] launch_data;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [11:0] imem_addr;
  logic [USERS-1:0] pending;
  logic [1:0] counted_core;  // whose counters the host reads
  /* verilator lint_on UNUSEDSIGNAL */

  // After a reset in the middle of a launch, the core waits for the answers it no longer wants.
  always_ff @(posedge clk_core)
    core_rst <= rst_core || core_reset || core_rst && pending[USERS-1:CORE] != '0;

  // All start together, and the launch ends with the last one.
  assign launch_ready = ready == '1;

  // Core n may claim a workgroup every 2 * CORES cycles, so all have heard of it before the next turn.
  if (CORES == 1) begin : g_single
    assign turn = 1'b1;
    assign advance = claim;
  end else begin : g_turns
    logic [2*CORES-1:0] turns;
    always_ff @(posedge clk_core) begin
      turns   <= core_rst ? (2 * CORES)'(1) : {turns[2*CORES-2:0], turns[2*CORES-1]};
      advance <= claim != '0;
    end
    for (genvar n = 0; n < CORES; n++) begin : g_turn
      assign turn[n] = turns[2*n];
    end
  end

  always_comb begin
    fault_valid = core_fault_valid != '0;
    fault = core_fault[0];
    for (int n = CORES - 1; n >= 0; n--) if (core_fault_valid[n]) fault = core_fault[n];
    running = 1'b0;
    for (int n = 0; n < CORES; n++) running |= events[n].running;
  end

  logic [5:0] reg_index;
  logic [CORES-1:0][31:0] counts;
  for (genvar n = 0; n < CORES; n++) begin : g_core
    logic valid;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [31:0] address;  // memory repeats after 32 MB
    logic mem_resp_ready;
    logic [1:0] commit_valid;
    commit_t [1:0] commit;
    /* verilator lint_on UNUSEDSIGNAL */
    assign req_valid[CORE+n] = valid && !core_rst;
    assign req_word[CORE+n] = address[24:2];

    gpu_core #(
        .T(T),
        .SHARED(CORES > 1)
    ) core (
        .clk(clk_core),
        .rst(core_rst),
        .imem_addr($clog2(T.imem_depth)'(imem_addr)),
        .launch_valid(launch_valid && launch_ready),
        .launch_ready(ready[n]),
        .turn(turn[n]),
        .claim(claim[n]),
        .mem_req_valid(valid),
        .mem_req_ready(req_ready[CORE+n]),
        .mem_req_write(req_write[CORE+n]),
        .mem_req_atomic(req_atomic[CORE+n]),
        .mem_req_launch(req_launch[CORE+n]),
        .mem_req_addr(address),
        .mem_req_data(req_data[CORE+n]),
        .mem_req_strobe(req_strobe[CORE+n]),
        .mem_resp_valid(resp_valid[CORE+n] && !core_rst),
        .mem_resp_data(resp_data),
        .fault_valid(core_fault_valid[n]),
        .fault(core_fault[n]),
        .events(events[n]),
        .*
    );

    // A core that has no more work counts on until the others are done, as `empty`.
    events_t counted;
    always_comb begin
      counted = events[n];
      counted.running = running;
      // Synthesis removes all that belongs to what is not counted.
      if (COUNTERS < 2) counted.refetched = 1'b0;
      if (COUNTERS == 0) counted = '0;
    end
    perf_counters counters (
        .clk(clk_core),
        .rst(rst_core),
        .events(counted),
        .reg_data(counts[n]),
        .*
    );
  end

  logic reg_we, table_we;
  logic [8:0] table_addr;
  logic [31:0] reg_data, setting;
  assign reg_data = setting | (COUNTERS != 0 ? counts[$clog2(CORES+1)'(counted_core)] : '0);  // the one that does not have this register gives 0
  assign req_strobe[HOST] = '1;
  assign req_atomic[PROCESSOR:HOST] = '0;
  assign req_launch[PROCESSOR:HOST] = '0;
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

  logic memory_ready, init_done, frame_end, frame_end_core, late, late_core, was_late, show, show_memory;
  logic [22:0] show_word;
  logic [6:0] buttons_core;
  assign req_write[PROCESSOR] = 1'b1;
  assign req_strobe[PROCESSOR] = '1;
  command_processor #(
      .CLK_HZ(CORE_HZ),
      .WIDTH(640 / SCALE),
      .HEIGHT(480 / SCALE),
      .CORES(CORES),
      .REFETCHED(COUNTERS >= 2)
  ) processor (
      .clk(clk_core),
      .rst(rst_core),
      .reg_in(req_data[HOST]),
      .reg_data(setting),
      .buttons(buttons_core),
      .mem_valid(req_valid[PROCESSOR]),
      .mem_ready(req_ready[PROCESSOR]),
      .mem_word(req_word[PROCESSOR]),
      .mem_data(req_data[PROCESSOR]),
      .launch_ready(launch_ready && !core_rst),
      .launch_taken(launch_taken && !core_rst),
      .frame_end(frame_end_core),
      .late(late_core),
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
  memory_port #(
      .USERS(USERS),
      .CORES(CORE)
  ) shared (
      .clk(clk_core),
      .rst(rst_core),
      .*
  );

  // The answers of the memory come from a block RAM at the pins of the SDRAM. With several cores, the
  // way from there gets a register in both directions.
  logic back_valid, back_ready;
  logic [31:0] back_data;
  if (CORES == 1) begin : g_near
    assign in_valid = back_valid;
    assign in_data = back_data;
    assign back_ready = in_ready;
  end else begin : g_far
    pipe_reg #(
        .WIDTH(32),
        .REGISTER_READY(1'b1)
    ) answer (
        .clk(clk_core),
        .rst(rst_core),
        .in_data(back_data),
        .in_valid(back_valid),
        .in_ready(back_ready),
        .out_data(in_data),
        .out_valid(in_valid),
        .out_ready(in_ready)
    );
  end

  logic display_valid, display_ready, display_resp_valid;
  logic [23:0] display_half;
  logic [15:0] display_resp_data;
  sdram_port #(
      .CLK_HZ(MEMORY_HZ),
      .CAS_LATENCY(CAS_LATENCY),
      .READ_DELAY(READ_DELAY),
      // At 100 MHz, a line may take 6,400 cycles, or 3,200 with SCALE = 1. These are 10 pieces in
      // about 4,700 cycles, or 20 in 2,500. A slower pace finds more gaps between the requests of the cores.
      .EVERY(SCALE == 1 ? 128 : 512)
  ) memory (
      .req_valid(out_valid),
      .req_ready(out_ready),
      .req_write(out_write),
      .req_word(out_word),
      .req_data(out_data),
      .req_strobe(out_strobe),
      .resp_valid(back_valid),
      .resp_ready(back_ready),
      .resp_data(back_data),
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
    fault_valid, core_rst, was_late, show, pending[USERS-1:CORE] != '0, !launch_ready, memory_ready, 1'b1
  };
endmodule
