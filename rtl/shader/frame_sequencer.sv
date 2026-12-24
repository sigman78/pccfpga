// Launches a kernel for every image, and shows the images in turn.
//
// An image takes these steps: write the 4 uniforms that change (address of the framebuffer, number of
// the image, time, buttons) to the start of the CONST block, launch the kernel, and wait until it is
// done. The display takes the image over when it has shown the last line of the one before.
//
// There are three framebuffers, used in turn: one is shown, one may wait for the display, and one is
// drawn. So the core only waits for the display if it draws faster than that shows.
//
// A plain launch does none of this. It runs any kernel once, for general computation.

module frame_sequencer
  import core_pkg::*;
#(
    parameter int unsigned CLK_HZ = 75_000_000,
    parameter int unsigned WIDTH = 320,
    parameter int unsigned HEIGHT = 240,
    parameter int unsigned CORES = 1,
    parameter bit REFETCHED = 1'b0  // the cores count refetched lines
) (
    input logic clk,
    input logic rst,
    input logic reg_we,
    input logic [5:0] reg_index,
    input logic [31:0] reg_in,
    output logic [31:0] reg_data,  // one cycle after `reg_index`
    input logic [6:0] buttons,
    input logic memory_ready,
    // Uniforms to memory
    output logic mem_valid,
    input logic mem_ready,
    output logic [22:0] mem_word,
    output logic [31:0] mem_data,
    // The core
    output logic core_reset,
    output logic launch_valid,
    input logic launch_ready,
    output kernel_t kernel,
    output logic [1:0] counted_core,  // whose performance counters the host reads
    input logic fault_valid,
    input fault_t fault,
    // The display
    input logic frame_end,
    input logic late,
    output logic show,
    output logic [22:0] show_word
);
  // Registers. shader/unit.py has the same list. Those behind the last one are in perf_counters.sv.
  typedef enum logic [5:0] {
    R_CONTROL,
    R_STATUS,
    R_ENTRY_PC,
    R_GRID_X,
    R_GRID_Y,
    R_BLOCK_X,
    R_BLOCK_Y,
    R_VGPRS,
    R_LDS_BYTES,
    R_CONST_BASE,
    R_CONST_SIZE,
    R_BUFFER_0,
    R_BUFFER_1,
    R_BUFFER_2,
    R_FRAME,
    R_TIME,
    R_TIME_STEP,
    R_CYCLES,
    R_REFRESHES,
    R_FAULT_PC,
    R_FAULT_X,
    R_FAULT_Y,
    R_CLOCK_HZ,
    R_SCREEN,
    R_FINISHED,
    // Write: whose counters to read. Read: how many cores there are, and in bit 8 whether they count
    // refetched lines
    R_CORE = 6'd63
  } reg_e;

  typedef enum logic [1:0] {
    IDLE,
    UNIFORMS,
    LAUNCH,
    RUNNING
  } state_e;

  state_e state;
  logic run, want_launch, want_image, is_image;
  logic [2:0][31:0] buffers;
  logic [1:0] drawing, shown, waiting, finished_buffer, written;
  logic is_waiting, was_late;
  logic [31:0] frame, now, now_step, cycles, last_cycles, refreshes;
  logic finished;

  function automatic logic [1:0] after(logic [1:0] buffer);
    return buffer == 2'd2 ? 2'd0 : buffer + 2'd1;
  endfunction

  // An image is only finished when none waits for the display. So `drawing` is never the buffer that
  // is shown: the one before it waits or is shown, and the one after it is free.
  assign finished = state == RUNNING && launch_ready && !(is_image && is_waiting);
  assign launch_valid = state == LAUNCH;
  assign mem_valid = state == UNIFORMS;
  assign mem_word = kernel.const_base[24:2] + 23'(written);
  assign show_word = buffers[shown][24:2];

  always_comb
    case (written)
      2'd0: mem_data = buffers[drawing];
      2'd1: mem_data = frame;
      2'd2: mem_data = now;
      default: mem_data = 32'(buttons);
    endcase

  always_ff @(posedge clk) begin
    case (state)
      IDLE: begin
        written  <= '0;
        cycles   <= '0;
        is_image <= !want_launch;
        if (want_launch && memory_ready) begin
          want_launch <= 1'b0;
          state <= LAUNCH;
        end else if ((want_image || run) && !want_launch && memory_ready) begin
          want_image <= 1'b0;
          state <= UNIFORMS;
        end
      end
      UNIFORMS:
      if (mem_ready) begin
        written <= written + 1;
        if (written == 2'd3) state <= LAUNCH;
      end
      LAUNCH: if (launch_ready) state <= RUNNING;
      default: begin
        if (!launch_ready) cycles <= cycles + 1;
        if (finished) begin
          last_cycles <= cycles;
          state <= IDLE;
        end
      end
    endcase

    if (frame_end) begin
      refreshes <= refreshes + 1;
      if (run) now <= now + now_step;
      if (is_waiting) begin
        shown <= waiting;
        show <= 1'b1;
        is_waiting <= 1'b0;
      end
    end
    if (finished && is_image) begin
      is_waiting <= 1'b1;
      waiting <= drawing;
      finished_buffer <= drawing;
      drawing <= after(drawing);
      frame <= frame + 1;
    end
    if (late) was_late <= 1'b1;

    if (reg_we)
      case (reg_index)
        R_CONTROL: begin
          want_launch <= reg_in[0];
          want_image <= reg_in[1];
          run <= reg_in[2];
          core_reset <= reg_in[3];
          was_late <= 1'b0;
          if (reg_in[3]) state <= IDLE;
        end
        R_ENTRY_PC: kernel.entry_pc <= reg_in;
        R_GRID_X: kernel.grid_x <= reg_in;
        R_GRID_Y: kernel.grid_y <= reg_in;
        R_BLOCK_X: kernel.block_x <= reg_in;
        R_BLOCK_Y: kernel.block_y <= reg_in;
        R_VGPRS: kernel.vgpr_count <= reg_in;
        R_LDS_BYTES: kernel.lds_bytes <= reg_in;
        R_CONST_BASE: kernel.const_base <= reg_in;
        R_CONST_SIZE: kernel.const_size <= reg_in;
        R_BUFFER_0: buffers[0] <= reg_in;
        R_BUFFER_1: buffers[1] <= reg_in;
        R_BUFFER_2: buffers[2] <= reg_in;
        R_FRAME: frame <= reg_in;
        R_TIME: now <= reg_in;
        R_TIME_STEP: now_step <= reg_in;
        R_CORE: counted_core <= reg_in[1:0];
        default: ;
      endcase

    case (reg_index)
      R_CONTROL: reg_data <= {28'd0, core_reset, run, want_image, want_launch};
      R_STATUS:
      reg_data <= {
        18'd0, fault.warp_id, fault.cause, 4'd0, memory_ready, was_late, fault_valid, state != IDLE
      };
      R_FRAME: reg_data <= frame;
      R_TIME: reg_data <= now;
      R_CYCLES: reg_data <= last_cycles;
      R_REFRESHES: reg_data <= refreshes;
      R_FAULT_PC: reg_data <= fault.pc;
      R_FAULT_X: reg_data <= fault.bid_x;
      R_FAULT_Y: reg_data <= fault.bid_y;
      R_CLOCK_HZ: reg_data <= CLK_HZ;
      R_SCREEN: reg_data <= {16'(HEIGHT), 16'(WIDTH)};
      R_FINISHED: reg_data <= 32'(finished_buffer);
      R_CORE: reg_data <= CORES | 32'(REFETCHED) << 8;
      default: reg_data <= '0;
    endcase

    if (rst) begin
      state <= IDLE;
      {run, want_launch, want_image, core_reset, show, is_waiting, was_late} <= '0;
      {drawing, shown, finished_buffer} <= '0;
      {frame, now, refreshes, last_cycles} <= '0;
      counted_core <= '0;
      now_step <= 32'd1101;  // 1/65536 s in the 16.8 ms of an image
    end
  end
endmodule
