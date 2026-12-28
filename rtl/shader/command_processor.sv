// Decides what runs next, and is the only one that starts the cores (ARCH-053, DEC-135).
//
// It takes, in this order:
// - What the running kernel has launched (ISA-077). It belongs to whatever has started that kernel, which is
//   only done when none of these are left (ARCH-054).
// - Entries of the host: a launch of a kernel in the table, or an image for the display. The host puts them
//   into the memory below, and then says how many there are (SUBMITTED). They run one after the other.
// - A plain launch: kernel 0 of the table, once.
// - Images of a shader: kernel 0 again. An image takes these steps: write the 4 uniforms that change
//   (address of the framebuffer, number of the image, time, buttons) to the start of the CONST block, launch
//   the kernel, wait until it is done, and hand the image to the display.
//
// The display takes an image over when it has shown the last line of the one before. One image may wait for
// that. An entry with a second one waits, and all entries behind it. There are three framebuffers, used in
// turn: one is shown, one may wait for the display, and one is drawn. So the cores only wait for the display
// if they draw faster than that shows. For images of the host, it has to use three in the same way.
//
// The memory has 512 words, and shader/unit.py knows them too:
//   0-255    32 kernels of 8 words: entry_pc, block_x, block_y, vgpr_count, lds_bytes, const_size, and the
//            grid and const_base of a launch that is not an entry
//   256-383  32 entries of the host, of 4 words: kernel and grid (as in LAUNCH, ISA-077), const_base or the
//            address of the image, KIND_LAUNCH or KIND_SHOW, and one that is free
//   384-511  32 launches of kernels, the same with only the first two words
//
// A LAUNCH that names no kernel of the table (KERNELS says how many there are), or finds no room, is a fault:
// nothing starts any more until a reset. While STOP is set in CONTROL, all that waits or arrives is dropped,
// so only the running launch goes on to its end. A launch whose words are being read counts as running. An image
// that has lost a launch in this way does not go to the display (DEC-141).

module command_processor
  import core_pkg::*;
#(
    parameter int unsigned CLK_HZ = 80_000_000,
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
    input logic table_we,  // `reg_in` goes to the memory of kernels and entries
    input logic [8:0] table_addr,
    // A LAUNCH of a kernel. The words stay for 2 cycles, and the next one does not come before
    input logic launch_taken,
    input logic [22:0] launch_word,  // const_base / 4
    input logic [31:0] launch_data,  // kernel and grid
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
    output logic is_child,  // a kernel has launched it
    output logic [1:0] counted_core,  // whose performance counters the host reads
    input logic fault_valid,
    input fault_t fault,
    // The display
    input logic frame_end,
    input logic late,
    output logic show,
    output logic was_late,  // the same as in STATUS
    output logic [22:0] show_word
);
  // Registers. shader/unit.py has the same list. Those behind the last one are in perf_counters.sv.
  typedef enum logic [5:0] {
    R_CONTROL,
    R_STATUS,
    R_SUBMITTED,  // entries of the host, as a running count of 16 bits. Writing it starts them
    R_DONE,  // the same for those that have ended
    R_WORKED,  // cycles of all launches together, as a running count
    R_KERNELS,  // write only: how many the table has
    R_BUFFER_0 = 6'd11,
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

  localparam logic [1:0] KIND_SHOW = 2'd2;  // KIND_LAUNCH is 1

  typedef enum logic [2:0] {
    IDLE,
    ENTRY,  // read the entry
    KERNEL,  // read the kernel from the table
    UNIFORMS,
    LAUNCH,
    RUNNING,
    SHOW  // wait until the display can take an image
  } state_e;

  state_e state;
  logic run, stop, want_launch, want_image, is_image, is_entry;
  logic [15:0] submitted, done;
  logic [4:0] number;  // of the kernel
  logic [3:0] step;  // in ENTRY and KERNEL
  logic [31:0] stored;  // the word whose address belongs to `step` - 2
  logic [2:0][31:0] buffers;
  logic [1:0] drawing, finished_buffer, written;
  logic [22:0] waiting;  // address of the image that waits for the display
  logic is_waiting;
  logic [31:0] frame, now, now_step, cycles, last_cycles, worked, refreshes;
  logic finished;

  // Launches of kernels, as running counts. All are written to the next place, but only those that count move
  // it on. If the queue is full, that place has the oldest one, so nothing is written: a grid with a 0 may still
  // come then, and is no fault.
  logic [5:0] queued, begun;
  logic [5:0] kernels;  // in the table
  logic accepted;  // one cycle after `launch_taken`
  logic reads_child;  // the entry of a kernel, whose place must stay the same until all words are there
  logic is_cut;  // STOP has dropped a launch of what runs
  logic known, empty, full, is_more;
  fault_e refusal;
  logic [7:0] refused;  // the number of the kernel
  assign known = launch_data[7:0] < 8'(kernels);
  assign empty = launch_data[19:8] == '0 || launch_data[31:20] == '0;
  assign full = queued - begun == 6'd32;
  assign is_more = queued != begun;
  assign reads_child = state == ENTRY && is_child;

  // The host cannot be held back, but its next word comes hundreds of cycles later. So a word of the host waits
  // here until no kernel launches. After 32 launches the queue is full, so that is not long. A launch that takes
  // no entry can come more often, so it must not take the port: one with an empty grid, or one after STOP.
  logic host_waits, host_writes;
  logic takes;  // a launch writes its first word. The second one follows with `accepted`
  assign takes = launch_taken && known && !empty && !full && !stop;
  logic [8:0] host_addr;
  assign host_writes = host_waits && !takes && !accepted;

  ram_1r1w #(
      .DEPTH(512)
  ) entries (
      .we({4{host_writes || takes || accepted}}),
      .waddr(takes || accepted ? {2'b11, queued[4:0], 1'b0, accepted} : host_addr),
      .wdata(takes ? launch_data : accepted ? {7'd0, launch_word, 2'd0} : reg_in),
      .raddr(state != ENTRY ? {1'b0, number, step[2:0]}
          : is_child ? {2'b11, begun[4:0], step[1:0]} : {2'b10, done[4:0], step[1:0]}),
      .rdata(stored),
      .*
  );

  always_ff @(posedge clk) begin
    if (table_we) host_addr <= table_addr;
    host_waits <= table_we || host_waits && !host_writes;
    accepted <= takes;
    if (accepted) queued <= queued + 1;
    if (launch_taken && refusal == FAULT_NONE) begin
      if (!known) refusal <= FAULT_NO_KERNEL;
      else if (!empty && full && !stop) refusal <= FAULT_NO_ROOM;
      refused <= launch_data[7:0];
    end
    if (reads_child) begin
      if (step == 4'd4) begun <= begun + 1;
    end else if (stop) begun <= queued;
    if (state == IDLE) is_cut <= 1'b0;
    else if (stop && !reads_child && (is_more || launch_taken && !empty)) is_cut <= 1'b1;
    if (rst || core_reset) begin
      {queued, begun} <= '0;
      accepted <= 1'b0;
      refusal <= FAULT_NONE;
    end
    if (rst) host_waits <= 1'b0;
  end

  function automatic logic [1:0] after(logic [1:0] buffer);
    return buffer == 2'd2 ? 2'd0 : buffer + 2'd1;
  endfunction

  // An image is only finished when none waits for the display. So `drawing` is never the buffer that
  // is shown: the one before it waits or is shown, and the one after it is free.
  assign finished = state == RUNNING && launch_ready && refusal == FAULT_NONE && !is_more
      && !(is_image && is_waiting);
  assign launch_valid = state == LAUNCH;
  assign mem_valid = state == UNIFORMS;
  assign mem_word = kernel.const_base[24:2] + 23'(written);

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
        written <= '0;
        cycles <= '0;
        step <= '0;
        number <= '0;
        is_entry <= submitted != done;
        is_image <= submitted == done && !want_launch;
        is_child <= 1'b0;
        if (memory_ready)
          if (submitted != done) begin
            if (stop) done <= submitted;
            else state <= ENTRY;
          end else if (want_launch) begin
            want_launch <= 1'b0;
            state <= KERNEL;
          end else if (want_image || run) begin
            want_image <= 1'b0;
            state <= KERNEL;
          end
      end
      ENTRY: begin
        step <= step + 1;
        case (step)
          4'd2: begin
            number <= stored[4:0];
            kernel.grid_x <= 32'(stored[19:8]);
            kernel.grid_y <= 32'(stored[31:20]);
          end
          4'd3: kernel.const_base <= stored;
          4'd4: begin
            step <= '0;
            if (is_child) state <= KERNEL;  // its third word means nothing
            else if (stored[1:0] == KIND_SHOW) state <= SHOW;
            else if (kernel.grid_x[11:0] == '0 || kernel.grid_y[11:0] == '0) begin
              done  <= done + 1;
              state <= IDLE;
            end else state <= KERNEL;
          end
          default: ;
        endcase
      end
      KERNEL: begin
        step <= step + 1;
        case (step)
          4'd2: kernel.entry_pc <= stored;
          4'd3: kernel.block_x <= stored;
          4'd4: kernel.block_y <= stored;
          4'd5: kernel.vgpr_count <= stored;
          4'd6: kernel.lds_bytes <= stored;
          4'd7: kernel.const_size <= stored;
          4'd8:
          if (!is_entry && !is_child) begin
            kernel.grid_x <= 32'(stored[19:8]);
            kernel.grid_y <= 32'(stored[31:20]);
          end
          4'd9: begin
            if (!is_entry && !is_child) kernel.const_base <= stored;
            step  <= '0;
            state <= is_image && !is_child ? UNIFORMS : LAUNCH;
          end
          default: ;
        endcase
      end
      UNIFORMS:
      if (mem_ready) begin
        written <= written + 1;
        if (written == 2'd3) state <= LAUNCH;
      end
      LAUNCH: if (launch_ready) state <= RUNNING;
      RUNNING: begin
        if (!launch_ready) begin
          cycles <= cycles + 1;
          worked <= worked + 1;
        end
        if (launch_ready && refusal == FAULT_NONE && is_more && !stop) begin
          is_child <= 1'b1;
          state <= ENTRY;
        end
        if (finished) begin
          last_cycles <= cycles;
          if (is_entry) done <= done + 1;
          state <= IDLE;
        end
      end
      default:
      if (!is_waiting) begin
        is_waiting <= 1'b1;
        waiting <= kernel.const_base[24:2];
        done <= done + 1;
        state <= IDLE;
      end
    endcase

    if (frame_end) begin
      refreshes <= refreshes + 1;
      if (run) now <= now + now_step;
      if (is_waiting) begin
        show_word <= waiting;
        show <= 1'b1;
        is_waiting <= 1'b0;
      end
    end
    if (finished && is_image && !is_cut) begin
      is_waiting <= 1'b1;
      waiting <= buffers[drawing][24:2];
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
          stop <= reg_in[4];
          was_late <= 1'b0;
          if (reg_in[3]) begin
            state <= IDLE;
            {submitted, done} <= '0;
          end
        end
        R_SUBMITTED: submitted <= reg_in[15:0];
        R_KERNELS: kernels <= reg_in[5:0];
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
      R_CONTROL: reg_data <= {27'd0, stop, core_reset, run, want_image, want_launch};
      R_STATUS:
      reg_data <= {
        refused,
        10'd0,
        fault.warp_id,
        fault_valid ? fault.cause : refusal,
        4'd0,
        memory_ready,
        was_late,
        fault_valid || refusal != FAULT_NONE,
        state != IDLE || submitted != done
      };
      R_SUBMITTED: reg_data <= 32'(submitted);
      R_DONE: reg_data <= 32'(done);
      R_WORKED: reg_data <= worked;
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
      {run, stop, want_launch, want_image, core_reset, show, is_waiting, was_late} <= '0;
      kernels <= '0;
      {drawing, finished_buffer} <= '0;
      {submitted, done, show_word} <= '0;
      {frame, now, refreshes, last_cycles, worked} <= '0;
      counted_core <= '0;
      now_step <= 32'd1101;  // 1/65536 s in the 16.8 ms of an image
    end
  end
endmodule
