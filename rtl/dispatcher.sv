// Takes a launch and gives its warps to the warp slots: whole workgroups, in row-major order, as soon
// as there are enough free slots (SIM-010). Slot n owns the vGPRs from n * vgpr_count (ARCH-023).
//
// `lds_bytes` does not limit the resident workgroups yet. That comes with the LDS in M4.

module dispatcher
  import core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET,
    localparam int unsigned LANES = T.phys_lanes,
    localparam int unsigned BEATS = WARP_SIZE / LANES,
    localparam int unsigned SLOT_BITS = $clog2(T.max_warps),
    localparam int unsigned BASE_BITS = $clog2(T.vgpr_pool_per_lane)
) (
    input logic clk,
    input logic rst,
    input logic launch_valid,
    output logic launch_ready,
    /* verilator lint_off UNUSEDSIGNAL */
    input kernel_t kernel,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [6:0] block_x,
    output logic [6:0] block_y,
    output logic [T.max_warps-1:0][BASE_BITS-1:0] vgpr_base,
    // A warp starts
    output logic start,
    output logic [SLOT_BITS-1:0] start_slot,
    output logic [2:0] start_warp_id,
    output logic [31:0] start_bid_x,
    output logic [31:0] start_bid_y,
    output logic [31:0] start_pc,
    // A warp has ended
    input logic stop,
    input logic [SLOT_BITS-1:0] stop_slot,
    output logic [T.max_warps-1:0] resident,
    // Thread positions of the lanes in one beat. They are the same in every workgroup (ARCH-012).
    input logic [2:0] tid_warp_id,
    input logic [2:0] tid_beat,
    output logic [LANES-1:0][5:0] tid_x,
    output logic [LANES-1:0][5:0] tid_y
);
  localparam int unsigned THREADS = 64;  // at most in a workgroup (ARCH-010)

  typedef enum logic [1:0] {
    IDLE,
    PREPARE,  // number the threads, and divide the vGPRs
    WAIT,  // for enough free slots, or for the end
    START  // one warp per cycle
  } state_e;

  state_e state;
  logic [31:0] grid_x, grid_y;
  logic [7:0] vgpr_count;
  logic [2:0] last_warp;  // of a workgroup
  logic all_started;

  logic [5:0] thread;
  logic [6:0] x, y;
  logic numbered, last_thread;
  logic [SLOT_BITS:0] slot;  // T.max_warps when all are done
  logic [BASE_BITS+4:0] base, base_end;
  logic [T.max_warps-1:0] usable, free;

  assign launch_ready = state == IDLE;
  assign last_thread = x + 1 == block_x && y + 1 == block_y;
  assign base_end = base + (BASE_BITS + 5)'(vgpr_count);
  assign free = usable & ~resident;
  assign start = state == START;

  logic [SLOT_BITS:0] free_count;
  always_comb begin
    free_count = '0;
    start_slot = '0;
    for (int n = T.max_warps - 1; n >= 0; n--)
      if (free[n]) begin
        free_count += 1;
        start_slot = SLOT_BITS'(n);
      end
  end

  always_ff @(posedge clk) begin
    if (stop) resident[stop_slot] <= 1'b0;
    case (state)
      IDLE:
      if (launch_valid) begin
        start_pc <= kernel.entry_pc;
        grid_x <= kernel.grid_x;
        grid_y <= kernel.grid_y;
        block_x <= 7'(kernel.block_x);
        block_y <= 7'(kernel.block_y);
        vgpr_count <= 8'(kernel.vgpr_count);
        start_bid_x <= '0;
        start_bid_y <= '0;
        start_warp_id <= '0;
        all_started <= 1'b0;
        thread <= '0;
        x <= '0;
        y <= '0;
        numbered <= 1'b0;
        slot <= '0;
        base <= '0;
        state <= PREPARE;
      end
      PREPARE: begin
        if (!numbered) begin
          thread <= thread + 1;
          x <= x + 1;
          if (x + 1 == block_x) begin
            x <= '0;
            y <= y + 1;
          end
          numbered  <= last_thread;
          last_warp <= thread[5:3];
        end
        if (32'(slot) != T.max_warps) begin
          vgpr_base[SLOT_BITS'(slot)] <= BASE_BITS'(base);
          usable[SLOT_BITS'(slot)] <= 32'(base_end) <= T.vgpr_pool_per_lane;
          base <= base_end;
          slot <= slot + 1;
        end else if (numbered) state <= WAIT;
      end
      WAIT:
      if (all_started) begin
        if (resident == '0) state <= IDLE;
      end else if (free_count > (SLOT_BITS + 1)'(last_warp)) state <= START;
      START: begin
        resident[start_slot] <= 1'b1;
        start_warp_id <= start_warp_id + 1;
        if (start_warp_id == last_warp) begin
          start_warp_id <= '0;
          state <= WAIT;
          start_bid_x <= start_bid_x + 1;
          if (start_bid_x + 1 == grid_x) begin
            start_bid_x <= '0;
            start_bid_y <= start_bid_y + 1;
            all_started <= start_bid_y + 1 == grid_y;
          end
        end
      end
    endcase
    if (rst) begin
      state <= IDLE;
      resident <= '0;
    end
  end

  for (genvar n = 0; n < LANES; n++) begin : g_lane
    logic [11:0] positions[THREADS / LANES];
    always_ff @(posedge clk)
      if (state == PREPARE && !numbered && 32'(thread) % LANES == n)
        positions[$clog2(THREADS/LANES)'(32'(thread)/LANES)] <= {6'(y), 6'(x)};
    assign {tid_y[n], tid_x[n]} =
        positions[$clog2(THREADS/LANES)'(32'(tid_warp_id)*BEATS+32'(tid_beat))];
  end
endmodule
