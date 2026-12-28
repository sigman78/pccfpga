// Takes a launch and gives its warps to the warp slots: whole workgroups, in row-major order, as soon
// as there are enough free slots (SIM-010). Slot n owns the vGPRs from n * vgpr_count (ARCH-023). In
// the same way, resident workgroup n owns the LDS from n * lds_bytes (ARCH-045). The dispatcher also
// counts the warps that wait at a barrier (ARCH-043).
//
// Several cores can share a launch. All of them count through the same workgroups. The one that has
// its turn and enough free slots claims the next workgroup, and then all go on to the one after it.

module dispatcher
  import core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET,
    localparam int unsigned LANES = T.phys_lanes,
    localparam int unsigned BEATS = WARP_SIZE / LANES,
    localparam int unsigned SLOT_BITS = $clog2(T.max_warps),
    localparam int unsigned BASE_BITS = $clog2(T.vgpr_pool_per_lane),
    localparam int unsigned LDS_BITS = $clog2(T.lds_bytes)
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
    input logic [SLOT_BITS-1:0] lds_slot,
    output logic [LDS_BITS-1:0] lds_base,  // of the warp in `lds_slot`
    input logic memory_idle,
    input logic turn,  // this core may claim a workgroup. Always 1 for a single core
    output logic claim,
    input logic advance,  // some core has claimed one. It must arrive before the next turn of any core
    // A warp starts
    output logic start,
    output logic [SLOT_BITS-1:0] start_slot,
    output logic [2:0] start_warp_id,
    output logic [31:0] start_bid_x,
    output logic [31:0] start_bid_y,
    output logic [31:0] start_pc,
    // A warp has ended
    input logic stop,
    input logic [SLOT_BITS-1:0] stop_slot,  // one cycle before `stop`
    output logic [T.max_warps-1:0] resident,
    // A warp waits at a barrier, and all warps of its workgroup have come
    input logic arrive,
    input logic [SLOT_BITS-1:0] arrive_slot,  // one cycle before `arrive`
    output logic release_group,
    output logic [T.max_warps-1:0] release_slots,
    // Thread positions of the lanes in one beat. They are the same in every workgroup (ARCH-012).
    input logic [2:0] tid_warp_id,
    input logic [2:0] tid_beat,
    output logic [LANES-1:0][5:0] tid_x,
    output logic [LANES-1:0][5:0] tid_y
);
  localparam int unsigned WARPS = T.max_warps;
  localparam int unsigned THREADS = 64;  // at most in a workgroup (ARCH-010)

  typedef enum logic [1:0] {
    IDLE,
    PREPARE,  // number the threads, and divide the vGPRs
    WAIT,  // for enough free slots, or for the end
    START  // one warp per cycle
  } state_e;

  state_e state;
  logic [31:0] grid_x, grid_y, next_bid_x, next_bid_y;
  logic [7:0] vgpr_count;
  logic [2:0] last_warp;  // of a workgroup
  logic all_started;  // by any core

  logic [5:0] thread;
  logic [6:0] x, y;
  logic numbered, last_thread;
  logic [SLOT_BITS:0] slot;  // T.max_warps when all are done
  logic [BASE_BITS+4:0] base, base_end;
  logic [WARPS-1:0] usable, free;

  // Resident workgroups
  logic [LDS_BITS:0] lds_bytes;  // a multiple of 4
  logic [LDS_BITS+4:0] lds_next, lds_end;
  logic [WARPS-1:0][LDS_BITS-1:0] group_lds;
  logic [WARPS-1:0] group_usable, group_busy;
  logic [WARPS-1:0][2:0] group_left, group_arrived;  // warps that run, minus 1, and that wait
  logic [WARPS-1:0][SLOT_BITS-1:0] group_of;  // each warp slot
  logic [SLOT_BITS-1:0] free_group, group, stop_group, stopped_slot, arrive_group;
  logic group_found;

  assign launch_ready = state == IDLE;
  assign last_thread = x + 1 == block_x && y + 1 == block_y;
  assign base_end = base + (BASE_BITS + 5)'(vgpr_count);
  assign free = usable & ~resident;
  assign start = state == START;
  assign lds_end = lds_next + (LDS_BITS + 5)'(lds_bytes);
  assign lds_base = group_lds[group_of[lds_slot]];

  always_comb begin
    group_found = 1'b0;
    free_group  = '0;
    for (int n = WARPS - 1; n >= 0; n--)
      if (group_usable[n] && !group_busy[n]) begin
        group_found = 1'b1;
        free_group  = SLOT_BITS'(n);
      end
    for (int n = 0; n < WARPS; n++) release_slots[n] = group_of[n] == arrive_group;
    release_group = arrive && group_arrived[arrive_group] == last_warp;
  end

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

  // From registers, because the way from `resident` to a new group is long. Outside of START, slots and
  // groups only become free, so what was true a cycle ago still is.
  logic fits;
  logic [SLOT_BITS-1:0] next_group;
  always_ff @(posedge clk) begin
    fits <= state == WAIT && !claim && group_found && free_count > (SLOT_BITS + 1)'(last_warp);
    next_group <= free_group;
  end
  assign claim = state == WAIT && !all_started && turn && fits;

  always_ff @(posedge clk) begin
    // Looked up in advance, because the way from here to a release or to a free group is long. A slot
    // gets another group only when a warp starts in it, and then none of its instructions is on the way.
    arrive_group <= group_of[arrive_slot];
    stop_group <= group_of[stop_slot];
    stopped_slot <= stop_slot;
    if (stop) begin
      resident[stopped_slot] <= 1'b0;
      group_left[stop_group] <= group_left[stop_group] - 1;
      if (group_left[stop_group] == '0) group_busy[stop_group] <= 1'b0;
    end
    if (arrive) group_arrived[arrive_group] <= release_group ? '0 : group_arrived[arrive_group] + 1;
    case (state)
      IDLE:
      if (launch_valid) begin
        start_pc <= kernel.entry_pc;
        grid_x <= kernel.grid_x;
        grid_y <= kernel.grid_y;
        block_x <= 7'(kernel.block_x);
        block_y <= 7'(kernel.block_y);
        vgpr_count <= 8'(kernel.vgpr_count);
        lds_bytes <= {kernel.lds_bytes[LDS_BITS:2] + (LDS_BITS - 1)'(kernel.lds_bytes[1:0] != '0),
                      2'b00};
        lds_next <= '0;
        next_bid_x <= '0;
        next_bid_y <= '0;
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
          group_lds[SLOT_BITS'(slot)] <= LDS_BITS'(lds_next);
          group_usable[SLOT_BITS'(slot)] <= 32'(lds_end) <= T.lds_bytes;
          lds_next <= lds_end;
          base <= base_end;
          slot <= slot + 1;
        end else if (numbered) state <= WAIT;
      end
      WAIT:
      if (all_started) begin
        if (resident == '0 && memory_idle) state <= IDLE;
      end else if (claim) begin
        start_bid_x <= next_bid_x;
        start_bid_y <= next_bid_y;
        group <= next_group;
        group_busy[next_group] <= 1'b1;
        group_left[next_group] <= last_warp;
        group_arrived[next_group] <= '0;
        state <= START;
      end
      START: begin
        resident[start_slot] <= 1'b1;
        group_of[start_slot] <= group;
        start_warp_id <= start_warp_id + 1;
        if (start_warp_id == last_warp) begin
          start_warp_id <= '0;
          state <= WAIT;
        end
      end
    endcase
    if (advance) begin
      next_bid_x <= next_bid_x + 1;
      if (next_bid_x + 1 == grid_x) begin
        next_bid_x <= '0;
        next_bid_y <= next_bid_y + 1;
        all_started <= next_bid_y + 1 == grid_y;
      end
    end
    if (rst) begin
      state <= IDLE;
      resident <= '0;
      group_busy <= '0;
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
