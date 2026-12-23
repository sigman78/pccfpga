// Notes when each instruction passes the stages of the core (SIM-013, DEC-085). It is bound into
// gpu_core from outside, so the core and what synthesis makes of it stay as they are.
//
// With the plusarg +times=FILE it writes one line for each instruction, in the order of the last
// writes: workgroup x and y, sr_warp_id, number in its warp, pc, and the cycles listed in `times_t`.
// tb/cosim.py adds them to the trace. A line `launch` comes before those of each launch.

module core_probe #(
    parameter int unsigned WARPS = 8,
    parameter int unsigned ENTRIES = 4,
    parameter int unsigned SLOTS = 4,
    localparam int unsigned WARP_BITS = $clog2(WARPS),
    localparam int unsigned ENTRY_BITS = $clog2(ENTRIES),
    localparam int unsigned SLOT_BITS = $clog2(SLOTS),
    localparam int unsigned ID_BITS = WARP_BITS + ENTRY_BITS
) (
    input logic clk,
    input logic rst,
    input logic launched,
    // An instruction is known by its warp slot and its entry in the scoreboard.
    input logic enter,
    input logic [ID_BITS-1:0] enter_id,
    input logic [WARPS-1:0] free,
    input logic [WARPS-1:0][ENTRY_BITS-1:0] next,
    input logic issue,
    input logic [ID_BITS-1:0] issue_id,
    input logic beat,
    input logic beat_last,
    input logic [ID_BITS-1:0] beat_id,
    input logic [1:0] done,
    input logic [1:0][ID_BITS-1:0] done_id,
    // Memory instructions, by their slot in the memory unit
    input logic [SLOTS-1:0][ID_BITS-1:0] access_id,
    input logic lane,
    input logic [SLOT_BITS-1:0] lane_slot,
    input logic request,
    input logic [SLOT_BITS-1:0] request_slot,
    input logic line,
    input logic [SLOT_BITS-1:0] line_slot,
    input logic result,
    input logic [SLOT_BITS-1:0] result_slot,
    // The last write of an instruction
    input logic write,
    input logic [ID_BITS-1:0] write_id,
    input logic [31:0] bid_x,
    input logic [31:0] bid_y,
    input logic [2:0] warp_id,
    input logic [31:0] seq,
    input logic [31:0] pc
);
  // Cycles since the launch, or -1. tb/cosim.py has the same list.
  typedef struct {
    int enter;  // it comes into the scoreboard
    int ready;  // everything it needs is there
    int issue;  // it is chosen
    int first;  // its first beat, or the extra cycle before that
    int last;  // its last beat
    int lane;  // the memory unit begins with its first lane
    int request;  // its first request to memory
    int line;  // its last line is in the cache
    int result;  // its last lane is finished
    int done;  // the scoreboard lets others use its results
  } times_t;
  localparam times_t NEVER = '{default: -1};

  times_t times[WARPS * ENTRIES];
  int now;
  int file = 0;
  string path;

  initial if ($value$plusargs("times=%s", path)) file = $fopen(path, "w");
  final if (file != 0) $fclose(file);

  always @(posedge clk)
    if (file != 0) begin
      now <= launched ? 1 : now + 1;
      if (launched) $fdisplay(file, "launch");
      if (enter) begin
        times[enter_id] <= NEVER;
        times[enter_id].enter <= now;
      end
      for (int w = 0; w < WARPS; w++)
        if (free[w] && times[{WARP_BITS'(w), next[w]}].ready < 0)
          times[{WARP_BITS'(w), next[w]}].ready <= now;
      if (issue) times[issue_id].issue <= now;
      if (beat && times[beat_id].first < 0) times[beat_id].first <= now;
      if (beat && beat_last) times[beat_id].last <= now;
      if (lane && times[access_id[lane_slot]].lane < 0) times[access_id[lane_slot]].lane <= now;
      if (request && times[access_id[request_slot]].request < 0)
        times[access_id[request_slot]].request <= now;
      if (line) times[access_id[line_slot]].line <= now;
      if (result) times[access_id[result_slot]].result <= now;
      for (int d = 0; d < 2; d++) if (done[d]) times[done_id[d]].done <= now;
      if (write && !rst) begin
        $fwrite(file, "%0d %0d %0d %0d %0d", bid_x, bid_y, warp_id, seq, pc);
        $fwrite(file, " %0d %0d %0d", times[write_id].enter, times[write_id].ready, times[write_id].issue);
        $fwrite(file, " %0d %0d", times[write_id].first, times[write_id].last);
        $fwrite(file, " %0d %0d", times[write_id].lane, times[write_id].request);
        $fwrite(file, " %0d %0d", times[write_id].line, times[write_id].result);
        // `done` of a memory instruction is in the cycle of its last write.
        $fdisplay(file, " %0d %0d", done[1] && done_id[1] == write_id ? now : times[write_id].done, now);
      end
    end
endmodule

bind gpu_core core_probe #(
    .WARPS(WARPS),
    .ENTRIES(ENTRIES),
    .SLOTS(SLOTS)
) probe (
    .clk,
    .rst,
    .launched,
    .enter(decode_valid),
    .enter_id({decode_warp, decode_entry}),
    .free(scores.free),
    .next,
    .issue,
    .issue_id({choice, next[choice]}),
    .beat(beat_valid),
    .beat_last,
    .beat_id({beat.warp, beat.entry}),
    .done,
    .done_id({write.warp, write.entry, x[STAGES-2].warp, x[STAGES-2].entry}),
    .access_id({
      accesses[3].warp, accesses[3].entry,
      accesses[2].warp, accesses[2].entry,
      accesses[1].warp, accesses[1].entry,
      accesses[0].warp, accesses[0].entry
    }),
    .lane(memory.lane_valid),
    .lane_slot(memory.lane_slot),
    .request(memory.request_push && !memory.atomic_request),
    .request_slot(memory.act.slot),
    .line(memory.line_done),
    .line_slot(memory.entry.step.slot),
    .result(memory.aligned_valid && memory.aligned.last),
    .result_slot(memory.aligned.slot),
    .write(write_valid && write.last),
    .write_id({write.warp, write.entry}),
    .bid_x(positions[write.warp].bid_x),
    .bid_y(positions[write.warp].bid_y),
    .warp_id(positions[write.warp].warp_id),
    .seq(write.seq),
    .pc(32'(write.pc))
);
