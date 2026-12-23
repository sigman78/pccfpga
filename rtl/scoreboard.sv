// Holds back an instruction until the earlier ones of its warp have written the registers that it
// reads or writes.
//
// Each warp has ENTRIES entries. An instruction owns one from decode until its last write. Decoding
// compares its registers with the destinations of the other entries, once, and stores for which of
// them it has to wait. A finished instruction then only clears a bit in the entries of its warp.

module scoreboard
  import isa_pkg::*, core_pkg::*;
#(
    parameter int unsigned WARPS = 8,
    parameter int unsigned ENTRIES = 4,
    localparam int unsigned WARP_BITS = $clog2(WARPS),
    localparam int unsigned ENTRY_BITS = $clog2(ENTRIES)
) (
    input logic clk,
    input logic rst,
    output logic [WARPS-1:0] has_room,  // for one more instruction
    // An instruction arrives. Its warp must have room.
    input logic add,
    input logic [WARP_BITS-1:0] add_warp,
    /* verilator lint_off UNUSEDSIGNAL */
    input instr_t add_instr,
    input decoded_t add_decoded,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [ENTRY_BITS-1:0] add_entry,
    // The next instruction of each warp, in program order
    input logic memory_busy,
    output logic [WARPS-1:0] ready,
    output logic [WARPS-1:0] is_memory,  // it accesses memory
    output logic [WARPS-1:0][ENTRY_BITS-1:0] next,
    input logic issue,
    input logic [WARP_BITS-1:0] issue_warp,
    // Instructions finish: one in the pipeline, and one that accessed memory. The earliest read by
    // another one is 4 cycles after `done`, so the last write may come up to 3 cycles after it.
    input logic [1:0] done,
    input logic [1:0][WARP_BITS-1:0] done_warp,
    input logic [1:0][ENTRY_BITS-1:0] done_entry
);
  typedef struct packed {
    logic used;
    logic waiting;  // to be issued
    logic is_memory;
    logic [ENTRIES-1:0] waits_for;  // entries of the same warp
  } entry_t;

  entry_t [WARPS-1:0][ENTRIES-1:0] entries;
  logic [WARPS-1:0][ENTRY_BITS-1:0] tail;  // the entry for the next instruction
  logic [ENTRIES-1:0] conflicts;
  logic [WARPS-1:0][ENTRIES-1:0] finished;
  logic [WARPS-1:0] free;  // the next instruction of the warp has nothing to wait for

  assign add_entry = tail[add_warp];

  always_comb begin
    for (int w = 0; w < WARPS; w++) has_room[w] = !entries[w][tail[w]].used;
    finished = '0;
    for (int d = 0; d < 2; d++) if (done[d]) finished[done_warp[d]][done_entry[d]] = 1'b1;
  end

  // `free` comes from a register, because the choice among the warps takes most of a cycle. It is
  // late by one cycle, so a warp that has just issued must be left out.
  assign ready = free & ~(is_memory & {WARPS{memory_busy}});
  always_ff @(posedge clk)
    for (int w = 0; w < WARPS; w++) begin
      is_memory[w] <= entries[w][next[w]].is_memory;
      free[w] <= !rst && entries[w][next[w]].waiting && entries[w][next[w]].waits_for == '0
          && !(issue && issue_warp == WARP_BITS'(w));
    end

  for (genvar e = 0; e < ENTRIES; e++) begin : g_entry
    logic [8:0] destinations[WARPS];
    logic writes, hit;
    logic [7:0] rd;
    always_ff @(posedge clk)
      if (add && add_entry == ENTRY_BITS'(e))
        destinations[add_warp] <= {add_decoded.writes_rd, add_instr.rd};
    assign {writes, rd} = destinations[add_warp];
    assign hit = writes && (add_decoded.reads[0] && add_instr.rs1 == rd
        || add_decoded.reads[1] && add_instr.rs2 == rd
        || add_decoded.reads[2] && add_instr.rs3 == rd
        || add_decoded.writes_rd && add_instr.rd == rd);
    // EXIT is the last of its warp to finish (SIM-015).
    assign conflicts[e] = entries[add_warp][e].used && (hit || add_decoded.is_exit)
        && !finished[add_warp][e];
  end

  always_ff @(posedge clk) begin
    if (issue) begin
      entries[issue_warp][next[issue_warp]].waiting <= 1'b0;
      next[issue_warp] <= next[issue_warp] + 1;
    end
    for (int w = 0; w < WARPS; w++)
      for (int e = 0; e < ENTRIES; e++) begin
        if (finished[w][e]) entries[w][e].used <= 1'b0;
        entries[w][e].waits_for <= entries[w][e].waits_for & ~finished[w];
      end
    if (add) begin
      entries[add_warp][add_entry] <= '{
          used: 1'b1,
          waiting: add_decoded.implemented,  // or it stays here for ever (ISS-043)
          is_memory: add_decoded.is_load || add_decoded.is_store,
          waits_for: conflicts
      };
      tail[add_warp] <= tail[add_warp] + 1;
    end
    if (rst) begin
      entries <= '0;
      tail <= '0;
      next <= '0;
    end
  end
endmodule
