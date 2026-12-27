// Holds back an instruction until the earlier ones of its warp have written the registers and
// predicates that it reads or writes. EXEC needs no entry: a warp fetches nothing behind an instruction
// that writes it until that is done.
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
    // An instruction arrives. Its warp must have room. One cycle before `add`, `early_warp` and
    // `early_instr` say what comes, because comparing its registers takes most of a cycle.
    input logic [WARP_BITS-1:0] early_warp,
    /* verilator lint_off UNUSEDSIGNAL */
    input instr_t early_instr,
    input logic [2:0] early_pred_a,  // `pred_a` of what it is decoded to
    /* verilator lint_on UNUSEDSIGNAL */
    input logic add,
    input logic [WARP_BITS-1:0] add_warp,
    /* verilator lint_off UNUSEDSIGNAL */
    input instr_t add_instr,
    input decoded_t add_decoded,
    input logic add_legal,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic [ENTRY_BITS-1:0] add_entry,
    // The next instruction of each warp, in program order
    input logic memory_busy,
    output logic [WARPS-1:0] ready,
    output logic [WARPS-1:0] is_memory,  // it accesses memory
    output logic [WARPS-1:0][ENTRY_BITS-1:0] next,
    // For the performance counters: what the next instruction of each warp waits for, or its entry
    output logic [WARPS-1:0] has_next,  // it is there
    output logic [WARPS-1:0] next_is_memory,  // `is_memory` one cycle earlier
    output logic [WARPS-1:0] waits_memory,
    output logic [WARPS-1:0] waits_math,
    output logic [WARPS-1:0] waits_other,
    output logic [WARPS-1:0] wrong,  // it is illegal, and all before it have finished
    input logic issue,
    input logic [WARP_BITS-1:0] issue_warp,
    // Instructions finish: one in the pipeline, and one that accessed memory. The earliest read by
    // another one is 4 cycles after `done`, so the last write may come up to 3 cycles after it. The
    // same holds for predicates.
    input logic [1:0] done,
    input logic [1:0][WARP_BITS-1:0] done_warp,
    input logic [1:0][ENTRY_BITS-1:0] done_entry
);
  typedef struct packed {
    logic used;
    logic waiting;  // to be issued
    logic illegal;
    logic is_memory;
    logic is_math;  // a product, an f16 or the SFU
    logic [ENTRIES-1:0] waits_for;  // entries of the same warp
  } entry_t;

  entry_t [WARPS-1:0][ENTRIES-1:0] entries;
  logic [WARPS-1:0][ENTRY_BITS-1:0] tail;  // the entry for the next instruction
  logic [ENTRIES-1:0] conflicts;
  logic [WARPS-1:0][ENTRIES-1:0] finished;
  logic issued;  // one cycle after `issue`
  logic [WARP_BITS-1:0] issued_warp;
  logic [ENTRY_BITS-1:0] issued_entry;
  logic [WARPS-1:0] free;  // the next instruction of the warp has nothing to wait for

  assign add_entry = tail[add_warp];

  always_comb begin
    for (int w = 0; w < WARPS; w++) has_room[w] = !entries[w][tail[w]].used;
    finished = '0;
    for (int d = 0; d < 2; d++) if (done[d]) finished[done_warp[d]][done_entry[d]] = 1'b1;
  end

  always_comb begin
    {waits_memory, waits_math, waits_other} = '0;
    for (int w = 0; w < WARPS; w++) begin
      has_next[w] = entries[w][next[w]].waiting;
      next_is_memory[w] = entries[w][next[w]].is_memory;
      for (int e = 0; e < ENTRIES; e++)
        // Without a next instruction, the entry for it may be in use. Then its owner has to finish.
        if (has_next[w] ? entries[w][next[w]].waits_for[e]
            : entries[w][e].used && next[w] == ENTRY_BITS'(e)) begin
          if (entries[w][e].is_memory) waits_memory[w] = 1'b1;
          else if (entries[w][e].is_math) waits_math[w] = 1'b1;
          else waits_other[w] = 1'b1;
        end
    end
  end

  // `free` comes from a register, because the choice among the warps takes most of a cycle. It is
  // late by one cycle, so a warp that has just issued must be left out.
  assign ready = free & ~(is_memory & {WARPS{memory_busy}});
  always_ff @(posedge clk)
    for (int w = 0; w < WARPS; w++) begin
      is_memory[w] <= next_is_memory[w];
      free[w] <= !rst && entries[w][next[w]].waiting && entries[w][next[w]].waits_for == '0
          && !(issue && issue_warp == WARP_BITS'(w));
      wrong[w] <= !rst && entries[w][next[w]].illegal && entries[w][next[w]].waits_for == '0;
    end

  for (genvar e = 0; e < ENTRIES; e++) begin : g_entry
    logic [9:0] destinations[WARPS];
    logic writes_rd, writes_pd, hit, early_rd, early_pd;
    logic [7:0] rd;
    logic [3:0] same;  // register as rs1, rs2, rs3 or rd of the other instruction
    // The same for predicates. Two writes of one need no check: only the pipeline writes them, in order.
    logic same_guard, same_a, same_b;
    always_ff @(posedge clk)
      if (add && add_entry == ENTRY_BITS'(e))
        destinations[add_warp] <= {add_decoded.writes_rd, add_decoded.writes_pd, add_instr.rd};
    assign {early_rd, early_pd, rd} = destinations[early_warp];
    always_ff @(posedge clk) begin
      {writes_rd, writes_pd} <= {early_rd, early_pd};
      same <= {
        early_instr.rd == rd, early_instr.rs3 == rd, early_instr.rs2 == rd, early_instr.rs1 == rd
      };
      same_guard <= early_instr.pred[2:0] == rd[2:0];
      same_a <= early_pred_a == rd[2:0];
      same_b <= early_instr.rs2[2:0] == rd[2:0];
    end
    assign hit = writes_rd && ({add_decoded.writes_rd, add_decoded.reads} & same) != '0
        || writes_pd && (add_decoded.preds[0] && same_guard || add_decoded.preds[1] && same_a
        || add_decoded.preds[2] && same_b);
    // EXIT and BAR are the last of their warp to finish (SIM-015). An illegal word waits too, because
    // an access before it may still turn out to be wrong (ARCH-052).
    assign conflicts[e] = entries[add_warp][e].used && (hit || add_decoded.is_last || !add_legal)
        && !finished[add_warp][e];
  end

  always_ff @(posedge clk) begin
    // `waiting` goes one cycle late, because the choice among the warps takes most of a cycle. Nobody
    // sees that: `next` is already at another entry, and this one stays in use for longer.
    issued <= issue && !rst;
    issued_warp <= issue_warp;
    issued_entry <= next[issue_warp];
    if (issued) entries[issued_warp][issued_entry].waiting <= 1'b0;
    if (issue) next[issue_warp] <= next[issue_warp] + 1;
    for (int w = 0; w < WARPS; w++)
      for (int e = 0; e < ENTRIES; e++) begin
        if (finished[w][e]) entries[w][e].used <= 1'b0;
        entries[w][e].waits_for <= entries[w][e].waits_for & ~finished[w];
      end
    if (add) begin
      entries[add_warp][add_entry] <= '{
          used: 1'b1,
          waiting: add_legal,  // or it stays here for ever (ISS-043)
          illegal: !add_legal,
          is_memory: add_decoded.is_load || add_decoded.is_store || add_decoded.is_atomic,
          is_math: add_decoded.unit inside {UNIT_MULTIPLY, UNIT_F16, UNIT_SFU},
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
