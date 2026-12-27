// Says what the core does in each cycle, for performance counters (rtl/shader/perf_counters.sv).
//
// Every cycle of a launch is of one kind. If no instruction has a beat, several reasons can hold at
// once, for different warps. Then the first one in the order of cycle_e counts: what ends soonest
// comes first, because the first warp that can go on ends the idle time.
//
// Nothing in the core waits for this unit. All its inputs are late by the same number of cycles.

module event_unit
  import isa_pkg::*, core_pkg::*;
#(
    parameter int unsigned WARPS = 8,
    localparam int unsigned WARP_BITS = $clog2(WARPS)
) (
    input logic clk,
    input logic rst,
    input logic launched,
    input logic running,
    // The instruction that has a beat
    input logic load,  // the next one has its first beat in the next cycle
    input logic beat_valid,
    input logic beat_extra,
    input op_e beat_op,
    /* verilator lint_off UNUSEDSIGNAL */
    input decoded_t beat_decoded,
    /* verilator lint_on UNUSEDSIGNAL */
    // Those that wait for one
    input logic hold,
    input logic load_valid,  // an instruction was issued and has no beat yet
    input logic [WARP_BITS-1:0] load_warp,
    input logic memory_busy,
    input logic [WARPS-1:0] has_next,
    input logic [WARPS-1:0] next_is_memory,
    input logic [WARPS-1:0] waits_memory,
    input logic [WARPS-1:0] waits_math,
    input logic [WARPS-1:0] waits_other,
    // The warps
    input logic [WARPS-1:0] resident,
    input logic start,
    input logic [WARP_BITS-1:0] start_slot,
    input logic decode_valid,
    input logic decode_legal,
    input logic [WARP_BITS-1:0] decode_warp,
    input op_e decode_op,
    input logic decode_is_branch,
    // The memory unit
    input logic blocked,  // it has a result, and the pipeline writes now
    input lsu_events_t lsu_events,
    output events_t events
);
  // All inputs of one cycle. Two registers one after the other, so that the parts of the core that this
  // unit watches can stand far from it and from each other.
  typedef struct packed {
    logic launched;
    logic running;
    logic load;
    logic beat_valid;
    logic beat_extra;
    op_e beat_op;
    decoded_t beat_decoded;
    logic hold;
    logic load_valid;
    logic [WARP_BITS-1:0] load_warp;
    logic memory_busy;
    logic [WARPS-1:0] has_next;
    logic [WARPS-1:0] next_is_memory;
    logic [WARPS-1:0] waits_memory;
    logic [WARPS-1:0] waits_math;
    logic [WARPS-1:0] waits_other;
    logic [WARPS-1:0] resident;
    logic start;
    logic [WARP_BITS-1:0] start_slot;
    logic decode_valid;
    logic decode_legal;
    logic [WARP_BITS-1:0] decode_warp;
    op_e decode_op;
    logic decode_is_branch;
    logic blocked;
    lsu_events_t lsu_events;
  } seen_t;
  seen_t early, seen;
  always_ff @(posedge clk) seen <= early;
  always_ff @(posedge clk)
    early <= '{
        launched: launched,
        running: running,
        load: load,
        beat_valid: beat_valid,
        beat_extra: beat_extra,
        beat_op: beat_op,
        beat_decoded: beat_decoded,
        hold: hold,
        load_valid: load_valid,
        load_warp: load_warp,
        memory_busy: memory_busy,
        has_next: has_next,
        next_is_memory: next_is_memory,
        waits_memory: waits_memory,
        waits_math: waits_math,
        waits_other: waits_other,
        resident: resident,
        start: start,
        start_slot: start_slot,
        decode_valid: decode_valid,
        decode_legal: decode_legal,
        decode_warp: decode_warp,
        decode_op: decode_op,
        decode_is_branch: decode_is_branch,
        blocked: blocked,
        lsu_events: lsu_events
    };

  // What each warp has decoded last. It says why there is no next instruction.
  typedef enum logic [1:0] {
    AFTER_OTHER,
    AFTER_BRANCH,
    AFTER_BARRIER,
    AFTER_EXIT
  } last_e;
  last_e [WARPS-1:0] last;
  always_ff @(posedge clk) begin
    if (seen.decode_valid && seen.decode_legal)
      case (seen.decode_op)
        OP_BAR: last[seen.decode_warp] <= AFTER_BARRIER;
        OP_EXIT: last[seen.decode_warp] <= AFTER_EXIT;
        default: last[seen.decode_warp] <= seen.decode_is_branch ? AFTER_BRANCH : AFTER_OTHER;
      endcase
    if (seen.start) last[seen.start_slot] <= AFTER_OTHER;
  end

  // What the next instruction of each warp waits for, or has waited for if it can run now. It takes a
  // few cycles from there to the first beat, and those belong to the wait, too.
  typedef enum logic [2:0] {
    FOR_SLOT,
    FOR_MATH,
    FOR_INTEGER,
    FOR_BRANCH,
    FOR_FETCH,
    FOR_MEMORY,
    FOR_BARRIER,
    FOR_NOTHING  // it could run at once
  } reason_e;
  localparam int unsigned REASONS = 8;

  // First step. The inputs go into registers, and each warp gets its reason.
  logic loaded, was_on_its_way, was_issued, start_1, running_1, beat_1, hold_1, on_its_way_1;
  logic [WARPS-1:0] can_run_1, waiting_1;
  reason_e [WARPS-1:0] reason_1;
  reason_e issued_1;  // the reason of the instruction that is on its way
  access_state_e state_1;
  logic line_1, write_1, bus_busy_1, refetched_1;
  logic [3:0] lanes_1;
  cycle_e unit_1;
  // An instruction was issued in the cycle before, so `seen.load_warp` is new.
  assign was_issued = seen.load_valid && (loaded || !was_on_its_way);
  always_ff @(posedge clk) begin
    start_1 <= seen.launched && !rst;
    running_1 <= seen.running && !rst;
    loaded <= seen.load;
    was_on_its_way <= seen.load_valid && !rst;
    beat_1 <= seen.beat_valid;
    hold_1 <= seen.hold;
    on_its_way_1 <= seen.load_valid;
    if (was_issued) issued_1 <= reason_1[seen.load_warp];
    for (int w = 0; w < WARPS; w++) begin
      can_run_1[w] <= 1'b0;
      waiting_1[w] <= seen.resident[w];
      if (was_issued && seen.load_warp == WARP_BITS'(w)) reason_1[w] <= FOR_NOTHING;
      if (!seen.has_next[w] && last[w] == AFTER_EXIT) waiting_1[w] <= 1'b0;
      // Before the branch: if the entry for the next instruction still belongs to an access, the
      // warp waits for that, whatever the branch does.
      else if (seen.waits_memory[w]) reason_1[w] <= FOR_MEMORY;
      else if (!seen.has_next[w] && last[w] == AFTER_BRANCH) reason_1[w] <= FOR_BRANCH;
      else if (!seen.has_next[w] && last[w] == AFTER_BARRIER) reason_1[w] <= FOR_BARRIER;
      else if (seen.waits_math[w]) reason_1[w] <= FOR_MATH;
      else if (seen.waits_other[w]) reason_1[w] <= FOR_INTEGER;
      else if (!seen.has_next[w]) reason_1[w] <= FOR_FETCH;
      else if (seen.next_is_memory[w] && seen.memory_busy) reason_1[w] <= FOR_SLOT;
      else can_run_1[w] <= 1'b1;
    end

    if (seen.blocked) state_1 <= ACCESS_WRITE;
    else if (seen.lsu_events.atomic) state_1 <= ACCESS_ATOMIC;
    else if (seen.lsu_events.copying) state_1 <= seen.lsu_events.line_ready ? ACCESS_COPY : ACCESS_LINE;
    else if (seen.lsu_events.queue_full) state_1 <= ACCESS_QUEUE;
    else if (seen.lsu_events.reading) state_1 <= seen.lsu_events.storing ? ACCESS_STORE : ACCESS_LOAD;
    else state_1 <= ACCESS_STAGES;
    lanes_1 <= seen.lsu_events.lanes;
    line_1 <= seen.lsu_events.line;
    write_1 <= seen.lsu_events.write;
    bus_busy_1 <= seen.lsu_events.bus_busy;
    refetched_1 <= seen.lsu_events.refetched;

    if (seen.beat_extra) unit_1 <= CYCLE_OPERAND;
    else if (seen.beat_decoded.is_load || seen.beat_decoded.is_store || seen.beat_decoded.is_atomic)
      unit_1 <= CYCLE_MEMORY;
    else if (seen.beat_decoded.is_branch || seen.beat_decoded.is_jump || seen.beat_op == OP_EXIT)
      unit_1 <= CYCLE_CONTROL;
    else
      case (seen.beat_decoded.unit)
        UNIT_INTEGER: unit_1 <= CYCLE_INTEGER;
        UNIT_MULTIPLY: unit_1 <= CYCLE_MULTIPLY;
        UNIT_F16: unit_1 <= CYCLE_F16;
        default: unit_1 <= CYCLE_SFU;
      endcase
  end

  // The first beat comes one cycle after `seen.load`.
  logic instruction_1, scalar_1, load_1, store_1, atomic_1;
  always_ff @(posedge clk) begin
    instruction_1 <= loaded;
    scalar_1 <= seen.beat_decoded.scalar;
    load_1 <= seen.beat_decoded.is_load;
    store_1 <= seen.beat_decoded.is_store && !seen.beat_decoded.is_launch;
    atomic_1 <= seen.beat_decoded.is_atomic;
  end

  // Second step: the reasons of all warps that could go on next
  logic stopped, held;  // by `seen.hold`, up to the next beat
  assign stopped = !beat_1 && (hold_1 || held && on_its_way_1);
  logic [REASONS-1:0] found, found_2;
  logic beat_2, hold_2;
  cycle_e unit_2;
  access_state_e state_2;
  events_t events_2;
  always_comb begin
    found = '0;
    if (on_its_way_1) found[issued_1] = 1'b1;
    else
      for (int w = 0; w < WARPS; w++)
        if (waiting_1[w] && (can_run_1[w] || can_run_1 == '0)) found[reason_1[w]] = 1'b1;
  end
  always_ff @(posedge clk) begin
    held <= stopped;
    found_2 <= found;
    beat_2 <= beat_1;
    hold_2 <= stopped;
    unit_2 <= unit_1;
    state_2 <= state_1;
    events_2 <= '{
        start: start_1,
        running: running_1,
        kind: CYCLE_EMPTY,
        in_memory: 1'b0,
        state: ACCESS_STAGES,
        instruction: instruction_1,
        scalar: instruction_1 && scalar_1,
        load: instruction_1 && load_1,
        store: instruction_1 && store_1,
        atomic: instruction_1 && atomic_1,
        lanes: lanes_1,
        line: line_1,
        write: write_1,
        bus_busy: bus_busy_1,
        refetched: refetched_1
    };
  end

  // Third step: one kind for the cycle
  cycle_e kind;
  always_comb begin
    if (beat_2) kind = unit_2;
    else if (hold_2) kind = CYCLE_WRITE;
    else if (found_2[FOR_MATH]) kind = CYCLE_WAIT_MATH;
    else if (found_2[FOR_INTEGER]) kind = CYCLE_WAIT_INTEGER;
    else if (found_2[FOR_SLOT]) kind = CYCLE_SLOTS;
    else if (found_2[FOR_BRANCH]) kind = CYCLE_WAIT_BRANCH;
    else if (found_2[FOR_FETCH]) kind = CYCLE_WAIT_FETCH;
    else if (found_2[FOR_MEMORY]) kind = CYCLE_WAIT_MEMORY;
    else if (found_2[FOR_BARRIER]) kind = CYCLE_WAIT_BARRIER;
    else if (found_2[FOR_NOTHING]) kind = CYCLE_ISSUE;
    else kind = CYCLE_EMPTY;
  end
  always_ff @(posedge clk) begin
    events <= events_2;
    events.kind <= kind;
    events.in_memory <= kind inside {CYCLE_WRITE, CYCLE_SLOTS, CYCLE_WAIT_MEMORY};
    events.state <= state_2;
  end
endmodule
