// Counts what the core does during a launch, so that the host can see what limited it. The counters
// start at 0 with each launch, stop at its end, and keep their values until the next one. What a kernel has
// launched adds to them.
//
// They are registers of the host, from FIRST on: one for each cycle_e, one for each access_state_e,
// and then the events in the order of `counted`. shader/counters.py has the same list.
//
// A counter of 32 bits for each would need so much space that the core gets slower. So only the low
// bits count here, and one after the other is added to its total in a block RAM. That goes on until
// all are added, less than 100 cycles after the end of a launch. Then the host can read the RAM.

module perf_counters
  import core_pkg::*;
#(
    parameter int unsigned FIRST = 25
) (
    input logic clk,
    input logic rst,
    input events_t events,
    input logic is_child,  // a kernel has launched what runs now
    input logic [5:0] reg_index,
    output logic [31:0] reg_data  // one cycle after `reg_index`. 0 during a launch, or if it is no counter
);
  localparam int unsigned KINDS = 32'(CYCLE_EMPTY) + 1;
  localparam int unsigned STATES = 32'(ACCESS_WRITE) + 1;
  localparam int unsigned EVENTS = 10;
  localparam int unsigned COUNTERS = KINDS + STATES + EVENTS;
  localparam int unsigned LANES_AT = KINDS + STATES + 5;  // the only one that counts several at once

  logic [EVENTS-1:0] counted;
  assign counted = {
    events.refetched,
    events.bus_busy,
    events.write,
    events.line,
    1'b0,  // events.lanes
    events.atomic,
    events.store,
    events.load,
    events.scalar,
    events.instruction
  };

  // Each counter is visited every COUNTERS cycles, so it never gets further than that.
  localparam int unsigned LOW_BITS = $clog2(COUNTERS + 1);
  localparam int unsigned LANES_BITS = $clog2(WARP_SIZE * COUNTERS + 1);
  localparam int unsigned SETTLE = 2 * COUNTERS;

  logic clear, busy, is_counter;
  logic [COUNTERS-1:0] add;
  logic [COUNTERS-1:0][LOW_BITS-1:0] low;
  logic [3:0] add_lanes;
  logic [LANES_BITS-1:0] low_lanes;
  logic [5:0] visit, first_left;
  logic [$clog2(SETTLE+1)-1:0] settle_left;
  logic [31:0] total;
  // What belongs to the total that the RAM reads: it comes two cycles after its address.
  logic [1:0][5:0] visited;
  logic [1:0][LANES_BITS-1:0] part;
  logic [1:0] fresh, adds;

  always_ff @(posedge clk) begin
    clear <= events.start && !is_child;
    for (int n = 0; n < KINDS; n++) add[n] <= events.running && 32'(events.kind) == n;
    for (int n = 0; n < STATES; n++)
      add[KINDS+n] <= events.running && events.in_memory && 32'(events.state) == n;
    for (int n = 0; n < EVENTS; n++) add[KINDS+STATES+n] <= events.running && counted[n];

    add_lanes <= events.running ? events.lanes : '0;

    if (clear) low_lanes <= '0;
    else low_lanes <= (32'(visit) == LANES_AT ? '0 : low_lanes) + LANES_BITS'(add_lanes);
    for (int n = 0; n < COUNTERS; n++)
      if (clear) low[n] <= '0;
      else low[n] <= (32'(visit) == n ? '0 : low[n]) + LOW_BITS'(add[n]);

    // The first visit after the start of a launch replaces the old total.
    visit <= 32'(visit) == COUNTERS - 1 ? '0 : visit + 1;
    if (clear) first_left <= 6'(COUNTERS);
    else if (first_left != '0) first_left <= first_left - 1;
    if (clear || events.running) settle_left <= ($clog2(SETTLE + 1))'(SETTLE);
    else if (settle_left != '0) settle_left <= settle_left - 1;
    busy <= clear || settle_left != '0;  // from the first visit on

    visited <= {visited[0], visit};
    part <= {part[0], 32'(visit) == LANES_AT ? low_lanes : LANES_BITS'(low[visit])};
    fresh <= {fresh[0], first_left != '0};
    adds <= {adds[0], busy};
    is_counter <= !busy && 32'(reg_index) >= FIRST;
    if (rst) begin
      visit <= '0;
      first_left <= '0;
      settle_left <= '0;
      busy <= 1'b0;
    end
  end

  // Like rtl/ram_1r1w.sv, but the host reads in front of the output register.
  (* no_rw_check *) logic [31:0] totals[64];
  logic [31:0] read;
  always_ff @(posedge clk) begin
    if (adds[1]) totals[visited[1]] <= (fresh[1] ? '0 : total) + 32'(part[1]);
    read <= totals[busy?visit : 6'(32'(reg_index)-FIRST)];
    total <= read;
  end
  assign reg_data = is_counter ? read : '0;
endmodule
