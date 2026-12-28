// All memory accesses of the core: GLOB, CONST and LDS (DEC-078).
//
// Instructions are served strictly in order, one step per cycle at best. A step is one lane. In LDS,
// except for atomic additions, it is a group: lanes of one beat that need different banks, or load
// the same word.
//
//   lane    pick the next lane or group            queue   wait for the lines that are on their way
//   check   alignment, limits                      data    copy a line, store, or read the memory
//   wait    physical address, a short queue
//   tag     read the tag of its line               read1, read2, align
//   compare is the line in the cache?              results of up to SLOTS instructions
//   act     request a line, or post a store
//
// GLOB and CONST share one cache, with one half for each. CONST is direct-mapped, and GLOB may have two
// ways. A store writes through and
// updates a line that is there, but does not fetch one. A load that misses requests its line at once
// and waits in the queue, so later loads can request theirs. Because memory answers in order, the
// order of all accesses is the order of the instructions.
//
// Atomic additions in LDS follow each other in every cycle. Each writes its sum 4 cycles after it has
// read, and one behind it that needs the sum earlier gets it directly. All other accesses to LDS wait
// until the sums are written.
//
// An atomic addition in GLOB reads the cache, and all accesses behind it wait for its sum. With
// SHARED, another core may have changed the word in memory. Then memory adds, and answers with the
// old value. This goes through the queue like a line of one word, and nothing waits for it.
//
// A LAUNCH is a store that does not touch the cache, and the memory port hands it to the command processor.
// Its operands change places at the entrance: const_base is the address, so it is checked like one, and the
// kernel and its grid are the data, of which all bits count.

module lsu
  import isa_pkg::*, core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET,
    parameter int unsigned SLOTS = 8,
    parameter bit SHARED = 1'b0,
    localparam int unsigned LANES = T.phys_lanes,
    localparam int unsigned SLOT_BITS = $clog2(SLOTS),
    localparam int unsigned BUS_WIDTH = T.mem_bus_width
) (
    input logic clk,
    input logic rst,
    input logic flush,  // a launch starts (ARCH-046)
    input logic [31:0] const_base,
    input logic [31:0] const_size,
    input logic [31:0] lds_bytes,
    // One beat arrives. The slots are used in turn.
    input logic push,
    input logic [SLOT_BITS-1:0] push_slot,
    input logic [2:0] push_beat,
    input logic push_last,
    input access_t push_access,
    input logic [WARP_SIZE-1:0] push_lanes,  // of the instruction
    input logic [LANES-1:0][31:0] push_addr,
    input logic [LANES-1:0][31:0] push_data,
    // One beat of the oldest instruction is finished
    output logic valid,
    input logic take,
    output logic [SLOT_BITS-1:0] slot,
    output logic [2:0] beat,
    output logic last,
    output logic [WARP_SIZE-1:0] lanes,  // of the instruction
    output logic [LANES-1:0][31:0] data,
    output logic [WARP_SIZE-1:0][31:0] all_addr,  // for the commit port only
    output logic [WARP_SIZE-1:0][31:0] all_data,
    output fault_e fault,  // the oldest access that is not finished cannot be done
    output logic [SLOT_BITS-1:0] fault_slot,
    output logic idle,  // memory has answered every request
    output lsu_events_t lsu_events,  // for the performance counters
    output logic mem_req_valid,
    input logic mem_req_ready,
    output logic mem_req_write,
    output logic mem_req_atomic,
    output logic mem_req_launch,
    output logic [31:0] mem_req_addr,
    output logic [BUS_WIDTH-1:0] mem_req_data,
    output logic [BUS_WIDTH/8-1:0] mem_req_strobe,
    input logic mem_resp_valid,
    output logic mem_resp_ready,
    input logic [BUS_WIDTH-1:0] mem_resp_data
);
  localparam int unsigned BEATS = WARP_SIZE / LANES;
  localparam int unsigned LANE_BITS = $clog2(WARP_SIZE);
  localparam int unsigned LINE_BYTES = T.coalesce_line_bytes;
  localparam int unsigned LINE_BITS = $clog2(LINE_BYTES);
  localparam int unsigned LINE_WORDS = LINE_BYTES / 4;
  localparam int unsigned LINE_REQUESTS = LINE_BYTES / (BUS_WIDTH / 8);
  localparam int unsigned HALF_BYTES = T.l1_mode == L1_MODE_DM_4KB ? 4096 : 2048;
  localparam int unsigned HALF_BITS = $clog2(HALF_BYTES);
  localparam int unsigned WAYS = T.l1_mode == L1_MODE_SA_4KB ? 2 : 1;  // of the half for GLOB
  localparam int unsigned SETS = 2 * HALF_BYTES / LINE_BYTES;  // of both halves
  localparam int unsigned SET_BITS = $clog2(SETS);
  localparam int unsigned TAG_BITS = 32 - HALF_BITS;
  localparam int unsigned LDS_BITS = $clog2(T.lds_bytes);
  localparam int unsigned BANKS = T.lds_banks;  // of LDS, each with 32 bits: address / 4 % BANKS
  localparam int unsigned BANK_BITS = $clog2(BANKS);
  localparam int unsigned ROW_BITS = LDS_BITS - 2 - BANK_BITS;
  localparam int unsigned BUS_BITS = $clog2(BUS_WIDTH / 8);
  localparam int unsigned FILLS = 4;  // lines on their way
  localparam int unsigned FILL_WORDS = FILLS * LINE_REQUESTS;
  localparam int unsigned FILL_BITS = $clog2(FILL_WORDS);
  localparam int unsigned QUEUE = 16;
  localparam int unsigned REQUESTS = 16;  // waiting for the bus
  localparam int unsigned ANSWERS = 32;  // on their way

  if (LINE_REQUESTS < 4 || LANES < 2 || LANES > WARP_SIZE || BANKS < 2
      || SHARED && BUS_WIDTH != 32) begin : g_unsupported
    $error("lsu: unsupported target");
  end

  typedef struct packed {
    logic [SLOT_BITS-1:0] slot;
    logic [LANE_BITS-1:0] lane;  // the first of a group
    logic [LANES-1:0] group;  // physical lanes that pass with this one, itself included
    logic [LANES-1:0][BANK_BITS-1:0] banks;  // that they need
    logic last;  // of its instruction
    logic none;  // no lane is active: there is no access
    access_t access;
    logic [31:0] addr;
    logic [31:0] data;
  } step_t;

  function automatic logic [3:0] bytes_of(mem_type_e element);
    case (element)
      MEM_U8, MEM_I8: return 4'b0001;
      MEM_U16, MEM_I16, MEM_F16: return 4'b0011;
      default: return 4'b1111;
    endcase
  endfunction

  // Puts the element into every place of the word where it could be stored. The strobe chooses one.
  function automatic logic [31:0] spread(logic [31:0] value, mem_type_e element);
    case (element)
      MEM_U8, MEM_I8: return {4{value[7:0]}};
      MEM_U16, MEM_I16, MEM_F16: return {2{value[15:0]}};
      default: return value;
    endcase
  endfunction

  // Cuts a value to its element and extends it to 32 bits.
  function automatic logic [31:0] extend(logic [31:0] value, mem_type_e element);
    case (element)
      MEM_U8: return 32'(value[7:0]);
      MEM_I8: return 32'(signed'(value[7:0]));
      MEM_U16, MEM_F16: return 32'(value[15:0]);
      MEM_I16: return 32'(signed'(value[15:0]));
      default: return value;
    endcase
  endfunction

  logic advance;  // the stages tag to act move on
  logic feed;  // the stages before them move on
  logic atomic_done;

  // Instructions that arrive ----------------------------------------------------------------------

  logic [$bits(access_t)+WARP_SIZE-1:0] headers[SLOTS];
  logic [SLOT_BITS:0] arrived, taken;  // instructions so far
  access_t next_access, access;
  logic [WARP_SIZE-1:0] next_lanes, next_first, pending, active;  // pending: only the first of each group
  logic [SLOT_BITS-1:0] lane_slot;
  logic lane_valid, lane_last;
  logic [LANE_BITS-1:0] lane;
  logic [LANES-1:0][31:0] beat_addr, beat_data;

  assign {next_access, next_lanes} = headers[SLOT_BITS'(taken)];
  assign lane_last = (pending & (pending - 1)) == '0;

  always_comb begin
    lane = '0;
    for (int n = WARP_SIZE - 1; n >= 0; n--) if (pending[n]) lane = LANE_BITS'(n);
  end

  for (genvar n = 0; n < LANES; n++) begin : g_beats
    logic [63:0] beats[SLOTS*BEATS];
    always_ff @(posedge clk)
      if (push)
        beats[32'(push_slot)*BEATS+32'(push_beat)] <= n == 0 && push_access.launch
            ? {push_data[n], push_addr[n]} : {push_addr[n], push_data[n]};
    assign {beat_addr[n], beat_data[n]} = beats[32'(lane_slot)*BEATS+32'(lane)/LANES];
  end

  // Groups ----------------------------------------------------------------------------------------
  //
  // One cycle after a beat has arrived, its lanes are divided into groups. All have the same lds_base,
  // so whether two lanes clash does not depend on it. A lane goes with the first group in which it
  // clashes with no other. Lanes that store to one word clash, so they do so in their order.

  localparam int unsigned PAIRS = LANES * (LANES - 1) / 2;
  function automatic int unsigned pair_of(int unsigned first, int unsigned second);  // first < second
    return second * (second - 1) / 2 + first;
  endfunction

  // What each lane does in LDS
  typedef struct packed {
    logic [ROW_BITS-1:0] row;  // of its bank
    logic [1:0] offset;
    logic [31:0] data;
    logic [3:0] strobe;
  } lds_lane_t;

  logic fresh, clash_always;
  logic [SLOT_BITS-1:0] fresh_slot;
  logic [2:0] fresh_beat;
  logic [LANES-1:0] fresh_lanes, fresh_first;
  logic [LANES-1:0][LDS_BITS-3:0] fresh_addr;  // words
  logic [LDS_BITS-3:0] fresh_base;
  logic [PAIRS-1:0] clash, fresh_together;  // together: the first of the pair is the first of the group
  logic [LANES-1:0][LANES-1:0] members;  // [first][lane]

  assign clash_always = push_access.space != LD_LDS || push_access.atomic;
  always_ff @(posedge clk) begin
    fresh <= push && !rst;
    fresh_slot <= push_slot;
    fresh_beat <= push_beat;
    fresh_lanes <= LANES'(push_lanes >> 32'(push_beat) * LANES);
    fresh_base <= (LDS_BITS - 2)'(push_access.lds_base >> 2);
    for (int n = 0; n < LANES; n++) begin
      fresh_addr[n] <= push_addr[n][LDS_BITS-1:2];
      for (int m = 0; m < n; m++)
        clash[pair_of(m, n)] <= clash_always
            || push_addr[m][2+:BANK_BITS] == push_addr[n][2+:BANK_BITS]
            && (push_access.store || push_addr[m][LDS_BITS-1:2] != push_addr[n][LDS_BITS-1:2]);
    end
  end

  always_comb begin
    logic placed, fits;
    members = '0;
    fresh_together = '0;
    for (int n = 0; n < LANES; n++) begin
      placed = !fresh_lanes[n];
      for (int m = 0; m < n; m++) begin
        fits = members[m][m];
        for (int k = m; k < n; k++) if (members[m][k] && clash[pair_of(k, n)]) fits = 1'b0;
        if (fits && !placed) begin
          members[m][n] = 1'b1;
          fresh_together[pair_of(m, n)] = 1'b1;
          placed = 1'b1;
        end
      end
      members[n][n] = !placed;
      fresh_first[n] = !placed;
    end
  end

  logic [SLOTS-1:0][BEATS-1:0][LANES-1:0] first_lanes;
  logic [PAIRS-1:0] togethers[SLOTS*BEATS];
  logic [PAIRS-1:0] together;
  logic [LANES-1:0] lane_group;
  always_ff @(posedge clk)
    if (fresh) begin
      first_lanes[fresh_slot][$clog2(BEATS)'(fresh_beat)] <= fresh_first;
      togethers[32'(fresh_slot)*BEATS+32'(fresh_beat)] <= fresh_together;
    end
  assign together = togethers[32'(lane_slot)*BEATS+32'(lane)/LANES];

  always_comb begin
    // The last beat may have arrived just now. What is old belongs to beats that did not come.
    next_first = first_lanes[SLOT_BITS'(taken)];
    if (fresh && fresh_slot == SLOT_BITS'(taken))
      next_first[32'(fresh_beat)*LANES+:LANES] = fresh_first;
    next_first &= next_lanes;
    lane_group = '0;
    for (int n = 0; n < LANES; n++) begin
      if (n == 32'(lane) % LANES) lane_group[n] = pending != '0;
      for (int m = 0; m < n; m++)
        if (m == 32'(lane) % LANES && together[pair_of(m, n)]) lane_group[n] = 1'b1;
    end
  end

  // A second copy of the beats, with physical addresses. Groups read it behind the queue, so that the
  // queues hold one address and not one for each lane.
  lds_lane_t [LANES-1:0] queued_lanes;  // of the oldest step in the queue
  logic [$clog2(SLOTS*BEATS)-1:0] queued_beat;
  for (genvar n = 0; n < LANES; n++) begin : g_lds_beats
    logic [ROW_BITS-1:0] rows[SLOTS*BEATS];
    logic [37:0] stores[SLOTS*BEATS];
    /* verilator lint_off UNUSEDSIGNAL */
    logic [LDS_BITS-3:0] physical;  // `banks` of the step has the low bits
    /* verilator lint_on UNUSEDSIGNAL */
    assign physical = fresh_base + fresh_addr[n];
    always_ff @(posedge clk) begin
      if (push)
        stores[32'(push_slot)*BEATS+32'(push_beat)] <= {
          push_addr[n][1:0],
          spread(push_data[n], push_access.element),
          bytes_of(push_access.element) << push_addr[n][1:0]
        };
      if (fresh)
        rows[32'(fresh_slot)*BEATS+32'(fresh_beat)] <= physical[LDS_BITS-3-:ROW_BITS];
    end
    assign queued_lanes[n] = {rows[queued_beat], stores[queued_beat]};
  end

  step_t check, tag, compare, act;
  logic check_valid, tag_valid, compare_valid, act_valid;
  logic [LANES-1:0] checked;  // the lanes of `check` that must be right
  logic [LANES-1:0][31:0] check_addrs;

  always_ff @(posedge clk) begin
    if (push && push_last) begin
      headers[push_slot] <= {push_access, push_lanes};
      arrived <= arrived + 1;
    end
    if (feed) begin
      pending[lane] <= 1'b0;
      if (!lane_valid || lane_last) begin
        lane_valid <= arrived != taken;
        if (arrived != taken) taken <= taken + 1;
        lane_slot <= SLOT_BITS'(taken);
        access <= next_access;
        pending <= next_first;
        active <= next_lanes;
      end
      check_valid <= lane_valid;
      check.slot <= lane_slot;
      check.lane <= lane;
      check.group <= lane_group;
      check.banks <= '0;  // not known yet
      check.last <= lane_last;
      check.none <= pending == '0;
      check.access <= access;
      check.addr <= beat_addr[32'(lane)%LANES];
      check.data <= beat_data[32'(lane)%LANES];
      // The first group of a beat in LDS answers for all its lanes, so that the first wrong one counts.
      checked <= access.space == LD_LDS ? LANES'(active >> 32'(lane) / LANES * LANES) : lane_group;
      check_addrs <= beat_addr;
    end
    if (rst) begin
      arrived <= '0;
      taken <= '0;
      lane_valid <= 1'b0;
      check_valid <= 1'b0;
    end
  end

  // Check -----------------------------------------------------------------------------------------

  logic [2:0] size;
  logic [31:0] limit, offset_end;  // the last offset that is allowed
  logic too_small, limited;
  fault_e cause, tag_cause, compare_cause, act_cause;
  logic [3:0] tag_strobe, compare_strobe, act_strobe;
  logic hit, act_hit;
  logic hit_way, fill_way, act_way;  // which way has the line, gets it if it is missing, and either

  function automatic logic [2:0] size_of(mem_type_e element);
    return element inside {MEM_U8, MEM_I8} ? 3'd1 : element inside {MEM_U16, MEM_I16, MEM_F16} ? 3'd2 : 3'd4;
  endfunction

  // The limit is there with `check`.
  assign limit = access.space == LD_CONST ? const_size : lds_bytes;
  always_ff @(posedge clk)
    if (feed) begin
      offset_end <= limit - 32'(size_of(access.element));
      too_small <= limit < 32'(size_of(access.element));
      limited <= access.space != LD_GLOB;
    end

  always_comb begin
    size = size_of(check.access.element);
    cause = FAULT_NONE;
    for (int n = LANES - 1; n >= 0; n--)
      if (checked[n]) begin
        if ((check_addrs[n][1:0] & 2'(size - 1)) != '0) cause = FAULT_MISALIGNED;
        if (limited && (too_small || check_addrs[n] > offset_end))
          cause = check.access.space == LD_CONST ? FAULT_CONST_BOUNDS : FAULT_LDS_BOUNDS;
      end
  end

  // The short queue keeps the stall of the later stages away from the earlier ones.
  localparam int unsigned WAITING = 8;
  localparam int unsigned WAIT_BITS = $clog2(WAITING);
  logic [$bits(step_t)+$bits(fault_e)+3:0] waiting_steps[WAITING];
  logic [WAIT_BITS:0] wait_head, wait_tail;
  step_t located;
  fault_e located_cause;
  logic [3:0] located_strobe;
  logic located_valid;

  always_ff @(posedge clk) begin
    located <= check;
    case (check.access.space)
      LD_CONST: located.addr <= const_base + check.addr;
      LD_LDS: located.addr <= 32'(check.access.lds_base) + check.addr;
      default: ;
    endcase
    // An atomic addition is a single lane, and reads its value through physical lane 0.
    for (int n = 0; n < LANES; n++)
      located.banks[n] <= BANK_BITS'(check.access.lds_base >> 2)
          + (n == 0 && check.access.atomic ? check.addr[2+:BANK_BITS] : check_addrs[n][2+:BANK_BITS]);
    located.data <= spread(check.data, check.access.element);
    located_strobe <= bytes_of(check.access.element) << check.addr[1:0];
    located_cause <= cause;
    located_valid <= feed && check_valid && !rst;
    // Two places stay free for the steps that move while `feed` falls.
    feed <= wait_tail - wait_head < (WAIT_BITS + 1)'(WAITING - 2);
    if (located_valid) begin
      waiting_steps[WAIT_BITS'(wait_tail)] <= {located, located_cause, located_strobe};
      wait_tail <= wait_tail + 1;
    end
    if (advance) begin
      {tag, tag_cause, tag_strobe} <= waiting_steps[WAIT_BITS'(wait_head)];
      tag_valid <= wait_head != wait_tail;
      if (wait_head != wait_tail) wait_head <= wait_head + 1;
      compare <= tag;
      compare_strobe <= tag_strobe;
      compare_cause <= tag_cause;
      compare_valid <= tag_valid;
      act <= compare;
      act_strobe <= compare_strobe;
      act_cause <= compare_cause;
      act_valid <= compare_valid;
      act_hit <= hit;
      act_way <= hit ? hit_way : fill_way;
    end
    if (rst) begin
      wait_head <= '0;
      wait_tail <= '0;
      feed <= 1'b0;
      tag_valid <= 1'b0;
      compare_valid <= 1'b0;
      act_valid <= 1'b0;
    end
  end

  // Tags ------------------------------------------------------------------------------------------

  // In LUTs, because the output of a block RAM comes too late for a comparison.
  (* ram_style = "distributed" *) logic [TAG_BITS:0] tags[SETS];  // {valid, tag}
  logic [TAG_BITS:0] found;
  logic [SET_BITS:0] flushed;
  logic flushing, allocate, allocated;
  logic [SET_BITS-1:0] act_set;

  function automatic logic [SET_BITS-1:0] set_of(ld_space_e space,
                                                 logic [HALF_BITS-1:LINE_BITS] line);
    return {space == LD_CONST, line};
  endfunction

  logic hit_first;
  assign hit_first = found == {1'b1, compare.addr[31:HALF_BITS]}
      && !(T.l1_mode == L1_MODE_BYPASS && compare.access.space == LD_GLOB);

  assign act_set = set_of(act.access.space, act.addr[HALF_BITS-1:LINE_BITS]);
  assign flushing = !flushed[SET_BITS];
  always_ff @(posedge clk) begin
    // `act` requests a line for 4 cycles or more, so it is still there one cycle after `allocate`.
    allocated <= allocate && !rst;
    if (flushing || allocated && !act_way)
      tags[flushing?SET_BITS'(flushed) : act_set] <= {!flushing, act.addr[31:HALF_BITS]};
    if (advance) found <= tags[set_of(tag.access.space, tag.addr[HALF_BITS-1:LINE_BITS])];
    else if (allocated && !act_way && act_set == set_of(compare.access.space, compare.addr[HALF_BITS-1:LINE_BITS]))
      found <= {1'b1, act.addr[31:HALF_BITS]};  // the access behind it saw the old tag
    if (flushing) flushed <= flushed + 1;
    if (flush || rst) flushed <= '0;
  end

  // The second way of GLOB. A miss fills the way that its set has not filled last. This is as good as
  // the way that was not used last, and hits have nothing to write (DEC-105).
  logic [TAG_BITS:0] found_second;
  if (WAYS == 2) begin : g_ways
    typedef logic [HALF_BITS-1:LINE_BITS] line_t;
    (* ram_style = "distributed" *) logic [TAG_BITS:0] tags_second[SETS/2];
    (* ram_style = "distributed" *) logic fill_ways[SETS/2];
    logic hit_second;
    line_t act_line, compare_line;
    assign act_line = act.addr[HALF_BITS-1:LINE_BITS];
    assign compare_line = compare.addr[HALF_BITS-1:LINE_BITS];
    always_ff @(posedge clk) begin
      if (flushing || allocated && act_way)
        tags_second[flushing?line_t'(flushed) : act_line] <= {!flushing, act.addr[31:HALF_BITS]};
      if (allocated && act.access.space == LD_GLOB) fill_ways[act_line] <= !act_way;
      if (advance) found_second <= tags_second[tag.addr[HALF_BITS-1:LINE_BITS]];
      else if (allocated && act_way && act_line == compare_line)
        found_second <= {1'b1, act.addr[31:HALF_BITS]};
    end
    assign hit_second = found_second == {1'b1, compare.addr[31:HALF_BITS]}
        && compare.access.space == LD_GLOB;
    assign hit = hit_first || hit_second;
    assign hit_way = hit_second;
    assign fill_way = compare.access.space == LD_GLOB && fill_ways[compare_line];
  end else begin : g_direct
    assign found_second = '0;
    assign hit = hit_first;
    assign hit_way = 1'b0;
    assign fill_way = 1'b0;
  end

  // For the counters only: the line that each set has lost last. If a miss fetches just that one, two
  // lines take turns in the set, and the cache does not help either of them.
  (* ram_style = "distributed" *) logic [TAG_BITS:0] victims[SETS];  // {valid, tag}
  logic [TAG_BITS:0] replaced;  // what the set of `act` had before
  logic [SET_BITS-1:0] victim_set;
  logic refetched;
  assign victim_set = flushing ? SET_BITS'(flushed) : act_set;
  always_ff @(posedge clk) begin
    if (advance) replaced <= fill_way ? found_second : found;
    if (flushing || allocated) victims[victim_set] <= flushing ? '0 : replaced;
    refetched <= allocated && victims[victim_set] == {1'b1, act.addr[31:HALF_BITS]};
  end

  // Act -------------------------------------------------------------------------------------------

  logic is_cached, miss, remote, needs_request, stopped;  // remote: memory adds
  logic [$clog2(LINE_REQUESTS)-1:0] requested;  // words of the line
  logic last_request, waiting;  // for the atomic addition
  logic enqueue, queue_ready, request_ready, request_valid, fill_ready;
  logic [$clog2(FILLS):0] fills;

  // What `act` has to do, decided one stage before, because it stalls all stages up to here.
  logic compare_cached, compare_remote, has_cause, is_atomic_act;
  assign compare_remote = SHARED && compare.access.atomic && compare_cached;
  assign compare_cached = compare.access.space != LD_LDS && !compare.none;
  always_ff @(posedge clk)
    if (advance) begin
      is_cached <= compare_cached;
      miss <= compare_cached && !compare.access.store && !compare_remote && !hit;
      remote <= compare_remote;
      needs_request <= compare_cached && (compare.access.store || compare_remote || !hit);
      is_atomic_act <= compare.access.atomic && compare_cached && !compare_remote;
      has_cause <= compare_cause != FAULT_NONE;
    end
  assign stopped = act_valid && has_cause;
  assign last_request = !miss || requested == '1;
  assign fill_ready = fills < ($clog2(FILLS) + 1)'(FILLS) || requested != '0;
  assign request_valid = act_valid && !stopped && !waiting && needs_request && fill_ready
      && (queue_ready || requested != '0);
  // A miss enters the queue with its first request.
  assign enqueue = act_valid && !stopped && !waiting && requested == '0 && queue_ready
      && (!needs_request || request_ready && fill_ready);
  assign allocate = enqueue && miss;

  always_comb begin
    if (!act_valid) advance = 1'b1;
    else if (stopped) advance = 1'b0;
    else if (waiting) advance = atomic_done;
    else if (is_atomic_act) advance = 1'b0;
    else if (needs_request) advance = request_valid && request_ready && last_request;
    else advance = queue_ready;
    if (flushing) advance = 1'b0;
  end

  always_ff @(posedge clk) begin
    if (miss && request_valid && request_ready) requested <= requested + 1;
    if (act_valid && is_atomic_act && !waiting && !stopped
        && (miss ? request_valid && request_ready && last_request : enqueue))
      waiting <= 1'b1;
    if (atomic_done) waiting <= 1'b0;
    if (rst) begin
      requested <= '0;
      waiting <= 1'b0;
    end
  end

  assign fault = stopped ? act_cause : FAULT_NONE;
  assign fault_slot = act.slot;

  // Requests to memory ----------------------------------------------------------------------------

  typedef struct packed {
    logic write;
    logic atomic;
    logic launch;
    logic [29:0] word;  // address / 4
    logic [31:0] data;
    logic [3:0] strobe;
  } request_t;

  request_t requests[REQUESTS];
  request_t request, sent;
  logic [$clog2(REQUESTS):0] request_head, request_tail;
  logic atomic_request, request_push;
  logic [$clog2(ANSWERS):0] answers_left;

  // While an atomic addition writes its sum, `act` waits for it.
  assign request_push = (request_valid || atomic_request) && request_ready;
  assign sent = requests[$clog2(REQUESTS)'(request_head)];
  assign mem_req_valid = request_head != request_tail && answers_left != '0;
  assign mem_req_write = sent.write;
  assign mem_req_atomic = sent.atomic;
  assign mem_req_launch = sent.launch;
  assign mem_req_addr = {sent.word[29:BUS_BITS-2], BUS_BITS'(0)};
  if (BUS_WIDTH == 32) begin : g_narrow
    assign mem_req_data = sent.data;
    assign mem_req_strobe = sent.strobe;
  end else begin : g_wide
    assign mem_req_data = {BUS_WIDTH / 32{sent.data}};
    assign mem_req_strobe = (BUS_WIDTH/8)'(sent.strobe) << {sent.word[BUS_BITS-3:0], 2'd0};
  end

  // Every request has one answer. That of a write says only that it is done.
  logic answers[ANSWERS];  // whether it is a line
  logic [$clog2(ANSWERS)-1:0] answer_head, answer_tail;
  logic sending, answered;
  assign sending = mem_req_valid && mem_req_ready;
  assign answered = mem_resp_valid && mem_resp_ready;
  assign mem_resp_ready = 1'b1;
  assign idle = request_head == request_tail && answers_left == ($clog2(ANSWERS) + 1)'(ANSWERS);

  always_ff @(posedge clk) begin
    if (request_push) begin
      requests[$clog2(REQUESTS)'(request_tail)] <= request;
      request_tail <= request_tail + 1;
    end
    // Counts what leaves one cycle late, so that nothing waits for the bus.
    request_ready <= request_tail - request_head < ($clog2(REQUESTS) + 1)'(REQUESTS - 1);
    if (sending) begin
      request_head <= request_head + 1;
      answers[answer_tail] <= !sent.write;
      answer_tail <= answer_tail + 1;
    end
    if (answered) answer_head <= answer_head + 1;
    answers_left <= answers_left + ($clog2(ANSWERS) + 1)'(answered)
        - ($clog2(ANSWERS) + 1)'(sending);
    if (rst) begin
      request_head <= '0;
      request_tail <= '0;
      answer_head <= '0;
      answer_tail <= '0;
      answers_left <= ($clog2(ANSWERS) + 1)'(ANSWERS);
    end
  end

  // Lines that have arrived
  logic [BUS_WIDTH-1:0] filled[FILL_WORDS];
  logic [FILL_BITS:0] fill_head, fill_tail;
  logic line_done, fill_take;
  always_ff @(posedge clk) begin
    if (answered && answers[answer_head]) begin
      filled[FILL_BITS'(fill_tail)] <= mem_resp_data;
      fill_tail <= fill_tail + 1;
    end
    if (fill_take) fill_head <= fill_head + 1;
    fills <= fills + ($clog2(FILLS) + 1)'(allocate || enqueue && remote) - ($clog2(FILLS) + 1)'(line_done);
    if (rst) begin
      fill_head <= '0;
      fill_tail <= '0;
      fills <= '0;
    end
  end

  // Queue -----------------------------------------------------------------------------------------

  typedef struct packed {
    step_t step;
    logic [3:0] strobe;
    logic in_lds;
    logic miss;
    logic remote;
    logic present;  // the line is in the cache, or will be
    logic way;  // there
  } entry_t;

  entry_t queue[QUEUE];
  entry_t entry, queued;
  logic [$clog2(QUEUE):0] queue_head, queue_tail;
  logic entry_valid, entry_done;
  lds_lane_t [LANES-1:0] entry_lanes;
  logic [BANKS-1:0][LANES-1:0] bank_lanes;  // that use each bank

  assign queued = queue[$clog2(QUEUE)'(queue_head)];
  assign queued_beat = $clog2(SLOTS * BEATS)'(32'(queued.step.slot) * BEATS + 32'(queued.step.lane) / LANES);

  always_ff @(posedge clk) begin
    if (enqueue) begin
      queue[$clog2(QUEUE)'(queue_tail)] <= '{
          step: act,
          strobe: act_strobe,
          in_lds: act.access.space == LD_LDS,
          miss: miss,
          remote: remote,
          present: is_cached && (act_hit || miss) && !act.access.launch,
          way: act_way
      };
      queue_tail <= queue_tail + 1;
    end
    queue_ready <= queue_tail - queue_head < ($clog2(QUEUE) + 1)'(QUEUE - 1);
    if (!entry_valid || entry_done) begin
      entry <= queued;
      entry_lanes <= queued_lanes;
      for (int b = 0; b < BANKS; b++)
        for (int n = 0; n < LANES; n++)
          bank_lanes[b][n] <= queued.step.group[n] && 32'(queued.step.banks[n]) == b;
      entry_valid <= queue_head != queue_tail;
      if (queue_head != queue_tail) queue_head <= queue_head + 1;
    end
    if (rst) begin
      queue_head <= '0;
      queue_tail <= '0;
      entry_valid <= 1'b0;
    end
  end

  // Data ------------------------------------------------------------------------------------------

  typedef enum logic [1:0] {
    NEW,  // the line may have to be copied first
    COPIED,
    ADDING,  // an atomic addition waits for the old value
    ADDED  // and writes the sum
  } phase_e;

  phase_e phase;
  logic [$clog2(LINE_WORDS)-1:0] copied;
  logic copying, reading, line_ready, fetching;  // the old value that memory sends
  // One more bit than a half needs, and one for the way
  logic [HALF_BITS-3+WAYS:0] cache_word, cache_write_word;
  logic [LDS_BITS-3:0] lds_word;
  logic [3:0] cache_we;
  logic lds_store;
  logic [31:0] write_word, cache_data, fill_word, sum;
  logic [BANKS-1:0][31:0] lds_data;
  logic is_atomic, is_store, added;  // is_atomic: in the cache

  step_t read1, read2;
  /* verilator lint_off UNUSEDSIGNAL */
  step_t aligned;
  /* verilator lint_on UNUSEDSIGNAL */
  logic read1_valid, read2_valid, aligned_valid, read1_in_lds, read2_in_lds;
  logic read1_remote, read2_remote, aligned_remote;
  logic [LANES-1:0][1:0] read1_offsets, read2_offsets;  // of the bytes in their word
  logic [LANES-1:0][BANKS-1:0] read2_banks;  // the bank of each lane, or none
  logic [LANES-1:0][31:0] words, values;  // of the lanes of `read2` and `aligned`

  assign is_store = entry.step.access.store && !entry.step.none;
  assign is_atomic = entry.step.access.atomic && !entry.step.none && !entry.remote && !entry.in_lds;

  // Atomic additions in LDS, by what they do in this cycle. The last one has written its sum.
  typedef struct packed {
    logic valid;
    logic [LDS_BITS-3:0] word;
  } addition_t;
  addition_t lds_read1, lds_read2, lds_add, lds_write, lds_written;
  logic lds_atomic, adding, held;
  logic same_1, same_2, same_3, same_4, add_same_1;  // the word of the addition 1 to 4 cycles before
  logic [31:0] addend, sum_1, sum_2, old;  // sum_1 and sum_2: the sums before `sum`
  assign lds_atomic = entry.step.access.atomic && !entry.step.none && entry.in_lds;
  assign adding = lds_read1.valid || lds_read2.valid || lds_add.valid || lds_write.valid;
  // Atomic additions in GLOB use the same adder.
  assign held = adding && !lds_atomic && !entry.step.none
      && (entry.in_lds || entry.step.access.atomic);
  assign copying = entry_valid && entry.miss && phase == NEW;
  assign line_ready = fill_head != fill_tail;
  assign fetching = entry_valid && entry.remote && phase == NEW && !held;
  assign line_done = line_ready && (copying && copied == '1 || fetching);
  assign reading = entry_valid && !held
      && (phase == COPIED || phase == NEW && !entry.miss && (!entry.remote || line_ready));
  assign cache_word = (HALF_BITS - 2 + WAYS)'({entry.way, entry.step.access.space == LD_CONST, entry.step.addr[HALF_BITS-1:2]});
  assign lds_word = entry.step.addr[LDS_BITS-1:2];

  if (BUS_WIDTH == 32) begin : g_fill_narrow
    assign fill_word = filled[FILL_BITS'(fill_head)];
    assign fill_take = (copying || fetching) && line_ready;
  end else begin : g_fill_wide
    localparam int unsigned PART_BITS = $clog2(BUS_WIDTH / 32);
    assign fill_word = 32'(filled[FILL_BITS'(fill_head)] >> {copied[PART_BITS-1:0], 5'd0});
    assign fill_take = copying && line_ready && copied[PART_BITS-1:0] == '1;
  end

  always_comb begin
    write_word = phase == ADDED ? sum : entry.step.data;
    cache_write_word = cache_word;
    cache_we = '0;
    lds_store = 1'b0;
    if (copying) begin
      write_word = fill_word;
      cache_write_word[$clog2(LINE_WORDS)-1:0] = copied;
      cache_we = {4{line_ready}};
    end else if (entry_valid && (!held && is_store || phase == ADDED && added)) begin
      // A store never misses and has nothing to wait for, so this is `reading`, but without the long way
      // from the queue of filled words.
      if (entry.in_lds) lds_store = 1'b1;
      else if (entry.present) cache_we = entry.strobe;
    end
  end

  always_ff @(posedge clk)
    if (!rst && entry_valid && is_store)
      assert (reading == !held)
      else $error("lsu: a store waits for memory");

  assign atomic_request = phase == ADDED && !entry.remote;
  assign atomic_done = atomic_request && request_ready;
  assign added = atomic_done || phase == ADDED && entry.remote;
  assign entry_done = added || reading && !is_atomic && !entry.remote;

  assign request = atomic_request ?
      '{write: 1'b1, atomic: 1'b0, launch: 1'b0, word: entry.step.addr[31:2], data: sum, strobe: 4'b1111}
      : remote ?
      '{write: 1'b0, atomic: 1'b1, launch: 1'b0, word: act.addr[31:2], data: act.data, strobe: '0}
      : miss ?
      '{write: 1'b0,
        atomic: 1'b0,
        launch: 1'b0,
        word: 30'({act.addr[31:LINE_BITS], requested}) << (BUS_BITS - 2),
        data: '0,
        strobe: '0}
      : '{write: 1'b1,
        atomic: 1'b0,
        launch: act.access.launch,
        word: act.addr[31:2],
        data: act.data,
        strobe: act_strobe};

  ram_1r1w #(
      .DEPTH(WAYS * 2 * HALF_BYTES / 4)
  ) cache (
      .we(cache_we),
      .waddr(cache_write_word),
      .wdata(write_word),
      .raddr(cache_word),
      .rdata(cache_data),
      .*
  );
  for (genvar b = 0; b < BANKS; b++) begin : g_bank
    logic [ROW_BITS-1:0] row;
    logic [31:0] stored;
    logic [3:0] strobe;
    // Lanes that share a bank load the same word, so it does no harm to combine their addresses.
    always_comb begin
      row = '0;
      stored = '0;
      strobe = '0;
      for (int n = 0; n < LANES; n++)
        if (bank_lanes[b][n]) begin
          row |= entry_lanes[n].row;
          stored |= entry_lanes[n].data;
          strobe |= entry_lanes[n].strobe;
        end
      if (!lds_store) strobe = '0;
      if (lds_write.valid) strobe = {4{32'(lds_write.word[BANK_BITS-1:0]) == b}};
    end
    ram_1r1w #(
        .DEPTH(T.lds_bytes / 4 / BANKS)
    ) lds (
        .we(strobe),
        .waddr(lds_write.valid ? lds_write.word[LDS_BITS-3-:ROW_BITS] : row),
        .wdata(lds_write.valid ? sum : stored),
        .raddr(row),
        .rdata(lds_data[b]),
        .*
    );
  end

  always_comb
    for (int n = 0; n < LANES; n++) begin
      words[n] = read2_in_lds ? '0 : read2_remote ? read2.data : cache_data;
      for (int b = 0; b < BANKS; b++) if (read2_banks[n][b]) words[n] |= lds_data[b];
    end

  assign old = add_same_1 ? sum : values[0];

  always_ff @(posedge clk) begin
    if (copying && line_ready) copied <= copied + 1;
    case (phase)
      NEW: if (fetching) phase <= line_ready ? ADDED : NEW;
      else if (line_done) phase <= COPIED;
      else if (reading && is_atomic) phase <= ADDING;
      COPIED: phase <= is_atomic ? ADDING : NEW;
      ADDING: if (aligned_valid && aligned.access.atomic && !aligned.none && !aligned_remote) phase <= ADDED;
      default: if (added) phase <= NEW;
    endcase
    read1_valid <= reading;
    read1 <= entry.step;
    if (entry.remote) read1.data <= fill_word;
    read1_in_lds <= entry.in_lds;
    read1_remote <= entry.remote;
    read2_remote <= read1_remote;
    aligned_remote <= read2_remote;
    read2_valid <= read1_valid;
    read2 <= read1;
    read2_in_lds <= read1_in_lds;
    aligned_valid <= read2_valid;
    aligned <= read2;
    for (int n = 0; n < LANES; n++) begin
      read1_offsets[n] <= entry.in_lds && !entry.step.access.atomic ? entry_lanes[n].offset
          : entry.step.addr[1:0];
      for (int b = 0; b < BANKS; b++)
        read2_banks[n][b] <= read1_in_lds && 32'(read1.banks[n]) == b;
      values[n] <= extend(words[n] >> {read2_offsets[n], 3'd0}, read2.access.element);
    end
    // The latest addition to the same word counts. That of the cycle before has no sum yet.
    if (lds_read2.valid && same_2) values[0] <= sum;
    else if (lds_read2.valid && same_3) values[0] <= sum_1;
    else if (lds_read2.valid && same_4) values[0] <= sum_2;
    read2_offsets <= read1_offsets;
    addend <= read2.data;
    add_same_1 <= lds_read2.valid && same_1;
    if (lds_add.valid || phase == ADDING) sum <= old + addend;
    else if (fetching) sum <= fill_word + entry.step.data;
    {sum_1, sum_2} <= {sum, sum_1};
    lds_read1 <= '{valid: reading && lds_atomic, word: lds_word};
    lds_read2 <= lds_read1;
    lds_add <= lds_read2;
    lds_write <= lds_add;
    lds_written <= lds_write;
    same_1 <= lds_read2.valid && lds_read2.word == lds_read1.word;
    same_2 <= lds_add.valid && lds_add.word == lds_read1.word;
    same_3 <= lds_write.valid && lds_write.word == lds_read1.word;
    same_4 <= lds_written.valid && lds_written.word == lds_read1.word;
    if (rst) begin
      copied <= '0;
      phase <= NEW;
      read1_valid <= 1'b0;
      read2_valid <= 1'b0;
      aligned_valid <= 1'b0;
      lds_read1.valid <= 1'b0;
      lds_read2.valid <= 1'b0;
      lds_add.valid <= 1'b0;
      lds_write.valid <= 1'b0;
    end
  end

  // Results ---------------------------------------------------------------------------------------

  logic [SLOT_BITS:0] complete, written;  // instructions so far
  /* verilator lint_off UNUSEDSIGNAL */
  access_t done_access;
  /* verilator lint_on UNUSEDSIGNAL */

  for (genvar n = 0; n < LANES; n++) begin : g_results
    logic [31:0] results[SLOTS*BEATS];
    always_ff @(posedge clk)
      if (aligned_valid && aligned.group[n])
        results[32'(aligned.slot)*BEATS+32'(aligned.lane)/LANES] <=
            n == 0 || aligned.access.atomic ? old : values[n];
    assign data[n] = results[32'(slot)*BEATS+32'(beat)];
  end

  assign slot = SLOT_BITS'(written);
  assign valid = complete != written;
  assign {done_access, lanes} = headers[slot];
  assign last = !done_access.wide || beat == 3'(BEATS - 1);

  always_ff @(posedge clk) begin
    if (aligned_valid && aligned.last) complete <= complete + 1;
    if (take) beat <= last ? '0 : beat + 1;
    if (take && last) written <= written + 1;
    if (rst) begin
      complete <= '0;
      written <= '0;
      beat <= '0;
    end
  end

  // Performance counters. The queue has at most one place left when it holds back a request.
  assign lsu_events = '{
      atomic: waiting || fetching && !line_ready || entry_valid && held,
      copying: copying,
      line_ready: line_ready,
      reading: reading,
      storing: is_store,
      queue_full: act_valid && needs_request
          && request_tail - request_head >= ($clog2(REQUESTS) + 1)'(REQUESTS - 2),
      lanes: enqueue ? 4'($countones(act.group)) : '0,
      line: allocate,
      write: request_push && request.write,
      bus_busy: mem_req_valid && !mem_req_ready,
      refetched: refetched
  };

  // What each lane did. Synthesis removes this, because only the commit port reads it.
  logic [WARP_SIZE-1:0][31:0] addr_log[SLOTS], data_log[SLOTS];
  logic [1:0][31:0] log_addend;
  logic [31:0] log_read1;
  lds_lane_t [2:0][LANES-1:0] log_lanes;
  always_ff @(posedge clk) begin
    log_read1  <= entry.step.data;
    log_addend <= {log_addend[0], log_read1};
    log_lanes  <= {log_lanes[1:0], entry_lanes};
  end
  always_ff @(posedge clk)
    for (int n = 0; n < LANES; n++)
      if (aligned_valid && aligned.group[n]) begin
        automatic logic [LANE_BITS-1:0] lane_n = LANE_BITS'(32'(aligned.lane) / LANES * LANES + n);
        /* verilator lint_off UNUSEDSIGNAL */
        automatic lds_lane_t own = log_lanes[2][n];
        /* verilator lint_on UNUSEDSIGNAL */
        automatic logic in_lds = aligned.access.space == LD_LDS;
        addr_log[aligned.slot][lane_n] <=
            in_lds ? 32'({own.row, aligned.banks[n], own.offset}) - 32'(aligned.access.lds_base)
            : aligned.addr;
        data_log[aligned.slot][lane_n] <=
            aligned.access.atomic ? old + log_addend[1]
            : !aligned.access.store ? values[n]
            : extend(in_lds ? own.data >> {own.offset, 3'd0}
                : log_addend[1] >> {aligned.addr[1:0], 3'd0}, aligned.access.element);
      end
  assign all_addr = addr_log[slot];
  assign all_data = data_log[slot];
endmodule
