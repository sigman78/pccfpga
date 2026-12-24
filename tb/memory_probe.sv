// Notes what holds back the memory unit (DEC-085). Like tb/core_probe.sv, it is bound into gpu_core
// from outside. With the plusarg +limits=FILE it writes `name value` lines at the end of each launch,
// after a line `launch`. All are cycles of the core, unless the name says something else.
//
// The limits are counted one by one, so several can hold in the same cycle.
//
// With +states=FILE it also writes what happens in each cycle, as lines `cycle beat hold slots unit`
// for each change. The cycles are those of tb/core_probe.sv, and `unit` is one of unit_e.

module memory_probe #(
    parameter int unsigned KINDS = 12,
    parameter int unsigned ANSWERS = 32
) (
    input logic clk,
    input logic launched,
    input logic launch_ready,
    input logic busy,  // a memory instruction was issued and is not finished
    input logic [KINDS-1:0] holds,  // in the order of NAMES
    input logic beat,  // the lanes start something
    input logic hold,  // results of the memory unit need a gap
    input logic backed,  // a request waits, and the queue has at most one place for it
    input logic delayed,  // a result of the memory unit cannot be written
    input logic sending,
    input logic sending_write,
    input logic answered
);
  localparam string NAMES[KINDS] = '{
      "slots",  // SLOTS instructions are not finished
      "waiting",  // WAITING lanes between check and tag
      "queue",  // QUEUE lanes wait for data
      "fills",  // FILLS lines are on their way
      "requests",  // REQUESTS wait for the bus
      "answers",  // ANSWERS requests have no answer
      "bus",  // the bus does not take a request
      "atomic",  // accesses wait behind an atomic addition
      "asking",  // the words of a line are requested
      "arriving",  // the oldest access waits for its line
      "copying",  // a line is copied into the cache
      "data"  // the oldest access gets or stores its data
  };

  // What the oldest access is doing
  typedef enum logic [2:0] {
    MOVING,  // none is there, or it passes the stages around the memory unit, which take fixed time
    ARRIVING,  // it waits for the next word of its line
    COPYING,  // a word of its line is copied into the cache
    SERVING,  // it gets or stores the data of a lane, and memory does not limit that
    ADDING,  // it is an atomic addition
    STUCK,  // none of these, and requests leave only as fast as memory takes them
    WRITING  // its result is there, but the pipeline writes now
  } unit_e;
  unit_e unit;
  always_comb begin
    unit = MOVING;
    if (delayed) unit = WRITING;
    else if (holds[7]) unit = ADDING;
    else if (holds[9]) unit = ARRIVING;
    else if (holds[10]) unit = COPYING;
    else if (backed) unit = STUCK;
    else if (holds[11]) unit = SERVING;
  end

  int states_file = 0, states_now;
  string states_path;
  logic [5:0] state, state_before;
  assign state = {beat, hold, holds[0], unit};
  initial if ($value$plusargs("states=%s", states_path)) states_file = $fopen(states_path, "w");
  final if (states_file != 0) $fclose(states_file);
  always @(posedge clk)
    if (states_file != 0) begin
      states_now <= launched ? 1 : states_now + 1;
      state_before <= state;
      if (launched) $fdisplay(states_file, "launch\n0 0 0 0 0");
      else if (state != state_before)
        $fdisplay(states_file, "%0d %0d %0d %0d %0d", states_now, beat, hold, holds[0], unit);
    end

  int file = 0;
  string path;
  initial if ($value$plusargs("limits=%s", path)) file = $fopen(path, "w");
  final if (file != 0) $fclose(file);

  logic running;
  int now, busy_cycles, reads, writes, latency_sum, latency_min, latency_max;
  int counts[KINDS];
  // When each request without an answer was sent, and whether it is a write
  int sent_at[ANSWERS];
  logic sent_write[ANSWERS];
  logic [$clog2(ANSWERS)-1:0] head, tail;
  int latency;
  assign latency = now - sent_at[head];

  always @(posedge clk)
    if (file != 0) begin
      now <= now + 1;
      if (sending) begin
        sent_at[tail] <= now;
        sent_write[tail] <= sending_write;
        tail <= tail + 1;
      end
      if (answered) head <= head + 1;
      if (launched) begin
        running <= 1'b1;
        {busy_cycles, reads, writes, latency_sum, latency_max} <= '0;
        latency_min <= 1_000_000;
        for (int n = 0; n < KINDS; n++) counts[n] <= 0;
      end else if (running) begin
        if (busy) busy_cycles <= busy_cycles + 1;
        for (int n = 0; n < KINDS; n++) if (holds[n]) counts[n] <= counts[n] + 1;
        if (sending && sending_write) writes <= writes + 1;
        if (sending && !sending_write) reads <= reads + 1;
        if (answered && !sent_write[head]) begin
          latency_sum <= latency_sum + latency;
          if (latency < latency_min) latency_min <= latency;
          if (latency > latency_max) latency_max <= latency;
        end
        if (launch_ready) begin
          running <= 1'b0;
          $fdisplay(file, "launch\nbusy %0d", busy_cycles);
          for (int n = 0; n < KINDS; n++) $fdisplay(file, "%s %0d", NAMES[n], counts[n]);
          $fdisplay(file, "read_requests %0d\nwrite_requests %0d", reads, writes);
          $fdisplay(file, "read_latency_sum %0d", latency_sum);
          $fdisplay(file, "read_latency_min %0d\nread_latency_max %0d", latency_min, latency_max);
        end
      end
    end
endmodule

bind gpu_core memory_probe memory_limits (
    .clk,
    .launched,
    .launch_ready,
    .busy(issued != '0),
    .holds({
      memory.reading,
      memory.copying && memory.line_ready,
      memory.copying && !memory.line_ready,
      memory.miss && memory.request_valid && memory.request_ready,
      memory.waiting || memory.entry_valid && memory.held,
      memory.mem_req_valid && !memory.mem_req_ready,
      memory.answers_left == '0,
      !memory.request_ready,
      memory.fills == 3'd4,
      !memory.queue_ready,
      !memory.feed,
      memory_busy
    }),
    .beat(beat_valid),
    .hold,
    .backed(memory.act_valid && memory.needs_request
        && int'(memory.request_tail - memory.request_head) >= memory.REQUESTS - 2),
    .delayed(lsu_valid && !lsu_take),
    .sending(memory.sending),
    .sending_write(memory.mem_req_write),
    .answered(memory.answered)
);
