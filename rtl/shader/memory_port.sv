// The core side of the memory: its users share one stream of 32-bit requests.
//
// Requests leave in the order in which they are taken, and memory answers reads in that order. A
// write is answered as soon as it is the oldest request, because every later request sees it. So the
// answers of each user are in order too, as rtl/lsu.sv needs it (DEC-078).
//
// The users from CORES on are cores. They take turns of up to BURST requests, and of whole lines,
// because the SDRAM has one open row, and takes 8 cycles to open another one. A core can have an
// atomic addition: a read, after which the port adds and writes the sum. Until then no core gets to
// this word, so no other access comes between the two (ARCH-044).
//
// A core can also have a LAUNCH (ISA-077). It is a write for all here, but goes to the command processor. That
// gets it one cycle after it was taken, and so before the core can have the answer. After it, no core gets a
// turn for one cycle, because the command processor needs two for each.

module memory_port #(
    parameter int unsigned USERS = 3,
    parameter int unsigned CORES = 2,  // the first user that is a core. The lowest one goes first
    parameter int unsigned BURST = 16,  // requests of a core before another one can go first
    parameter int unsigned ATOMICS = 8,  // additions that are not written yet
    parameter int unsigned DEPTH = 64,  // requests without an answer
    localparam int unsigned USER_BITS = $clog2(USERS)
) (
    input logic clk,
    input logic rst,
    input logic [USERS-1:0] req_valid,
    output logic [USERS-1:0] req_ready,
    input logic [USERS-1:0] req_write,
    input logic [USERS-1:0] req_atomic,
    input logic [USERS-1:0] req_launch,
    input logic [USERS-1:0][22:0] req_word,  // address / 4
    input logic [USERS-1:0][31:0] req_data,
    input logic [USERS-1:0][3:0] req_strobe,
    output logic [USERS-1:0] resp_valid,  // cannot be held back
    output logic [31:0] resp_data,
    output logic [USERS-1:0] pending,  // the user has requests without an answer
    // To the command processor. The words stay until the next one, which comes 2 cycles later at the earliest
    output logic launch_taken,
    output logic [22:0] launch_word,  // const_base / 4
    output logic [31:0] launch_data,  // kernel and grid
    // To memory. `in_data` answers the reads.
    output logic out_valid,
    input logic out_ready,
    output logic out_write,
    output logic [22:0] out_word,
    output logic [31:0] out_data,
    output logic [3:0] out_strobe,
    input logic in_valid,
    output logic in_ready,
    input logic [31:0] in_data
);
  localparam int unsigned INDEX = $clog2(DEPTH);

  logic [USER_BITS+1:0] owners[DEPTH];  // {atomic, is a write, user}
  logic [INDEX:0] head, tail;
  logic [USER_BITS-1:0] user, owner;
  logic has_room, take, stage_ready, give, is_write, is_atomic;

  typedef struct packed {
    logic atomic;
    logic launch;
    logic write;
    logic [22:0] word;
    logic [31:0] data;
    logic [3:0] strobe;
  } request_t;

  // A register for each user, so that no user waits within a cycle for what another one does.
  request_t [USERS-1:0] first;
  logic [USERS-1:0] first_valid, first_ready;
  for (genvar n = 0; n < USERS; n++) begin : g_user
    pipe_reg #(
        .WIDTH($bits(request_t)),
        .REGISTER_READY(1'b1)
    ) register (
        .in_data({req_atomic[n], req_launch[n], req_write[n], req_word[n], req_data[n], req_strobe[n]}),
        .in_valid(req_valid[n]),
        .in_ready(req_ready[n]),
        .out_data(first[n]),
        .out_valid(first_valid[n]),
        .out_ready(first_ready[n]),
        .*
    );
  end

  request_t [USERS-1:0] request;
  logic [USERS-1:0] valid, taken, allowed;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [USERS-1:0] conflict;  // waits for an atomic addition to the same word (tb/sdram_probe.sv)
  /* verilator lint_on UNUSEDSIGNAL */
  logic [USERS-1:0] held;  // must not go now, for this or another reason
  logic [USER_BITS-1:0] favorite;  // the core that goes first
  logic sum_valid;  // the sum of an atomic addition goes before all requests
  request_t sum;
  assign allowed = valid & ~held;

  // All that only several cores need: turns, and atomic additions. A single core adds in its cache
  // and has `req_atomic` = 0 (SHARED in rtl/lsu.sv).
  if (USERS - CORES > 1) begin : g_several
    // Atomic additions, in the order of their reads: those with a sum to write come first.
    localparam int unsigned ATOMIC_BITS = $clog2(ATOMICS);
    localparam int unsigned COMPARED = 10;  // bits of the address. Another word may wait in vain
    logic [22:0] atomic_word[ATOMICS];
    logic [31:0] added[ATOMICS], sums[ATOMICS];
    logic [ATOMICS-1:0][COMPARED-1:0] atomic_low;
    logic [ATOMICS-1:0] atomic_busy;
    logic [ATOMIC_BITS-1:0] atomic_tail, atomic_answer, atomic_sum, atomic_head;
    logic [ATOMICS-1:0] has_sum;
    logic answered_atomic;
    logic atomic_full, pause;
    logic [USERS-1:0] pauses;  // after this request, the cores wait for a cycle
    assign sum_valid = has_sum[atomic_head];
    assign sum = '{
            atomic: 1'b0,
            launch: 1'b0,
            write: 1'b1,
            word: atomic_word[atomic_head],
            data: sums[atomic_head],
            strobe: '1
        };

    function automatic logic is_busy(logic [COMPARED-1:0] low);
      is_busy = 1'b0;
      for (int k = 0; k < ATOMICS; k++)
        if (atomic_busy[k] && atomic_low[k] == low) is_busy = 1'b1;
    endfunction

    for (genvar n = 0; n < USERS; n++) begin : g_check
      if (n >= CORES) begin : g_core
        // A second register, so that addresses are compared one cycle before the choice of a user.
        assign first_ready[n] = !valid[n] || taken[n];
        always_ff @(posedge clk) begin
          if (first_ready[n]) begin
            request[n] <= first[n];
            valid[n]   <= first_valid[n];
            pauses[n]  <= first[n].atomic || first[n].launch;
          end
          conflict[n] <= first_ready[n] ? is_busy(first[n].word[COMPARED-1:0])
              : is_busy(request[n].word[COMPARED-1:0]);
          if (rst) valid[n] <= 1'b0;
        end
        // `conflict` and `atomic_full` are one cycle late, so the cores wait for one after each
        // addition.
        assign held[n] = conflict[n] || pause || request[n].atomic && atomic_full;
      end else begin : g_other
        assign request[n] = first[n];
        assign valid[n] = first_valid[n];
        assign first_ready[n] = taken[n];
        assign conflict[n] = 1'b0;
        assign held[n] = 1'b0;
        assign pauses[n] = 1'b0;
      end
    end

    always_ff @(posedge clk) begin
      if (take && request[user].atomic) begin
        atomic_word[atomic_tail] <= request[user].word;
        atomic_low[atomic_tail] <= request[user].word[COMPARED-1:0];
        added[atomic_tail] <= request[user].data;
        atomic_busy[atomic_tail] <= 1'b1;
        atomic_tail <= atomic_tail + 1;
      end
      pause <= take && pauses[user];
      atomic_full  <= atomic_busy[atomic_tail];
      // One cycle later, so that the sum does not start at the answer of the memory
      answered_atomic <= give && is_atomic;
      if (give && is_atomic) atomic_answer <= atomic_answer + 1;
      atomic_sum <= atomic_answer;
      if (answered_atomic) begin
        sums[atomic_sum] <= resp_data + added[atomic_sum];
        has_sum[atomic_sum] <= 1'b1;
      end
      if (sum_valid && stage_ready) begin
        has_sum[atomic_head] <= 1'b0;
        atomic_busy[atomic_head] <= 1'b0;
        atomic_head <= atomic_head + 1;
      end
      if (rst) begin
        atomic_busy <= '0;
        has_sum <= '0;
        answered_atomic <= 1'b0;
        pause <= 1'b0;
        {atomic_tail, atomic_answer, atomic_head} <= '0;
      end
    end

    // Turns
    localparam int unsigned LINE_BITS = 4;  // two lines of 8 words, which is faster than one
    logic [$clog2(BURST)-1:0] burst;  // requests of the favorite, minus 1
    logic in_line, others_turn;
    assign in_line = !request[user].write && !request[user].atomic
        && request[user].word[LINE_BITS-1:0] != '1;
    assign others_turn = user == favorite && burst == '1 && !in_line;
    always_ff @(posedge clk) begin
      if (take && 32'(user) >= CORES) begin
        favorite <= !others_turn ? user : 32'(user) == USERS - 1 ? USER_BITS'(CORES) : user + 1;
        if (others_turn || user != favorite) burst <= '0;
        else if (burst != '1) burst <= burst + 1;
      end
      if (rst) begin
        favorite <= USER_BITS'(CORES);
        burst <= '0;
      end
    end
  end else begin : g_single
    assign request = first;
    assign valid = first_valid;
    assign first_ready = taken;
    assign conflict = '0;
    assign held = USERS'(launch_taken) << CORES;
    assign favorite = USER_BITS'(CORES);
    assign sum_valid = 1'b0;
    assign sum = '0;
    /* verilator lint_off UNUSEDSIGNAL */
    logic unused;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused = is_atomic;
  end

  always_comb begin
    user = '0;
    for (int n = USERS - 1; n >= 0; n--) if (allowed[n]) user = USER_BITS'(n);
    for (int n = USERS - 1; n >= CORES; n--)
      if (allowed[n] && USER_BITS'(n) == favorite && allowed[CORES-1:0] == '0) user = favorite;
    take = allowed != '0 && stage_ready && has_room && !sum_valid;
    taken = '0;
    taken[user] = take;
  end

  always_ff @(posedge clk) begin
    launch_taken <= take && request[user].launch && !rst;
    if (take && request[user].launch) begin
      launch_word <= request[user].word;
      launch_data <= request[user].data;
    end
  end

  /* verilator lint_off UNUSEDSIGNAL */
  logic unused_atomic;  // memory only reads
  /* verilator lint_on UNUSEDSIGNAL */
  logic stage_valid, stage_launch;  // it has been handed over already, and ends here
  assign out_valid = stage_valid && !stage_launch;
  pipe_reg #(
      .WIDTH($bits(request_t)),
      .REGISTER_READY(1'b1)
  ) stage (
      .in_data(sum_valid ? sum : request[user]),
      .in_valid(take || sum_valid),
      .in_ready(stage_ready),
      .out_data({unused_atomic, stage_launch, out_write, out_word, out_data, out_strobe}),
      .out_valid(stage_valid),
      .out_ready(out_ready || stage_launch),
      .*
  );

  assign {is_atomic, is_write, owner} = owners[INDEX'(head)];
  assign give = head != tail && (is_write || in_valid);
  assign in_ready = head != tail && !is_write;

  logic [USERS-1:0][INDEX:0] counts;
  always_comb for (int n = 0; n < USERS; n++) pending[n] = counts[n] != '0;

  always_ff @(posedge clk) begin
    if (take) begin
      owners[INDEX'(tail)] <= {request[user].atomic, request[user].write, user};
      tail <= tail + 1;
    end
    has_room <= tail - head < (INDEX + 1)'(DEPTH - 1);
    if (give) head <= head + 1;
    resp_valid <= '0;
    resp_valid[owner] <= give;
    resp_data <= in_data;
    for (int n = 0; n < USERS; n++)
      counts[n] <= counts[n] + (INDEX + 1)'(req_valid[n] && req_ready[n]) - (INDEX + 1)'(resp_valid[n]);
    if (rst) begin
      head <= '0;
      tail <= '0;
      has_room <= 1'b0;
      resp_valid <= '0;
      counts <= '0;
    end
  end
endmodule
