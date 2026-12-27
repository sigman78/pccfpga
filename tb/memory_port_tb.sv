// Random requests from four users at the same time, through rtl/shader/memory_port.sv. The last two are
// cores: they also add 1 to a few words that they share, and read them. And they launch: that is answered
// like a write, but never reaches the memory. It comes out in the order of each core, before its answer, and
// with a free cycle behind it.
//
// The memory here answers as fast as the port allows, also in cycles that follow each other. The real
// SDRAM cannot do that. Each read must get the value that its place has at that point in the order.

module memory_port_tb;
  localparam int USERS = 4, CORES = 2, WORDS = 32, REQUESTS = 40000, SHARED = 3;
  localparam int FIRST = USERS * WORDS;  // of the shared words

  logic clk = 0, rst = 1;
  logic [USERS-1:0] req_valid = '0, req_ready, req_write, req_atomic, req_launch = '0, resp_valid, pending;
  logic [USERS-1:0][22:0] req_word;
  logic [USERS-1:0][31:0] req_data;
  logic [USERS-1:0][3:0] req_strobe;
  logic [31:0] resp_data, out_data, in_data;
  logic out_valid, out_ready = 0, out_write, in_valid = 0, in_ready;
  logic [22:0] out_word;
  logic [3:0] out_strobe;
  logic launch_taken, launched_before = 0;
  logic [22:0] launch_word;
  logic [31:0] launch_data;

  memory_port #(.USERS(USERS), .CORES(CORES)) port (.*);
  always #5 clk = !clk;

  // Each user writes only its own words, so it knows what it has to read.
  logic [31:0] own[USERS][WORDS], mem[FIRST + SHARED];
  logic [32:0] expected[USERS][$];  // {is a read, value}
  // For the shared words: which one, and whether 1 is added. Each old value must come once, and a core
  // never sees less than what it has seen before.
  int shared[USERS][$];
  bit seen[SHARED][REQUESTS];
  int additions[SHARED], least[USERS][SHARED];
  logic [31:0] answers[$];
  int sent = 0, received = 0, errors = 0, launches = 0;
  logic [31:0] launched[USERS][$];  // what each core has launched and the port has not handed over
  int unanswered[USERS][$];  // for each request: how many launches had been made before it, itself included
  int made[USERS], handed[USERS];

  initial begin
    for (int n = 0; n < FIRST; n++) mem[n] = n;
    for (int n = 0; n < SHARED; n++) mem[FIRST+n] = 0;
    for (int u = 0; u < USERS; u++) for (int n = 0; n < WORDS; n++) own[u][n] = u * WORDS + n;
    repeat (4) @(posedge clk);
    rst <= 0;
    while (received < REQUESTS && $time < 5_000_000) @(posedge clk);
    repeat (20) @(posedge clk);
    if (received != sent || pending != '0 || launches < 1000) errors++;
    for (int u = 0; u < USERS; u++) if (launched[u].size() != 0) errors++;
    for (int n = 0; n < SHARED; n++) begin
      if (int'(mem[FIRST+n]) != additions[n] || additions[n] < 1000) errors++;
      for (int k = 0; k < additions[n]; k++) if (!seen[n][k]) errors++;
    end
    $display("%0d requests, %0d answers, %0d errors", sent, received, errors);
    $finish;
  end

  always @(posedge clk) if (!rst) begin
    out_ready <= $urandom_range(0, 3) != 0;
    if (in_valid && in_ready) void'(answers.pop_front());
    launched_before <= launch_taken;
    if (launch_taken) begin
      int u;
      u = int'(launch_word);  // here, the address says who it was
      launches++;
      handed[u]++;
      if (launched_before || launched[u].size() == 0 || launched[u].pop_front() != launch_data) errors++;
    end
    if (out_valid && out_ready) begin
      if (int'(out_word) >= FIRST + SHARED) errors++;
      if (out_write) mem[out_word] <= out_data;
      else answers.push_back(mem[out_word]);
    end
    // An answer that is offered stays until it is taken.
    in_valid <= answers.size() != 0 && (in_valid && !in_ready || $urandom_range(0, 7) != 0);
    in_data <= answers.size() != 0 ? answers[0] : $urandom;
    for (int u = 0; u < USERS; u++) begin
      if (resp_valid[u]) begin
        received++;
        if (unanswered[u].pop_front() > handed[u]) errors++;
        if (expected[u].size() == 0) errors++;
        else begin
          logic [32:0] want;
          want = expected[u].pop_front();
          if (want[32] && want[31:0] == 32'hffff_ffff) begin
            int code, word, value;
            code = shared[u].pop_front();
            word = code / 2;
            value = int'(resp_data);
            if (value < least[u][word]) errors++;
            least[u][word] = value + code % 2;
            if (code % 2 == 1) begin
              if (seen[word][value]) errors++;
              seen[word][value] = 1;
            end
          end else if (want[32] && want[31:0] != resp_data) errors++;
        end
      end
      if (!req_valid[u] || req_ready[u]) begin
        int n;
        logic [31:0] value;
        n = $urandom_range(0, WORDS - 1);
        value = $urandom;
        // The others go first, so they must leave room for the cores.
        req_valid[u] <= sent < REQUESTS
            && (u < CORES ? $urandom_range(0, 9) == 0 : $urandom_range(0, 2) != 0);
        req_write[u] <= $urandom_range(0, 1) == 0;
        req_word[u] <= 23'(u * WORDS + n);
        req_data[u] <= value;
        req_strobe[u] <= '1;
        req_atomic[u] <= 0;
        req_launch[u] <= 0;
        if (u >= CORES && $urandom_range(0, 1) == 0) begin
          req_write[u] <= 0;
          req_atomic[u] <= $urandom_range(0, 3) != 0;
          req_word[u] <= 23'(FIRST + $urandom_range(0, SHARED - 1));
          req_data[u] <= 1;
        end else if (u >= CORES && $urandom_range(0, 3) == 0) begin
          req_write[u] <= 1;
          req_launch[u] <= 1;
          req_word[u] <= 23'(u);
        end
      end
      if (req_valid[u] && req_ready[u]) begin
        int n;
        n = int'(req_word[u]) - u * WORDS;
        sent++;
        if (req_launch[u]) begin
          made[u]++;
          launched[u].push_back(req_data[u]);
        end
        unanswered[u].push_back(made[u]);
        if (int'(req_word[u]) >= FIRST) begin
          expected[u].push_back('1);
          shared[u].push_back((int'(req_word[u]) - FIRST) * 2 + int'(req_atomic[u]));
          if (req_atomic[u]) additions[int'(req_word[u])-FIRST]++;
        end else begin
        expected[u].push_back({!req_write[u], req_launch[u] ? 32'd0 : own[u][n]});
        if (req_write[u] && !req_launch[u]) own[u][n] = req_data[u];
        end
      end
    end
  end
endmodule
