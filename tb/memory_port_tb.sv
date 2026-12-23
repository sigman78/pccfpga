// Random requests from three users at the same time, through rtl/shader/memory_port.sv.
//
// The memory here answers as fast as the port allows, also in cycles that follow each other. The real
// SDRAM cannot do that. Each read must get the value that its place has at that point in the order.

module memory_port_tb;
  localparam int USERS = 3, WORDS = 32, REQUESTS = 20000;

  logic clk = 0, rst = 1;
  logic [USERS-1:0] req_valid = '0, req_ready, req_write, resp_valid, pending;
  logic [USERS-1:0][22:0] req_word;
  logic [USERS-1:0][31:0] req_data;
  logic [USERS-1:0][3:0] req_strobe;
  logic [31:0] resp_data, out_data, in_data;
  logic out_valid, out_ready = 0, out_write, in_valid = 0, in_ready;
  logic [22:0] out_word;
  logic [3:0] out_strobe;

  memory_port #(.USERS(USERS)) port (.*);
  always #5 clk = !clk;

  // Each user writes only its own words, so it knows what it has to read.
  logic [31:0] own[USERS][WORDS], mem[USERS * WORDS];
  logic [32:0] expected[USERS][$];  // {is a read, value}
  logic [31:0] answers[$];
  int sent = 0, received = 0, errors = 0;

  initial begin
    for (int n = 0; n < USERS * WORDS; n++) mem[n] = n;
    for (int u = 0; u < USERS; u++) for (int n = 0; n < WORDS; n++) own[u][n] = u * WORDS + n;
    repeat (4) @(posedge clk);
    rst <= 0;
    while (received < REQUESTS && $time < 5_000_000) @(posedge clk);
    repeat (20) @(posedge clk);
    if (received != sent || pending != '0) errors++;
    $display("%0d requests, %0d answers, %0d errors", sent, received, errors);
    $finish;
  end

  always @(posedge clk) if (!rst) begin
    out_ready <= $urandom_range(0, 3) != 0;
    if (in_valid && in_ready) void'(answers.pop_front());
    if (out_valid && out_ready) begin
      if (out_write) mem[out_word] <= out_data;
      else answers.push_back(mem[out_word]);
    end
    // An answer that is offered stays until it is taken.
    in_valid <= answers.size() != 0 && (in_valid && !in_ready || $urandom_range(0, 7) != 0);
    in_data <= answers.size() != 0 ? answers[0] : $urandom;
    for (int u = 0; u < USERS; u++) begin
      if (resp_valid[u]) begin
        received++;
        if (expected[u].size() == 0) errors++;
        else begin
          logic [32:0] want;
          want = expected[u].pop_front();
          if (want[32] && want[31:0] != resp_data) errors++;
        end
      end
      if (!req_valid[u] || req_ready[u]) begin
        int n;
        logic [31:0] value;
        n = $urandom_range(0, WORDS - 1);
        value = $urandom;
        req_valid[u] <= sent < REQUESTS && $urandom_range(0, 2) != 0;
        req_write[u] <= $urandom_range(0, 1) == 0;
        req_word[u] <= 23'(u * WORDS + n);
        req_data[u] <= value;
        req_strobe[u] <= '1;
      end
      if (req_valid[u] && req_ready[u]) begin
        int n;
        n = int'(req_word[u]) - u * WORDS;
        sent++;
        expected[u].push_back({!req_write[u], own[u][n]});
        if (req_write[u]) own[u][n] = req_data[u];
      end
    end
  end
endmodule
