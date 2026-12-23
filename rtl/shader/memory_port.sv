// The core side of the memory: three users share one stream of 32-bit requests.
//
// Requests leave in the order in which they are taken, and memory answers reads in that order. A
// write is answered as soon as it is the oldest request, because every later request sees it. So the
// answers of each user are in order too, as rtl/lsu.sv needs it (DEC-078).

module memory_port #(
    parameter int unsigned USERS = 3,  // the lowest one goes first
    parameter int unsigned DEPTH = 64,  // requests without an answer
    localparam int unsigned USER_BITS = $clog2(USERS)
) (
    input logic clk,
    input logic rst,
    input logic [USERS-1:0] req_valid,
    output logic [USERS-1:0] req_ready,
    input logic [USERS-1:0] req_write,
    input logic [USERS-1:0][22:0] req_word,  // address / 4
    input logic [USERS-1:0][31:0] req_data,
    input logic [USERS-1:0][3:0] req_strobe,
    output logic [USERS-1:0] resp_valid,  // cannot be held back
    output logic [31:0] resp_data,
    output logic [USERS-1:0] pending,  // the user has requests without an answer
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

  logic [USER_BITS:0] owners[DEPTH];  // {is a write, user}
  logic [INDEX:0] head, tail;
  logic [USER_BITS-1:0] user, owner;
  logic has_room, take, stage_ready, give, is_write;

  // A register for each user, so that no user waits within a cycle for what another one does.
  typedef struct packed {
    logic write;
    logic [22:0] word;
    logic [31:0] data;
    logic [3:0] strobe;
  } request_t;
  request_t [USERS-1:0] request;
  logic [USERS-1:0] valid, taken;
  for (genvar n = 0; n < USERS; n++) begin : g_user
    pipe_reg #(
        .WIDTH($bits(request_t)),
        .REGISTER_READY(1'b1)
    ) first (
        .in_data({req_write[n], req_word[n], req_data[n], req_strobe[n]}),
        .in_valid(req_valid[n]),
        .in_ready(req_ready[n]),
        .out_data(request[n]),
        .out_valid(valid[n]),
        .out_ready(taken[n]),
        .*
    );
  end

  always_comb begin
    user = '0;
    for (int n = USERS - 1; n >= 0; n--) if (valid[n]) user = USER_BITS'(n);
    take = valid != '0 && stage_ready && has_room;
    taken = '0;
    taken[user] = take;
  end

  pipe_reg #(
      .WIDTH($bits(request_t)),
      .REGISTER_READY(1'b1)
  ) stage (
      .in_data(request[user]),
      .in_valid(take),
      .in_ready(stage_ready),
      .out_data({out_write, out_word, out_data, out_strobe}),
      .*
  );

  assign {is_write, owner} = owners[INDEX'(head)];
  assign give = head != tail && (is_write || in_valid);
  assign in_ready = head != tail && !is_write;

  logic [USERS-1:0][INDEX:0] counts;
  always_comb for (int n = 0; n < USERS; n++) pending[n] = counts[n] != '0;

  always_ff @(posedge clk) begin
    if (take) begin
      owners[INDEX'(tail)] <= {request[user].write, user};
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
