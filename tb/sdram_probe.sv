// Notes what the SDRAM of the shader unit does during a launch (DEC-085). It is bound into
// shader_unit from outside. With the plusarg +sdram=FILE it writes `name value` lines at the end of
// each launch, after a line `launch`. `port`, `crossing`, `other` and `same_word` are cycles of the
// core, and all others are cycles of the memory clock. `moving`, `refresh`, `row`, `turn` and `idle`
// add up to `all`. It works for any number of cores.

module sdram_probe (
    input logic clk_core,
    input logic clk_memory,
    input logic launched,
    input logic launch_ready,
    input logic port_full,
    input logic [3:0] allowed,  // for each core: its request could go
    input logic [3:0] taken,  // it goes
    input logic [3:0] blocked,  // its request waits for an atomic addition to the same word
    input logic crossing_full,
    input logic core_half,
    input logic display_half,
    input logic moves,
    input logic has_request,
    input logic opens,
    input logic refresh_due,
    input logic refreshes,
    input logic settled,
    input logic same_row
);
  int file = 0;
  string path;
  initial if ($value$plusargs("sdram=%s", path)) file = $fopen(path, "w");
  final if (file != 0) $fclose(file);

  typedef struct {
    int all;
    int moving;  // half a word is read or written
    int refresh;
    int row;  // the row of a request has to be opened, and the one before closed
    int turn;  // a write waits until the pins are free of read data
    int idle;  // nobody asks for anything
    int core;  // halves of words that the core reads or writes
    int display;
    int rows;  // that were opened
  } counts_t;
  counts_t counts;
  logic running, refreshing;
  int port;  // too many requests of all users have no answer
  int crossing;  // the queue between the clocks takes no request
  int other, same_word;  // of all cores together: another core goes first, or `blocked`

  always @(posedge clk_core)
    if (file != 0) begin
      if (launched) begin
        running <= 1'b1;
        {port, crossing, other, same_word} <= '0;
      end else if (running) begin
        if (port_full) port <= port + 1;
        if (crossing_full) crossing <= crossing + 1;
        if (taken != '0) other <= other + $countones(allowed & ~taken);
        same_word <= same_word + $countones(blocked);
        if (launch_ready) begin
          running <= 1'b0;
          $fdisplay(file, "launch\nport %0d\ncrossing %0d", port, crossing);
          $fdisplay(file, "all %0d\nmoving %0d", counts.all, counts.moving);
          $fdisplay(file, "refresh %0d\nrow %0d", counts.refresh, counts.row);
          $fdisplay(file, "turn %0d\nidle %0d", counts.turn, counts.idle);
          $fdisplay(file, "core %0d\ndisplay %0d", counts.core, counts.display);
          $fdisplay(file, "rows %0d", counts.rows);
          $fdisplay(file, "other %0d\nsame_word %0d", other, same_word);
        end
      end
    end

  always @(posedge clk_memory) begin
    if (refreshes) refreshing <= 1'b1;
    else if (settled) refreshing <= 1'b0;
    if (!running) counts <= '{default: 0};
    else begin
      counts.all <= counts.all + 1;
      if (moves) counts.moving <= counts.moving + 1;
      else if (refresh_due || refreshing) counts.refresh <= counts.refresh + 1;
      else if (!has_request) counts.idle <= counts.idle + 1;
      else if (same_row) counts.turn <= counts.turn + 1;
      else counts.row <= counts.row + 1;
      if (core_half) counts.core <= counts.core + 1;
      if (display_half) counts.display <= counts.display + 1;
      if (opens) counts.rows <= counts.rows + 1;
    end
  end
endmodule

bind shader_unit sdram_probe sdram_limits (
    .clk_core,
    .clk_memory,
    .launched(launch_valid && launch_ready),
    .launch_ready,
    .port_full(!shared.has_room),
    .allowed(4'(shared.allowed[USERS-1:CORE])),
    .taken(4'(shared.taken[USERS-1:CORE])),
    .blocked(4'(shared.valid[USERS-1:CORE] & shared.conflict[USERS-1:CORE])),
    .crossing_full(out_valid && !out_ready),
    .core_half(memory.request_valid && memory.half_ready),
    .display_half(display_valid && display_ready),
    .moves(memory.controller.go),
    .has_request(memory.access_valid || memory.controller.pend),
    .opens(memory.controller.cmd == memory.controller.CMD_ACT),
    .refresh_due(memory.controller.refresh_due),
    .refreshes(memory.controller.cmd == memory.controller.CMD_REF),
    .settled(memory.controller.may_start),
    // The request that opens a row waits in `pend` until the row is open.
    .same_row(!memory.controller.pend && memory.access_same && memory.controller.state == memory.controller.S_OPEN)
);
