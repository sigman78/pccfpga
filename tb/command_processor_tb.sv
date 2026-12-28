// rtl/shader/command_processor.sv alone, with a model of the cores. The host writes STOP once in every run,
// each time one cycle later. That needs far more runs than the whole unit could do.
//
// Prints the runs that went wrong, and how many there were.

module command_processor_tb;
  import core_pkg::*;
  localparam logic [31:0] LAUNCH = 1, IMAGE = 2, STOP = 16;
  localparam int LENGTH = 40;  // cycles of a launch

  logic clk = 0, rst = 1;
  logic reg_we = 0, table_we = 0, launch_taken = 0, launch_ready = 1, frame_end = 0;
  logic [5:0] reg_index = 0;
  logic [8:0] table_addr = 0;
  logic [31:0] reg_in = 0, reg_data, launch_data = 0, mem_data;
  logic [22:0] launch_word = 0, mem_word, show_word;
  logic mem_valid, core_reset, launch_valid, is_child, show, was_late;
  logic [1:0] counted_core;
  kernel_t kernel;
  command_processor dut (
      .buttons('0), .memory_ready(1'b1), .mem_ready(1'b1), .fault_valid(1'b0), .fault('0), .late(1'b0), .*);
  always #5 clk = ~clk;

  typedef struct packed {logic [31:0] sum, const_base;} launch_t;
  launch_t children[$];  // what kernel 0 launches. Kernel 5 launches itself for ever
  launch_t known[$];  // all launches that somebody has asked for
  int busy, age, launched, running, starts, late_starts, unknown, submitted, stops, wrong, images, lost;
  bit stopped;

  function automatic logic [31:0] sum(int number, int x, int y);
    return {12'(y), 12'(x), 8'(number)};
  endfunction

  task automatic step();
    launch_t next;
    launch_taken = 0;
    launch_ready = busy == 0;
    if (busy != 0) begin
      age++;
      busy--;
      next = running == 5 ? {sum(5, 1, 1), kernel.const_base ^ 32'h100} : children[launched];
      // The last one comes at least 4 cycles before the end, as from memory_port.
      if (age % 3 == 0 && busy > 3 && (running == 0 && launched < children.size() || running == 5 && launched == 0)) begin
        launch_taken = 1;
        launch_data = next.sum;
        launch_word = next.const_base[24:2];
        launched++;
        known.push_back(next);
      end
    end
    #1;
    if (launch_valid && launch_ready) begin
      next = {sum(kernel.entry_pc / 256, kernel.grid_x, kernel.grid_y), kernel.const_base};
      if (!(next inside {known}) || kernel.const_size != kernel.entry_pc + 5) unknown++;
      starts++;
      late_starts += 32'(stopped);
      {busy, age, launched, running} = {LENGTH, 0, 0, kernel.entry_pc / 256};
    end
    @(negedge clk);
    {reg_we, frame_end} = '0;
  endtask

  task automatic set(int index, logic [31:0] data);
    {reg_we, reg_index, reg_in} = {1'b1, 6'(index), data};
    step();
  endtask

  task automatic write(int place, logic [31:0] data);
    {table_we, table_addr, reg_in} = {1'b1, 9'(place), data};
    step();
    table_we = 0;
    repeat (2) step();
  endtask

  task automatic submit(logic [31:0] data, logic [31:0] address, int kind);
    write(256 + 4 * submitted, data);
    write(257 + 4 * submitted, address);
    write(258 + 4 * submitted, kind);
    known.push_back({data, address});
    submitted++;
  endtask

  function automatic bit is_done();
    return dut.state == 0 && dut.submitted == dut.done;
  endfunction

  task automatic finish(string name, int at, bit is_image);
    int all, earlier;
    for (int n = 0; n < at; n++) step();
    set(0, STOP);
    stopped = 1;
    for (int n = 0; n < 2000 && !is_done(); n++) begin
      frame_end = n == 1000;  // an image may wait for the display
      step();
    end
    all = is_image && starts == 3 ? 1 : 0;
    earlier = starts;
    stops++;
    images += all;
    // Then an entry must run as always.
    set(0, 0);
    submit(sum(6, 6, 6), 32'h66000, 1);
    set(2, submitted);
    for (int n = 0; n < 200 && !is_done(); n++) step();
    if (unknown != 0 || late_starts > 2 || starts != earlier + 1 || !is_done() || is_image && dut.frame != all
        || is_image && dut.is_waiting != all[0]) begin
      wrong++;
      $display("%s, STOP at %0d: %0d starts (%0d late, %0d unknown), image %0d, done %0d of %0d", name, at, starts,
               late_starts, unknown, dut.frame, dut.done, submitted);
    end
  endtask

  task automatic setup();
    {busy, starts, late_starts, unknown, submitted, stopped, launched} = '0;
    children = {};
    known = {};
    known.push_back({sum(0, 1, 1), 32'h50000});
    rst = 1;
    repeat (2) step();
    rst = 0;
    // What nobody has written, or an earlier program
    for (int n = 0; n < 512; n++) dut.entries.mem[n] = 32'h00E00E00 + 32'(4 * n);
    for (int number = 0; number < 8; number++) begin
      for (int field = 0; field < 6; field++) write(8 * number + field, 256 * number + field);
      write(8 * number + 6, sum(number, 1, 1));
      write(8 * number + 7, 32'h50000);
    end
    set(5, 8);
  endtask

  // A kernel launches in every second cycle, but nothing of it takes an entry. The words of the host must all
  // arrive, although it does not wait for them.
  task automatic flood(logic [31:0] data, bit is_stopped);
    setup();
    if (is_stopped) set(0, STOP);
    for (int n = 0; n < 128; n++) begin
      logic [31:0] word = $urandom;
      for (int cycle = 0; cycle < 20; cycle++) begin
        {table_we, table_addr} = {cycle == 0, 9'(256 + n)};
        if (cycle == 0) reg_in = word;
        launch_taken = cycle[0] == n[0];
        {launch_data, launch_word} = {data, 23'h12345};
        @(negedge clk);
      end
      reg_in = ~word;  // the next bytes are on their way
      @(negedge clk);
      if (dut.entries.mem[256+n] != word) lost++;
    end
    {table_we, launch_taken} = '0;
  endtask

  initial begin
    @(negedge clk);
    flood(sum(1, 0, 5), 0);  // an empty grid
    flood(sum(1, 2, 3), 1);  // after STOP
    for (int at = 0; at < 200; at++) begin
      setup();
      children.push_back({sum(1, 2, 3), 32'h1000});
      children.push_back({sum(2, 3, 4), 32'h2000});
      if (at % 2 == 1) children.push_back({sum(7, 0, 5), 32'h8000});  // no launch
      submit(sum(0, 1, 1), 32'h40000, 1);
      submit(sum(4, 4, 4), 32'h44000, 1);
      set(2, submitted);
      finish("launches of an entry", at, 0);

      setup();
      submit(sum(5, 1, 1), 32'h5000, 1);
      set(2, submitted);
      finish("launches for ever", at, 0);

      setup();
      children.push_back({sum(1, 2, 3), 32'h1000});
      children.push_back({sum(2, 3, 4), 32'h2000});
      set(0, IMAGE);
      finish("launches of an image", at, 1);

      setup();
      submit(0, 32'hB00000, 2);
      submit(0, 32'hC00000, 2);  // waits for the display
      submit(sum(1, 2, 3), 32'h1000, 1);
      set(2, submitted);
      finish("images of the host", at, 0);
    end
    $display("%0d stops, %0d wrong, %0d images, %0d lost", stops, wrong, images, lost);
    $finish;
  end
endmodule
