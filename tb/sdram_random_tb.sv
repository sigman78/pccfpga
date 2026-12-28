// rtl/shader/sdram_port.sv with random reads and writes of single bytes, for both CAS latencies.
//
// All accesses go to a few words in two rows, so a read is often directly in front of a write to the same row. The
// pins have two registers on the way out and one on the way in, as in synth/sdram_pads.sv. A model that knows
// nothing of the controller says what each read must give.

module sdram_random_tb;
  localparam int READS = 10_000, WORDS = 64;
  logic [3:2] done = '0;
  for (genvar latency = 2; latency <= 3; latency++) begin : g_latency
    logic clk = 0, clk_core = 0, rst = 1;
    always #5 clk = !clk;
    always #6.25 clk_core = !clk_core;

    logic req_valid = 0, req_ready, req_write = 0, resp_valid, init_done;
    logic [22:0] req_word;
    logic [31:0] req_data, resp_data;
    logic [3:0] req_strobe;
    logic csn, rasn, casn, wen, dq_oe;
    logic [1:0] ba, dqm;
    logic [12:0] a;
    logic [15:0] dq_out, dq_in, dq_pin;
    int unsigned model_errors;

    sdram_port #(
        .CAS_LATENCY(latency),
        .READ_DELAY(latency + 3)
    ) dut (
        .rst_core(rst),
        .resp_ready(1'b1),
        .display_valid(1'b0),
        .display_ready(),
        .display_half('0),
        .display_resp_valid(),
        .display_resp_data(),
        .sdram_csn(csn),
        .sdram_rasn(rasn),
        .sdram_casn(casn),
        .sdram_wen(wen),
        .sdram_ba(ba),
        .sdram_a(a),
        .sdram_dqm(dqm),
        .sdram_dq_out(dq_out),
        .sdram_dq_oe(dq_oe),
        .sdram_dq_in(dq_in),
        .*
    );

    typedef struct packed {
      logic [3:0] command;
      logic [1:0] ba, dqm;
      logic [12:0] a;
      logic [15:0] data;
      logic oe;
    } pins_t;
    pins_t first = '1, pins = '1;
    always_ff @(posedge clk) begin
      first <= {csn, rasn, casn, wen, ba, dqm, a, dq_out, dq_oe};
      pins <= first;
      pins.oe <= dq_oe || first.oe;
      dq_in <= dq_pin;
    end
    sdram_model #(
        .REF_WINDOW(32),
        .T_REF_NS(250_000.0)
    ) sdram (
        .clk(~clk),
        .power_off(rst),
        .cke(1'b1),
        .csn(pins.command[3]),
        .rasn(pins.command[2]),
        .casn(pins.command[1]),
        .wen(pins.command[0]),
        .ba(pins.ba),
        .a(pins.a),
        .dqm(pins.dqm),
        .dq_i(pins.data),
        .dq_i_oe(pins.oe),
        .dq_o(dq_pin),
        .dq_o_oe(),
        .errors(model_errors)
    );

    logic [31:0] memory[WORDS];
    logic [31:0] wanted[$];
    int number = 0, reads = 0, wrong = 0;
    function automatic logic [22:0] place(int n);
      return {2'(n >> 4), 13'(n[3]), 5'd0, 3'(n)};  // bank, row and column
    endfunction

    initial begin
      for (int n = 0; n < WORDS; n++) begin
        memory[n] = $urandom;
        {sdram.mem[2*32'(place(n))+1], sdram.mem[2*32'(place(n))]} = memory[n];
      end
      repeat (8) @(posedge clk_core);
      rst <= 0;
    end

    always @(posedge clk_core)
      if (!rst && !done[latency]) begin
        if (req_valid && req_ready) begin
          if (!req_write) wanted.push_back(memory[number]);
          for (int n = 0; n < 4; n++)
            if (req_write && req_strobe[n]) memory[number][8*n+:8] = req_data[8*n+:8];
        end
        if (!req_valid || req_ready) begin
          req_valid <= $urandom % 8 != 0 && wanted.size() < 60;
          number = $urandom % 4 != 0 ? (number & ~7) | ($urandom & 7) : $urandom % WORDS;  // often in one row
          req_word <= place(number);
          req_write <= 1'($urandom);
          req_data <= $urandom;
          req_strobe <= 4'($urandom % 15 + 1);
        end
        if (resp_valid) begin
          if (resp_data !== wanted.pop_front()) wrong++;
          reads++;
          if (reads == READS) begin
            $display("latency %0d: %0d reads, %0d wrong, %0d errors", latency, reads, wrong, model_errors);
            done[latency] <= 1'b1;
          end
        end
      end
  end
  always @(done) if (done == '1) $finish;
endmodule
