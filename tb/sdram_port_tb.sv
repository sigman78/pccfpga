// rtl/shader/sdram_port.sv between a display and a core that never stops asking.
//
// Each request of the core needs another row, and reads and writes take turns, so everything takes as
// long as it can. The display must still get every line in time. It shows words that hold their own
// address.
// The bench prints how many pixels were wrong and how many lines late, the longest time in which
// the core got nothing, and what the model of the SDRAM complains about.

module sdram_port_tb;
  logic [2:1] done = '0;
  for (genvar scale = 1; scale <= 2; scale++) begin : g_scale
    localparam int WIDTH = 640 / scale, HEIGHT = 480 / scale;
    localparam logic [22:0] BASE = 23'd1024;

    logic clk = 0, clk_core = 0, clk_pixel = 0, rst = 1;
    always #5 clk = !clk;
    always #6.25 clk_core = !clk_core;
    always #20 clk_pixel = !clk_pixel;

    logic req_valid, req_ready, req_write, init_done;
    logic [22:0] req_word;
    logic display_valid, display_ready, display_resp_valid, late, frame_end, de;
    logic [23:0] display_half;
    logic [15:0] display_resp_data, dq_out, dq_in, dq_pin;
    logic csn, rasn, casn, wen, dq_oe;
    logic [1:0] ba, dqm;
    logic [12:0] a;
    logic [7:0] red, green, blue;
    int unsigned model_errors;

    // The core: 1 KB further with each request, in the upper half of memory
    int sent = 0;
    assign req_valid = !rst;
    assign req_write = sent[0];
    assign req_word = {1'b1, 14'(sent), 8'(sent)};
    always @(posedge clk_core) if (req_valid && req_ready) sent <= sent + 1;

    sdram_port #(
        .READ_DELAY(3),
        .EVERY(scale == 1 ? 128 : 512)
    ) memory (
        .rst_core(rst),
        .req_data(32'(sent)),
        .req_strobe('1),
        .resp_valid(),
        .resp_ready(1'b1),
        .resp_data(),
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
    always @(posedge clk) dq_in <= dq_pin;

    scanout #(
        .SCALE(scale)
    ) display (
        .show(init_done),
        .base(BASE),
        .req_valid(display_valid),
        .req_ready(display_ready),
        .req_half(display_half),
        .resp_valid(display_resp_valid),
        .resp_data(display_resp_data),
        .rst_pixel(rst),
        .hsync(),
        .vsync(),
        .*
    );

    sdram_model #(
        .REF_WINDOW(32),
        .T_REF_NS(250_000.0)
    ) sdram (
        .clk(~clk),
        .power_off(rst),
        .cke(1'b1),
        .dq_i(dq_out),
        .dq_i_oe(dq_oe),
        .dq_o(dq_pin),
        .dq_o_oe(),
        .errors(model_errors),
        .*
    );
    initial
      for (int n = 0; n < WIDTH * HEIGHT; n++) begin
        sdram.mem[2*(32'(BASE)+n)] = 16'(n);
        sdram.mem[2*(32'(BASE)+n)+1] = 16'(n >> 16);
      end

    // The first image is left out, because it starts before memory is ready.
    int image = 0, lates = 0, wrong = 0, pixels = 0, waited = 0, longest = 0;
    always @(posedge clk)
      if (image != 0) begin
        if (late) lates <= lates + 1;
        waited <= memory.request_valid && !memory.half_ready ? waited + 1 : 0;
        if (waited > longest) longest <= waited;
      end
    always @(posedge clk_pixel) begin
      if (de) begin
        if (image != 0 && {blue, green, red} != 24'(pixels / 640 / scale * WIDTH + pixels % 640 / scale))
          wrong <= wrong + 1;
        pixels <= pixels + 1;
      end
      if (frame_end) begin
        pixels <= 0;
        image  <= image + 1;
        if (image == 2) begin
          $display("scale %0d: %0d wrong, %0d late, %0d longest, %0d errors", scale, wrong, lates,
                   longest, model_errors);
          done[scale] <= 1'b1;
        end
      end
    end

    initial begin
      repeat (8) @(posedge clk_pixel);
      rst <= 0;
    end
  end
  always @(done) if (done == '1) $finish;
endmodule
