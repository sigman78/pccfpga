// rtl/shader/scanout.sv before and after there is something to show. Prints two images of the display,
// one pixel as 6 hexadecimal digits in the order red, green, blue. All of the memory has one color.

module logo_tb;
  logic clk = 0, clk_pixel = 0, rst = 1, show = 0;
  always #5 clk = !clk;
  always #20 clk_pixel = !clk_pixel;

  logic late, req_valid, resp_valid = 0, frame_end, de, hsync, vsync;
  logic [23:0] req_half;
  logic [15:0] resp_data;
  logic [7:0] red, green, blue;
  scanout #(.SCALE(2)) display (.rst_pixel(rst), .base(23'd0), .req_ready(1'b1), .*);
  always @(posedge clk) begin
    resp_valid <= req_valid;
    resp_data <= req_half[0] ? 16'hFF11 : 16'h2233;
  end

  int image = 0;  // 0 and 2 are not printed: the first one is not whole, and `show` changes in the other
  logic de_before = 0;
  always @(posedge clk_pixel) begin
    de_before <= de;
    if (image == 1 || image == 3) begin
      if (de) $write("%02x%02x%02x ", red, green, blue);
      else if (de_before) $display("");
    end
    if (frame_end) begin
      if (image == 3) $finish;
      image <= image + 1;
      if (image == 0 || image == 2) $display("image");
      if (image == 1) show <= 1;
    end
  end

  initial begin
    repeat (8) @(posedge clk_pixel);
    rst <= 0;
  end
endmodule
