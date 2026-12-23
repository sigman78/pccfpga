// rtl/shader/scanout.sv with a memory that sometimes stops for longer than a line may take.
//
// Every word of memory holds its own address, so each pixel says where it was read. For each image,
// the bench prints the lines of the framebuffer that were shown wrong. The first image is left out,
// because its first line is requested before it starts.

module scanout_tb;
  localparam int IMAGES = 3, WIDTH = 320, HEIGHT = 240;

  logic clk = 0, clk_pixel = 0, rst = 1;
  always #5 clk = !clk;
  always #20 clk_pixel = !clk_pixel;

  logic late, req_valid, req_ready, resp_valid = 0, frame_end, de, hsync, vsync;
  logic [22:0] base = 23'd1000;
  logic [23:0] req_half;
  logic [15:0] resp_data;
  logic [7:0] red, green, blue;

  scanout #(.SCALE(2)) display (.rst_pixel(rst), .show(1'b1), .*);

  // Memory answers in the next cycle, except while it stops.
  int image = 0, stopped = 0, lates = 0;
  function automatic logic [23:0] line_start(int line);
    return 24'(2 * (32'(base) + line * WIDTH));
  endfunction
  assign req_ready = stopped == 0;
  always @(posedge clk) begin
    resp_valid <= req_valid && req_ready;
    resp_data <= req_half[0] ? 16'(req_half >> 17) : 16'(req_half >> 1);
    if (late) lates <= lates + 1;
    if (stopped != 0) stopped <= stopped - 1;
    else if (req_valid && image == 1 && req_half == line_start(50)) stopped <= 7000;
    // Until the first line of the next image has been requested too
    else if (req_valid && image == 2 && req_half == line_start(HEIGHT - 1)) stopped <= 153000;
  end

  // Each image has its own framebuffer, like those of the shader unit.
  int column = 0, row = 0;
  logic [HEIGHT-1:0] wrong = '0;
  logic [22:0] shown = '0;
  logic de_before = 0;
  always @(posedge clk_pixel) begin
    de_before <= de;
    if (de) begin
      column <= column + 1;
      if ({blue, green, red} != 24'(32'(shown) + row / 2 * WIDTH + column / 2)) wrong[row/2] <= 1;
    end else if (de_before) begin
      column <= 0;
      row <= row + 1;
    end
    if (frame_end) begin
      if (image != 0) begin
        $write("image %0d wrong:", image);
        for (int n = 0; n < HEIGHT; n++) if (wrong[n]) $write(" %0d", n);
        $display("");
      end
      if (image == IMAGES) begin
        $display("%0d late", lates);
        $finish;
      end
      image <= image + 1;
      row <= 0;
      wrong <= '0;
      shown <= base == 23'd1000 ? 23'd90000 : 23'd1000;
      base <= base == 23'd1000 ? 23'd90000 : 23'd1000;
    end
  end

  initial begin
    repeat (8) @(posedge clk_pixel);
    rst <= 0;
  end
endmodule
