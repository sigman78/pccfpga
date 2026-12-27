// Shows a framebuffer on a 640 x 480 display. Its pixels are 32-bit words in the byte order of
// PACK.rgb8, and each one covers SCALE x SCALE pixels of the display.
//
// The line buffer has two halves. While one is shown, the next line goes into the other.

module scanout #(
    parameter int unsigned SCALE = 2,
    localparam int unsigned WIDTH = 640 / SCALE,
    localparam int unsigned COLUMN_BITS = $clog2(WIDTH)
) (
    // Memory clock
    input logic clk,
    input logic rst,
    input logic show,  // or the display shows the logo
    input logic [22:0] base,  // address / 4, looked at before the first line of an image
    output logic late,  // a line did not arrive in time, for one cycle
    output logic req_valid,
    input logic req_ready,
    output logic [23:0] req_half,
    input logic resp_valid,
    input logic [15:0] resp_data,
    // Pixel clock
    input logic clk_pixel,
    input logic rst_pixel,
    output logic frame_end,  // the last line has been shown, for one cycle
    output logic [7:0] red,
    output logic [7:0] green,
    output logic [7:0] blue,
    output logic de,
    output logic hsync,
    output logic vsync
);
  if (SCALE != 1 && SCALE != 2) begin : g_unsupported
    $error("scanout: SCALE must be 1 or 2");
  end

  // Pixel clock -----------------------------------------------------------------------------------

  logic [9:0] x, y;
  logic odd;  // line of the framebuffer
  logic active, h, v, visible, waits, show_pixel;
  video_timing timing (
      .clk(clk_pixel),
      .rst(rst_pixel),
      .de(active),
      .hsync(h),
      .vsync(v),
      .*
  );

  // At the start of a line, ask for the one after it. The first line of the image comes early.
  logic ask, ask_first, ask_half;
  assign odd = y[$clog2(SCALE)];
  always_ff @(posedge clk_pixel) begin
    ask <= !rst_pixel && x == '0
        && (y == 10'd523 || y < 10'(480 - SCALE) && y % 10'(SCALE) == '0);
    ask_first <= y == 10'd523;
    ask_half <= y != 10'd523 && !odd;
    frame_end <= !rst_pixel && x == '0 && y == 10'd480;
  end

  logic [23:0] pixel, logo_color;
  logo start_picture (
      .clk(clk_pixel),
      .color(logo_color),
      .*
  );
  always_ff @(posedge clk_pixel) begin
    de <= active;
    hsync <= h;
    vsync <= v;
    visible <= active && show_pixel;
    waits <= !show_pixel;
  end
  assign {blue, green, red} = visible ? pixel : waits ? logo_color : '0;

  sync_ff show_sync (
      .clk(clk_pixel),
      .d(show),
      .q(show_pixel)
  );

  // Memory clock ----------------------------------------------------------------------------------

  logic start, start_first, start_half;
  cdc_event #(
      .WIDTH(2)
  ) asked (
      .src_clk(clk_pixel),
      .src_send(ask),
      .src_data({ask_first, ask_half}),
      .dst_clk(clk),
      .dst_valid(start),
      .dst_data({start_first, start_half})
  );

  logic [COLUMN_BITS+1:0] requested, arrived;  // halves of words
  logic [22:0] line_base;  // of the line after the last one that was asked for
  logic [22:0] start_base;  // of the line that `start` asks for
  logic half, busy;
  logic we;
  logic [COLUMN_BITS:0] waddr;
  logic [23:0] wdata;
  logic [15:0] low_half;
  localparam logic [COLUMN_BITS+1:0] HALVES = (COLUMN_BITS + 2)'(2 * WIDTH);

  // Memory is far away, so its answers go into registers first.
  logic got;
  logic [15:0] got_data;
  always_ff @(posedge clk) begin
    got <= resp_valid && !rst;
    got_data <= resp_data;
  end

  assign start_base = start_first ? base : line_base;
  always_ff @(posedge clk) begin
    late <= start && busy && show;
    // Also for a line that is dropped because the one before is late, or all below would move down.
    if (start && show) line_base <= start_base + 23'(WIDTH);
    if (req_valid && req_ready) begin
      req_half <= req_half + 1;
      requested <= requested + 1;
      req_valid <= requested + 1 != HALVES;
    end
    we <= got && arrived[0];
    waddr <= {half, arrived[COLUMN_BITS:1]};
    wdata <= {got_data[7:0], low_half};
    if (got) begin
      low_half <= got_data;
      arrived <= arrived + 1;
      if (arrived + 1 == HALVES) busy <= 1'b0;
    end
    if (start && !busy && show) begin
      busy <= 1'b1;
      half <= start_half;
      requested <= '0;
      arrived <= '0;
      req_valid <= 1'b1;
      req_half <= {start_base, 1'b0};
    end
    if (rst) begin
      busy <= 1'b0;
      req_valid <= 1'b0;
    end
  end

  ram_dual_clock #(
      .WIDTH(24),
      .DEPTH(2 << COLUMN_BITS)
  ) line_buffer (
      .wr_clk(clk),
      .wr_en(we),
      .wr_addr(waddr),
      .wr_data(wdata),
      .rd_clk(clk_pixel),
      .rd_addr({odd, COLUMN_BITS'(x / 10'(SCALE))}),
      .rd_data(pixel)
  );
endmodule
