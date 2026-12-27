// The name of the project in the middle of the display, until there is an image to show.

module logo (
    input logic clk,  // of the pixels
    input logic [9:0] x,
    input logic [9:0] y,
    output logic [23:0] color  // {blue, green, red} one cycle later, and 0 around the letters
);
  localparam int unsigned COLUMNS = 41, ROWS = 7;
  localparam int unsigned SCALE_BITS = 3;  // a dot covers 8 x 8 pixels
  localparam logic [9:0] LEFT = 10'((640 - (COLUMNS << SCALE_BITS)) / 2);
  localparam logic [9:0] TOP = 10'((480 - (ROWS << SCALE_BITS)) / 2);
  // The first row is the top one, and the highest bit is on the left.
  localparam logic [ROWS-1:0][COLUMNS-1:0] DOTS = {
    41'b11110_0_01110_0_01110_0_11111_0_11110_0_01110_0_01110,
    41'b10001_0_10001_0_10001_0_10000_0_10001_0_10001_0_10001,
    41'b10001_0_10000_0_10000_0_10000_0_10001_0_10000_0_10001,
    41'b11110_0_10000_0_10000_0_11110_0_11110_0_10111_0_11111,
    41'b10000_0_10000_0_10000_0_10000_0_10000_0_10001_0_10001,
    41'b10000_0_10001_0_10001_0_10000_0_10000_0_10001_0_10001,
    41'b10000_0_01110_0_01110_0_10000_0_10000_0_01111_0_10001
  };

  logic [9:0] right, down;  // from the corner of the logo
  logic inside_logo;
  logic [7:0] shade;
  assign right = x - LEFT;
  assign down = y - TOP;
  assign inside_logo = right < 10'(COLUMNS << SCALE_BITS) && down < 10'(ROWS << SCALE_BITS);
  assign shade = 8'(right >> 1);  // from 0 to 163

  // From blue on the left to orange on the right
  always_ff @(posedge clk)
    if (inside_logo && DOTS[3'(ROWS-1)-3'(down>>SCALE_BITS)][6'(COLUMNS-1)-6'(right>>SCALE_BITS)])
      color <= {8'd255 - shade, 8'd144, 8'd64 + shade};
    else color <= '0;
endmodule
