// From pvrfpga, rtl/video/dvi_out.sv at commit 7ca849b (MIT). Unchanged.
//
// DVI transmitter: one TMDS encoder per colour and the serialiser. The output
// is two bits per lane per clk_shift cycle, ready for DDR output cells, which
// are board specific and live outside this module.
//
// The sync signals ride on the blue lane during blanking. hsync and vsync are
// the levels to put on the wire, so the caller applies the polarity of the
// video mode (640x480 @ 60 Hz uses active-low pulses).
module dvi_out (
    input  logic            clk_pix,
    input  logic            rst_pix,    // synchronous to clk_pix
    input  logic            clk_shift,  // 5x clk_pix from the same PLL
    input  logic            rst_shift,  // synchronous to clk_shift
    input  logic [7:0]      r,
    input  logic [7:0]      g,
    input  logic [7:0]      b,
    input  logic            de,
    input  logic            hsync,
    input  logic            vsync,
    output logic [3:0][1:0] ddr         // lanes: 0 blue, 1 green, 2 red, 3 clock
);
    logic [2:0][9:0] word;

    tmds_encoder u_enc_b (
        .clk(clk_pix), .rst(rst_pix), .de(de), .d(b), .c({vsync, hsync}), .q(word[0])
    );
    tmds_encoder u_enc_g (
        .clk(clk_pix), .rst(rst_pix), .de(de), .d(g), .c(2'b00), .q(word[1])
    );
    tmds_encoder u_enc_r (
        .clk(clk_pix), .rst(rst_pix), .de(de), .d(r), .c(2'b00), .q(word[2])
    );

    tmds_serializer u_ser (
        .clk_pix(clk_pix), .clk_shift(clk_shift), .rst_shift(rst_shift), .word(word), .ddr(ddr)
    );
endmodule
