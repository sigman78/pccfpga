// From pvrfpga, rtl/video/tmds_serializer.sv at commit 7ca849b (MIT).
// Changed: `load` is a register, because the pins are far apart. It is decided one cycle earlier, so the
// loads come in the same cycles as before, without the first one after a reset.
//
// TMDS serialiser: takes three 10-bit symbols per pixel clock and hands out two
// bits per lane on every clk_shift cycle, for a DDR output cell to send one on
// each clock edge. clk_shift is 5x clk_pix from the same PLL (5 cycles x 2 bits
// = 10 bits per pixel). A fourth lane carries the pixel clock as the constant
// symbol 0000011111.
//
// The symbols cross from the clk_pix domain to the clk_shift domain here. The
// crossing is made safe by construction rather than by timing analysis: the
// shift registers load in the middle of the pixel, when the symbols have been
// stable for at least two clk_shift cycles and will stay stable for at least
// one more. To find the middle, a flag that flips every pixel is passed through
// a synchroniser; the first flip seen after reset fixes the load phase for good.
module tmds_serializer (
    input  logic            clk_pix,
    input  logic            clk_shift,  // 5x clk_pix
    input  logic            rst_shift,  // synchronous to clk_shift
    input  logic [2:0][9:0] word,       // clk_pix domain; bit 0 is sent first
    output logic [3:0][1:0] ddr         // clk_shift domain; lane 3 is the clock,
                                        // ddr[n][0] goes out before ddr[n][1]
);
    localparam logic [9:0] CLOCK_WORD = 10'b0000011111;

    // ---- clk_pix domain: a flag that flips once per pixel, never reset --------
    /* verilator lint_off PROCASSINIT */
    logic pix_toggle = 1'b0;
    /* verilator lint_on PROCASSINIT */
    always_ff @(posedge clk_pix) pix_toggle <= ~pix_toggle;

    // ---- clk_shift domain -------------------------------------------------------
    // Two flops to bring the flag into this domain, a third to spot it changing.
    // These run all the time, so every pix_edge pulse marks a real pixel boundary.
    logic [2:0] toggle_sync;
    always_ff @(posedge clk_shift) toggle_sync <= {toggle_sync[1:0], pix_toggle};
    wire pix_edge = toggle_sync[2] ^ toggle_sync[1];

    // pix_edge is high for one cycle, 16 to 24 ns after the symbols changed
    // (for 8 ns clk_shift), whatever the phase between the two clocks. The
    // first one after reset triggers a load; after that a load comes every
    // fifth cycle.
    logic       aligned;
    logic [2:0] phase;  // cycles since the last load
    logic       load;

    always_ff @(posedge clk_shift) begin
        load <= aligned && phase == 3'd3 && !rst_shift;
        if (rst_shift) begin
            aligned <= 1'b0;
            phase   <= '0;
        end else if (aligned ? load : pix_edge) begin
            aligned <= 1'b1;
            phase   <= '0;
        end else begin
            phase <= phase + 3'd1;
        end
    end

    logic [3:0][9:0] shift;
    always_ff @(posedge clk_shift) begin
        for (int i = 0; i < 4; i++) begin
            if (load) shift[i] <= (i == 3) ? CLOCK_WORD : word[i];
            else      shift[i] <= {2'b00, shift[i][9:2]};
        end
    end

    always_comb begin
        for (int i = 0; i < 4; i++) ddr[i] = shift[i][1:0];
    end
endmodule
