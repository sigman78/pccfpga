// From pvrfpga, rtl/video/video_timing.sv at commit 7ca849b (MIT). Without its proof.
//
// Video timing generator: pixel/line counters plus the sync and data-enable
// signals derived from them. Defaults are 640x480 @ 60 Hz (25.175 MHz nominal
// pixel clock, 800 x 525 total).
//
// Each line is laid out as  active | front porch | sync | back porch,  and each
// frame the same way vertically, so x and y are the pixel coordinates whenever
// de is high.
//
// hsync and vsync are high during the sync pulse. 640x480 uses negative sync
// polarity on the wire; the output stage applies that.
module video_timing #(
    parameter int unsigned H_ACTIVE = 640,
    parameter int unsigned H_FP     = 16,
    parameter int unsigned H_SYNC   = 96,
    parameter int unsigned H_BP     = 48,
    parameter int unsigned V_ACTIVE = 480,
    parameter int unsigned V_FP     = 10,
    parameter int unsigned V_SYNC   = 2,
    parameter int unsigned V_BP     = 33,

    localparam int unsigned H_TOTAL = H_ACTIVE + H_FP + H_SYNC + H_BP,
    localparam int unsigned V_TOTAL = V_ACTIVE + V_FP + V_SYNC + V_BP,
    localparam int unsigned XW      = $clog2(H_TOTAL),
    localparam int unsigned YW      = $clog2(V_TOTAL)
) (
    input  logic          clk,   // pixel clock
    input  logic          rst,   // synchronous, active high
    output logic [XW-1:0] x,
    output logic [YW-1:0] y,
    output logic          de,    // high while (x, y) is a visible pixel
    output logic          hsync,
    output logic          vsync
);
    // Boundaries as constants of exactly the counter width, so every
    // comparison below is between equally sized operands.
    localparam logic [XW-1:0] X_LAST     = XW'(H_TOTAL - 1);
    localparam logic [XW-1:0] X_ACTIVE   = XW'(H_ACTIVE);
    localparam logic [XW-1:0] X_SYNC_BEG = XW'(H_ACTIVE + H_FP);
    localparam logic [XW-1:0] X_SYNC_END = XW'(H_ACTIVE + H_FP + H_SYNC);
    localparam logic [YW-1:0] Y_LAST     = YW'(V_TOTAL - 1);
    localparam logic [YW-1:0] Y_ACTIVE   = YW'(V_ACTIVE);
    localparam logic [YW-1:0] Y_SYNC_BEG = YW'(V_ACTIVE + V_FP);
    localparam logic [YW-1:0] Y_SYNC_END = YW'(V_ACTIVE + V_FP + V_SYNC);

    always_ff @(posedge clk) begin
        if (rst) begin
            x <= '0;
            y <= '0;
        end else if (x == X_LAST) begin
            x <= '0;
            y <= (y == Y_LAST) ? '0 : y + 1'b1;
        end else begin
            x <= x + 1'b1;
        end
    end

    always_comb begin
        de    = (x < X_ACTIVE) && (y < Y_ACTIVE);
        hsync = (x >= X_SYNC_BEG) && (x < X_SYNC_END);
        vsync = (y >= Y_SYNC_BEG) && (y < Y_SYNC_END);
    end

endmodule
