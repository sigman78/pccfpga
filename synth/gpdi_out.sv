// From pvrfpga, boards/ulx3s/gpdi_out.sv at commit 7ca849b (MIT). Unchanged.
//
// GPDI (HDMI connector) output pads for the ULX3S: one ECP5 DDR output cell per
// lane. ODDRX1F sends D0 after the rising edge of SCLK and D1 after the falling
// edge, so each lane carries two bits per clk_shift cycle.
//
// Only the positive pins appear as ports. They are constrained as LVCMOS33D in
// the LPF, which makes the tools drive the paired negative pin with the
// inverted signal.
module gpdi_out (
    input  logic            clk_shift,
    input  logic [3:0][1:0] ddr,      // per lane: bit 0 is sent first
    output logic [3:0]      gpdi_dp   // 0 blue, 1 green, 2 red, 3 clock
);
    for (genvar i = 0; i < 4; i++) begin : g_lane
        ODDRX1F u_ddr (
            .SCLK(clk_shift),
            .RST (1'b0),
            .D0  (ddr[i][0]),
            .D1  (ddr[i][1]),
            .Q   (gpdi_dp[i])
        );
    end
endmodule
