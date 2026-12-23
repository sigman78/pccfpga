// From pvrfpga, rtl/common/reset_sync.sv at commit 7ca849b (MIT). Unchanged.
//
// Reset synchroniser. rst asserts as soon as arst goes high, with or without a
// clock, and releases two clk edges after arst goes low. Every flop in the clk
// domain therefore leaves reset on the same edge, with a full clock period of
// margin.
module reset_sync (
    input  logic clk,
    input  logic arst,  // asynchronous request, active high
    output logic rst    // synchronous to clk, active high
);
    // Its users may take rst either way, as a synchronous reset or, where the
    // clock may be standing still, as an asynchronous one (fifo_async.sv).
    /* verilator lint_off SYNCASYNCNET */
    logic [1:0] sync;
    /* verilator lint_on SYNCASYNCNET */

    always_ff @(posedge clk or posedge arst) begin
        if (arst) sync <= 2'b11;
        else      sync <= {sync[0], 1'b0};
    end

    assign rst = sync[1];
endmodule
