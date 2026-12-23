// From pvrfpga, rtl/common/sync_ff.sv at commit 7ca849b (MIT). Unchanged.
//
// Two-flop synchroniser for signals that come from outside this clock: a pin,
// or logic on another clock. The first flop may catch the input mid-change
// and take a moment to settle; the second gives it a whole clock to do so.
// Each bit is synchronised on its own, so use this for single-bit signals and
// for buses whose bits are unrelated (buttons), never for a multi-bit value
// that must arrive as a whole.
module sync_ff #(
    parameter int unsigned WIDTH = 1
) (
    input  logic             clk,
    input  logic [WIDTH-1:0] d,   // asynchronous
    output logic [WIDTH-1:0] q
);
    logic [WIDTH-1:0] meta;

    always_ff @(posedge clk) begin
        meta <= d;
        q    <= meta;
    end
endmodule
