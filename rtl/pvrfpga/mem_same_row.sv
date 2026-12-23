// From pvrfpga, rtl/mem/mem_same_row.sv at commit 7ca849b (MIT). Unchanged.
//
// For a stream of memory requests: is this one for the same row of the SDRAM
// (bank and row: address bits 23:9) as the request taken before it?
//
// The SDRAM controller (rtl/mem/sdram_ctrl.sv) wants to know that of every
// request, as `req_same`: the row it has open is the row of the request
// before, so "same row" is "can go straight onto the pins". Compared in the
// controller, between the request and the row it remembers, the answer was
// the first part of the design's slowest path: comparison, hit, ready, and
// then everything that waits for "ready". Here it is worked out one step
// earlier, where requests enter the register stage in front of the
// controller, and goes through that stage with the request as one bit more.
//
// `same` is combinational from `row`; with the first request after reset
// it is anything (there is no request before it, and the controller has no
// row open then).
module mem_same_row #(
    parameter int unsigned W = 15       // bits of a row's number, the bank's with them
) (
    input  logic          clk,

    input  logic          valid,   // a request is offered,
    input  logic          ready,   //   and taken in this clock
    input  logic [W-1:0]  row,     //   for this row
    output logic          same
);
    logic [W-1:0] last_row;   // of the request taken last

    always_ff @(posedge clk) if (valid && ready) last_row <= row;

    assign same = (row == last_row);
endmodule
