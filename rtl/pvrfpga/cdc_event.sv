// From pvrfpga, rtl/common/cdc_event.sv at commit 7ca849b (MIT). Unchanged.
//
// Sends an event, with a value attached, from one clock domain to another.
//
// A pulse cannot be handed to another clock directly: it may fall between two
// of the other clock's edges and be missed, or straddle one and be seen wrong.
// So the sender turns each event into a change of level (a flip-flop that
// toggles), which stays until the next event. The receiver passes that level
// through a two-flop synchroniser and takes every change as one event.
//
// The value is not synchronised bit by bit, which could deliver a mix of old
// and new bits. It is held still in a register on the sending side from the
// moment the level changes, and the receiver copies it two of its clocks
// later, when it has long been stable.
//
// Events must be at least four receiver clocks apart, plus one sender clock.
// The level and the receiver's flip-flops are not reset: a reset of one side
// alone would look like an event to the other. They start at 0 from power-up.
module cdc_event #(
    parameter int unsigned WIDTH = 8
) (
    input  logic             src_clk,
    input  logic             src_send,   // one src_clk cycle: send src_data
    input  logic [WIDTH-1:0] src_data,

    input  logic             dst_clk,
    output logic             dst_valid,  // one dst_clk cycle: dst_data is a new value
    output logic [WIDTH-1:0] dst_data
);
    /* verilator lint_off PROCASSINIT */
    logic             level = 1'b0;
    logic [WIDTH-1:0] held;

    logic [2:0]       level_dst = 3'b000;  // [0] may be unsettled, [1] is safe, [2] is last clock's
    /* verilator lint_on PROCASSINIT */

    always_ff @(posedge src_clk) begin
        if (src_send) begin
            level <= ~level;
            held  <= src_data;
        end
    end

    always_ff @(posedge dst_clk) begin
        level_dst <= {level_dst[1:0], level};
        dst_valid <= (level_dst[2] != level_dst[1]);
        if (level_dst[2] != level_dst[1]) dst_data <= held;
    end
endmodule
