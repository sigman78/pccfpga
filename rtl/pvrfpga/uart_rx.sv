// From pvrfpga, rtl/uart/uart_rx.sv at commit 7ca849b (MIT). Unchanged.
//
// UART receiver, 8N1. valid is high for one clock when a byte has arrived; data
// holds it until the next one. There is no ready: a UART cannot be paused, so
// whatever follows must take the byte at once.
//
// rxd comes from outside the FPGA and is unrelated to clk, so it first passes
// through two flops. After the falling edge of a start bit the receiver waits
// half a bit, checks the line is still low (a shorter pulse is noise), then
// samples in the middle of each of the following bits. A byte whose stop bit
// is not high is dropped. The receiver is back to watching for a start bit
// from the middle of the stop bit, which absorbs small differences in baud rate.
module uart_rx #(
    parameter int unsigned CLK_HZ = 25_000_000,
    parameter int unsigned BAUD   = 115_200
) (
    input  logic       clk,
    input  logic       rst,    // synchronous, active high
    input  logic       rxd,
    output logic [7:0] data,
    output logic       valid
);
    localparam int unsigned DIV = (CLK_HZ + BAUD / 2) / BAUD;  // clocks per bit, rounded
    localparam int unsigned DW  = $clog2(DIV);

    logic [1:0] rxd_sync;
    always_ff @(posedge clk) begin
        if (rst) rxd_sync <= 2'b11;
        else     rxd_sync <= {rxd_sync[0], rxd};
    end
    wire rx = rxd_sync[1];

    logic          busy;
    logic [DW-1:0] div_cnt;  // clocks until the next sample point
    logic [3:0]    bit_idx;  // 0 = start bit, 1..8 = data bits, 9 = stop bit
    logic [7:0]    shift;

    always_ff @(posedge clk) begin
        valid <= 1'b0;
        if (rst) begin
            busy    <= 1'b0;
            div_cnt <= '0;
            bit_idx <= '0;
        end else if (!busy) begin
            if (!rx) begin
                busy    <= 1'b1;
                div_cnt <= DW'(DIV / 2 - 1);  // to the middle of the start bit
                bit_idx <= '0;
            end
        end else if (div_cnt != '0) begin
            div_cnt <= div_cnt - 1'b1;
        end else begin
            // Sample point.
            div_cnt <= DW'(DIV - 1);
            bit_idx <= bit_idx + 4'd1;
            if (bit_idx == 4'd0) begin
                if (rx) busy <= 1'b0;         // start bit gone: it was a glitch
            end else if (bit_idx == 4'd9) begin
                busy <= 1'b0;
                if (rx) begin                 // stop bit present: the byte is good
                    data  <= shift;
                    valid <= 1'b1;
                end
            end else begin
                shift <= {rx, shift[7:1]};    // LSB arrives first
            end
        end
    end
endmodule
