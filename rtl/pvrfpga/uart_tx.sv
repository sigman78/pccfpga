// From pvrfpga, rtl/uart/uart_tx.sv at commit 7ca849b (MIT). Unchanged.
//
// UART transmitter, 8 data bits, no parity, 1 stop bit (8N1).
//
// A byte is taken when valid and ready are both high in the same clock (the
// valid/ready handshake used for every data stream in this project). ready is
// low while a byte is on the wire, up to the last clock of its stop bit.
//
// On the wire: idle high, one start bit (low), eight data bits LSB first, one
// stop bit (high). Each bit lasts DIV clocks.
module uart_tx #(
    parameter int unsigned CLK_HZ = 25_000_000,
    parameter int unsigned BAUD   = 115_200
) (
    input  logic       clk,
    input  logic       rst,    // synchronous, active high
    input  logic [7:0] data,
    input  logic       valid,
    output logic       ready,
    output logic       txd
);
    localparam int unsigned DIV = (CLK_HZ + BAUD / 2) / BAUD;  // clocks per bit, rounded
    localparam int unsigned DW  = $clog2(DIV);

    logic [DW-1:0] div_cnt;    // clocks left in the current bit
    logic [3:0]    bits_left;  // bits still to send, including start and stop
    logic [9:0]    shift;      // shift[0] is on the wire; refilled with ones (idle level)

    // Ready when idle, and also during the final clock of a stop bit, so that a
    // waiting byte starts exactly 10 bit times after the previous one.
    wire idle      = (bits_left == 4'd0);
    wire last_tick = (bits_left == 4'd1) && (div_cnt == '0);

    assign ready = idle || last_tick;
    assign txd   = shift[0];

    always_ff @(posedge clk) begin
        if (rst) begin
            div_cnt   <= '0;
            bits_left <= '0;
            shift     <= '1;
        end else if (ready && valid) begin
            shift     <= {1'b1, data, 1'b0};  // stop, data, start
            bits_left <= 4'd10;
            div_cnt   <= DW'(DIV - 1);
        end else if (!idle) begin
            if (div_cnt == '0) begin
                shift     <= {1'b1, shift[9:1]};
                bits_left <= bits_left - 4'd1;
                div_cnt   <= DW'(DIV - 1);
            end else begin
                div_cnt <= div_cnt - 1'b1;
            end
        end
    end
endmodule
