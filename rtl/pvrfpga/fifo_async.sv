// From pvrfpga, rtl/common/fifo_async.sv at commit 7ca849b (MIT). Without its proof.
//
// FIFO between two clocks that have nothing to do with each other: valid/ready
// on both sides, words written on wr_clk come out in the same order on rd_clk.
//
// Each side counts its own words in a pointer and has to know how far the
// other side is. A binary pointer cannot be handed across: from 7 to 8 four
// bits change, and a flip-flop on the other clock that looks at that moment
// may see any mix of old and new, so any number. In a Gray code one bit
// changes from each number to the next, and whoever looks at that moment sees
// the old number or the new one. Both are safe: what a side knows about the
// other is only ever late, so the writer may think the FIFO fuller than it is
// and the reader emptier, never the other way round.
//
// in_room is the number of free words as the writer knows it: at least that
// many more fit. It is for a source that cannot stop at once
// (rtl/host/ft245_bus.sv). It goes down in the clock after a word goes in and
// up a few clocks after one is taken out.
//
// The storage is a block RAM with the same timing as fifo_sync's: the read
// address is always the word that will be at the head after this clock. The
// word that is being written is never one that the reader takes as valid.
//
// Resets. Both sides must be reset by the same event, each through its own
// reset_sync. They act at once, without a clock, because one of the two
// clocks may be standing still (the FT232H's does until a PC program turns
// it on): a side that was reset would otherwise see the other's old pointer
// and take it for words. Which side leaves reset first does not matter.
module fifo_async #(
    parameter int unsigned WIDTH = 8,
    parameter int unsigned DEPTH = 2048,  // power of two, at least 4

    localparam int unsigned AW = $clog2(DEPTH)
) (
    input  logic             wr_clk,
    input  logic             wr_rst,     // asserted without a clock, released on wr_clk
    input  logic [WIDTH-1:0] in_data,
    input  logic             in_valid,
    output logic             in_ready,   // low when full
    output logic [AW:0]      in_room,    // free words, 0 to DEPTH

    input  logic             rd_clk,
    input  logic             rd_rst,     // asserted without a clock, released on rd_clk
    output logic [WIDTH-1:0] out_data,
    output logic             out_valid,  // low when empty
    input  logic             out_ready
);
    if (DEPTH < 4 || DEPTH != (1 << AW)) begin : g_check
        $error("fifo_async: DEPTH must be a power of two, at least 4");
    end

    function automatic logic [AW:0] to_gray(input logic [AW:0] value);
        return value ^ (value >> 1);
    endfunction

    function automatic logic [AW:0] from_gray(input logic [AW:0] gray);
        logic [AW:0] value;
        for (int i = 0; i <= int'(AW); i++) value[i] = ^(gray >> i);
        return value;
    endfunction

    // As in fifo_sync, a pointer has one bit more than the address: equal
    // pointers mean empty, pointers DEPTH apart mean full. The Gray copies are
    // registers of their own, since a value must come straight from flip-flops
    // to be looked at by another clock.
    logic [AW:0] wr_ptr, wr_gray;
    logic [AW:0] rd_ptr, rd_gray;

    // ---- writer ------------------------------------------------------------
    logic [AW:0] rd_gray_meta, rd_gray_wr;  // the reader's pointer, two flip-flops
    logic [AW:0] rd_ptr_wr;                 // and in binary, a clock later

    wire         push        = in_valid && in_ready;
    wire  [AW:0] wr_ptr_next = wr_ptr + (AW + 1)'(push);

    assign in_room  = (AW + 1)'(DEPTH) - (wr_ptr - rd_ptr_wr);
    assign in_ready = (in_room != '0);

    always_ff @(posedge wr_clk or posedge wr_rst) begin
        if (wr_rst) begin
            wr_ptr       <= '0;
            wr_gray      <= '0;
            rd_gray_meta <= '0;
            rd_gray_wr   <= '0;
            rd_ptr_wr    <= '0;
        end else begin
            wr_ptr       <= wr_ptr_next;
            wr_gray      <= to_gray(wr_ptr_next);
            rd_gray_meta <= rd_gray;
            rd_gray_wr   <= rd_gray_meta;
            rd_ptr_wr    <= from_gray(rd_gray_wr);
        end
    end

    // ---- reader ------------------------------------------------------------
    logic [AW:0] wr_gray_meta, wr_gray_rd;  // the writer's pointer, two flip-flops

    wire         pop         = out_valid && out_ready;
    wire  [AW:0] rd_ptr_next = rd_ptr + (AW + 1)'(pop);
    wire  [AW:0] rd_gray_next = to_gray(rd_ptr_next);

    always_ff @(posedge rd_clk or posedge rd_rst) begin
        if (rd_rst) begin
            rd_ptr       <= '0;
            rd_gray      <= '0;
            wr_gray_meta <= '0;
            wr_gray_rd   <= '0;
            out_valid    <= 1'b0;
        end else begin
            rd_ptr       <= rd_ptr_next;
            rd_gray      <= rd_gray_next;
            wr_gray_meta <= wr_gray;
            wr_gray_rd   <= wr_gray_meta;
            out_valid    <= (wr_gray_rd != rd_gray_next);
        end
    end

    ram_dual_clock #(.WIDTH(WIDTH), .DEPTH(DEPTH)) u_ram (
        .wr_clk (wr_clk),
        .wr_en  (push),
        .wr_addr(wr_ptr[AW-1:0]),
        .wr_data(in_data),
        .rd_clk (rd_clk),
        .rd_addr(rd_ptr_next[AW-1:0]),
        .rd_data(out_data)
    );

endmodule
