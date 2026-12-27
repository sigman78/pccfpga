// From pvrfpga, rtl/mem/mem_arbiter.sv at commit 7ca849b (MIT). Without its proof. New: the parameter DW, the width of the write data. Changed: `tag_full` comes from a register, and is 1 one entry early.
//
// Memory arbiter: lets several users share one SDRAM controller.
//
// Each user has the controller's own request/response interface. The arbiter
// keeps one request in a register on its way to the controller. Whenever that
// register is free, or is being emptied in this very clock, it takes the
// request of the lowest-numbered port that is asking, so port 0 is for whoever
// has a deadline (the display). A request already in the register is not
// swapped for a more urgent one: the urgent user waits for at most one access.
//
// So requests can pass at one per clock, which the controller can keep up
// with inside a row. A user that keeps asking keeps the controller until a
// lower-numbered port asks: the display reads a whole line without the
// others getting a word in, which also keeps its row of the memory open.
//
// What the controller sees comes from flip-flops. The users' "ready" does
// depend on the controller's (through "is being emptied"), so the controller's
// should come from a flip-flop: rtl/pvr_core.sv puts a pipe_reg with
// REGISTER_READY between the two.
//
// Only reads are answered, and answers come back in the order the reads went
// out. So the arbiter keeps a short queue of port numbers, one per read on its
// way, and uses the oldest to tell whose answer has arrived. While the queue
// is full, no request is taken; TAG_DEPTH must be at least the number of reads
// that can be on their way, plus 1, or it slows reading down.
module mem_arbiter #(
    parameter int unsigned PORTS     = 3,
    parameter int unsigned AW        = 24,
    parameter int unsigned DW        = 16,   // write data, and what goes with it
    parameter int unsigned TAG_DEPTH = 16    // reads on their way at once; a power of two
) (
    input  logic                     clk,
    input  logic                     rst,        // synchronous, active high

    // Users. Port 0 has the highest priority.
    input  logic [PORTS-1:0]         req_valid,
    output logic [PORTS-1:0]         req_ready,
    input  logic [PORTS-1:0]         req_write,
    input  logic [PORTS-1:0][AW-1:0] req_addr,
    input  logic [PORTS-1:0][DW-1:0] req_wdata,
    output logic [PORTS-1:0]         rsp_valid,  // this read data is for that port
    output logic [15:0]              rsp_rdata,  // shared by all ports

    // Towards the SDRAM controller
    output logic                     out_valid,
    input  logic                     out_ready,
    output logic                     out_write,
    output logic [AW-1:0]            out_addr,
    output logic [DW-1:0]            out_wdata,
    input  logic                     in_rsp_valid,
    input  logic [15:0]              in_rsp_rdata
);
    localparam int unsigned PW = (PORTS > 1) ? $clog2(PORTS) : 1;
    localparam int unsigned TW = $clog2(TAG_DEPTH);

    if (TAG_DEPTH < 2 || (TAG_DEPTH & (TAG_DEPTH - 1)) != 0) begin : g_check_depth
        $error("mem_arbiter: TAG_DEPTH must be a power of two, at least 2");
    end

    // ---- queue of port numbers, one per read on its way --------------------------
    logic [PW-1:0] tags [TAG_DEPTH];
    logic [TW:0]   tag_wr, tag_rd;   // one bit wider than the index, as in fifo_sync
    wire  [TW:0]   tag_count = tag_wr - tag_rd;
    // Behind "full" is the longest path of the memory's clock, so it comes from a register. What that says is
    // one clock old, and one more request can be taken in this clock: so there must be room for two.
    logic          tag_full;
    always_ff @(posedge clk) tag_full <= !rst && tag_count >= (TW + 1)'(TAG_DEPTH - 1);
    wire           tag_empty = (tag_count == '0);

    // ---- who is served ----------------------------------------------------------
    // The lowest-numbered port that is asking.
    logic [PW-1:0] first;
    always_comb begin
        first = '0;
        for (int i = PORTS - 1; i >= 0; i--) begin
            if (req_valid[i]) first = PW'(i);
        end
    end

    // A request is taken when the output register is free, or will be at the
    // end of this clock, and the queue has room.
    wire take = (req_valid != '0) && (!out_valid || out_ready) && !tag_full;

    always_comb begin
        req_ready = '0;
        req_ready[first] = take;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            out_valid <= 1'b0;
            tag_wr    <= '0;
            tag_rd    <= '0;
        end else begin
            if (out_valid && out_ready) out_valid <= 1'b0;
            if (take) begin
                out_valid <= 1'b1;
                out_write <= req_write[first];
                out_addr  <= req_addr[first];
                out_wdata <= req_wdata[first];
                // The port is noted for every request, and kept (tag_wr
                // moves on) only for a read: a write's note is in an entry
                // that is not in use, and the next request writes over it.
                // So whether the memory of notes is written does not wait
                // for "which port, and is its request a write".
                tags[tag_wr[TW-1:0]] <= first;
                if (!req_write[first]) tag_wr <= tag_wr + 1'b1;
            end
            if (in_rsp_valid && !tag_empty) tag_rd <= tag_rd + 1'b1;
        end
    end

    // ---- answers ----------------------------------------------------------------
    wire [PW-1:0] rsp_port = tags[tag_rd[TW-1:0]];

    always_comb begin
        rsp_valid = '0;
        if (in_rsp_valid && !tag_empty) rsp_valid[rsp_port] = 1'b1;
    end
    assign rsp_rdata = in_rsp_rdata;

    // The controller answers only reads that it was given. The arbiter does
    // not rely on that (an answer with no read waiting goes to nobody, above),
    // and its proof below does not assume it: it holds for any controller.
    // So this is no `promise` but a check on the controller, in simulation
    // only: the front end of synthesis and of the proofs defines SYNTHESIS.
`ifndef SYNTHESIS
    always_ff @(posedge clk)
        if (!rst) assert (!(in_rsp_valid && tag_empty)) else $error("answers_only_to_reads: the controller gave an answer with no read waiting");
`endif

endmodule
