// From pvrfpga, rtl/common/pipe_reg.sv at commit 7ca849b (MIT). Without its proof.
//
// Pipeline register for a valid/ready stream: storage between two stages, so
// that the data and valid seen by the next stage come straight from
// flip-flops. Used where the source is slow to produce its data within the
// clock (a block RAM output takes about 6 ns), to give the logic after it a
// full period again. In both forms a steady stream passes one word per clock.
//
// REGISTER_READY = 0: one word of storage. A word moves in whenever the
// register is empty or is being emptied in the same clock. Only data and valid
// are registered; in_ready still depends on out_ready directly.
//
// REGISTER_READY = 1: in_ready comes straight from a flip-flop too, so no
// signal crosses this module within a clock in either direction. That takes a
// second word of storage (this form is often called a skid buffer): when the
// next stage stops, in_ready can only follow a clock later, and the word that
// arrives in between has to go somewhere. It goes into the spare register,
// and in_ready is simply "the spare register is empty".
module pipe_reg #(
    parameter int unsigned WIDTH          = 8,
    parameter bit          REGISTER_READY = 1'b0
) (
    input  logic             clk,
    input  logic             rst,       // synchronous, active high

    input  logic [WIDTH-1:0] in_data,
    input  logic             in_valid,
    output logic             in_ready,

    output logic [WIDTH-1:0] out_data,
    output logic             out_valid,
    input  logic             out_ready
);
    logic             spare_valid;  // REGISTER_READY only: a second word is waiting
    logic [WIDTH-1:0] spare_data;

    if (REGISTER_READY) begin : g_skid
        assign in_ready = !spare_valid;

        always_ff @(posedge clk) begin
            if (rst) begin
                out_valid   <= 1'b0;
                spare_valid <= 1'b0;
            end else if (spare_valid) begin
                // Full. When the front word is taken, the spare one moves up.
                if (out_ready) begin
                    out_data    <= spare_data;
                    spare_valid <= 1'b0;
                end
            end else if (in_valid) begin
                // A word arrives: behind a front word that stays, it goes into
                // the spare register; otherwise it becomes the front word.
                if (out_valid && !out_ready) begin
                    spare_data  <= in_data;
                    spare_valid <= 1'b1;
                end else begin
                    out_data  <= in_data;
                    out_valid <= 1'b1;
                end
            end else if (out_ready) begin
                out_valid <= 1'b0;
            end
        end
    end else begin : g_plain
        assign in_ready    = !out_valid || out_ready;
        assign spare_valid = 1'b0;
        assign spare_data  = '0;
        wire _unused = &{1'b0, spare_valid, spare_data};

        always_ff @(posedge clk) begin
            if (rst) begin
                out_valid <= 1'b0;
            end else if (in_ready) begin
                out_valid <= in_valid;
                out_data  <= in_data;
            end else if (out_ready) begin
                out_valid <= 1'b0;  // taken, and nothing could move in this clock
            end
        end
    end

endmodule
