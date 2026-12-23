// From pvrfpga, rtl/video/tmds_encoder.sv at commit 7ca849b (MIT). Without its proof.
//
// TMDS encoder for one DVI lane (DVI 1.0 spec, section 3.2.2, figure 3-5).
//
// Turns each 8-bit value into a 10-bit symbol in two steps:
//   1. Transition minimising: chain the bits with XOR or XNOR, whichever gives
//      fewer 0/1 changes on the wire. Bit 8 records which was used.
//   2. DC balancing: send the result as is or inverted, whichever pulls the
//      running count of ones versus zeros back towards zero. Bit 9 records it.
// While de is low, one of four fixed control symbols carries c instead. They
// have many transitions, which is how a receiver finds the symbol boundaries.
//
// q is registered: it appears one clock after d, c and de.
module tmds_encoder (
    input  logic       clk,
    input  logic       rst,  // synchronous, active high
    input  logic       de,   // high: encode d; low: send control symbol for c
    input  logic [7:0] d,
    input  logic [1:0] c,
    output logic [9:0] q     // q[0] goes on the wire first
);
    localparam logic [9:0] CTRL_0 = 10'b1101010100;
    localparam logic [9:0] CTRL_1 = 10'b0010101011;
    localparam logic [9:0] CTRL_2 = 10'b0101010100;
    localparam logic [9:0] CTRL_3 = 10'b1010101011;

    // ---- step 1: transition minimised code q_m ---------------------------------
    logic [3:0] ones_d;    // number of ones in d
    logic       use_xnor;
    logic [8:0] q_m;

    always_comb begin
        logic acc;  // the previous output bit while walking along the chain

        ones_d = '0;
        for (int i = 0; i < 8; i++) ones_d = ones_d + 4'(d[i]);

        use_xnor = (ones_d > 4'd4) || (ones_d == 4'd4 && !d[0]);

        acc    = d[0];
        q_m[0] = acc;
        for (int i = 1; i < 8; i++) begin
            acc    = use_xnor ? ~(acc ^ d[i]) : (acc ^ d[i]);
            q_m[i] = acc;
        end
        q_m[8] = ~use_xnor;
    end

    // ---- step 2: DC balance ----------------------------------------------------
    logic        [3:0] ones_qm;  // number of ones in q_m[7:0]
    logic signed [4:0] diff_qm;  // ones minus zeros in q_m[7:0]: -8 .. +8
    logic signed [4:0] cnt;      // running disparity: ones minus zeros sent so far
    logic signed [4:0] cnt_next;
    logic        [9:0] q_next;

    always_comb begin
        ones_qm = '0;
        for (int i = 0; i < 8; i++) ones_qm = ones_qm + 4'(q_m[i]);
        diff_qm = ($signed({1'b0, ones_qm}) - 5'sd4) <<< 1;

        if (cnt == 5'sd0 || diff_qm == 5'sd0) begin
            // Nothing to correct: bit 9 is chosen to balance bit 8 itself.
            q_next   = {~q_m[8], q_m[8], q_m[8] ? q_m[7:0] : ~q_m[7:0]};
            cnt_next = q_m[8] ? cnt + diff_qm : cnt - diff_qm;
        end else if ((cnt > 5'sd0) == (diff_qm > 5'sd0)) begin
            // The symbol would push the disparity further out: invert it.
            q_next   = {1'b1, q_m[8], ~q_m[7:0]};
            cnt_next = cnt - diff_qm + (q_m[8] ? 5'sd2 : 5'sd0);
        end else begin
            q_next   = {1'b0, q_m[8], q_m[7:0]};
            cnt_next = cnt + diff_qm - (q_m[8] ? 5'sd0 : 5'sd2);
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            q   <= CTRL_0;
            cnt <= '0;
        end else if (de) begin
            q   <= q_next;
            cnt <= cnt_next;
        end else begin
            cnt <= '0;
            unique case (c)
                2'b00: q <= CTRL_0;
                2'b01: q <= CTRL_1;
                2'b10: q <= CTRL_2;
                2'b11: q <= CTRL_3;
            endcase
        end
    end

endmodule
