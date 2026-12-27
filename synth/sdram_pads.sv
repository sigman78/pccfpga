// From pvrfpga, boards/ulx3s/sdram_pads.sv at commit 7ca849b (MIT). Changed: the mask pins have registers like all other pins, because the masks differ now.
//
// ULX3S SDRAM pins: registers in the I/O cells, the clock output and the
// bidirectional data pins.
//
// A clock period is 10 ns (100 MHz; the figures worked through below are for
// 12 ns, 83.3 MHz, where they were first written down) and the wiring inside the FPGA between a
// register and a pin can take a good part of it, differently for every pin.
// So the last register before each output pin, and the first after each
// input pin, sits in the I/O cell next to the pin itself, where that delay is
// small and the same for all pins. (* syn_useioff *) asks the place-and-route
// tool to put a register there. One more ordinary register stage in front
// gives the tool freedom to bring the signals across the chip.
//
// Timing, with T = 0 the clock edge at which the I/O registers put a command
// on the pins, and d the delay through an I/O buffer (about 2 ns):
//   - The chip's clock is clk_sdram, later than ours by SDRAM_PHASE_DEG: at
//     255 degrees it rises near T = 8.5 ns + d. Command and data pins changed
//     at T = 0 + d: about 8.5 ns of setup against the 1.5 ns the chip needs,
//     and they stay for 3.5 ns after, against 0.8 ns of hold.
//   - With CAS latency 2 the chip puts read data out 5.4 ns after its clock
//     edge at T = 20.5 ns + d and holds it until 2.7 ns after the edge at
//     T = 32.5 ns + d. Seen at our input register, after the input buffer as
//     well, that is roughly T = 30 .. 39 ns: the edge at T = 36 ns is the one
//     that falls inside, three clocks after the command went out.
//   So from a READ on the controller's outputs to valid data on dq_in:
//   2 (output registers) + 3 + 1 (input register) = 6 clocks.
//
// Measured on the board with scripts/sdram_scan.py (IS42S16160G, the
// self-test over all 32 MB, which reads a word in every clock), in steps of
// 30 degrees (1 ns):
//
//   83.3 MHz   read delay 6: error-free from 180 to 330 degrees (6 to 11 ns);
//              fails at 150 and below, where the read data is not there yet
//              at our edge, and at 0 (360), where the chip's clock edge meets
//              the pins changing. Default 255 degrees, the middle, with at
//              least 2.5 ns to spare on either side.
//              Read delay 5: 30 to 120 degrees only.
//   100 MHz    (SYS_DIV 5, the default here) read delay 6: 126 to 342
//              degrees, middle 234, the default. Read delay 5: 36 to 90
//              degrees; 7: never.
//   125 MHz    (SYS_DIV 4) read delay 6: 67.5 to 315 degrees, in steps of
//              22.5 (0.5 ns), default 180. Measured with `just memory-phase`.
//
// The right phase depends on the clock period, so it has to be measured again
// whenever SYS_DIV changes.
//
// An earlier scan, made when the controller read one word at a time, showed a
// much wider range (from 54 degrees, and any phase at a read delay of 7).
// That was misleading: after a single read nothing drives the data pins, so
// the value lingers on them and can be sampled far too late. Measure with
// reads that follow each other without a gap.
module sdram_pads (
    input  logic        clk,          // system clock
    input  logic        clk_sdram,    // delayed copy, for the chip's clock pin only

    // From rtl/mem/sdram_ctrl.sv
    input  logic        csn,
    input  logic        rasn,
    input  logic        casn,
    input  logic        wen,
    input  logic [1:0]  ba,
    input  logic [12:0] a,
    input  logic [1:0]  dqm,
    input  logic [15:0] dq_out,
    input  logic        dq_oe,
    output logic [15:0] dq_in,

    // Pins
    output logic        sdram_clk,
    output logic        sdram_cke,
    output logic        sdram_csn,
    output logic        sdram_rasn,
    output logic        sdram_casn,
    output logic        sdram_wen,
    output logic [1:0]  sdram_ba,
    output logic [12:0] sdram_a,
    output logic [1:0]  sdram_dqm,
    inout  wire  [15:0] sdram_d
);
    assign sdram_cke = 1'b1;  // clock always enabled

    // A clock leaves the FPGA through a double-data-rate output cell fed with
    // constants (1 after the rising edge, 0 after the falling edge), so that
    // it has the same kind of path to its pin as the data has.
    ODDRX1F u_clk (
        .SCLK(clk_sdram),
        .RST (1'b0),
        .D0  (1'b1),
        .D1  (1'b0),
        .Q   (sdram_clk)
    );

    // Outputs: one ordinary stage, then the I/O cell stage. The command pins
    // start as NOP (chip select low, the other three high), as in the controller.
    /* verilator lint_off PROCASSINIT */
    logic [3:0]  cmd_q = 4'b0111;
    logic [1:0]  ba_q, dqm_q;
    logic [12:0] a_q;
    logic [15:0] dq_out_q;

    (* syn_useioff, ioff_dir = "output" *) logic [3:0]  cmd_pad = 4'b0111;
    (* syn_useioff, ioff_dir = "output" *) logic [1:0]  ba_pad;
    (* syn_useioff, ioff_dir = "output" *) logic [12:0] a_pad;
    (* syn_useioff, ioff_dir = "output" *) logic [1:0]  dqm_pad;
    (* syn_useioff, ioff_dir = "output" *) logic [15:0] dq_out_pad;
    (* syn_useioff, ioff_dir = "input"  *) logic [15:0] dq_in_pad;
    /* verilator lint_on PROCASSINIT */

    // The output enable cannot go into the I/O cell, so it is made uncritical
    // instead: the pins are driven for two clocks, the one before the data is
    // there and the one in which the chip samples it.
    logic oe_q, oe_pad;

    always_ff @(posedge clk) begin
        cmd_q    <= {csn, rasn, casn, wen};
        ba_q     <= ba;
        a_q      <= a;
        dqm_q    <= dqm;
        dq_out_q <= dq_out;
        oe_q     <= dq_oe;

        cmd_pad    <= cmd_q;
        ba_pad     <= ba_q;
        a_pad      <= a_q;
        dqm_pad    <= dqm_q;
        dq_out_pad <= dq_out_q;
        oe_pad     <= dq_oe || oe_q;

        dq_in_pad  <= sdram_d;
    end

    assign {sdram_csn, sdram_rasn, sdram_casn, sdram_wen} = cmd_pad;
    assign sdram_ba  = ba_pad;
    assign sdram_a   = a_pad;
    assign sdram_dqm = dqm_pad;

    // Bidirectional data pins: driven while oe_pad is high, otherwise released
    // (high impedance, 'z) so the chip can drive them.
    assign sdram_d = oe_pad ? dq_out_pad : 16'bz;
    assign dq_in   = dq_in_pad;
endmodule
