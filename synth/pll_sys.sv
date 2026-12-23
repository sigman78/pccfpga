// From pvrfpga, boards/ulx3s/pll_sys.sv at commit 7ca849b (MIT). Unchanged. `clk_sys` is the clock of the SDRAM here.
//
// ULX3S clocks: one ECP5 PLL turns the 25 MHz oscillator into
//   clk_sys    100 MHz    system clock (host port, memory, renderer); 500 MHz / SYS_DIV
//   clk_shift  125 MHz    video serialiser, 5x the pixel clock
//   clk_pix     25 MHz    pixel clock
//   clk_sdram  100 MHz    same as clk_sys but later by SDRAM_PHASE_DEG; goes
//                         only to the SDRAM's clock pin
//
// Inside the PLL an oscillator (the VCO) runs at 500 MHz, and each output is
// that divided by a whole number: 500/SYS_DIV, 500/4, 500/20. 500 MHz is the
// one VCO frequency in the allowed 400-800 MHz range that gives the two video
// rates exactly, which is why this file is written by hand: ecppll picks a VCO
// for its first output only. The VCO is locked to the input through the
// 125 MHz output: 125 MHz / 5 is compared with the 25 MHz input.
//
// SYS_DIV picks the system clock: 5 gives 100 MHz (10 ns), 6 gives 83.3 MHz
// (12 ns), 8 gives 62.5 MHz. The sibling project went from 100 to 83.3 MHz
// when its 2D accelerator made 100 a tight fit; this one starts at 100 again
// and falls back the same way if it must (docs/plan.md). To change, set SYS_DIV
// in the Makefile and measure the SDRAM clock phase again
// (scripts/sdram_scan.py), since the right phase depends on the period.
//
// An output can be delayed in steps of one eighth of a VCO period, 0.25 ns:
// CPHASE counts whole VCO periods and FPHASE the eighths. Every output starts
// from CPHASE 2, so that the undelayed ones are in step with each other.
module pll_sys #(
    parameter int unsigned SYS_DIV         = 5,
    parameter int unsigned SDRAM_PHASE_DEG = 234  // in steps of 0.25 ns: 9 degrees at SYS_DIV 5
) (
    input  logic clk_25mhz,
    output logic clk_sys,
    output logic clk_shift,
    output logic clk_pix,
    output logic clk_sdram,
    output logic locked
);
    // One system clock period is 8 * SYS_DIV eighths of a VCO period.
    localparam int unsigned STEPS  = (SDRAM_PHASE_DEG % 360) * 8 * SYS_DIV / 360;
    localparam int unsigned CPHASE = 2 + STEPS / 8;
    localparam int unsigned FPHASE = STEPS % 8;

    if ((SDRAM_PHASE_DEG * 8 * SYS_DIV) % 360 != 0) begin : g_check_phase
        $error("pll_sys: SDRAM_PHASE_DEG must be a whole number of 0.25 ns steps");
    end
    if (SYS_DIV < 4 || SYS_DIV > 20) begin : g_check_div
        $error("pll_sys: SYS_DIV out of range");
    end

    // The FREQUENCY_PIN attributes are for reports only: nextpnr works the
    // output frequencies out from the input's and the dividers.
    /* verilator lint_off PINCONNECTEMPTY */
    (* FREQUENCY_PIN_CLKI="25" *)
    (* FREQUENCY_PIN_CLKOP="125" *)
    (* FREQUENCY_PIN_CLKOS2="25" *)
    (* ICP_CURRENT="12" *) (* LPF_RESISTOR="8" *) (* MFG_ENABLE_FILTEROPAMP="1" *) (* MFG_GMCREF_SEL="2" *)
    EHXPLLL #(
        .PLLRST_ENA      ("DISABLED"),
        .INTFB_WAKE      ("DISABLED"),
        .STDBY_ENABLE    ("DISABLED"),
        .DPHASE_SOURCE   ("DISABLED"),
        .OUTDIVIDER_MUXA ("DIVA"),
        .OUTDIVIDER_MUXB ("DIVB"),
        .OUTDIVIDER_MUXC ("DIVC"),
        .OUTDIVIDER_MUXD ("DIVD"),
        .CLKI_DIV        (1),
        .CLKOP_ENABLE    ("ENABLED"),
        .CLKOP_DIV       (4),          // 125 MHz
        .CLKOP_CPHASE    (2),
        .CLKOP_FPHASE    (0),
        .CLKOS_ENABLE    ("ENABLED"),
        .CLKOS_DIV       (SYS_DIV),    // the system clock
        .CLKOS_CPHASE    (2),
        .CLKOS_FPHASE    (0),
        .CLKOS2_ENABLE   ("ENABLED"),
        .CLKOS2_DIV      (20),         // 25 MHz
        .CLKOS2_CPHASE   (2),
        .CLKOS2_FPHASE   (0),
        .CLKOS3_ENABLE   ("ENABLED"),
        .CLKOS3_DIV      (SYS_DIV),    // the same, delayed
        .CLKOS3_CPHASE   (CPHASE),
        .CLKOS3_FPHASE   (FPHASE),
        .FEEDBK_PATH     ("CLKOP"),
        .CLKFB_DIV       (5)           // 25 MHz x 5 = 125 MHz at CLKOP
    ) u_pll (
        .RST         (1'b0),
        .STDBY       (1'b0),
        .CLKI        (clk_25mhz),
        .CLKOP       (clk_shift),
        .CLKOS       (clk_sys),
        .CLKOS2      (clk_pix),
        .CLKOS3      (clk_sdram),
        .CLKFB       (clk_shift),
        .CLKINTFB    (),
        .PHASESEL0   (1'b0),
        .PHASESEL1   (1'b0),
        .PHASEDIR    (1'b1),
        .PHASESTEP   (1'b1),
        .PHASELOADREG(1'b1),
        .PLLWAKESYNC (1'b0),
        .ENCLKOP     (1'b0),
        .LOCK        (locked),
        .ENCLKOS     (),
        .ENCLKOS2    (),
        .ENCLKOS3    (),
        .INTLOCK     (),
        .REFCLK      ()
    );
    /* verilator lint_on PINCONNECTEMPTY */
endmodule
