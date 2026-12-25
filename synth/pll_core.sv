// The clock of the core. The oscillator of the PLL runs at 25 MHz * FEEDBACK * SECOND / REFERENCE, and
// `clk` is that divided by OUTPUT. The PLL locks on a second output, the oscillator divided by SECOND,
// because the phase detector needs 10 MHz or more: 80 MHz as feedback would allow only 5. The oscillator
// must stay between 400 and 800 MHz. tools/bitstream.py chooses the numbers.

module pll_core #(
    parameter int unsigned REFERENCE = 1,
    parameter int unsigned FEEDBACK = 4,
    parameter int unsigned SECOND = 8,
    parameter int unsigned OUTPUT = 10
) (
    input logic clk_25mhz,
    output logic clk,
    output logic locked
);
  logic feedback;

  (* ICP_CURRENT="12" *) (* LPF_RESISTOR="8" *) (* MFG_ENABLE_FILTEROPAMP="1" *)
  (* MFG_GMCREF_SEL="2" *)
  EHXPLLL #(
      .PLLRST_ENA("DISABLED"),
      .INTFB_WAKE("DISABLED"),
      .STDBY_ENABLE("DISABLED"),
      .DPHASE_SOURCE("DISABLED"),
      .OUTDIVIDER_MUXA("DIVA"),
      .OUTDIVIDER_MUXB("DIVB"),
      .OUTDIVIDER_MUXC("DIVC"),
      .OUTDIVIDER_MUXD("DIVD"),
      .CLKI_DIV(REFERENCE),
      .CLKOP_ENABLE("ENABLED"),
      .CLKOP_DIV(OUTPUT),
      .CLKOP_CPHASE(OUTPUT / 2),
      .CLKOP_FPHASE(0),
      .CLKOS_ENABLE("ENABLED"),
      .CLKOS_DIV(SECOND),
      .CLKOS_CPHASE(SECOND / 2),
      .CLKOS_FPHASE(0),
      .FEEDBK_PATH("CLKOS"),
      .CLKFB_DIV(FEEDBACK)
  ) pll (
      .RST(1'b0),
      .STDBY(1'b0),
      .CLKI(clk_25mhz),
      .CLKOP(clk),
      .CLKOS(feedback),
      .CLKOS2(),
      .CLKOS3(),
      .CLKFB(feedback),
      .CLKINTFB(),
      .PHASESEL0(1'b0),
      .PHASESEL1(1'b0),
      .PHASEDIR(1'b1),
      .PHASESTEP(1'b1),
      .PHASELOADREG(1'b1),
      .PLLWAKESYNC(1'b0),
      .ENCLKOP(1'b0),
      .LOCK(locked),
      .ENCLKOS(),
      .ENCLKOS2(),
      .ENCLKOS3(),
      .INTLOCK(),
      .REFCLK()
  );
endmodule
