// The clock of the core: 25 MHz * FEEDBACK / REFERENCE. The oscillator of the PLL runs OUTPUT times as
// fast and must stay between 400 and 800 MHz. tools/bitstream.py chooses the numbers.

module pll_core #(
    parameter int unsigned REFERENCE = 1,
    parameter int unsigned FEEDBACK = 3,
    parameter int unsigned OUTPUT = 8
) (
    input logic clk_25mhz,
    output logic clk,
    output logic locked
);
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
      .FEEDBK_PATH("CLKOP"),
      .CLKFB_DIV(FEEDBACK)
  ) pll (
      .RST(1'b0),
      .STDBY(1'b0),
      .CLKI(clk_25mhz),
      .CLKOP(clk),
      .CLKOS(),
      .CLKOS2(),
      .CLKOS3(),
      .CLKFB(clk),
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
