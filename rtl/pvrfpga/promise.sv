// From pvrfpga, rtl/common/promise.sv at commit 7ca849b (MIT). Unchanged.
//
// A rule for whoever uses a module, written so that it is checked.
//
// A module's proof holds for users that keep to the module's rules: in the
// proof the rules are assumed, so the solver tries every user that keeps
// them and no other. Whether the design's own users do keep them is a
// question that no proof of the module can answer. So a rule is one line
// that is
//
//   - in a proof (FORMAL)   an assumption;
//   - in simulation         a check: the simulation stops with an error in
//                           the clock the rule is broken, and the error
//                           names this instance. So give the instance a
//                           name that says what the rule is;
//   - in synthesis          nothing. (The front end defines SYNTHESIS by
//                           itself.) Logic that only feeds `kept` goes with
//                           it, since nothing uses it then.
//
//   promise never_over_full (.clk, .rst, .kept(!(in_valid && count == DEPTH)));
//
// `kept` is looked at at every clock edge at which `rst` is low. A module
// without a reset gives 1'b0.
//
// A test that breaks a rule on purpose (to show what the hardware does
// then) sets that instance's `off` for as long, and says why:
//
//   dut.u_engine.u_minor.below_d_at_go.off.value = 1
module promise (
    input logic clk,
    input logic rst,     // synchronous, active high: no rule holds during reset
    input logic kept     // the rule: must be high
);
`ifdef FORMAL
    always_ff @(posedge clk) if (!rst) assume (kept);
`elsif SYNTHESIS
    // Nothing.
`else
    /* verilator lint_off PROCASSINIT */
    logic off = 1'b0;    // set by a test only: see above
    /* verilator lint_on PROCASSINIT */

    always_ff @(posedge clk)
        if (!rst && !off) assert (kept) else $error("a rule for this module's user is broken: the instance's name says which");
`endif
endmodule
