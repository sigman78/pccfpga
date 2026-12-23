// From pvrfpga, sim/models/sdram_model.sv at commit 7ca849b (MIT). Unchanged.
//
// Simulation model of a 16-bit SDR SDRAM (4 banks), for testbenches only.
//
// It stores data like the real chip, and it is strict: every command is checked
// against the datasheet rules, measured in simulated nanoseconds rather than in
// clocks, so that it shares no arithmetic with the controller under test. Each
// violation prints a message and adds one to `errors`; a testbench passes only
// if `errors` is still zero at the end.
//
// Limits: burst length 1 only, no automatic precharge, CKE must stay high.
// `power_off` stands for the supply: while it is high the model forgets its
// state (the stored data is kept, for convenience), and the power-on wait is
// measured from the moment it goes low.
// The data pins are split into in / out, as on the controller; `dq_i_oe` tells
// the model whether the other side is driving, which a real chip cannot see
// but which lets the model report both sides driving at once.
//
// Read data is on `dq_o` for exactly one clock, from the clock edge before
// the one where CAS latency says it is valid. Outside that clock `dq_o`
// carries random values, so a controller that samples a clock early or late
// reads rubbish, as it would on the board.
/* verilator lint_off BLKSEQ */
module sdram_model #(
    parameter int unsigned ROW_BITS   = 13,
    parameter int unsigned COL_BITS   = 9,
    // Datasheet minimums in nanoseconds (same worst case as rtl/mem/sdram_ctrl.sv).
    parameter real         T_INIT_NS  = 200_000.0,
    parameter real         T_RC_NS    = 63.0,
    parameter real         T_RAS_NS   = 49.0,
    parameter real         T_RCD_NS   = 21.0,
    parameter real         T_RP_NS    = 21.0,
    parameter real         T_RRD_NS   = 14.0,
    parameter real         T_WR_NS    = 14.0,
    parameter real         T_MRD_NS   = 14.0,
    parameter real         T_RAS_MAX_NS = 100_000.0,  // a row may not stay open longer
    // Refresh rule: any REF_WINDOW consecutive refreshes must fit in T_REF_NS.
    // The real figures are 8192 in 64 ms; a testbench may check a shorter
    // window at the same rate to keep simulations short.
    parameter int unsigned REF_WINDOW = 8192,
    parameter real         T_REF_NS   = 64_000_000.0
) (
    input  logic                clk,
    input  logic                power_off,
    input  logic                cke,
    input  logic                csn,
    input  logic                rasn,
    input  logic                casn,
    input  logic                wen,
    input  logic [1:0]          ba,
    input  logic [ROW_BITS-1:0] a,
    input  logic [1:0]          dqm,
    input  logic [15:0]         dq_i,
    input  logic                dq_i_oe,
    output logic [15:0]         dq_o,
    output logic                dq_o_oe,
    output int unsigned         errors
);
    localparam int unsigned AW = 2 + ROW_BITS + COL_BITS;

    logic [15:0] mem [1 << AW];

    // Per bank: is a row open, which one, and when things last happened.
    logic                bank_open [4];
    logic [ROW_BITS-1:0] bank_row  [4];
    real                 t_act     [4];
    real                 t_pre     [4];
    real                 t_write   [4];
    real                 t_ref;
    real                 t_lmr;

    // Start-up sequence progress.
    logic        seen_precharge_all;
    int unsigned init_refreshes;
    logic        mode_set;
    int unsigned cas_latency;

    // Times of the last REF_WINDOW refreshes.
    real         ref_times [REF_WINDOW];
    int unsigned ref_count;

    // Read data on its way out: slot [n] goes onto the pins n clocks from now.
    logic        rd_valid [4];
    logic [15:0] rd_data  [4];
    logic [1:0]  dqm_q;  // DQM one clock ago: it acts on read data two clocks later

    real now;
    real t_power;  // when the supply came up

    task automatic fail(input string msg);
        errors = errors + 1;
        $display("[sdram_model %0t] ERROR: %s", $time, msg);
    endtask

    // "At least `min` ns since `since`", with a little slack for rounding.
    function automatic logic too_soon(input real since, input real min);
        return (now - since) < (min - 0.001);
    endfunction

    function automatic logic all_idle();
        return !(bank_open[0] || bank_open[1] || bank_open[2] || bank_open[3]);
    endfunction

    task automatic check_after_precharge(input string what);
        for (int b = 0; b < 4; b++) begin
            if (too_soon(t_pre[b], T_RP_NS)) fail({what, " too soon after PRECHARGE (tRP)"});
        end
    endtask

    task automatic precharge(input int b);
        if (bank_open[b]) begin
            if (too_soon(t_act[b], T_RAS_NS)) fail("PRECHARGE too soon after ACTIVATE (tRAS)");
            if (too_soon(t_write[b], T_WR_NS)) fail("PRECHARGE too soon after written data (tWR)");
            if ((now - t_act[b]) > T_RAS_MAX_NS) fail("row left open too long (tRAS max)");
        end
        bank_open[b] = 1'b0;
        t_pre[b]     = now;
    endtask

    task automatic power_up();
        seen_precharge_all = 1'b0;
        init_refreshes     = 0;
        mode_set           = 1'b0;
        cas_latency        = 2;
        ref_count          = 0;
        t_ref              = -1.0e9;
        t_lmr              = -1.0e9;
        dq_o_oe            = 1'b0;
        dqm_q              = 2'b11;
        for (int b = 0; b < 4; b++) begin
            bank_open[b] = 1'b0;
            t_act[b]     = -1.0e9;
            t_pre[b]     = -1.0e9;
            t_write[b]   = -1.0e9;
            rd_valid[b]  = 1'b0;
        end
    endtask

    initial begin
        errors  = 0;
        t_power = 0.0;
        power_up();
    end

    always @(posedge clk) begin
        automatic logic [3:0]    command = {csn, rasn, casn, wen};
        automatic int            b       = int'(ba);
        automatic logic [AW-1:0] addr    = {ba, bank_row[ba], a[COL_BITS-1:0]};
        now = $realtime;

        if (power_off) begin
            power_up();
            t_power = now;
            command = 4'b1111;
        end

        if (!cke) fail("CKE low is not supported by this model");

        // ---- read data out -------------------------------------------------
        // Slot 1 holds data that is valid at the next clock edge: drive it now.
        if (rd_valid[1]) begin
            dq_o    <= rd_data[1];
            if (dqm_q[0]) dq_o[7:0]  <= 8'($urandom);
            if (dqm_q[1]) dq_o[15:8] <= 8'($urandom);
            dq_o_oe <= 1'b1;
            if (dq_i_oe) fail("both sides drive the data pins");
        end else begin
            dq_o    <= 16'($urandom);
            dq_o_oe <= 1'b0;
        end
        for (int i = 1; i < 4; i++) begin
            rd_valid[i-1] = rd_valid[i];
            rd_data[i-1]  = rd_data[i];
        end
        rd_valid[3] = 1'b0;
        dqm_q       = dqm;

        // ---- commands ----------------------------------------------------------
        if (command[3] == 1'b0 && command != 4'b0111) begin
            if (too_soon(t_power, T_INIT_NS)) fail("command before the power-on wait is over");
            if (too_soon(t_lmr, T_MRD_NS)) fail("command too soon after LOAD MODE REGISTER (tMRD)");
            if (!seen_precharge_all && !(command == 4'b0010 && a[10]))
                fail("first command after power-on must be PRECHARGE of all banks");
        end

        case (command)
            4'b0011: begin  // ACTIVATE
                if (!(mode_set && init_refreshes >= 2)) fail("ACTIVATE before the start-up sequence is complete");
                if (bank_open[b]) fail("ACTIVATE on a bank whose row is already open");
                if (too_soon(t_pre[b], T_RP_NS)) fail("ACTIVATE too soon after PRECHARGE (tRP)");
                if (too_soon(t_act[b], T_RC_NS)) fail("ACTIVATE too soon after ACTIVATE (tRC)");
                if (too_soon(t_ref, T_RC_NS)) fail("ACTIVATE too soon after REFRESH (tRC)");
                for (int o = 0; o < 4; o++) begin
                    if (o != b && too_soon(t_act[o], T_RRD_NS)) fail("ACTIVATE too soon after ACTIVATE of another bank (tRRD)");
                end
                bank_open[b] = 1'b1;
                bank_row[b]  = a;
                t_act[b]     = now;
            end

            4'b0101, 4'b0100: begin  // READ, WRITE
                if (!bank_open[b]) fail("READ or WRITE on a bank with no open row");
                if (too_soon(t_act[b], T_RCD_NS)) fail("READ or WRITE too soon after ACTIVATE (tRCD)");
                if (a[10]) fail("automatic precharge is not supported by this model");
                if (command == 4'b0101) begin
                    rd_valid[cas_latency-1] = 1'b1;
                    rd_data[cas_latency-1]  = mem[addr];
                end else begin
                    if (!dq_i_oe) fail("WRITE with nobody driving the data pins");
                    if (dq_o_oe) fail("WRITE while read data is still on the data pins");
                    if (!dqm[0]) mem[addr][7:0]  = dq_i[7:0];
                    if (!dqm[1]) mem[addr][15:8] = dq_i[15:8];
                    t_write[b] = now;
                end
            end

            4'b0010: begin  // PRECHARGE
                if (a[10]) begin
                    for (int o = 0; o < 4; o++) precharge(o);
                    seen_precharge_all = 1'b1;
                end else begin
                    precharge(b);
                end
            end

            4'b0001: begin  // AUTO REFRESH
                if (!all_idle()) fail("REFRESH with a row open");
                check_after_precharge("REFRESH");
                if (too_soon(t_ref, T_RC_NS)) fail("REFRESH too soon after REFRESH (tRC)");
                for (int o = 0; o < 4; o++) begin
                    if (too_soon(t_act[o], T_RC_NS)) fail("REFRESH too soon after ACTIVATE (tRC)");
                end
                // The chip refreshes its rows in turn, so each row is refreshed
                // once in every REF_WINDOW refreshes.
                if (mode_set && ref_count >= REF_WINDOW && (now - ref_times[ref_count % REF_WINDOW]) > T_REF_NS)
                    fail("refreshes too far apart: a row went unrefreshed for too long");
                ref_times[ref_count % REF_WINDOW] = now;
                ref_count      = ref_count + 1;
                init_refreshes = init_refreshes + 1;
                t_ref          = now;
            end

            4'b0000: begin  // LOAD MODE REGISTER
                if (!all_idle()) fail("LOAD MODE REGISTER with a row open");
                check_after_precharge("LOAD MODE REGISTER");
                if (too_soon(t_ref, T_RC_NS)) fail("LOAD MODE REGISTER too soon after REFRESH (tRC)");
                if (a[2:0] != 3'b000) fail("this model supports burst length 1 only");
                if (a[6:4] != 3'd2 && a[6:4] != 3'd3) fail("CAS latency must be 2 or 3");
                cas_latency = int'(a[6:4]);
                mode_set    = 1'b1;
                t_lmr       = now;
            end

            4'b0110: fail("BURST TERMINATE is not supported by this model");

            default: ;  // NOP or chip not selected
        endcase
    end
endmodule
/* verilator lint_on BLKSEQ */
