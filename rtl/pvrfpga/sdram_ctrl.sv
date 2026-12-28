// From pvrfpga, rtl/mem/sdram_ctrl.sv at commit 7ca849b (MIT). Without its proof. New: `req_mask`, which bytes a write stores. Changed: C_TURN is one clock shorter, and `waited` is a register.
//
// SDRAM controller for a 16-bit single-data-rate SDRAM (256 Mbit, 4 banks x
// 8192 rows x 512 columns).
//
// What an SDRAM needs from its controller:
//   - a start-up sequence after power-on (wait, precharge, refreshes, mode
//     register) before it stores anything;
//   - for an access: ACTIVATE a row, wait, then READ or WRITE columns of that
//     row, one per clock if wanted, and in the end PRECHARGE (close the row)
//     and wait, before another row can be opened;
//   - an AUTO REFRESH command about every 7.8 microseconds, for ever, or the
//     stored charge leaks away; all rows must be closed for it;
//   - minimum times between all of these, given in the datasheet in
//     nanoseconds. The parameters below take those figures and the clock
//     frequency, and the controller works out the waits in clocks.
//
// User side: one request per word; a request is taken when req_valid &&
// req_ready. A write is complete at that moment as far as the user is
// concerned. A read answers later with rsp_valid for one clock; answers come
// in request order, and several reads can be on their way at once.
//
// Speed: the controller leaves a row open after an access. A request for the
// same row (address bits 23:9 equal) is then taken at once and is on the pins
// in the next clock, so a run of requests within a row moves one word per
// clock, reads and writes mixed. A request for another row waits while the
// open row is closed and the new one opened: 8 clocks at 100 MHz. An open row
// is also closed when a refresh falls due. The user does nothing special for
// any of this; sequential addresses are simply fast. (The chip is left in its
// "burst length 1" mode: every word has its own READ or WRITE command.)
//
// Going from reading to writing costs a pause: the chip is still driving read
// data onto the data pins for some clocks after a READ, and a WRITE must wait
// until they are free. Going from writing to reading costs nothing.
//
// Pin side: every output is a register, so the board wrapper can connect them
// straight to pads. A command the state machine decides on in one clock is on
// the pins in the next; all waits are counted the same way, so the offset
// cancels out. The data pins are split into out / output-enable / in; the
// board wrapper joins them into bidirectional pads. Read data is sampled
// READ_DELAY clocks after the READ command appears on this module's outputs.
// Wired straight to a chip whose clock is the inverse of clk, that is the CAS
// latency; a board wrapper that puts registers between this module and the
// pins, or whose pin delays are a large part of the clock period, needs more
// (see boards/ulx3s/sdram_pads.sv).
module sdram_ctrl #(
    parameter int unsigned CLK_HZ         = 25_000_000,
    parameter int unsigned CAS_LATENCY    = 2,        // 2 or 3: programmed into the chip
    parameter int unsigned READ_DELAY     = CAS_LATENCY,  // clocks from READ on the outputs to sampling the data
    // Datasheet minimums in nanoseconds: the worst case over the ISSI
    // IS42S16160-7 and Alliance AS4C16M16-7 / AS4C32M16-7 parts on ULX3S boards.
    parameter int unsigned T_INIT_NS      = 200_000,  // power-on to first command
    parameter int unsigned T_RC_NS        = 63,       // ACTIVATE or REFRESH to the next one
    parameter int unsigned T_RAS_NS       = 49,       // ACTIVATE to PRECHARGE, at least
    parameter int unsigned T_RAS_MAX_NS   = 100_000,  // ACTIVATE to PRECHARGE, at most
    parameter int unsigned T_RCD_NS       = 21,       // ACTIVATE to READ or WRITE
    parameter int unsigned T_RP_NS        = 21,       // PRECHARGE to the next command
    parameter int unsigned T_WR_NS        = 14,       // written data to PRECHARGE (2 clocks at least)
    parameter int unsigned T_MRD_NS       = 14,       // mode register to next command (2 clocks at least)
    parameter int unsigned T_REFI_NS      = 7_812,    // longest gap between refreshes: 64 ms / 8192 rows
    parameter int unsigned INIT_REFRESHES = 8         // datasheets ask for at least 2
) (
    input  logic        clk,
    input  logic        rst,          // synchronous, active high

    input  logic        req_valid,
    output logic        req_ready,
    input  logic        req_write,
    input  logic [23:0] req_addr,     // word address: {bank[1:0], row[12:0], column[8:0]}
    input  logic        req_same,     // bank and row are those of the request taken before this one
                                      //   (rtl/mem/mem_same_row.sv; a promise, see below)
    input  logic [15:0] req_wdata,
    input  logic [1:0]  req_mask,     // bytes that a write stores
    output logic        rsp_valid,    // one clock per read
    output logic [15:0] rsp_rdata,
    output logic        init_done,    // start-up sequence finished

    output logic        sdram_csn,
    output logic        sdram_rasn,
    output logic        sdram_casn,
    output logic        sdram_wen,
    output logic [1:0]  sdram_ba,
    output logic [12:0] sdram_a,
    output logic [1:0]  sdram_dqm,
    output logic [15:0] sdram_dq_out,
    output logic        sdram_dq_oe,  // 1: drive sdram_dq_out onto the data pins
    input  logic [15:0] sdram_dq_in
);
    // ---- datasheet times as numbers of clocks ----------------------------------
    function automatic int unsigned ns_to_clocks(input int unsigned ns);  // rounded up
        return int'((longint'(ns) * longint'(CLK_HZ) + 64'sd999_999_999) / 64'sd1_000_000_000);
    endfunction

    function automatic int unsigned at_least(input int unsigned a, input int unsigned b);
        return (a > b) ? a : b;
    endfunction

    localparam int unsigned C_INIT = at_least(ns_to_clocks(T_INIT_NS), 1);
    localparam int unsigned C_RC   = at_least(ns_to_clocks(T_RC_NS), 1);
    localparam int unsigned C_RAS  = at_least(ns_to_clocks(T_RAS_NS), 1);
    localparam int unsigned C_RCD  = at_least(ns_to_clocks(T_RCD_NS), 1);
    localparam int unsigned C_RP   = at_least(ns_to_clocks(T_RP_NS), 1);
    localparam int unsigned C_WR   = at_least(ns_to_clocks(T_WR_NS), 2);
    localparam int unsigned C_MRD  = at_least(ns_to_clocks(T_MRD_NS), 2);

    // READ to the next WRITE. The chip drives the data pins for one clock per
    // READ, and the controller samples them READ_DELAY clocks after the READ
    // left its outputs. One clock more, and the chip has let go of the pins
    // before a WRITE drives them, whether the chip is wired directly or
    // through pin registers. With pin registers there is a lot to spare: a
    // WRITE goes through the same ones as the READ did, so its data reaches
    // the pins C_TURN clocks after the READ, and the chip is done 3 clocks
    // after it (CAS latency 2). The pins may be driven one clock early.
    localparam int unsigned C_TURN = READ_DELAY + 1;

    // ACTIVATE to the first READ or WRITE of the row: tRCD, or longer if that
    // access is a WRITE which must still wait for the READs of the row before.
    // The last of those was at least one clock before the PRECHARGE, which was
    // C_RP before this ACTIVATE.
    localparam int unsigned C_FIRST = at_least(C_RCD, (C_TURN > C_RP + 1) ? C_TURN - C_RP - 1 : 0);

    // Longest time from an ACTIVATE until a REFRESH can follow, if nothing but
    // that row's first access is done: the access, then tRAS and the write
    // recovery time, the PRECHARGE and tRP; and tRC in any case. A refresh
    // that falls due waits this long at most, so the refresh timer is set
    // that much short of the datasheet interval.
    localparam int unsigned C_ACCESS     = at_least(at_least(C_FIRST + C_WR, C_RAS) + C_RP, C_RC);
    localparam int unsigned C_REFI       = int'(longint'(T_REFI_NS) * longint'(CLK_HZ) / 64'sd1_000_000_000);
    localparam int unsigned C_REF_PERIOD = C_REFI - C_ACCESS;

    if (CAS_LATENCY != 2 && CAS_LATENCY != 3) begin : g_check_cl
        $error("sdram_ctrl: CAS_LATENCY must be 2 or 3");
    end
    if (READ_DELAY < 2) begin : g_check_rd
        $error("sdram_ctrl: READ_DELAY must be at least 2");
    end
    if (INIT_REFRESHES < 2) begin : g_check_init
        $error("sdram_ctrl: INIT_REFRESHES must be at least 2");
    end
    if (C_REFI < C_ACCESS + 2) begin : g_check_refresh
        $error("sdram_ctrl: clock too slow to keep up the refresh interval");
    end
    // A row stays open from one refresh to the next at most.
    if (T_REFI_NS > T_RAS_MAX_NS) begin : g_check_ras_max
        $error("sdram_ctrl: refresh interval longer than a row may stay open");
    end

    // ---- commands: {CS#, RAS#, CAS#, WE#} --------------------------------------
    localparam logic [3:0] CMD_NOP   = 4'b0111;
    localparam logic [3:0] CMD_ACT   = 4'b0011;  // ACTIVATE: open a row
    localparam logic [3:0] CMD_READ  = 4'b0101;
    localparam logic [3:0] CMD_WRITE = 4'b0100;
    localparam logic [3:0] CMD_PRE   = 4'b0010;  // PRECHARGE: close the row
    localparam logic [3:0] CMD_REF   = 4'b0001;  // AUTO REFRESH
    localparam logic [3:0] CMD_LMR   = 4'b0000;  // LOAD MODE REGISTER

    // Mode register: burst length 1, sequential, the chosen CAS latency.
    localparam logic [12:0] MODE = {6'b000000, 3'(CAS_LATENCY), 1'b0, 3'b000};

    // The command pins must say NOP from the moment the FPGA is configured,
    // before any clock or reset: all-zero would be LOAD MODE REGISTER.
    /* verilator lint_off PROCASSINIT */
    logic [3:0] cmd = CMD_NOP;
    /* verilator lint_on PROCASSINIT */
    assign {sdram_csn, sdram_rasn, sdram_casn, sdram_wen} = cmd;

    // ---- state ---------------------------------------------------------------
    typedef enum logic [1:0] {
        S_INIT,      // power-on wait, then PRECHARGE all
        S_INIT_REF,  // start-up refreshes, then the mode register
        S_IDLE,      // all rows closed: refresh, or open a row for a request
        S_OPEN       // a row is open: READ and WRITE in it, then PRECHARGE
    } state_t;

    localparam int unsigned WW = $clog2(C_INIT + 1);
    localparam int unsigned RW = $clog2(C_RC + 1);
    localparam int unsigned GW = $clog2(at_least(C_RP, C_MRD) + 1);
    localparam int unsigned FW = $clog2(C_REF_PERIOD + 1);
    localparam int unsigned IW = $clog2(INIT_REFRESHES + 1);
    localparam int unsigned AW = $clog2(C_RAS + 1);
    localparam int unsigned DW = $clog2(C_WR + 1);
    localparam int unsigned TW = $clog2(C_TURN + 1);

    state_t        state;
    logic [WW-1:0] wait_cnt;   // clocks until the power-on wait, or tRCD, is over
    logic          waited;     // wait_cnt is 0: a flip-flop, because the wait after power-on makes it long
    logic [RW-1:0] rc_cnt;     // clocks until another ACTIVATE or REFRESH is allowed
    logic [GW-1:0] gap_cnt;    // clocks until the PRECHARGE or mode register has settled
    logic [AW-1:0] ras_cnt;    // clocks until the open row may be closed (tRAS)
    logic [DW-1:0] wr_cnt;     // clocks until the last WRITE allows a PRECHARGE
    logic [TW-1:0] turn_cnt;   // clocks until the last READ allows a WRITE
    logic [FW-1:0] ref_cnt;    // clocks since the last REFRESH, stops at C_REF_PERIOD
    logic [IW-1:0] init_refs;  // start-up refreshes still to do

    /* verilator lint_off UNUSEDSIGNAL */
    logic [14:0]   open_row;   // {bank, row} of the open row: for the proof, nothing here reads it
    /* verilator lint_on UNUSEDSIGNAL */
    logic          pend;       // the request the row was opened for has yet to be done
    logic          is_write;   // that request
    logic [8:0]    col;
    logic [15:0]   wdata;
    logic [1:0]    mask;

    // One bit per clock between a READ on the outputs and its data.
    logic [READ_DELAY-1:0] rd_pipe;

    // A refresh is due: ref_cnt has reached C_REF_PERIOD. A flip-flop that is
    // set in the clock the counter gets there, not a comparison of the
    // counter: this decides `req_ready`, which half the design waits for, and
    // the comparison in front of it was the slowest path of some placements.
    logic refresh_due;
    wire may_start   = (rc_cnt == '0) && (gap_cnt == '0);
    wire turn_ok     = (turn_cnt == '0);

    // A request for the open row is taken at once, unless the row's first
    // access is still waiting, a refresh is due, or it is a write and read
    // data is still on its way.
    //
    // "For the open row": the open row is the row of the request taken last
    // (that one either opened it or was for it), so the request is for the
    // open row exactly when it is for the same row as the one before, and
    // that the user says with it, as `req_same`. Comparing the request's row
    // with open_row here says the same, 15 bits and three logic levels
    // later, at the start of the way to `req_ready`.
    wire hit      = req_same;

    // What the user promises (rtl/common/promise.sv): `req_same` is true.
    logic [14:0] f_before;   // the row of the request taken last,
    logic        f_have;     //   if there was one since reset

    always_ff @(posedge clk) begin
        if (rst) f_have <= 1'b0;
        else if (req_valid && req_ready) begin
            f_before <= req_addr[23:9];
            f_have   <= 1'b1;
        end
    end

    promise same_row_said_right (.clk, .rst, .kept(!(req_valid && f_have) || req_same == (req_addr[23:9] == f_before)));
    wire take_hit = (state == S_OPEN) && !pend && hit && !refresh_due && (!req_write || turn_ok);

    assign req_ready = ((state == S_IDLE) && may_start && !refresh_due) || take_hit;

    // The READ or WRITE to issue in this clock, if any: the access the row was
    // opened for, once tRCD is over, or a request just taken.
    wire        go_pend  = pend && waited && (!is_write || turn_ok);
    wire        go       = (state == S_OPEN) && (go_pend || (req_valid && take_hit));
    wire        go_write = pend ? is_write : req_write;
    wire [8:0]  go_col   = pend ? col      : req_addr[8:0];
    wire [15:0] go_wdata = pend ? wdata    : req_wdata;

    // The open row is in the way: a refresh is due, or a request is waiting
    // for another row. It can be closed once tRAS and the write recovery time
    // are over. (After a READ, one clock is enough, and that much has always
    // passed: a READ decided in the last clock is on the pins in this one.)
    wire close    = !pend && (refresh_due || (req_valid && !hit));
    wire close_ok = (ras_cnt == '0) && (wr_cnt == '0);

    always_ff @(posedge clk) begin
        // Unless a state says otherwise below: no command, data pins released,
        // no answer, and every timer moves on by one clock.
        cmd         <= CMD_NOP;
        sdram_dq_oe <= 1'b0;
        rsp_valid   <= 1'b0;
        if (!waited) wait_cnt <= wait_cnt - 1'b1;
        waited <= (wait_cnt <= WW'(1));
        if (rc_cnt   != '0) rc_cnt   <= rc_cnt - 1'b1;
        if (gap_cnt  != '0) gap_cnt  <= gap_cnt - 1'b1;
        if (ras_cnt  != '0) ras_cnt  <= ras_cnt - 1'b1;
        if (wr_cnt   != '0) wr_cnt   <= wr_cnt - 1'b1;
        if (turn_cnt != '0) turn_cnt <= turn_cnt - 1'b1;
        if (!refresh_due) begin
            ref_cnt     <= ref_cnt + 1'b1;
            refresh_due <= (ref_cnt == FW'(C_REF_PERIOD - 1));
        end

        rd_pipe <= {rd_pipe[READ_DELAY-2:0], 1'b0};
        if (rd_pipe[READ_DELAY-1]) begin
            rsp_valid <= 1'b1;
            rsp_rdata <= sdram_dq_in;
        end

        if (rst) begin
            state     <= S_INIT;
            wait_cnt  <= WW'(C_INIT - 1);
            waited    <= (C_INIT == 1);
            rc_cnt    <= '0;
            gap_cnt   <= '0;
            ras_cnt   <= '0;
            wr_cnt    <= '0;
            turn_cnt  <= '0;
            ref_cnt   <= '0;
            refresh_due <= 1'b0;
            init_refs <= IW'(INIT_REFRESHES);
            init_done <= 1'b0;
            pend      <= 1'b0;
            rd_pipe   <= '0;
            rsp_valid <= 1'b0;  // a read cut off by reset is not answered
            sdram_dqm <= 2'b11;
        end else begin
            unique case (state)
                S_INIT: if (waited) begin
                    cmd         <= CMD_PRE;
                    sdram_a[10] <= 1'b1;  // all banks
                    gap_cnt     <= GW'(C_RP - 1);
                    state       <= S_INIT_REF;
                end

                S_INIT_REF: if (may_start) begin
                    if (init_refs != '0) begin
                        cmd       <= CMD_REF;
                        rc_cnt    <= RW'(C_RC - 1);
                        ref_cnt   <= '0;
                        refresh_due <= 1'b0;
                        init_refs <= init_refs - 1'b1;
                    end else begin
                        cmd       <= CMD_LMR;
                        sdram_ba  <= 2'b00;
                        sdram_a   <= MODE;
                        gap_cnt   <= GW'(C_MRD - 1);
                        sdram_dqm <= 2'b00;
                        init_done <= 1'b1;
                        state     <= S_IDLE;
                    end
                end

                S_IDLE: if (may_start) begin
                    if (refresh_due) begin
                        cmd     <= CMD_REF;
                        rc_cnt  <= RW'(C_RC - 1);
                        ref_cnt <= '0;
                        refresh_due <= 1'b0;
                    end else if (req_valid) begin
                        cmd      <= CMD_ACT;
                        sdram_ba <= req_addr[23:22];
                        sdram_a  <= req_addr[21:9];
                        open_row <= req_addr[23:9];
                        pend     <= 1'b1;
                        is_write <= req_write;
                        col      <= req_addr[8:0];
                        wdata    <= req_wdata;
                        mask     <= req_mask;
                        rc_cnt   <= RW'(C_RC - 1);
                        ras_cnt  <= AW'(C_RAS - 1);
                        wait_cnt <= WW'(C_RCD - 1);
                        waited   <= (C_RCD == 1);
                        state    <= S_OPEN;
                    end
                end

                S_OPEN: begin
                    // The address and data pins are loaded in every clock of
                    // this state, with what a READ, WRITE or PRECHARGE would
                    // need; only the command waits for the decision whether
                    // there is one. With no command the memory does not look
                    // at them. (Loaded only with `go`, the pins' flip-flops
                    // were the end of the design's slowest path: row
                    // comparison, hit, go, and then 29 enables and resets.)
                    // A10: low for a READ or WRITE (no automatic precharge),
                    // high for a PRECHARGE (all banks). Nothing is pending
                    // and the request is not for this row, or a refresh is
                    // due: then the command, if any, is a PRECHARGE.
                    sdram_a      <= {2'b00, !pend && (refresh_due || !hit), 1'b0, go_col};
                    sdram_dq_out <= go_wdata;
                    // Low for a READ: its data comes two clocks later, and the mask acts on it then.
                    // With a CAS latency of 3 the data of the last READ is still to come while a WRITE
                    // waits for its turn, so the mask waits as well.
                    sdram_dqm    <= go_write && turn_ok ? ~(pend ? mask : req_mask) : 2'b00;
                    if (go) begin
                        cmd         <= go_write ? CMD_WRITE : CMD_READ;
                        sdram_dq_oe <= go_write;
                        rd_pipe[0]  <= !go_write;
                        pend        <= 1'b0;
                        if (go_write) wr_cnt   <= DW'(C_WR - 1);
                        else          turn_cnt <= TW'(C_TURN - 1);
                    end else if (close && close_ok) begin
                        cmd     <= CMD_PRE;
                        gap_cnt <= GW'(C_RP - 1);
                        state   <= S_IDLE;
                    end
                end

                default: state <= S_INIT;
            endcase
        end
    end

endmodule
