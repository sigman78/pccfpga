// Gives every port of the core a name that tb/bench.py can reach. The macros CORE and TARGET select
// the module and its target, LANES can change the physical lanes of the target, and PARAMETERS can set
// more parameters: `, .NAME(1)`.

`ifndef PARAMETERS
`define PARAMETERS
`endif

module tb_top;
  import core_pkg::*, target_pkg::*;
  function automatic target_t target();
    target_t t = `TARGET;
`ifdef LANES
    t.phys_lanes = `LANES;
    t.fma_units  = `LANES;
`endif
    return t;
  endfunction
  localparam target_t T = target();

  /* verilator public_flat_rw_on */
  logic clk, rst;
  logic imem_we;
  logic [$clog2(T.imem_depth)-1:0] imem_addr;
  logic [63:0] imem_data;
  logic launch_valid, launch_ready;
  logic [31:0] entry_pc, grid_x, grid_y, block_x, block_y;
  logic [31:0] vgpr_count, lds_bytes, const_base, const_size;

  logic mem_req_valid, mem_req_ready, mem_req_write;
  /* verilator lint_off UNUSEDSIGNAL */
  /* verilator lint_off UNDRIVEN */
  logic mem_req_atomic, turn, claim, advance;  // for several cores
  /* verilator lint_on UNDRIVEN */
  /* verilator lint_on UNUSEDSIGNAL */
  assign turn = 1'b1;
  assign advance = claim;
  logic [31:0] mem_req_addr;
  logic [T.mem_bus_width-1:0] mem_req_data;
  logic [T.mem_bus_width/8-1:0] mem_req_strobe;
  logic mem_resp_valid, mem_resp_ready;
  logic [T.mem_bus_width-1:0] mem_resp_data;

  logic fault_valid;
  logic [31:0] fault_pc, fault_bid_x, fault_bid_y;
  logic [2:0] fault_cause, fault_warp_id;

  // Each of the two that can finish in one cycle
  logic [1:0] commit_valid;
  logic [1:0][31:0] commit_bid_x, commit_bid_y, commit_seq, commit_pc, commit_clock;
  logic [1:0][2:0] commit_warp_id;
  logic [1:0][63:0] commit_instr;
  logic [1:0][WARP_SIZE-1:0] commit_exec_mask;
  logic [1:0] commit_rd_en, commit_pd_en, commit_exec_en;
  logic [1:0][7:0] commit_rd_id;
  logic [1:0][1:0] commit_rd_halves;
  logic [1:0][2:0] commit_pd_id;
  logic [1:0][WARP_SIZE-1:0] commit_rd_lanes, commit_pd_lanes, commit_mem_lanes;
  logic [1:0][WARP_SIZE-1:0] commit_pd_data, commit_exec_data;
  logic [1:0][WARP_SIZE-1:0][31:0] commit_rd_data, commit_mem_addr, commit_mem_data;
  /* verilator public_off */

  kernel_t kernel;
  assign kernel = '{
      entry_pc: entry_pc,
      grid_x: grid_x,
      grid_y: grid_y,
      block_x: block_x,
      block_y: block_y,
      vgpr_count: vgpr_count,
      lds_bytes: lds_bytes,
      const_base: const_base,
      const_size: const_size
  };

  fault_t fault;
  assign fault_cause = fault.cause;
  assign fault_pc = fault.pc;
  assign fault_warp_id = fault.warp_id;
  assign fault_bid_x = fault.bid_x;
  assign fault_bid_y = fault.bid_y;

  commit_t [1:0] commit;
  /* verilator lint_off UNUSEDSIGNAL */
  events_t events;  // only the shader unit counts them
  /* verilator lint_on UNUSEDSIGNAL */
  for (genvar n = 0; n < 2; n++) begin : g_commit
    assign commit_bid_x[n] = commit[n].bid_x;
    assign commit_bid_y[n] = commit[n].bid_y;
    assign commit_warp_id[n] = commit[n].warp_id;
    assign commit_seq[n] = commit[n].seq;
    assign commit_pc[n] = commit[n].pc;
    assign commit_instr[n] = commit[n].instr;
    assign commit_exec_mask[n] = commit[n].exec_mask;
    assign commit_clock[n] = commit[n].clock;
    assign commit_rd_en[n] = commit[n].rd_en;
    assign commit_rd_id[n] = commit[n].rd_id;
    assign commit_rd_lanes[n] = commit[n].rd_lanes;
    assign commit_rd_halves[n] = commit[n].rd_halves;
    assign commit_rd_data[n] = commit[n].rd_data;
    assign commit_pd_en[n] = commit[n].pd_en;
    assign commit_pd_id[n] = commit[n].pd_id;
    assign commit_pd_lanes[n] = commit[n].pd_lanes;
    assign commit_pd_data[n] = commit[n].pd_data;
    assign commit_exec_en[n] = commit[n].exec_en;
    assign commit_exec_data[n] = commit[n].exec_data;
    assign commit_mem_lanes[n] = commit[n].mem_lanes;
    assign commit_mem_addr[n] = commit[n].mem_addr;
    assign commit_mem_data[n] = commit[n].mem_data;
  end

  `CORE #(.T(T) `PARAMETERS) core (.*);
endmodule
