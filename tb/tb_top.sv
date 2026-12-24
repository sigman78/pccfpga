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
  logic [31:0] mem_req_addr;
  logic [T.mem_bus_width-1:0] mem_req_data;
  logic [T.mem_bus_width/8-1:0] mem_req_strobe;
  logic mem_resp_valid, mem_resp_ready;
  logic [T.mem_bus_width-1:0] mem_resp_data;

  logic fault_valid;
  logic [31:0] fault_pc, fault_bid_x, fault_bid_y;
  logic [2:0] fault_cause, fault_warp_id;

  logic commit_valid;
  logic [31:0] commit_bid_x, commit_bid_y, commit_seq, commit_pc, commit_clock;
  logic [2:0] commit_warp_id;
  logic [63:0] commit_instr;
  logic [WARP_SIZE-1:0] commit_exec_mask;
  logic commit_rd_en, commit_pd_en, commit_exec_en;
  logic [7:0] commit_rd_id;
  logic [1:0] commit_rd_halves;
  logic [2:0] commit_pd_id;
  logic [WARP_SIZE-1:0] commit_rd_lanes, commit_pd_lanes, commit_mem_lanes;
  logic [WARP_SIZE-1:0] commit_pd_data, commit_exec_data;
  logic [WARP_SIZE-1:0][31:0] commit_rd_data, commit_mem_addr, commit_mem_data;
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

  commit_t commit;
  /* verilator lint_off UNUSEDSIGNAL */
  events_t events;  // only the shader unit counts them
  /* verilator lint_on UNUSEDSIGNAL */
  assign commit_bid_x = commit.bid_x;
  assign commit_bid_y = commit.bid_y;
  assign commit_warp_id = commit.warp_id;
  assign commit_seq = commit.seq;
  assign commit_pc = commit.pc;
  assign commit_instr = commit.instr;
  assign commit_exec_mask = commit.exec_mask;
  assign commit_clock = commit.clock;
  assign commit_rd_en = commit.rd_en;
  assign commit_rd_id = commit.rd_id;
  assign commit_rd_lanes = commit.rd_lanes;
  assign commit_rd_halves = commit.rd_halves;
  assign commit_rd_data = commit.rd_data;
  assign commit_pd_en = commit.pd_en;
  assign commit_pd_id = commit.pd_id;
  assign commit_pd_lanes = commit.pd_lanes;
  assign commit_pd_data = commit.pd_data;
  assign commit_exec_en = commit.exec_en;
  assign commit_exec_data = commit.exec_data;
  assign commit_mem_lanes = commit.mem_lanes;
  assign commit_mem_addr = commit.mem_addr;
  assign commit_mem_data = commit.mem_data;

  `CORE #(.T(T) `PARAMETERS) core (.*);
endmodule
