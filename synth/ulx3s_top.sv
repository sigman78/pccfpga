// The core between registers, to measure its size and clock on the ULX3S. It does nothing useful.
//
// The core has far more ports than the board has pins. So a shift register drives all its inputs, and
// another one takes a snapshot of all its outputs and shifts it to a pin. Synthesis can therefore
// remove nothing, and every path of the core starts and ends in a register. The commit port is left
// open, because hardware does not need it, and so is that of the events, which only the shader unit counts.

module ulx3s_top
  import core_pkg::*, target_pkg::*;
#(
    parameter target_t TARGET = DEFAULT_TARGET,
    parameter int unsigned PHYS_LANES = 0,  // instead of that of the target, if it is not 0
    parameter int unsigned ENTRIES = 4
) (
    input logic clk_25mhz,
    input logic [2:0] btn,
    output logic led
);
  function automatic target_t build(target_t t, int unsigned lanes);
    if (lanes != 0) begin
      t.phys_lanes = lanes;
    end
    return t;
  endfunction

  localparam target_t T = build(TARGET, PHYS_LANES);

  logic clk;
  assign clk = clk_25mhz;  // no PLL: only the timing report matters here

  typedef struct packed {
    logic rst;
    logic imem_we;
    logic [$clog2(T.imem_depth)-1:0] imem_addr;
    logic [63:0] imem_data;
    logic launch_valid;
    kernel_t kernel;
    logic mem_req_ready;
    logic mem_resp_valid;
    logic [T.mem_bus_width-1:0] mem_resp_data;
  } inputs_t;

  typedef struct packed {
    logic launch_ready;
    logic mem_req_valid;
    logic mem_req_write;
    logic mem_req_launch;
    logic [31:0] mem_req_addr;
    logic [T.mem_bus_width-1:0] mem_req_data;
    logic [T.mem_bus_width/8-1:0] mem_req_strobe;
    logic mem_resp_ready;
    logic fault_valid;
    fault_t fault;
  } outputs_t;

  inputs_t shift_in, in;
  outputs_t shift_out, out;
  logic [2:0] pins;

  always_ff @(posedge clk) begin
    pins <= btn;
    shift_in <= {shift_in[$bits(inputs_t)-2:0], pins[1]};
    if (pins[2]) in <= shift_in;
    shift_out <= pins[2] ? out : {shift_out[$bits(outputs_t)-2:0], 1'b0};
    led <= shift_out[$bits(outputs_t)-1];
  end

  logic claim;
  gpu_core #(
      .T(T),
      .ENTRIES(ENTRIES)
  ) core (
      .clk,
      .rst(in.rst),
      .imem_we(in.imem_we),
      .imem_addr(in.imem_addr),
      .imem_data(in.imem_data),
      .launch_valid(in.launch_valid),
      .launch_ready(out.launch_ready),
      .kernel(in.kernel),
      .turn(1'b1),
      .claim,
      .advance(claim),
      .mem_req_atomic(),
      .mem_req_valid(out.mem_req_valid),
      .mem_req_ready(in.mem_req_ready),
      .mem_req_write(out.mem_req_write),
      .mem_req_launch(out.mem_req_launch),
      .mem_req_addr(out.mem_req_addr),
      .mem_req_data(out.mem_req_data),
      .mem_req_strobe(out.mem_req_strobe),
      .mem_resp_valid(in.mem_resp_valid),
      .mem_resp_ready(out.mem_resp_ready),
      .mem_resp_data(in.mem_resp_data),
      .fault_valid(out.fault_valid),
      .fault(out.fault),
      .events(),
      .commit_valid(),
      .commit()
  );
endmodule
