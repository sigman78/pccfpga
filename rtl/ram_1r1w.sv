// Block RAM with one write port and one read port, 32 bits wide with byte enables, and a register
// behind its output (REG_RAM_OUTREG): the data comes two clock edges after the address.
//
// Reading the address that is being written returns an undefined value
// (docs/targets/ecp5/README.md). Simulation returns a wrong one, so that a use of it is noticed.

module ram_1r1w #(
    parameter int unsigned DEPTH = 512
) (
    input logic clk,
    input logic [3:0] we,
    input logic [$clog2(DEPTH)-1:0] waddr,
    input logic [31:0] wdata,
    input logic [$clog2(DEPTH)-1:0] raddr,
    output logic [31:0] rdata
);
  (* no_rw_check *) logic [31:0] mem[DEPTH];
  logic [31:0] read;

  always_ff @(posedge clk) begin
    for (int b = 0; b < 4; b++) if (we[b]) mem[waddr][b*8+:8] <= wdata[b*8+:8];
    read <= mem[raddr];
`ifdef VERILATOR
    if (we != '0 && waddr == raddr) read <= ~mem[raddr] ^ 32'h5A5A_0F0F;
`endif
    rdata <= read;
  end
endmodule
