// Block RAM with one write port and one read port, 32 bits wide with byte enables. Reading the
// address that is being written returns an undefined value (docs/targets/ecp5/README.md).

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

  always_ff @(posedge clk) begin
    for (int b = 0; b < 4; b++) if (we[b]) mem[waddr][b*8+:8] <= wdata[b*8+:8];
    rdata <= mem[raddr];
  end
endmodule
