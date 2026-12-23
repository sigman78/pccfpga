// Global memory accesses of one beat, one lane after another. Each waits for the answer to the one
// before. The coalescer of M4 replaces this.

module lsu_blocking
  import isa_pkg::*;
#(
    parameter int unsigned LANES = 2,
    parameter int unsigned BUS_WIDTH = 32
) (
    input logic clk,
    input logic rst,
    input logic start,  // for one cycle, while not busy
    input logic write,
    input mem_type_e element,
    input logic [LANES-1:0] lanes,
    input logic [LANES-1:0][31:0] start_addr,
    input logic [LANES-1:0][31:0] start_data,
    output logic done,  // for one cycle, with the results
    output logic [LANES-1:0][31:0] addr,
    output logic [LANES-1:0][31:0] data,  // extended after a load, cut to its size for a store
    output logic mem_req_valid,
    input logic mem_req_ready,
    output logic mem_req_write,
    output logic [31:0] mem_req_addr,
    output logic [BUS_WIDTH-1:0] mem_req_data,
    output logic [BUS_WIDTH/8-1:0] mem_req_strobe,
    input logic mem_resp_valid,
    output logic mem_resp_ready,
    input logic [BUS_WIDTH-1:0] mem_resp_data
);
  localparam int unsigned OFFSET_BITS = $clog2(BUS_WIDTH / 8);

  // Cuts a value to its element and extends it to 32 bits.
  function automatic logic [31:0] extend(logic [31:0] value, mem_type_e kind);
    case (kind)
      MEM_U8: return 32'(value[7:0]);
      MEM_I8: return 32'(signed'(value[7:0]));
      MEM_U16: return 32'(value[15:0]);
      MEM_I16: return 32'(signed'(value[15:0]));
      default: return value;
    endcase
  endfunction

  logic [LANES-1:0] todo;  // lanes without an answer
  logic busy, waiting;
  int unsigned lane;  // the lowest lane in `todo`
  logic [3:0] bytes;
  logic [31:0] lane_addr;
  logic [OFFSET_BITS+2:0] shift;

  always_comb begin
    lane = 0;
    for (int n = LANES - 1; n >= 0; n--) if (todo[n]) lane = n;
    case (element)
      MEM_U8, MEM_I8: bytes = 4'b0001;
      MEM_U16, MEM_I16: bytes = 4'b0011;
      default: bytes = 4'b1111;
    endcase
  end

  assign lane_addr = addr[lane];
  assign shift = {lane_addr[OFFSET_BITS-1:0], 3'd0};
  assign done = busy && todo == '0;
  assign mem_req_valid = todo != '0 && !waiting;
  assign mem_req_write = write;
  assign mem_req_addr = {lane_addr[31:OFFSET_BITS], OFFSET_BITS'(0)};
  assign mem_req_data = BUS_WIDTH'(data[lane]) << shift;
  assign mem_req_strobe = (BUS_WIDTH / 8)'(bytes) << lane_addr[OFFSET_BITS-1:0];
  assign mem_resp_ready = waiting;

  always_ff @(posedge clk) begin
    if (start) begin
      busy <= 1'b1;
      todo <= lanes;
      addr <= start_addr;
      for (int n = 0; n < LANES; n++) data[n] <= extend(start_data[n], element);
    end else if (done) busy <= 1'b0;
    if (mem_req_valid && mem_req_ready) waiting <= 1'b1;
    if (waiting && mem_resp_valid) begin
      waiting <= 1'b0;
      todo[lane] <= 1'b0;
      if (!write) data[lane] <= extend(32'(mem_resp_data >> shift), element);
    end
    if (rst) begin
      busy <= 1'b0;
      waiting <= 1'b0;
      todo <= '0;
    end
  end
endmodule
