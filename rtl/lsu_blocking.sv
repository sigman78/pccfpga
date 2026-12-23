// Global memory accesses of one instruction. Its beats are stored first, and then every lane waits
// for the answer to the one before. The coalescer of M4 replaces this.

module lsu_blocking
  import isa_pkg::*;
#(
    parameter int unsigned LANES = 2,
    parameter int unsigned BEATS = 4,
    parameter int unsigned BUS_WIDTH = 32
) (
    input logic clk,
    input logic rst,
    input logic write,  // both are constant from the first beat to the last result
    input mem_type_e element,
    // One beat arrives
    input logic push,
    input logic [LANES-1:0] push_lanes,
    input logic [LANES-1:0][31:0] push_addr,
    input logic [LANES-1:0][31:0] push_data,
    // One beat is finished
    output logic valid,
    input logic take,
    output logic [LANES-1:0] lanes,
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
  localparam int unsigned BEAT_BITS = $clog2(BEATS) + 1;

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

  logic [LANES*65-1:0] beats[BEATS];
  logic [BEAT_BITS-1:0] head, tail;
  logic [LANES-1:0] next_lanes;
  logic [LANES-1:0][31:0] next_addr, next_data;

  logic [LANES-1:0] todo;  // lanes without an answer
  logic waiting;
  int unsigned lane;  // the lowest lane in `todo`
  logic [3:0] bytes;
  logic [31:0] lane_addr;
  logic [OFFSET_BITS+2:0] shift;

  always_ff @(posedge clk)
    if (push) beats[$clog2(BEATS)'(tail)] <= {push_lanes, push_addr, push_data};
  assign {next_lanes, next_addr, next_data} = beats[$clog2(BEATS)'(head)];

  always_comb begin
    lane = 0;
    for (int n = LANES - 1; n >= 0; n--) if (todo[n]) lane = n;
    case (element)
      MEM_U8, MEM_I8: bytes = 4'b0001;
      MEM_U16, MEM_I16: bytes = 4'b0011;
      default: bytes = 4'b1111;
    endcase
  end

  logic busy;
  assign lane_addr = addr[lane];
  assign shift = {lane_addr[OFFSET_BITS-1:0], 3'd0};
  assign valid = busy && todo == '0;
  assign mem_req_valid = todo != '0 && !waiting;
  assign mem_req_write = write;
  assign mem_req_addr = {lane_addr[31:OFFSET_BITS], OFFSET_BITS'(0)};
  assign mem_req_data = BUS_WIDTH'(data[lane]) << shift;
  assign mem_req_strobe = (BUS_WIDTH / 8)'(bytes) << lane_addr[OFFSET_BITS-1:0];
  assign mem_resp_ready = waiting;

  always_ff @(posedge clk) begin
    if (push) tail <= tail + 1;
    if (take) busy <= 1'b0;
    if ((take || !busy) && head != tail) begin
      busy  <= 1'b1;
      head  <= head + 1;
      todo  <= next_lanes;
      lanes <= next_lanes;
      addr  <= next_addr;
      for (int n = 0; n < LANES; n++) data[n] <= extend(next_data[n], element);
    end
    if (mem_req_valid && mem_req_ready) waiting <= 1'b1;
    if (waiting && mem_resp_valid) begin
      waiting <= 1'b0;
      todo[lane] <= 1'b0;
      if (!write) data[lane] <= extend(32'(mem_resp_data >> shift), element);
    end
    if (rst) begin
      head <= '0;
      tail <= '0;
      busy <= 1'b0;
      waiting <= 1'b0;
      todo <= '0;
    end
  end
endmodule
