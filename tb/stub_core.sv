// Stands in for the core to test the test bench. It computes nothing: it replays the commits in the
// file +replay=PATH, one per line, as written by tb/stub.py. What it does for real is fetch the
// instruction words from its instruction memory and access global memory over the bus, one lane at
// a time. +flip_write=N flips a bit of write number N on the bus, but not in the commit.

module stub_core
  import isa_pkg::*, core_pkg::*, target_pkg::*;
#(
    parameter target_t T = DEFAULT_TARGET
) (
    input logic clk,
    input logic rst,
    input logic imem_we,
    input logic [$clog2(T.imem_depth)-1:0] imem_addr,
    input logic [63:0] imem_data,
    input logic launch_valid,
    output logic launch_ready,
    /* verilator lint_off UNUSEDSIGNAL */
    input kernel_t kernel,
    /* verilator lint_on UNUSEDSIGNAL */
    output logic mem_req_valid,
    input logic mem_req_ready,
    output logic mem_req_write,
    output logic [31:0] mem_req_addr,
    output logic [T.mem_bus_width-1:0] mem_req_data,
    output logic [T.mem_bus_width/8-1:0] mem_req_strobe,
    input logic mem_resp_valid,
    output logic mem_resp_ready,
    input logic [T.mem_bus_width-1:0] mem_resp_data,
    output logic fault_valid,
    output fault_t fault,
    output events_t events,
    output logic [1:0] commit_valid,
    output commit_t [1:0] commit
);
  localparam int unsigned BUS_BYTES = T.mem_bus_width / 8;
  localparam int unsigned OFFSET_BITS = $clog2(BUS_BYTES);

  typedef enum logic [2:0] {IDLE, READ_LINE, GAP, REQUEST, RESPONSE, COMMIT} state_e;

  logic [63:0] imem[T.imem_depth];
  state_e state;
  commit_t current;
  int file, gap, writes, flip_write;
  logic [2:0] lane;

  initial if (!$value$plusargs("flip_write=%d", flip_write)) flip_write = -1;

  always_ff @(posedge clk) if (imem_we) imem[imem_addr] <= imem_data;

  // The access of the current lane
  logic is_store, on_bus;
  logic [31:0] addr, element;
  logic [OFFSET_BITS+2:0] shift;
  logic [3:0] bytes;

  always_comb begin
    is_store = current.instr.op != OP_LD;
    // ST and ATOM_ADD have the same code for LDS as LD.
    on_bus = current.mem_lanes != 0 && current.instr.space != LD_LDS;
    addr = current.mem_addr[lane];
    shift = {addr[OFFSET_BITS-1:0], 3'd0};
    element = 32'(mem_resp_data >> shift);
    case (current.instr.type_code)
      MEM_U8: {bytes, element} = {4'b0001, 32'(element[7:0])};
      MEM_I8: {bytes, element} = {4'b0001, 32'(signed'(element[7:0]))};
      MEM_U16: {bytes, element} = {4'b0011, 32'(element[15:0])};
      MEM_I16: {bytes, element} = {4'b0011, 32'(signed'(element[15:0]))};
      default: bytes = 4'b1111;
    endcase
  end

  assign launch_ready = state == IDLE;
  assign fault_valid = 1'b0;
  assign fault = '0;
  assign mem_req_valid = state == REQUEST && current.mem_lanes[lane];
  assign mem_req_write = is_store;
  assign mem_req_addr = {addr[31:OFFSET_BITS], OFFSET_BITS'(0)};
  assign mem_req_data = T.mem_bus_width'(current.mem_data[lane] ^ 32'(writes == flip_write)) << shift;
  assign mem_req_strobe = BUS_BYTES'(bytes) << addr[OFFSET_BITS-1:0];
  assign mem_resp_ready = state == RESPONSE;
  assign events = '0;
  assign commit_valid = {1'b0, state == COMMIT};
  assign commit = {commit_t'('0), current};

  // Reads one line into `current`. Returns 0 at the end of the file.
  function automatic logic read_line();
    commit_t c;
    int idle;
    int found = $fscanf(file, "%h %h %h %h %h %h %h %h", idle, c.bid_x, c.bid_y, c.warp_id, c.seq,
                        c.pc, c.exec_mask, c.clock);
    found += $fscanf(file, "%h %h %h %h %h", c.rd_en, c.rd_id, c.rd_lanes, c.rd_halves, c.rd_data);
    found += $fscanf(file, "%h %h %h %h", c.pd_en, c.pd_id, c.pd_lanes, c.pd_data);
    found += $fscanf(file, "%h %h", c.exec_en, c.exec_data);
    found += $fscanf(file, "%h %h %h", c.mem_lanes, c.mem_addr, c.mem_data);
    if (found != 22) return 1'b0;
    c.instr = imem[c.pc[$clog2(T.imem_depth)-1:0]];
    current <= c;
    gap <= idle;
    return 1'b1;
  endfunction

  always_ff @(posedge clk) begin
    case (state)
      IDLE:
      if (launch_valid) begin
        string path;
        if (!$value$plusargs("replay=%s", path)) $fatal(1, "+replay is missing");
        file <= $fopen(path, "r");
        writes <= 0;
        state <= READ_LINE;
      end
      READ_LINE: state <= read_line() ? GAP : IDLE;
      GAP: begin
        gap <= gap - 1;
        lane <= 0;
        if (gap == 0) state <= on_bus ? REQUEST : COMMIT;
      end
      REQUEST: begin
        if (mem_req_valid && mem_req_ready) begin
          state <= RESPONSE;
          if (is_store) writes <= writes + 1;
        end else if (!mem_req_valid) begin
          lane <= lane + 1;
          if (lane == 7) state <= COMMIT;
        end
      end
      RESPONSE:
      if (mem_resp_valid) begin
        if (!is_store) begin
          current.mem_data[lane] <= element;
          if (current.rd_en) current.rd_data[lane] <= element;
        end
        lane  <= lane + 1;
        state <= lane == 7 ? COMMIT : REQUEST;
      end
      COMMIT: state <= READ_LINE;
      default: state <= IDLE;
    endcase
    if (rst) state <= IDLE;
  end
endmodule
