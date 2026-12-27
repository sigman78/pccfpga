// Lets a computer read and write 32-bit words over a serial line: memory, the program and registers.
//
// A command is `W` or `R`, an address of 4 bytes and a number of words of 2 bytes, all with the lowest
// byte first. `W` goes on with the words, and is answered with `K`. `R` is answered with the words.
// The highest 4 bits of the address say where: 0 memory, 13 kernels and entries of the command processor
// (write only), 14 program, 15 registers. After a pause of 2**TIMEOUT cycles inside a command, the next byte
// starts a new one.

module host_port #(
    parameter int unsigned CLK_HZ = 80_000_000,
    parameter int unsigned BAUD = 3_000_000,
    parameter int unsigned TIMEOUT = 23
) (
    input logic clk,
    input logic rst,
    input logic rxd,
    output logic txd,
    output logic mem_valid,
    input logic mem_ready,
    output logic mem_write,
    output logic [22:0] mem_word,
    output logic [31:0] data,  // for all four places
    input logic mem_resp_valid,
    input logic [31:0] mem_resp_data,
    output logic imem_we,
    output logic [11:0] imem_addr,
    output logic [63:0] imem_data,
    output logic table_we,
    output logic [8:0] table_addr,
    output logic reg_we,
    output logic [5:0] reg_index,
    input logic [31:0] reg_data  // of `reg_index`, one cycle later
);
  localparam logic [7:0] WRITE = "W", READ = "R", DONE = "K";
  localparam logic [3:0] MEMORY = 4'h0, TABLE = 4'hD, PROGRAM = 4'hE, REGISTERS = 4'hF;

  typedef enum logic [2:0] {
    COMMAND,
    HEADER,
    WORD,  // bytes to write arrive
    STORE,
    FETCH,
    AWAIT,
    SEND,
    ANSWER
  } state_e;

  state_e state;
  logic is_write, rx_valid, tx_valid, tx_ready;
  logic [7:0] rx_data, tx_data;
  logic [2:0] count;  // bytes
  logic [47:0] header;  // {words, address}
  logic [15:0] words;  // left
  logic [31:0] address, low_word;
  logic [TIMEOUT:0] silence;

  uart_rx #(
      .CLK_HZ(CLK_HZ),
      .BAUD(BAUD)
  ) receiver (
      .data(rx_data),
      .valid(rx_valid),
      .*
  );
  uart_tx #(
      .CLK_HZ(CLK_HZ),
      .BAUD(BAUD)
  ) sender (
      .data(tx_data),
      .valid(tx_valid),
      .ready(tx_ready),
      .*
  );

  assign {words, address} = header;
  assign mem_valid = (state == STORE || state == FETCH) && address[31:28] == MEMORY;
  assign mem_write = state == STORE;
  assign mem_word = address[24:2];
  assign imem_we = state == STORE && address[31:28] == PROGRAM && address[2];
  assign imem_addr = address[14:3];
  assign imem_data = {data, low_word};
  assign table_we = state == STORE && address[31:28] == TABLE;
  assign table_addr = address[10:2];
  assign reg_we = state == STORE && address[31:28] == REGISTERS;
  assign reg_index = address[7:2];
  assign tx_valid = state == SEND || state == ANSWER;
  assign tx_data = state == ANSWER ? DONE : data[7:0];

  always_ff @(posedge clk) begin
    silence <= rx_valid || state == COMMAND ? '0 : silence + 1;
    case (state)
      COMMAND:
      if (rx_valid) begin
        is_write <= rx_data == WRITE;
        count <= '0;
        if (rx_data == WRITE || rx_data == READ) state <= HEADER;
      end
      HEADER:
      if (rx_valid) begin
        header <= {rx_data, header[47:8]};
        count  <= count + 1;
        if (count == 3'd5) begin
          count <= '0;
          state <= is_write ? WORD : FETCH;
        end
      end
      WORD:
      if (rx_valid) begin
        data  <= {rx_data, data[31:8]};
        count <= count + 1;
        if (count == 3'd3) state <= STORE;
      end
      STORE:
      if (!mem_valid || mem_ready) begin
        low_word <= data;
        header <= {words - 16'd1, address + 32'd4};
        count <= '0;
        state <= words == 16'd1 ? ANSWER : WORD;
      end
      FETCH: if (!mem_valid || mem_ready) state <= AWAIT;
      AWAIT:
      if (address[31:28] != MEMORY || mem_resp_valid) begin
        data  <= address[31:28] == MEMORY ? mem_resp_data : reg_data;
        count <= '0;
        state <= SEND;
      end
      SEND:
      if (tx_ready) begin
        data  <= data >> 8;
        count <= count + 1;
        if (count == 3'd3) begin
          header <= {words - 16'd1, address + 32'd4};
          state  <= words == 16'd1 ? COMMAND : FETCH;
        end
      end
      default: if (tx_ready) state <= COMMAND;
    endcase
    if (silence[TIMEOUT] && (state == HEADER || state == WORD)) state <= COMMAND;
    if (rst) begin
      state   <= COMMAND;
      silence <= '0;
    end
  end
endmodule
