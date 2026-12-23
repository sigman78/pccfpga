// Picks one request, starting behind the one that was picked last.

module round_robin #(
    parameter int unsigned N = 8
) (
    input logic clk,
    input logic rst,
    input logic [N-1:0] requests,
    input logic take,  // the choice is used in this cycle
    output logic valid,
    output logic [$clog2(N)-1:0] choice
);
  logic [N-1:0] behind;  // positions behind the last choice

  always_comb begin
    valid  = requests != '0;
    choice = '0;
    for (int n = N - 1; n >= 0; n--) if (requests[n]) choice = $clog2(N)'(n);
    for (int n = N - 1; n >= 0; n--) if (requests[n] && behind[n]) choice = $clog2(N)'(n);
  end

  always_ff @(posedge clk)
    if (rst) behind <= '0;
    else if (take && valid) for (int n = 0; n < N; n++) behind[n] <= n > 32'(choice);
endmodule
