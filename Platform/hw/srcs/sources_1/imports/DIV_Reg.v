module DIV_Reg (
    input wire clk,
    input wire rst_n,
    input wire start_i,
    input wire [31:0] r_i,
    input wire [33:0] d_i,
    input wire [33:0] neg_d_i,
    input wire [65:0] r_1_i,
    input wire [65:0] r_2_i,
    input wire [31:0] pos_q_i,
    input wire [31:0] neg_q_i,
    input wire [4:0] shift_i,
    input wire r_sign_i, 
    input wire d_sign_i,
    input wire unsign_i,
    input wire rem_i,

    output wire start_o,
    output reg [31:0] r_o,
    output reg [33:0] d_o,
    output reg [33:0] neg_d_o,
    output reg [65:0] r_1_o,
    output reg [65:0] r_2_o,
    output reg [31:0] pos_q_o,
    output reg [31:0] neg_q_o,
    output reg [4:0] shift_o,
    output reg r_sign_o,
    output reg d_sign_o,
    output reg unsign_o,
    output reg rem_o
);

    PipelineRegister #(.WIDTH( 1)) reg_start (.clk(clk), .rst_n(rst_n), .clear(1'b0), .en(1'b1), .data_i(start_i), .data_o(start_o));

    // Datapath registers have no async reset so global reset does not fan out to 6,400+ pins;
    // values are only consumed when start_o is high.
    always @(posedge clk) begin
        r_o      <= r_i;
        d_o      <= d_i;
        neg_d_o  <= neg_d_i;
        r_1_o    <= r_1_i;
        r_2_o    <= r_2_i;
        pos_q_o  <= pos_q_i;
        neg_q_o  <= neg_q_i;
        shift_o  <= shift_i;
        r_sign_o <= r_sign_i;
        d_sign_o <= d_sign_i;
        unsign_o <= unsign_i;
        rem_o    <= rem_i;
    end
    

endmodule
