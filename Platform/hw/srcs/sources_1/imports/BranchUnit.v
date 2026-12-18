module BranchUnit (
    input is_br,
    /* verilator lint_off UNUSEDSIGNAL */
    input is_j,
    /* verilator lint_on UNUSEDSIGNAL */
    
    input [2:0] cmp_op,
    input signed [31:0] reg_rd_data1,
    input signed [31:0] reg_rd_data2,

    output br_taken // inst br taken
);
// 0 beq
// 1 bne
// 2 blt
// 3 bge
// 4 bltu
// 5 bgeu

wire eq = (reg_rd_data1 == reg_rd_data2);
wire is_unsigned = cmp_op[2];
wire signed [32:0] op1_ext = {is_unsigned ? 1'b0 : reg_rd_data1[31], reg_rd_data1};
wire signed [32:0] op2_ext = {is_unsigned ? 1'b0 : reg_rd_data2[31], reg_rd_data2};
wire lt = (op1_ext < op2_ext);

wire cond_raw = (cmp_op[2:1] == 2'b00) ? eq : lt;
assign br_taken = is_br ? (cond_raw ^ cmp_op[0]) : 1'b0;


endmodule
