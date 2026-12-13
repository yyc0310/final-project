module BranchUnit (
    input is_br,
    input is_j,
    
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

reg cond_met;
always @(*) begin
    case (cmp_op)
        3'b000:  cond_met = eq;   // beq
        3'b001:  cond_met = ~eq;  // bne
        3'b010,
        3'b100:  cond_met = lt;   // blt / bltu
        3'b011,
        3'b101:  cond_met = ~lt;  // bge / bgeu
        default: cond_met = 1'b0;
    endcase
end

assign br_taken = (cmp_op <= 3'b101) ? ((is_br & cond_met) | is_j) : 1'b0;


endmodule
