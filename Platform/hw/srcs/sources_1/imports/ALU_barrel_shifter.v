//-----------------------------------------------------------------
// Barrel Shifter
//-----------------------------------------------------------------
module ALU_barrel_shifter(
    input [31:0] In,
    input [4:0] ShAmt,
    input [1:0] Oper,
    output [31:0] Out
);

// 3-stage (4:1 -> 4:1 -> 2:1) barrel shifter without unused rotate datapath.
reg [31:0] sll_s1, sll_s2;
reg [31:0] shr_s1, shr_s2;

wire r_fill = (~Oper[0]) & In[31];

always @(*) begin
    case (ShAmt[1:0])
        2'd1:    sll_s1 = {In[30:0], 1'b0};
        2'd2:    sll_s1 = {In[29:0], 2'b0};
        2'd3:    sll_s1 = {In[28:0], 3'b0};
        default: sll_s1 = In;
    endcase
    case (ShAmt[3:2])
        2'd1:    sll_s2 = {sll_s1[27:0], 4'b0};
        2'd2:    sll_s2 = {sll_s1[23:0], 8'b0};
        2'd3:    sll_s2 = {sll_s1[19:0], 12'b0};
        default: sll_s2 = sll_s1;
    endcase

    case (ShAmt[1:0])
        2'd1:    shr_s1 = {r_fill, In[31:1]};
        2'd2:    shr_s1 = {{2{r_fill}}, In[31:2]};
        2'd3:    shr_s1 = {{3{r_fill}}, In[31:3]};
        default: shr_s1 = In;
    endcase
    case (ShAmt[3:2])
        2'd1:    shr_s2 = {{4{r_fill}}, shr_s1[31:4]};
        2'd2:    shr_s2 = {{8{r_fill}}, shr_s1[31:8]};
        2'd3:    shr_s2 = {{12{r_fill}}, shr_s1[31:12]};
        default: shr_s2 = shr_s1;
    endcase
end

wire [31:0] sll_s3 = ShAmt[4] ? {sll_s2[15:0], 16'b0} : sll_s2;
wire [31:0] shr_s3 = ShAmt[4] ? {{16{r_fill}}, shr_s2[31:16]} : shr_s2;
assign Out = Oper[1] ? shr_s3 : sll_s3;

endmodule
