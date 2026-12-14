//-----------------------------------------------------------------
// ALU
//-----------------------------------------------------------------
module ALU(
    input  [31:0] InA,
    input  [31:0] InB,
    input         Cin,
    input  [2:0]  Oper,
    input         invA,
    input         invB,
    input         Sign,
    output [31:0] Out,
    output        Ofl,
    output        Zero
);

wire [31:0] shift_out; 
wire [31:0] invertA, A, add_b, add_sum;
wire signA, signB, sign_result;
wire sign_ofl, unsign_ofl;

reg [31:0] result;
reg Ofl_result, Zero_result;

ALU_barrel_shifter shifter(
    .In(A),
    .ShAmt(InB[4:0]),
    .Oper(Oper[1:0]),
    .Out(shift_out)
);

// Single-adder two's-complement subtraction: A + (~InB) + invB + Cin
assign invertA = ~InA + 32'd1;
assign A = invA ? invertA : InA;
assign add_b = invB ? ~InB : InB;
assign add_sum = A + add_b + {31'd0, invB} + {31'd0, Cin};

// First Bit of A, B, result
assign signA = A[31];
assign signB = invB ? ~InB[31] : InB[31];
assign sign_result = result[31];

// Overflow Detection
assign sign_ofl = (~signA & ~signB & sign_result) | (signA & signB & ~sign_result);
assign unsign_ofl = (signA & signB) | (signA & ~sign_result) | (signB & ~sign_result); 

// Result Assign
assign Out = result;
assign Ofl = Ofl_result; 
assign Zero = Zero_result;

always @(*)begin
    case(Oper)
        3'b100: result = add_sum;
        3'b101: result = A & InB;
        3'b110: result = A | InB;
        3'b111: result = A ^ InB;
        default: result = shift_out;
    endcase

    case (Oper)
        3'b100:  Ofl_result = (Sign)?sign_ofl:unsign_ofl;
        default: Ofl_result = 1'b0;
    endcase
    
    Zero_result = (Out == 32'b0);
end

endmodule
