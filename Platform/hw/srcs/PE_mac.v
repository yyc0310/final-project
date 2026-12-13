`timescale 1ns / 1ps

// Single-DSP48E1 9-bit x 9-bit -> 32-bit pipelined MAC processing element.
// No async reset on a_reg / b_reg / prod_reg / psum_out so Vivado packs
// AREG + BREG + MREG + PREG inside one DSP48E1.
module PE_mac (
    input  wire                 clk,
    input  wire                 en_mul,
    input  wire                 en_acc,
    input  wire                 clr_acc,
    input  wire signed [8:0]    a_in,
    input  wire signed [8:0]    b_in,
    output reg  signed [31:0]   psum_out
);
    // 18-bit signed product is required: (-256) * (-256) = +65536 overflows 17-bit signed.
    (* use_dsp = "yes" *) reg signed [8:0]  a_reg;
    (* use_dsp = "yes" *) reg signed [8:0]  b_reg;
    (* use_dsp = "yes" *) reg signed [17:0] prod_reg;

    always @(posedge clk) begin
        a_reg <= a_in;
        b_reg <= b_in;
        if (en_mul)
            prod_reg <= a_reg * b_reg;
        if (en_acc)
            psum_out <= clr_acc ? {{14{prod_reg[17]}}, prod_reg}
                                : (psum_out + {{14{prod_reg[17]}}, prod_reg});
    end
endmodule
