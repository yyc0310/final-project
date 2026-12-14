`timescale 1ns / 1ps

// Behavioral BootROM stub for Verilator CPU simulation: jumps straight to 0x6000_0000.
module BootROM (
    input  wire        clk,
    input  wire [31:0] addr,
    output reg  [31:0] dout
);
    always @(posedge clk) begin
        case (addr[11:2])
            10'd0:   dout <= 32'h600002b7; // lui t0, 0x60000
            10'd1:   dout <= 32'h00028067; // jalr x0, 0(t0)
            default: dout <= 32'h00000013; // nop
        endcase
    end
endmodule
