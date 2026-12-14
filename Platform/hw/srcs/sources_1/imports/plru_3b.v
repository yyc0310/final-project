`timescale 1ns / 1ps

// 3-bit Tree-PLRU replacement state for 1024-set 4-way D-cache.
// plru_o is registered to stay phase-aligned with synchronous BRAM tag reads.
module plru_3b (
    input        clk,
    input        we,
    input  [9:0] index,
    input  [2:0] old_plru_i,
    input  [1:0] used_way_i,
    output reg [2:0] plru_o
);
    reg [2:0] next_plru;
    always @(*) begin
        case (used_way_i)
            2'd0: next_plru = {old_plru_i[2], 1'b1, 1'b1};
            2'd1: next_plru = {old_plru_i[2], 1'b0, 1'b1};
            2'd2: next_plru = {1'b1, old_plru_i[1], 1'b0};
            2'd3: next_plru = {1'b0, old_plru_i[1], 1'b0};
        endcase
    end

    wire [2:0] plru_raw;
    DistributedRAM #(
        .DATA_WIDTH(3),
        .ADDR_WIDTH(10)
    ) plru_arr (
        .a(index),
        .d(next_plru),
        .clk(clk),
        .we(we),
        .spo(plru_raw)
    );

    always @(posedge clk) begin
        plru_o <= we ? next_plru : plru_raw;
    end
endmodule
