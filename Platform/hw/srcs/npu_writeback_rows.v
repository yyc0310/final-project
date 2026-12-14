`timescale 1ns / 1ps

// Stage up to 64 output columns for each of 128 rows. The MAC producer
// writes a packed group across rows before advancing to the next group.
// The writeback consumer reads consecutive groups from a single row.
module npu_writeback_rows (
    input clk,
    input write_en,
    input [6:0] write_row,
    input [3:0] write_group,
    input [31:0] write_data,
    input read_en,
    input [6:0] read_row,
    input [3:0] read_group,
    output reg [31:0] read_data
);
    // Collection and flushing are separate phases. Write takes priority
    // if both enables are asserted. Read data is valid on the next cycle.
    (* ram_style = "block" *) reg [31:0] data [0:2047];
    wire [10:0] address = write_en ? {write_row, write_group} :
                                     {read_row, read_group};

    always @(posedge clk) begin
        if (write_en)
            data[address] <= write_data;
        else if (read_en)
            read_data <= data[address];
    end
endmodule
