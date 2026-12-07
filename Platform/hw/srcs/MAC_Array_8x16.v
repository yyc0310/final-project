`timescale 1ns / 1ps

// 8-row x 16-column = 128-PE output-stationary 2D MAC array.
// Pipeline:
//   Stage 1 (perimeter regs): sign-extend INT8 + offset -> 9-bit signed a_pipe[0:7], b_pipe[0:15]
//   Stage 2 (PE_mac MREG):    en_mul = vld_d1 & row_mask_d1[r]
//   Stage 3 (PE_mac PREG):    en_acc = vld_d2 & row_mask_d2[r], clr_acc = clr_d2
module MAC_Array_8x16 (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 valid_in,
    input  wire                 clr_in,
    input  wire [7:0]           row_mask_in,
    input  wire signed [8:0]    a_offset,
    input  wire signed [8:0]    b_offset,
    input  wire [8*8-1:0]       a_bytes_in,
    input  wire [16*8-1:0]      b_bytes_in,
    input  wire [2:0]           rd_row,
    input  wire [1:0]           rd_col_grp,
    output wire signed [31:0]   psum_rd0,
    output wire signed [31:0]   psum_rd1,
    output wire signed [31:0]   psum_rd2,
    output wire signed [31:0]   psum_rd3,
    output wire                 busy
);
    reg signed [8:0] a_pipe [0:7];
    reg signed [8:0] b_pipe [0:15];
    reg              vld_d1, vld_d2;
    reg              clr_d1, clr_d2;
    reg [7:0]        row_mask_d1, row_mask_d2;

    wire signed [31:0] psum_grid [0:7][0:15];

    assign busy = vld_d1 | vld_d2;

    integer idx_r, idx_c;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vld_d1      <= 1'b0;
            vld_d2      <= 1'b0;
            clr_d1      <= 1'b0;
            clr_d2      <= 1'b0;
            row_mask_d1 <= 8'd0;
            row_mask_d2 <= 8'd0;
            for (idx_r = 0; idx_r < 8; idx_r = idx_r + 1)
                a_pipe[idx_r] <= 9'sd0;
            for (idx_c = 0; idx_c < 16; idx_c = idx_c + 1)
                b_pipe[idx_c] <= 9'sd0;
        end else begin
            vld_d1      <= valid_in;
            clr_d1      <= clr_in;
            row_mask_d1 <= row_mask_in;

            vld_d2      <= vld_d1;
            clr_d2      <= clr_d1;
            row_mask_d2 <= row_mask_d1;

            if (valid_in) begin
                for (idx_r = 0; idx_r < 8; idx_r = idx_r + 1) begin
                    a_pipe[idx_r] <= $signed({a_bytes_in[idx_r*8 + 7],
                                              a_bytes_in[idx_r*8 +: 8]}) + a_offset;
                end
                for (idx_c = 0; idx_c < 16; idx_c = idx_c + 1) begin
                    b_pipe[idx_c] <= $signed({b_bytes_in[idx_c*8 + 7],
                                              b_bytes_in[idx_c*8 +: 8]}) + b_offset;
                end
            end
        end
    end

    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : gen_row
            wire row_en_mul = vld_d1 & row_mask_d1[r];
            wire row_en_acc = vld_d2 & row_mask_d2[r];
            for (c = 0; c < 16; c = c + 1) begin : gen_col
                PE_mac u_pe (
                    .clk      (clk),
                    .en_mul   (row_en_mul),
                    .en_acc   (row_en_acc),
                    .clr_acc  (clr_d2),
                    .a_in     (a_pipe[r]),
                    .b_in     (b_pipe[c]),
                    .psum_out (psum_grid[r][c])
                );
            end
        end
    endgenerate

    wire [3:0] col_base = {rd_col_grp, 2'b00};
    assign psum_rd0 = psum_grid[rd_row][col_base + 4'd0];
    assign psum_rd1 = psum_grid[rd_row][col_base + 4'd1];
    assign psum_rd2 = psum_grid[rd_row][col_base + 4'd2];
    assign psum_rd3 = psum_grid[rd_row][col_base + 4'd3];
endmodule
