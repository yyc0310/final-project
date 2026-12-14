`timescale 1ns / 1ps

// 8-row x 16-column = 128-PE output-stationary 2D MAC array.
// Pipeline:
//   Stage 1 (perimeter regs): replicated a_pipe_g / b_pipe_g (low fanout, no CE)
//   Stage 2 (PE_mac AREG/BREG): a_reg / b_reg, plus pre-registered row_en_mul_r
//   Stage 3 (PE_mac MREG):    en_mul = row_en_mul_r[r]
//   Stage 4 (PE_mac PREG):    en_acc = row_en_acc_r[r], clr_acc = clr_row_d3[r]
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
    (* dont_touch = "true" *) reg signed [8:0] a_pipe_g [0:3][0:7];
    (* dont_touch = "true" *) reg signed [8:0] b_pipe_g [0:1][0:15];
    reg              vld_d1, vld_d2, vld_d3;
    reg              clr_d1, clr_d2;
    reg [7:0]        row_mask_d1;
    reg [7:0]        row_en_mul_r, row_en_acc_r, clr_row_d3;

    wire signed [31:0] psum_grid [0:7][0:15];

    assign busy = vld_d1 | vld_d2 | vld_d3;

    integer idx_r, idx_c, g_a, g_b;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vld_d1       <= 1'b0;
            vld_d2       <= 1'b0;
            vld_d3       <= 1'b0;
            clr_d1       <= 1'b0;
            clr_d2       <= 1'b0;
            row_mask_d1  <= 8'd0;
            row_en_mul_r <= 8'd0;
            row_en_acc_r <= 8'd0;
            clr_row_d3   <= 8'd0;
            for (g_a = 0; g_a < 4; g_a = g_a + 1)
                for (idx_r = 0; idx_r < 8; idx_r = idx_r + 1)
                    a_pipe_g[g_a][idx_r] <= 9'sd0;
            for (g_b = 0; g_b < 2; g_b = g_b + 1)
                for (idx_c = 0; idx_c < 16; idx_c = idx_c + 1)
                    b_pipe_g[g_b][idx_c] <= 9'sd0;
        end else begin
            vld_d1      <= valid_in;
            clr_d1      <= clr_in;
            row_mask_d1 <= row_mask_in;

            vld_d2       <= vld_d1;
            clr_d2       <= clr_d1;
            row_en_mul_r <= vld_d1 ? row_mask_d1 : 8'd0;

            vld_d3       <= vld_d2;
            row_en_acc_r <= row_en_mul_r;
            clr_row_d3   <= {8{clr_d2}};

            // Register unconditionally to avoid high-fanout CE nets across DSP array.
            for (g_a = 0; g_a < 4; g_a = g_a + 1) begin
                for (idx_r = 0; idx_r < 8; idx_r = idx_r + 1) begin
                    a_pipe_g[g_a][idx_r] <= $signed({a_bytes_in[idx_r*8 + 7],
                                                     a_bytes_in[idx_r*8 +: 8]}) + a_offset;
                end
            end
            for (g_b = 0; g_b < 2; g_b = g_b + 1) begin
                for (idx_c = 0; idx_c < 16; idx_c = idx_c + 1) begin
                    b_pipe_g[g_b][idx_c] <= $signed({b_bytes_in[idx_c*8 + 7],
                                                     b_bytes_in[idx_c*8 +: 8]}) + b_offset;
                end
            end
        end
    end

    genvar r, c;
    generate
        for (r = 0; r < 8; r = r + 1) begin : gen_row
            for (c = 0; c < 16; c = c + 1) begin : gen_col
                PE_mac u_pe (
                    .clk      (clk),
                    .en_mul   (row_en_mul_r[r]),
                    .en_acc   (row_en_acc_r[r]),
                    .clr_acc  (clr_row_d3[r]),
                    .a_in     (a_pipe_g[c[3:2]][r]),
                    .b_in     (b_pipe_g[r[2]][c]),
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
