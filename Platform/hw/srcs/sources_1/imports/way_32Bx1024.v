`timescale 1ns / 1ps

// 1-way storage for 128 KiB 4-way D-cache: 1024 sets x 32 B (8 x 32-bit banks).
// All read outputs (tag_o, vld_o, dty_o, cpu_data_o, mem_data_o) are synchronous
// (1-cycle latency from index/word_offset presentation).
module way_32Bx1024 (
    input         clk,
    input         cpu_wr,
    input         mem_wr,
    input         wr_vld,
    input         wr_dty,
    input  [ 3:0] mask,
    input  [16:0] tag_i,
    input  [ 9:0] index,
    input  [ 2:0] word_offset,
    input  [31:0] cpu_data_i,
    input  [255:0] mem_data_i,
    input         vld_i,
    input         dty_i,

    output [31:0]  cpu_data_o,
    output [255:0] mem_data_o,
    output reg     vld_o,
    output reg     dty_o,
    output [16:0]  tag_o
);
    wire vld_raw, dty_raw;

    DistributedRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(10)
    ) vld_arr (
        .a(index),
        .d(vld_i),
        .clk(clk),
        .we(wr_vld),
        .spo(vld_raw)
    );

    DistributedRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(10)
    ) dty_arr (
        .a(index),
        .d(dty_i),
        .clk(clk),
        .we(wr_dty),
        .spo(dty_raw)
    );

    // Phase-align valid and dirty outputs with synchronous BRAM tag/data reads.
    always @(posedge clk) begin
        vld_o <= wr_vld ? vld_i : vld_raw;
        dty_o <= wr_dty ? dty_i : dty_raw;
    end

    SDPBRAM #(
        .DATA_WIDTH(17),
        .ADDR_WIDTH(10)
    ) t_arr (
        .clk(clk),
        .we(mem_wr),
        .waddr(index),
        .din(tag_i),
        .raddr(index),
        .dout(tag_o)
    );

    // Data banks: do not gate din on cpu_wr/word_ena; wea selects active banks.
    wire [ 7:0] word_ena = (8'd1 << word_offset);
    wire [31:0] word_o [0:7];
    reg  [ 3:0] wea [0:7];
    reg  [31:0] data_i [0:7];
    reg  [ 2:0] word_ofs_q;

    integer i;
    always @(*) begin
        for (i = 0; i < 8; i = i + 1) begin
            if (mem_wr) begin
                wea[i]    = 4'hF;
                data_i[i] = mem_data_i[i*32 + 31 -: 32];
            end else begin
                wea[i]    = (cpu_wr && word_ena[i]) ? mask : 4'h0;
                data_i[i] = cpu_data_i;
            end
        end
    end

    always @(posedge clk) begin
        word_ofs_q <= word_offset;
    end

    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            SDPBRAMD #(
                .ADDR_WIDTH(10)
            ) b (
                .clk(clk),
                .we(wea[j]),
                .waddr(index),
                .din(data_i[j]),
                .raddr(index),
                .dout(word_o[j])
            );
        end
    endgenerate

    assign cpu_data_o = word_o[word_ofs_q];
    assign mem_data_o = {word_o[7], word_o[6], word_o[5], word_o[4],
                         word_o[3], word_o[2], word_o[1], word_o[0]};

endmodule
