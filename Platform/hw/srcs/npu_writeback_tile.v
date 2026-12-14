`timescale 1ns / 1ps

// Prototype for consecutive outputs in one matrix row. Each group contributes
// 1-4 bytes in increasing lane order. Collect the entire tile before giving
// any address to AXI so malformed groups cannot leave a burst short.
module npu_writeback_tile (
    input clk,
    input rst_n,
    input start_valid,
    output start_ready,
    input [31:0] start_addr,
    input [6:0] start_bytes,
    input group_valid,
    output group_ready,
    input [31:0] group_data,
    input [2:0] group_bytes,
    output reg done,
    output reg error,
    output [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWVALID,
    input M_AXI_AWREADY,
    output [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output M_AXI_WLAST,
    output M_AXI_WVALID,
    input M_AXI_WREADY,
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY
);
    localparam [1:0] IDLE = 0, COLLECT = 1, START_WRITE = 2, STREAM = 3;
    reg [1:0] state;
    reg [31:0] address;
    reg [6:0] length, collected, read_index;
    wire [31:0] read_word;
    wire [7:0] read_byte = read_word[8 * read_index[1:0] +: 8];
    wire [32:0] end_addr = {1'b0, start_addr} + {26'd0, start_bytes};
    wire [7:0] next_count = {1'b0, collected} + {5'd0, group_bytes};
    wire valid_group = group_bytes >= 1 && group_bytes <= 4 &&
                       next_count <= {1'b0, length};
    wire write_start_ready, write_ready, write_done, write_error;

    assign start_ready = state == IDLE;
    assign group_ready = state == COLLECT;

    npu_axi_writeback writer (
        .clk(clk), .rst_n(rst_n),
        .start_valid(state == START_WRITE), .start_ready(write_start_ready),
        .start_addr(address), .start_bytes({25'd0, length}),
        .in_valid(state == STREAM && read_index < length),
        .in_ready(write_ready), .in_data(read_byte),
        .done(write_done), .error(write_error),
        .M_AXI_AWADDR(M_AXI_AWADDR), .M_AXI_AWLEN(M_AXI_AWLEN),
        .M_AXI_AWSIZE(M_AXI_AWSIZE), .M_AXI_AWBURST(M_AXI_AWBURST),
        .M_AXI_AWVALID(M_AXI_AWVALID), .M_AXI_AWREADY(M_AXI_AWREADY),
        .M_AXI_WDATA(M_AXI_WDATA), .M_AXI_WSTRB(M_AXI_WSTRB),
        .M_AXI_WLAST(M_AXI_WLAST), .M_AXI_WVALID(M_AXI_WVALID),
        .M_AXI_WREADY(M_AXI_WREADY), .M_AXI_BRESP(M_AXI_BRESP),
        .M_AXI_BVALID(M_AXI_BVALID), .M_AXI_BREADY(M_AXI_BREADY)
    );

    // Four consecutive byte addresses touch distinct banks, even when a
    // group crosses a word boundary. Each bank has one write port.
    genvar bank;
    generate for (bank = 0; bank < 4; bank = bank + 1) begin : tile_bank
        localparam [1:0] BANK = bank;
        reg [7:0] bytes [0:15];
        wire [1:0] lane = BANK - collected[1:0];
        wire [5:0] write_index = collected[5:0] + {4'd0, lane};
        always @(posedge clk) begin
            if (rst_n && group_ready && group_valid && valid_group &&
                {1'b0, lane} < group_bytes)
                bytes[write_index[5:2]] <= group_data[8 * lane +: 8];
        end
        assign read_word[8 * bank +: 8] = bytes[read_index[5:2]];
    end endgenerate

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            done <= 0;
            error <= 0;
            address <= 0;
            length <= 0;
            collected <= 0;
            read_index <= 0;
        end else begin
            done <= 0;
            case (state)
                IDLE: if (start_valid) begin
                    if (start_bytes == 0 || start_bytes > 64 ||
                        end_addr > 33'h100000000) begin
                        error <= 1;
                        done <= 1;
                    end else begin
                        error <= 0;
                        address <= start_addr;
                        length <= start_bytes;
                        collected <= 0;
                        read_index <= 0;
                        state <= COLLECT;
                    end
                end
                COLLECT: if (group_valid) begin
                    if (!valid_group) begin
                        error <= 1;
                        done <= 1;
                        state <= IDLE;
                    end else begin
                        collected <= next_count[6:0];
                        if (next_count == {1'b0, length}) state <= START_WRITE;
                    end
                end
                START_WRITE: if (write_start_ready) state <= STREAM;
                STREAM: begin
                    if (write_ready && read_index < length)
                        read_index <= read_index + 7'd1;
                    if (write_done) begin
                        done <= 1;
                        error <= write_error;
                        state <= IDLE;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
