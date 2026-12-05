`timescale 1ns / 1ps

module npu_writeback_tile_compare (
    input tiled,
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
    output done,
    output error,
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
    wire direct_start_ready, tile_start_ready;
    assign start_ready = tiled ? tile_start_ready : direct_start_ready;
    wire direct_group_ready, tile_group_ready;
    assign group_ready = tiled ? tile_group_ready : direct_group_ready;
    wire direct_done, tile_done;
    assign done = tiled ? tile_done : direct_done;
    wire direct_error, tile_error;
    assign error = tiled ? tile_error : direct_error;
    wire [31:0] direct_M_AXI_AWADDR, tile_M_AXI_AWADDR;
    assign M_AXI_AWADDR = tiled ? tile_M_AXI_AWADDR : direct_M_AXI_AWADDR;
    wire [7:0] direct_M_AXI_AWLEN, tile_M_AXI_AWLEN;
    assign M_AXI_AWLEN = tiled ? tile_M_AXI_AWLEN : direct_M_AXI_AWLEN;
    wire [2:0] direct_M_AXI_AWSIZE, tile_M_AXI_AWSIZE;
    assign M_AXI_AWSIZE = tiled ? tile_M_AXI_AWSIZE : direct_M_AXI_AWSIZE;
    wire [1:0] direct_M_AXI_AWBURST, tile_M_AXI_AWBURST;
    assign M_AXI_AWBURST = tiled ? tile_M_AXI_AWBURST : direct_M_AXI_AWBURST;
    wire direct_M_AXI_AWVALID, tile_M_AXI_AWVALID;
    assign M_AXI_AWVALID = tiled ? tile_M_AXI_AWVALID : direct_M_AXI_AWVALID;
    wire [31:0] direct_M_AXI_WDATA, tile_M_AXI_WDATA;
    assign M_AXI_WDATA = tiled ? tile_M_AXI_WDATA : direct_M_AXI_WDATA;
    wire [3:0] direct_M_AXI_WSTRB, tile_M_AXI_WSTRB;
    assign M_AXI_WSTRB = tiled ? tile_M_AXI_WSTRB : direct_M_AXI_WSTRB;
    wire direct_M_AXI_WLAST, tile_M_AXI_WLAST;
    assign M_AXI_WLAST = tiled ? tile_M_AXI_WLAST : direct_M_AXI_WLAST;
    wire direct_M_AXI_WVALID, tile_M_AXI_WVALID;
    assign M_AXI_WVALID = tiled ? tile_M_AXI_WVALID : direct_M_AXI_WVALID;
    wire direct_M_AXI_BREADY, tile_M_AXI_BREADY;
    assign M_AXI_BREADY = tiled ? tile_M_AXI_BREADY : direct_M_AXI_BREADY;

    npu_axi_writeback direct_writer (
        .clk(clk),
        .rst_n(rst_n),
        .start_valid(!tiled && start_valid),
        .start_ready(direct_start_ready),
        .start_addr(start_addr),
        .start_bytes({25'd0, start_bytes}),
        .in_valid(!tiled && group_valid),
        .in_ready(direct_group_ready),
        .in_data(group_data[7:0]),
        .done(direct_done),
        .error(direct_error),
        .M_AXI_AWADDR(direct_M_AXI_AWADDR),
        .M_AXI_AWLEN(direct_M_AXI_AWLEN),
        .M_AXI_AWSIZE(direct_M_AXI_AWSIZE),
        .M_AXI_AWBURST(direct_M_AXI_AWBURST),
        .M_AXI_AWVALID(direct_M_AXI_AWVALID),
        .M_AXI_AWREADY(M_AXI_AWREADY),
        .M_AXI_WDATA(direct_M_AXI_WDATA),
        .M_AXI_WSTRB(direct_M_AXI_WSTRB),
        .M_AXI_WLAST(direct_M_AXI_WLAST),
        .M_AXI_WVALID(direct_M_AXI_WVALID),
        .M_AXI_WREADY(M_AXI_WREADY),
        .M_AXI_BRESP(M_AXI_BRESP),
        .M_AXI_BVALID(M_AXI_BVALID),
        .M_AXI_BREADY(direct_M_AXI_BREADY)
    );

    npu_writeback_tile tile_writer (
        .clk(clk),
        .rst_n(rst_n),
        .start_valid(tiled && start_valid),
        .start_ready(tile_start_ready),
        .start_addr(start_addr),
        .start_bytes(start_bytes),
        .group_valid(tiled && group_valid),
        .group_ready(tile_group_ready),
        .group_data(group_data),
        .group_bytes(group_bytes),
        .done(tile_done),
        .error(tile_error),
        .M_AXI_AWADDR(tile_M_AXI_AWADDR),
        .M_AXI_AWLEN(tile_M_AXI_AWLEN),
        .M_AXI_AWSIZE(tile_M_AXI_AWSIZE),
        .M_AXI_AWBURST(tile_M_AXI_AWBURST),
        .M_AXI_AWVALID(tile_M_AXI_AWVALID),
        .M_AXI_AWREADY(M_AXI_AWREADY),
        .M_AXI_WDATA(tile_M_AXI_WDATA),
        .M_AXI_WSTRB(tile_M_AXI_WSTRB),
        .M_AXI_WLAST(tile_M_AXI_WLAST),
        .M_AXI_WVALID(tile_M_AXI_WVALID),
        .M_AXI_WREADY(M_AXI_WREADY),
        .M_AXI_BRESP(M_AXI_BRESP),
        .M_AXI_BVALID(M_AXI_BVALID),
        .M_AXI_BREADY(tile_M_AXI_BREADY)
    );
endmodule
