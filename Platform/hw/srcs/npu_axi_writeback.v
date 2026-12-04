`timescale 1ns / 1ps

// Writes a contiguous byte stream using the NPU's existing 32-bit AXI
// write channels. Only one burst is outstanding. A failing BRESP aborts the
// command. Bytes already accepted by the target are not rolled back.
module npu_axi_writeback (
    input clk,
    input rst_n,
    input start_valid,
    output start_ready,
    input [31:0] start_addr,
    input [31:0] start_bytes,
    input in_valid,
    output in_ready,
    input [7:0] in_data,
    output reg done,
    output reg error,
    output reg [31:0] M_AXI_AWADDR,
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
    localparam [2:0] IDLE = 0, PREPARE = 1, FILL = 2, SEND = 3, RESPONSE = 4;

    reg [2:0] state;
    reg [31:0] byte_addr, remaining;
    reg [6:0] burst_bytes_left;
    reg [3:0] fill_word, send_word, last_word;
    reg [31:0] partial_data;
    reg [3:0] partial_strb;
    reg [31:0] burst_data [0:15];
    reg [3:0] burst_strb [0:15];
    reg aw_pending, w_pending;

    wire [1:0] lane = byte_addr[1:0];
    wire [12:0] page_bytes = 13'd4096 - {1'b0, byte_addr[11:0]};
    wire [6:0] buffer_bytes = 7'd64 - {5'd0, lane};
    wire [6:0] capacity = page_bytes < {6'd0, buffer_bytes}
                               ? page_bytes[6:0] : buffer_bytes;
    wire [6:0] burst_bytes = remaining < {25'd0, capacity}
                                 ? remaining[6:0] : capacity;
    wire [6:0] last_byte = {5'd0, lane} + burst_bytes - 7'd1;
    wire [32:0] end_addr = {1'b0, start_addr} + {1'b0, start_bytes};
    wire aw_done = !aw_pending || M_AXI_AWREADY;
    wire w_done = !w_pending || (M_AXI_WREADY && M_AXI_WLAST);
    reg [31:0] packed_data;
    reg [3:0] packed_strb;

    assign start_ready = state == IDLE;
    assign in_ready = state == FILL;
    assign M_AXI_AWLEN = {4'd0, last_word};
    assign M_AXI_AWSIZE = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWVALID = (state == FILL || state == SEND) && aw_pending;
    assign M_AXI_WVALID = state == SEND && w_pending;
    assign M_AXI_WDATA = burst_data[send_word];
    assign M_AXI_WSTRB = burst_strb[send_word];
    assign M_AXI_WLAST = M_AXI_WVALID && send_word == last_word;
    assign M_AXI_BREADY = state == RESPONSE;

    always @* begin
        packed_data = partial_data;
        packed_strb = partial_strb;
        packed_data[{lane, 3'b000} +: 8] = in_data;
        packed_strb[lane] = 1'b1;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            done <= 0;
            error <= 0;
            M_AXI_AWADDR <= 0;
            byte_addr <= 0;
            remaining <= 0;
            burst_bytes_left <= 0;
            fill_word <= 0;
            send_word <= 0;
            last_word <= 0;
            partial_data <= 0;
            partial_strb <= 0;
            aw_pending <= 0;
            w_pending <= 0;
        end else begin
            done <= 0;
            if (M_AXI_AWVALID && M_AXI_AWREADY) aw_pending <= 0;
            case (state)
                IDLE: if (start_valid) begin
                    error <= end_addr > 33'h100000000;
                    if (start_bytes == 0 || end_addr > 33'h100000000)
                        done <= 1;
                    else begin
                        byte_addr <= start_addr;
                        remaining <= start_bytes;
                        state <= PREPARE;
                    end
                end
                PREPARE: begin
                    M_AXI_AWADDR <= {byte_addr[31:2], 2'b00};
                    burst_bytes_left <= burst_bytes;
                    // Start AW while packing bytes. W can still proceed if the
                    // slave holds AWREADY low until it has accepted the data.
                    last_word <= last_byte[5:2];
                    aw_pending <= 1;
                    fill_word <= 0;
                    partial_data <= 0;
                    partial_strb <= 0;
                    state <= FILL;
                end
                FILL: if (in_valid) begin
                    byte_addr <= byte_addr + 32'd1;
                    remaining <= remaining - 32'd1;
                    burst_bytes_left <= burst_bytes_left - 7'd1;
                    if (lane == 3 || burst_bytes_left == 1) begin
                        burst_data[fill_word] <= packed_data;
                        burst_strb[fill_word] <= packed_strb;
                        partial_data <= 0;
                        partial_strb <= 0;
                        fill_word <= fill_word + 4'd1;
                    end else begin
                        partial_data <= packed_data;
                        partial_strb <= packed_strb;
                    end
                    if (burst_bytes_left == 1) begin
                        send_word <= 0;
                        w_pending <= 1;
                        state <= SEND;
                    end
                end
                SEND: begin
                    // AW and W can make progress in either order.
                    if (M_AXI_WVALID && M_AXI_WREADY) begin
                        if (M_AXI_WLAST) w_pending <= 0;
                        else send_word <= send_word + 4'd1;
                    end
                    if (aw_done && w_done) state <= RESPONSE;
                end
                RESPONSE: if (M_AXI_BVALID) begin
                    if (M_AXI_BRESP != 0 || remaining == 0) begin
                        error <= M_AXI_BRESP != 0;
                        done <= 1;
                        state <= IDLE;
                    end else state <= PREPARE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
