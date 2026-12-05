`timescale 1ns / 1ps

module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    //output  [3:0] M_AXI_AWID,
    output reg [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output reg M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output reg [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output reg M_AXI_WLAST,
    output reg M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
    output reg [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output reg M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // CUSTOM-0 funct3=0: 5 scalar add, 16 configure, 17 load A, 18 load B,
    // 19 dot, 20 read sum, 21 configure output, 22 set bank bias, 23 write,
    // 24 dot and write.
    localparam [3:0] IDLE = 0, REPLY = 1, BURST = 2, ADDRESS = 3,
                     READ = 4, DRAIN = 5, MAC = 6,
                     WRITE_START = 7, WRITE_STREAM = 8;
    reg [3:0] state;
    reg [10:0] words;
    reg [1:0] tail;
    reg signed [8:0] a_offset, b_offset;
    reg [10:0] load_index;
    reg [8:0] burst_left;
    reg load_b, read_error;
    reg [1:0] load_bank;
    reg [1:0] last_bank;
    reg [10:0] issue_index;
    reg read_valid, product_valid, reduce_valid;
    reg [3:0] read_mask;
    reg [31:0] a_word;
    (* ram_style = "block" *) reg [31:0] a_mem [0:1023];
    wire [31:0] sums [0:3];
    reg result_valid, quant_valid, dot_writeback;
    reg [31:0] output_multiplier, output_params;
    reg [31:0] output_bias [0:3];
    reg [31:0] write_addr;
    reg [2:0] write_count, write_index;
    integer bias_bank;

    wire post_in_ready, post_valid, post_ready;
    wire [7:0] post_data;
    wire write_start_ready, write_done, write_error;
    wire [31:0] write_awaddr, write_wdata;
    wire write_awvalid, write_wvalid, write_wlast;
    wire fused_dot = funct7_i == 32'd24;
    wire [1:0] requested_bank = fused_dot ? rs2_i[1:0] - 2'd1 : rs1_i[1:0];
    wire valid_dot_request = words != 0 &&
        (fused_dot ? quant_valid && rs2_i >= 1 && rs2_i <= 4 : rs1_i <= 3);

    npu_quantized_postprocess postprocess (
        .clk(clk), .rst_n(rst_n && state == WRITE_STREAM),
        .in_valid(state == WRITE_STREAM && write_index < write_count),
        .in_ready(post_in_ready), .in_accumulator(sums[write_index[1:0]]),
        .in_bias(output_bias[write_index[1:0]]),
        .in_multiplier(output_multiplier), .in_shift(output_params[5:0]),
        .in_output_offset(output_params[15:8]),
        .in_activation_min(output_params[23:16]),
        .in_activation_max(output_params[31:24]),
        .out_valid(post_valid), .out_ready(post_ready), .out_data(post_data)
    );

    npu_axi_writeback writeback (
        .clk(clk), .rst_n(rst_n),
        .start_valid(state == WRITE_START), .start_ready(write_start_ready),
        .start_addr(write_addr), .start_bytes({29'd0, write_count}),
        .in_valid(post_valid && state == WRITE_STREAM),
        .in_ready(post_ready), .in_data(post_data),
        .done(write_done), .error(write_error),
        .M_AXI_AWADDR(write_awaddr), .M_AXI_AWLEN(M_AXI_AWLEN),
        .M_AXI_AWSIZE(M_AXI_AWSIZE), .M_AXI_AWBURST(M_AXI_AWBURST),
        .M_AXI_AWVALID(write_awvalid), .M_AXI_AWREADY(M_AXI_AWREADY),
        .M_AXI_WDATA(write_wdata), .M_AXI_WSTRB(M_AXI_WSTRB),
        .M_AXI_WLAST(write_wlast), .M_AXI_WVALID(write_wvalid),
        .M_AXI_WREADY(M_AXI_WREADY), .M_AXI_BRESP(M_AXI_BRESP),
        .M_AXI_BVALID(M_AXI_BVALID), .M_AXI_BREADY(M_AXI_BREADY)
    );

    wire [10:0] remaining = words - load_index;
    wire [10:0] to_boundary = 11'd1024 - {1'b0, M_AXI_ARADDR[11:2]};
    wire [10:0] limited = remaining < to_boundary ? remaining : to_boundary;
    wire [8:0] burst_words = limited > 11'd256 ? 9'd256 : limited[8:0];
    wire accepted = state == READ && M_AXI_RVALID;
    wire issuing = state == MAC && issue_index < words;
    wire last_issue = issue_index + 11'd1 == words;

    assign M_AXI_AWLOCK = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT = 3'b000;
    assign M_AXI_AWQOS = 4'd0;
    assign M_AXI_AWUSER = 16'd0;
    assign M_AXI_ARLEN = burst_left[7:0] - 8'd1;
    assign M_AXI_ARSIZE = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT = 3'b000;
    assign M_AXI_ARQOS = 4'd0;
    assign M_AXI_ARUSER = 16'd0;
    assign M_AXI_RREADY = state == READ || state == DRAIN;

    always @* begin
        M_AXI_AWADDR = write_awaddr;
        M_AXI_AWVALID = write_awvalid;
        M_AXI_WDATA = write_wdata;
        M_AXI_WLAST = write_wlast;
        M_AXI_WVALID = write_wvalid;
        M_AXI_ARVALID = state == ADDRESS;
    end

    always @(posedge clk) begin
        if (accepted && !load_b)
            a_mem[load_index[9:0]] <= M_AXI_RDATA;
        if (issuing)
            a_word <= a_mem[issue_index[9:0]];
    end

    genvar bank, lane;
    generate for (bank = 0; bank < 4; bank = bank + 1) begin : dot_bank
        (* ram_style = "block" *) reg [31:0] b_mem [0:1023];
        reg [31:0] b_word;
        reg signed [17:0] product [0:3];
        reg signed [18:0] pair01, pair23;
        reg signed [31:0] accumulator;
        wire enabled = last_bank >= bank[1:0];
        assign sums[bank] = accumulator;

        always @(posedge clk) begin
            if (accepted && load_b && load_bank == bank[1:0])
                b_mem[load_index[9:0]] <= M_AXI_RDATA;
            if (issuing && enabled)
                b_word <= b_mem[issue_index[9:0]];
            if (product_valid && enabled) begin
                pair01 <= $signed({product[0][17], product[0]}) +
                          $signed({product[1][17], product[1]});
                pair23 <= $signed({product[2][17], product[2]}) +
                          $signed({product[3][17], product[3]});
            end
            if (state == IDLE && NPU_start && funct3_i == 4'd0 &&
                (funct7_i == 32'd19 || fused_dot) && valid_dot_request)
                accumulator <= 0;
            else if (reduce_valid && enabled)
                accumulator <= accumulator + {{13{pair01[18]}}, pair01} +
                                             {{13{pair23[18]}}, pair23};
        end
        for (lane = 0; lane < 4; lane = lane + 1) begin : simd
            wire [7:0] a_byte = a_word[8*lane +: 8];
            wire [7:0] b_byte = b_word[8*lane +: 8];
            wire signed [8:0] a = $signed({a_byte[7], a_byte}) + a_offset;
            wire signed [8:0] b = $signed({b_byte[7], b_byte}) + b_offset;
            always @(posedge clk) begin
                if (read_valid && enabled)
                    product[lane] <= read_mask[lane] ? a * b : 18'sd0;
            end
        end
    end endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            NPU_done <= 0;
            NPU_out <= 0;
            M_AXI_ARADDR <= 0;
            words <= 0;
            tail <= 0;
            a_offset <= 0;
            b_offset <= 0;
            load_index <= 0;
            burst_left <= 0;
            load_b <= 0;
            load_bank <= 0;
            read_error <= 0;
            last_bank <= 0;
            issue_index <= 0;
            read_valid <= 0;
            product_valid <= 0;
            reduce_valid <= 0;
            read_mask <= 0;
            result_valid <= 0;
            quant_valid <= 0;
            dot_writeback <= 0;
            output_multiplier <= 0;
            output_params <= 0;
            write_addr <= 0;
            write_count <= 0;
            write_index <= 0;
            for (bias_bank = 0; bias_bank < 4; bias_bank = bias_bank + 1)
                output_bias[bias_bank] <= 0;
        end else begin
            NPU_done <= 0;
            read_valid <= issuing;
            product_valid <= read_valid;
            reduce_valid <= product_valid;
            if (issuing) begin
                issue_index <= issue_index + 11'd1;
                read_mask <= last_issue && tail != 0
                           ? (4'b0001 << tail) - 4'b0001 : 4'b1111;
            end
            case (state)
                IDLE: if (NPU_start) begin
                    NPU_out <= 0;
                    state <= REPLY;
                    if (funct3_i == 4'd0) begin
                        case (funct7_i)
                            5: NPU_out <= rs1_i + rs2_i + 32'd5;
                            16: begin
                                result_valid <= 0;
                                if (rs1_i == 0 || rs1_i > 4096) begin
                                    words <= 0;
                                    NPU_out <= 1;
                                end else begin
                                    words <= rs1_i[12:2] +
                                             {10'd0, |rs1_i[1:0]};
                                    tail <= rs1_i[1:0];
                                    a_offset <= rs2_i[8:0];
                                    b_offset <= rs2_i[17:9];
                                end
                            end
                            17, 18: begin
                                if (words == 0 || rs1_i[1:0] != 0 ||
                                    (funct7_i == 18 && rs2_i > 3))
                                    NPU_out <= 1;
                                else begin
                                    M_AXI_ARADDR <= rs1_i;
                                    load_bank <= rs2_i[1:0];
                                    load_b <= funct7_i == 18;
                                    load_index <= 0;
                                    read_error <= 0;
                                    result_valid <= 0;
                                    state <= BURST;
                                end
                            end
                            19, 24: begin
                                if (!valid_dot_request)
                                    NPU_out <= 1;
                                else begin
                                    last_bank <= requested_bank;
                                    issue_index <= 0;
                                    result_valid <= 0;
                                    dot_writeback <= fused_dot;
                                    if (fused_dot) begin
                                        write_addr <= rs1_i;
                                        write_count <= rs2_i[2:0];
                                        write_index <= 0;
                                    end
                                    state <= MAC;
                                end
                            end
                            20: NPU_out <= sums[rs1_i[1:0]];
                            21: begin
                                if (rs1_i[31] || $signed(rs2_i[7:0]) < -8'sd31 ||
                                    $signed(rs2_i[7:0]) > 8'sd30 ||
                                    $signed(rs2_i[23:16]) > $signed(rs2_i[31:24])) begin
                                    quant_valid <= 0;
                                    NPU_out <= 1;
                                end else begin
                                    output_multiplier <= rs1_i;
                                    output_params <= rs2_i;
                                    quant_valid <= 1;
                                end
                            end
                            22: begin
                                if (rs1_i > 3) NPU_out <= 1;
                                else output_bias[rs1_i[1:0]] <= rs2_i;
                            end
                            23: begin
                                if (!quant_valid || !result_valid || rs2_i == 0 ||
                                    rs2_i > {30'd0, last_bank} + 32'd1)
                                    NPU_out <= 1;
                                else begin
                                    write_addr <= rs1_i;
                                    write_count <= rs2_i[2:0];
                                    write_index <= 0;
                                    state <= WRITE_START;
                                end
                            end
                            default: NPU_out <= 1;
                        endcase
                    end else NPU_out <= 1;
                end
                BURST: begin
                    burst_left <= burst_words;
                    state <= ADDRESS;
                end
                ADDRESS: if (M_AXI_ARREADY) state <= READ;
                READ: if (M_AXI_RVALID) begin
                    if (M_AXI_RRESP != 0 || M_AXI_RID != 0) read_error <= 1;
                    load_index <= load_index + 11'd1;
                    burst_left <= burst_left - 9'd1;
                    M_AXI_ARADDR <= M_AXI_ARADDR + 32'd4;
                    if (M_AXI_RLAST) begin
                        if (burst_left != 1 || read_error ||
                            M_AXI_RRESP != 0 || M_AXI_RID != 0) begin
                            NPU_out <= 1;
                            state <= REPLY;
                        end else if (load_index + 11'd1 == words)
                            state <= REPLY;
                        else state <= BURST;
                    end else if (burst_left == 1) begin
                        NPU_out <= 1;
                        state <= DRAIN;
                    end
                end
                DRAIN: if (M_AXI_RVALID && M_AXI_RLAST) state <= REPLY;
                MAC: if (!issuing && !read_valid && !product_valid &&
                         !reduce_valid) begin
                    result_valid <= 1;
                    state <= dot_writeback ? WRITE_START : REPLY;
                end
                WRITE_START: if (write_start_ready) state <= WRITE_STREAM;
                WRITE_STREAM: begin
                    if (post_in_ready && write_index < write_count)
                        write_index <= write_index + 3'd1;
                    if (write_done) begin
                        NPU_out <= {31'd0, write_error};
                        state <= REPLY;
                    end
                end
                REPLY: begin
                    NPU_done <= 1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
