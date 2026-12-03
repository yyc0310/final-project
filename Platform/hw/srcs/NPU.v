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
    // 19 dot, 20 read sum. Offsets are packed as two signed 9-bit fields.
    localparam [3:0] IDLE = 0, REPLY = 1, ADDRESS = 3,
                     READ = 4, DRAIN = 5, MAC = 6;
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

    wire [31:0] next_addr = M_AXI_ARADDR + 32'd4;
    wire [10:0] next_index = load_index + 11'd1;
    // Prepare the address and burst length together before asserting ARVALID.
    wire [9:0] burst_page_word = state == IDLE ? rs1_i[11:2] : next_addr[11:2];
    wire [10:0] remaining = state == IDLE ? words : words - next_index;
    wire [10:0] to_boundary = 11'd1024 - {1'b0, burst_page_word};
    wire [10:0] limited = remaining < to_boundary ? remaining : to_boundary;
    wire [8:0] burst_words = limited > 11'd256 ? 9'd256 : limited[8:0];
    wire accepted = state == READ && M_AXI_RVALID;
    wire issuing = state == MAC && issue_index < words;
    wire last_issue = issue_index + 11'd1 == words;

    assign M_AXI_AWLEN = 8'd0;
    assign M_AXI_AWSIZE = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT = 3'b000;
    assign M_AXI_AWQOS = 4'd0;
    assign M_AXI_AWUSER = 16'd0;
    assign M_AXI_WSTRB = 4'b1111;
    assign M_AXI_BREADY = 1'b1;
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
        M_AXI_AWADDR = 32'd0;
        M_AXI_AWVALID = 1'b0;
        M_AXI_WDATA = 32'd0;
        M_AXI_WLAST = 1'b0;
        M_AXI_WVALID = 1'b0;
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
                funct7_i == 32'd19)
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
                                    burst_left <= burst_words;
                                    state <= ADDRESS;
                                end
                            end
                            19: begin
                                if (words == 0 || rs1_i > 3)
                                    NPU_out <= 1;
                                else begin
                                    last_bank <= rs1_i[1:0];
                                    issue_index <= 0;
                                    state <= MAC;
                                end
                            end
                            20: NPU_out <= sums[rs1_i[1:0]];
                            default: NPU_out <= 1;
                        endcase
                    end else NPU_out <= 1;
                end
                ADDRESS: if (M_AXI_ARREADY) state <= READ;
                READ: if (M_AXI_RVALID) begin
                    if (M_AXI_RRESP != 0 || M_AXI_RID != 0) read_error <= 1;
                    load_index <= next_index;
                    burst_left <= burst_left - 9'd1;
                    M_AXI_ARADDR <= next_addr;
                    if (M_AXI_RLAST) begin
                        if (burst_left != 1 || read_error ||
                            M_AXI_RRESP != 0 || M_AXI_RID != 0) begin
                            NPU_out <= 1;
                            state <= REPLY;
                        end else if (next_index == words)
                            state <= REPLY;
                        else begin
                            burst_left <= burst_words;
                            state <= ADDRESS;
                        end
                    end else if (burst_left == 1) begin
                        NPU_out <= 1;
                        state <= DRAIN;
                    end
                end
                DRAIN: if (M_AXI_RVALID && M_AXI_RLAST) state <= REPLY;
                MAC: if (!issuing && !read_valid && !product_valid &&
                         !reduce_valid) state <= REPLY;
                REPLY: begin
                    NPU_done <= 1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
