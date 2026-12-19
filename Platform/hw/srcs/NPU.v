`timescale 1ns / 1ps

module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output     [31:0] NPU_out,
    input             NPU_start,
    output            NPU_done,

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
    // 24 dot and write, 25 dot and stage (rs1={row,group}, rs2=lanes),
    // 26 flush one staged row (rs1=DDR address, rs2={row,byte count}).
    // 2D core: 32 CFG_DIM, 33 CFG_OFFSET, 27-29 address and stride,
    // 30 RUN_GEMM, 31 QUERY_STAT. Commands 20 and 21 are shared.
    // CUSTOM-0 funct3=1: 4-lane INT8 elementwise SIMD engine (funct7 = 1..9).
    // CFG_DIM flags [0:5]: bias, writeback, skip CBO B, reuse A,
    // initialize accumulation, final accumulation.
    localparam [4:0] IDLE = 0, REPLY = 1, BURST = 2, ADDRESS = 3,
                     READ = 4, DRAIN = 5, MAC = 6,
                     WRITE_START = 7, WRITE_STREAM = 8, STAGE = 9,
                     ROW_START = 10, ROW_FETCH = 11, ROW_STREAM = 12,
                     ROW_RESPONSE = 13, V2_RUN = 14, V2_READ_C20 = 15,
                     ELEM_WAIT = 16;
    reg [4:0] state;
    reg [31:0] v12_out;
    reg        v12_done;
    reg [10:0] words;
    reg [1:0] tail;
    reg signed [8:0] a_offset, b_offset;
    reg [10:0] load_index;
    reg [8:0] burst_left;
    reg load_b, read_error;
    reg [1:0] load_bank;
    reg [1:0] last_bank;
    reg [10:0] issue_index;
    reg read_valid, offset_valid, product_valid, reduce_valid;
    reg [3:0] read_mask, offset_mask;
    reg [31:0] a_word;
    reg signed [8:0] a_s9 [0:3];
    (* ram_style = "block" *) reg [31:0] a_mem [0:1023];
    wire [31:0] sums [0:3];
    reg result_valid, quant_valid, dot_writeback;
    reg [31:0] output_multiplier, output_params;
    reg [31:0] output_bias [0:3];
    reg [31:0] write_addr;
    reg [2:0] write_count, write_index;
    reg dot_stage;
    reg [6:0] staged_row, row_bytes, row_index;
    reg [3:0] staged_group;
    reg [2:0] stage_index;
    reg [23:0] stage_prefix;
    wire [31:0] staged_data;
    wire stage_store = state == STAGE && post_valid &&
                       stage_index + 3'd1 == write_count;
    wire row_start = state == ROW_START;
    wire row_stream = state == ROW_STREAM;
    wire writer_ready;
    wire [31:0] stage_word = {24'd0, post_data} << (8 * stage_index);
    integer bias_bank;

    reg [31:0] v1_araddr;
    reg [15:0] cfg_M, cfg_N, cfg_K, cfg_flags;
    reg signed [8:0] cfg_a_off, cfg_b_off;
    reg [31:0] cfg_addr_A, cfg_addr_B, cfg_addr_C, cfg_addr_bias;
    reg [31:0] cfg_stride_A, cfg_stride_C;
    reg        dim_valid, last_mode_v2, core_start;
    reg [1:0]  core_mode;

    wire v2_active = (state == V2_RUN);
    wire npu_ready = (state == IDLE) || (state == ELEM_WAIT && elem_done);
    wire dbg_rd_en = npu_ready && NPU_start && (funct3_i == 4'd0) &&
                     (funct7_i == 32'd20) && last_mode_v2;
    wire elem_start = npu_ready && NPU_start && (funct3_i == 4'd1);
    wire        elem_done;
    wire [31:0] elem_out;

    assign NPU_done = v12_done | elem_done;
    assign NPU_out  = elem_done ? elem_out : v12_out;

    npu_elemwise u_elemwise (
        .clk        (clk),
        .rst_n      (rst_n),
        .cmd_start  (elem_start),
        .cmd_funct7 (funct7_i),
        .cmd_rs1    (rs1_i),
        .cmd_rs2    (rs2_i),
        .cmd_done   (elem_done),
        .cmd_out    (elem_out)
    );

    wire core_done, core_error, core_busy;
    wire [31:0] core_dbg_rd_data;
    wire [31:0] stat_dma_cycles, stat_mac_cycles, stat_wb_cycles;
    wire [31:0] stat_overlap_cycles, stat_total_cycles;
    wire        core_post_rst_n, core_post_in_valid;
    wire signed [31:0] core_post_in_acc, core_post_in_bias;
    wire        core_wb_start_valid;
    wire [31:0] core_wb_start_addr, core_wb_start_bytes;
    wire [31:0] core_araddr;
    wire [7:0]  core_arlen;
    wire        core_arvalid, core_rready;

    wire post_in_ready, post_valid, post_ready;
    wire [7:0] post_data;
    wire write_start_ready, write_done, write_error;
    wire [31:0] write_awaddr, write_wdata;
    wire write_awvalid, write_wvalid, write_wlast;
    wire stage_dot = funct7_i == 32'd25;
    wire fused_dot = funct7_i == 32'd24 || stage_dot;
    wire [1:0] requested_bank = fused_dot ? rs2_i[1:0] - 2'd1 : rs1_i[1:0];
    wire valid_dot_request = words != 0 &&
        (fused_dot ? quant_valid && rs2_i >= 1 && rs2_i <= 4 : rs1_i <= 3);

    npu_writeback_rows row_buffer (
        .clk(clk), .write_en(stage_store), .write_row(staged_row),
        .write_group(staged_group), .write_data({8'd0, stage_prefix} | stage_word),
        .read_en(state == ROW_FETCH), .read_row(staged_row),
        .read_group(row_index[5:2]), .read_data(staged_data)
    );

    wire legacy_post_active = state == WRITE_STREAM || state == STAGE;
    wire [31:0] legacy_write_bytes = row_start ? {25'd0, row_bytes} : {29'd0, write_count};

    assign post_ready = state == STAGE || writer_ready;

    npu_core_2d core_2d (
        .clk                 (clk),
        .rst_n               (rst_n),
        .start               (core_start),
        .mode                (core_mode),
        .cfg_M               (cfg_M),
        .cfg_N               (cfg_N),
        .cfg_K               (cfg_K),
        .cfg_has_bias        (cfg_flags[0]),
        .cfg_wb_en           (cfg_flags[1]),
        .cfg_reuse_a         (cfg_flags[3]),
        .cfg_k_accum_init    (cfg_flags[4]),
        .cfg_k_accum_last    (cfg_flags[5]),
        .cfg_a_off           (cfg_a_off),
        .cfg_b_off           (cfg_b_off),
        .cfg_addr_A          (cfg_addr_A),
        .cfg_addr_B          (cfg_addr_B),
        .cfg_addr_C          (cfg_addr_C),
        .cfg_addr_bias       (cfg_addr_bias),
        .cfg_stride_A        (cfg_stride_A),
        .cfg_stride_C        (cfg_stride_C),
        .done                (core_done),
        .error               (core_error),
        .busy                (core_busy),
        .dbg_rd_en           (dbg_rd_en),
        .dbg_rd_row          (rs1_i[6:0]),
        .dbg_rd_col          (rs2_i[3:0]),
        .dbg_rd_data         (core_dbg_rd_data),
        .stat_dma_cycles     (stat_dma_cycles),
        .stat_mac_cycles     (stat_mac_cycles),
        .stat_wb_cycles      (stat_wb_cycles),
        .stat_overlap_cycles (stat_overlap_cycles),
        .stat_total_cycles   (stat_total_cycles),
        .post_rst_n          (core_post_rst_n),
        .post_in_valid       (core_post_in_valid),
        .post_in_ready       (post_in_ready),
        .post_in_acc         (core_post_in_acc),
        .post_in_bias        (core_post_in_bias),
        .wb_start_valid      (core_wb_start_valid),
        .wb_start_ready      (write_start_ready),
        .wb_start_addr       (core_wb_start_addr),
        .wb_start_bytes      (core_wb_start_bytes),
        .wb_done             (write_done),
        .wb_error            (write_error),
        .M_AXI_ARADDR        (core_araddr),
        .M_AXI_ARLEN         (core_arlen),
        .M_AXI_ARVALID       (core_arvalid),
        .M_AXI_ARREADY       (v2_active ? M_AXI_ARREADY : 1'b0),
        .M_AXI_RID           (M_AXI_RID),
        .M_AXI_RDATA         (M_AXI_RDATA),
        .M_AXI_RRESP         (M_AXI_RRESP),
        .M_AXI_RLAST         (M_AXI_RLAST),
        .M_AXI_RVALID        (v2_active ? M_AXI_RVALID : 1'b0),
        .M_AXI_RREADY        (core_rready)
    );

    npu_quantized_postprocess postprocess (
        .clk(clk),
        .rst_n(rst_n && (v2_active ? core_post_rst_n : legacy_post_active)),
        .in_valid(v2_active ? core_post_in_valid : (legacy_post_active && write_index < write_count)),
        .in_ready(post_in_ready),
        .in_accumulator(v2_active ? core_post_in_acc : sums[write_index[1:0]]),
        .in_bias(v2_active ? core_post_in_bias : output_bias[write_index[1:0]]),
        .in_multiplier(output_multiplier), .in_shift(output_params[5:0]),
        .in_output_offset(output_params[15:8]),
        .in_activation_min(output_params[23:16]),
        .in_activation_max(output_params[31:24]),
        .out_valid(post_valid), .out_ready(post_ready), .out_data(post_data)
    );

    npu_axi_writeback writeback (
        .clk(clk), .rst_n(rst_n),
        .start_valid(v2_active ? core_wb_start_valid : (state == WRITE_START || row_start)),
        .start_ready(write_start_ready),
        .start_addr(v2_active ? core_wb_start_addr : write_addr),
        .start_bytes(v2_active ? core_wb_start_bytes : legacy_write_bytes),
        .in_valid((post_valid && (v2_active ? core_post_rst_n : state == WRITE_STREAM)) || row_stream),
        .in_ready(writer_ready),
        .in_data(row_stream ? staged_data[8 * row_index[1:0] +: 8] : post_data),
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
    wire [10:0] to_boundary = 11'd1024 - {1'b0, v1_araddr[11:2]};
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
    assign M_AXI_ARLEN = v2_active ? core_arlen : (burst_left[7:0] - 8'd1);
    assign M_AXI_ARSIZE = 3'b010;
    assign M_AXI_ARBURST = 2'b01;
    assign M_AXI_ARLOCK = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT = 3'b000;
    assign M_AXI_ARQOS = 4'd0;
    assign M_AXI_ARUSER = 16'd0;
    assign M_AXI_RREADY = v2_active ? core_rready : (state == READ || state == DRAIN);

    always @* begin
        M_AXI_AWADDR = write_awaddr;
        M_AXI_AWVALID = write_awvalid;
        M_AXI_WDATA = write_wdata;
        M_AXI_WLAST = write_wlast;
        M_AXI_WVALID = write_wvalid;
        M_AXI_ARADDR = v2_active ? core_araddr : v1_araddr;
        M_AXI_ARVALID = v2_active ? core_arvalid : (state == ADDRESS);
    end

    integer a_lane;
    always @(posedge clk) begin
        if (accepted && !load_b)
            a_mem[load_index[9:0]] <= M_AXI_RDATA;
        if (issuing)
            a_word <= a_mem[issue_index[9:0]];
        if (read_valid) begin
            for (a_lane = 0; a_lane < 4; a_lane = a_lane + 1) begin
                a_s9[a_lane] <= $signed({a_word[8*a_lane + 7], a_word[8*a_lane +: 8]}) + a_offset;
            end
        end
    end

    genvar bank, lane;
    generate for (bank = 0; bank < 4; bank = bank + 1) begin : dot_bank
        (* ram_style = "block" *) reg [31:0] b_mem [0:1023];
        reg [31:0] b_word;
        reg signed [8:0] b_s9 [0:3];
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
            wire [7:0] b_byte = b_word[8*lane +: 8];
            wire signed [8:0] b = $signed({b_byte[7], b_byte}) + b_offset;
            always @(posedge clk) begin
                if (read_valid && enabled)
                    b_s9[lane] <= b;
                if (offset_valid && enabled)
                    product[lane] <= offset_mask[lane] ? a_s9[lane] * b_s9[lane] : 18'sd0;
            end
        end
    end endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            v12_done <= 0;
            core_start <= 0;
            v12_out <= 0;
            v1_araddr <= 0;
            cfg_M <= 0;
            cfg_N <= 0;
            cfg_K <= 0;
            cfg_flags <= 0;
            cfg_a_off <= 0;
            cfg_b_off <= 0;
            cfg_addr_A <= 0;
            cfg_addr_B <= 0;
            cfg_addr_C <= 0;
            cfg_addr_bias <= 0;
            cfg_stride_A <= 0;
            cfg_stride_C <= 0;
            dim_valid <= 0;
            last_mode_v2 <= 0;
            core_start <= 0;
            core_mode <= 0;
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
            offset_valid <= 0;
            product_valid <= 0;
            reduce_valid <= 0;
            read_mask <= 0;
            offset_mask <= 0;
            result_valid <= 0;
            quant_valid <= 0;
            dot_writeback <= 0;
            output_multiplier <= 0;
            output_params <= 0;
            write_addr <= 0;
            write_count <= 0;
            write_index <= 0;
            dot_stage <= 0;
            staged_row <= 0;
            staged_group <= 0;
            row_bytes <= 0;
            row_index <= 0;
            stage_index <= 0;
            stage_prefix <= 0;
            for (bias_bank = 0; bias_bank < 4; bias_bank = bias_bank + 1)
                output_bias[bias_bank] <= 0;
        end else begin
            v12_done <= 0;
            core_start <= 0;
            read_valid <= issuing;
            offset_valid <= read_valid;
            offset_mask <= read_mask;
            product_valid <= offset_valid;
            reduce_valid <= product_valid;
            if (issuing) begin
                issue_index <= issue_index + 11'd1;
                read_mask <= last_issue && tail != 0
                           ? (4'b0001 << tail) - 4'b0001 : 4'b1111;
            end
            case (state)
                IDLE, ELEM_WAIT: begin
                    if (state == ELEM_WAIT && !elem_done) begin
                        // Hold until u_elemwise asserts elem_done
                    end else if (NPU_start) begin
                        if (funct3_i == 4'd1) begin
                            state <= ELEM_WAIT;
                        end else begin
                            v12_out <= 0;
                            state <= REPLY;
                            if (funct3_i == 4'd0) begin
                                case (funct7_i)
                                    5: v12_out <= rs1_i + rs2_i + 32'd5;
                                    16: begin
                                        result_valid <= 0;
                                        if (rs1_i == 0 || rs1_i > 4096) begin
                                            words <= 0;
                                            v12_out <= 1;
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
                                            v12_out <= 1;
                                        else begin
                                            v1_araddr <= rs1_i;
                                            load_bank <= rs2_i[1:0];
                                            load_b <= funct7_i == 18;
                                            load_index <= 0;
                                            read_error <= 0;
                                            result_valid <= 0;
                                            state <= BURST;
                                        end
                                    end
                                    19, 24, 25: begin
                                        if (!valid_dot_request || (stage_dot && rs1_i[31:11] != 0))
                                            v12_out <= 1;
                                        else begin
                                            last_bank <= requested_bank;
                                            last_mode_v2 <= 0;
                                            issue_index <= 0;
                                            result_valid <= 0;
                                            dot_writeback <= fused_dot;
                                            dot_stage <= stage_dot;
                                            if (stage_dot) begin
                                                staged_row <= rs1_i[10:4];
                                                staged_group <= rs1_i[3:0];
                                                stage_index <= 0;
                                                stage_prefix <= 0;
                                            end
                                            if (fused_dot) begin
                                                write_addr <= rs1_i;
                                                write_count <= rs2_i[2:0];
                                                write_index <= 0;
                                            end
                                            state <= MAC;
                                        end
                                    end
                                    20: begin
                                        if (last_mode_v2)
                                            state <= V2_READ_C20;
                                        else
                                            v12_out <= sums[rs1_i[1:0]];
                                    end
                                    21: begin
                                        if (rs1_i[31] || $signed(rs2_i[7:0]) < -8'sd31 ||
                                            $signed(rs2_i[7:0]) > 8'sd30 ||
                                            $signed(rs2_i[23:16]) > $signed(rs2_i[31:24])) begin
                                            quant_valid <= 0;
                                            v12_out <= 1;
                                        end else begin
                                            output_multiplier <= rs1_i;
                                            output_params <= rs2_i;
                                            quant_valid <= 1;
                                        end
                                    end
                                    22: begin
                                        if (rs1_i > 3) v12_out <= 1;
                                        else output_bias[rs1_i[1:0]] <= rs2_i;
                                    end
                                    23: begin
                                        if (!quant_valid || !result_valid || rs2_i == 0 ||
                                            rs2_i > {30'd0, last_bank} + 32'd1)
                                            v12_out <= 1;
                                        else begin
                                            write_addr <= rs1_i;
                                            write_count <= rs2_i[2:0];
                                            write_index <= 0;
                                            state <= WRITE_START;
                                        end
                                    end
                                    26: begin
                                        if (rs2_i[31:14] != 0 || rs2_i[6:0] == 0 ||
                                            rs2_i[6:0] > 64)
                                            v12_out <= 1;
                                        else begin
                                            write_addr <= rs1_i;
                                            staged_row <= rs2_i[13:7];
                                            row_bytes <= rs2_i[6:0];
                                            row_index <= 0;
                                            state <= ROW_START;
                                        end
                                    end
                                    32: begin
                                        if (rs1_i[15:0] == 16'd0 || rs1_i[31:16] == 16'd0 ||
                                            rs2_i[15:0] == 16'd0 || rs2_i[15:0] > 16'd8192 ||
                                            (rs2_i[16] && rs1_i[31:16] > 16'd2048)) begin
                                            dim_valid <= 0;
                                            v12_out <= 1;
                                        end else begin
                                            cfg_M <= rs1_i[15:0];
                                            cfg_N <= rs1_i[31:16];
                                            cfg_K <= rs2_i[15:0];
                                            cfg_flags <= rs2_i[31:16];
                                            dim_valid <= 1;
                                        end
                                    end
                                    33: begin
                                        cfg_a_off <= rs1_i[8:0];
                                        cfg_b_off <= rs1_i[17:9];
                                    end
                                    27: begin
                                        cfg_addr_A <= rs1_i;
                                        cfg_addr_B <= rs2_i;
                                    end
                                    28: begin
                                        cfg_addr_C <= rs1_i;
                                        cfg_addr_bias <= rs2_i;
                                    end
                                    29: begin
                                        cfg_stride_A <= rs1_i;
                                        cfg_stride_C <= rs2_i;
                                    end
                                    30: begin
                                        if (!dim_valid || rs1_i > 32'd2 ||
                                            (rs1_i != 32'd1 && cfg_flags[1] && cfg_flags[5] &&
                                             !quant_valid)) begin
                                            v12_out <= 1;
                                        end else begin
                                            core_start <= 1;
                                            core_mode <= rs1_i[1:0];
                                            last_mode_v2 <= 1;
                                            state <= V2_RUN;
                                        end
                                    end
                                    31: begin
                                        case (rs1_i)
                                            32'd0: v12_out <= stat_dma_cycles;
                                            32'd1: v12_out <= stat_mac_cycles;
                                            32'd2: v12_out <= stat_wb_cycles;
                                            32'd3: v12_out <= stat_overlap_cycles;
                                            32'd4: v12_out <= stat_total_cycles;
                                            default: v12_out <= 32'd0;
                                        endcase
                                    end
                                    default: v12_out <= 1;
                                endcase
                            end else v12_out <= 1;
                        end
                    end else if (state == ELEM_WAIT) begin
                        state <= IDLE;
                    end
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
                    v1_araddr <= v1_araddr + 32'd4;
                    if (M_AXI_RLAST) begin
                        if (burst_left != 1 || read_error ||
                            M_AXI_RRESP != 0 || M_AXI_RID != 0) begin
                            v12_out <= 1;
                            state <= REPLY;
                        end else if (load_index + 11'd1 == words)
                            state <= REPLY;
                        else state <= BURST;
                    end else if (burst_left == 1) begin
                        v12_out <= 1;
                        state <= DRAIN;
                    end
                end
                DRAIN: if (M_AXI_RVALID && M_AXI_RLAST) state <= REPLY;
                MAC: if (!issuing && !read_valid && !offset_valid &&
                         !product_valid && !reduce_valid) begin
                    result_valid <= 1;
                    state <= dot_stage ? STAGE : (dot_writeback ? WRITE_START : REPLY);
                end
                WRITE_START: if (write_start_ready) state <= WRITE_STREAM;
                WRITE_STREAM: begin
                    if (post_in_ready && write_index < write_count)
                        write_index <= write_index + 3'd1;
                    if (write_done) begin
                        v12_out <= {31'd0, write_error};
                        state <= REPLY;
                    end
                end
                STAGE: begin
                    if (post_in_ready && write_index < write_count)
                        write_index <= write_index + 3'd1;
                    if (post_valid) begin
                        stage_prefix <= stage_prefix | stage_word[23:0];
                        stage_index <= stage_index + 3'd1;
                        if (stage_store) state <= REPLY;
                    end
                end
                ROW_START: if (write_start_ready) state <= ROW_FETCH;
                ROW_FETCH: begin
                    if (write_done) begin
                        v12_out <= {31'd0, write_error};
                        state <= REPLY;
                    end else state <= ROW_STREAM;
                end
                ROW_STREAM: begin
                    if (write_done) begin
                        v12_out <= {31'd0, write_error};
                        state <= REPLY;
                    end else if (writer_ready) begin
                        row_index <= row_index + 7'd1;
                        if (row_index + 7'd1 == row_bytes) state <= ROW_RESPONSE;
                        else if (row_index[1:0] == 3) state <= ROW_FETCH;
                    end
                end
                ROW_RESPONSE: if (write_done) begin
                    v12_out <= {31'd0, write_error};
                    state <= REPLY;
                end
                V2_RUN: if (core_done) begin
                    v12_out <= {31'd0, core_error};
                    state <= REPLY;
                end
                V2_READ_C20: begin
                    v12_out <= core_dbg_rd_data;
                    state <= REPLY;
                end
                REPLY: begin
                    v12_done <= 1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
