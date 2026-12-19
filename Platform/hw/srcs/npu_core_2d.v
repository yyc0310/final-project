`timescale 1ns / 1ps

// M1 2D GEMM Compute Core:
// - 128 KiB 8-bank A-Buffer (32 RAMB36)
// - 16 KiB Ping-Pong 16-bank B-Buffer (8 RAMB36)
// - 8 KiB Bias BRAM (2 RAMB36)
// - 16 KiB Ping-Pong 4-bank C_acc_buf (4 RAMB36)
// - 8x16 2D MAC Array (128 DSP48E1)
// - 0-bubble AXI4 Read DMA + Byte Aligner
// - Concurrent DMA prefetch + MAC compute + stall-safe M3 WB streaming
module npu_core_2d (
    input  wire                 clk,
    input  wire                 rst_n,

    // Control & configuration
    input  wire                 start,
    input  wire [1:0]           mode,            // 0: full, 1: load A only, 2: reuse A
    input  wire [15:0]          cfg_M,
    input  wire [15:0]          cfg_N,
    input  wire [15:0]          cfg_K,
    input  wire                 cfg_has_bias,
    input  wire                 cfg_wb_en,
    input  wire                 cfg_reuse_a,
    input  wire                 cfg_k_accum_init,
    input  wire                 cfg_k_accum_last,
    input  wire signed [8:0]    cfg_a_off,
    input  wire signed [8:0]    cfg_b_off,
    input  wire [31:0]          cfg_addr_A,
    input  wire [31:0]          cfg_addr_B,
    input  wire [31:0]          cfg_addr_C,
    input  wire [31:0]          cfg_addr_bias,
    input  wire [31:0]          cfg_stride_A,
    input  wire [31:0]          cfg_stride_C,

    output reg                  done,
    output reg                  error,
    output wire                 busy,

    // Debug C_acc_buf read port (cmd 20 when wb_en == 0)
    input  wire                 dbg_rd_en,
    input  wire [6:0]           dbg_rd_row,
    input  wire [3:0]           dbg_rd_col,
    output wire [31:0]          dbg_rd_data,

    // Performance counters (cmd 31)
    output reg  [31:0]          stat_dma_cycles,
    output reg  [31:0]          stat_mac_cycles,
    output reg  [31:0]          stat_wb_cycles,
    output reg  [31:0]          stat_overlap_cycles,
    output reg  [31:0]          stat_total_cycles,

    // M1 -> M3 postprocess & AXI writeback streaming interface
    output wire                 post_rst_n,
    output wire                 post_in_valid,
    input  wire                 post_in_ready,
    output wire signed [31:0]   post_in_acc,
    output wire signed [31:0]   post_in_bias,
    output wire                 wb_start_valid,
    input  wire                 wb_start_ready,
    output wire [31:0]          wb_start_addr,
    output wire [31:0]          wb_start_bytes,
    input  wire                 wb_done,
    input  wire                 wb_error,

    // AXI4 Read channels
    output wire [31:0]          M_AXI_ARADDR,
    output wire [7:0]           M_AXI_ARLEN,
    output wire                 M_AXI_ARVALID,
    input  wire                 M_AXI_ARREADY,
    input  wire [3:0]           M_AXI_RID,
    input  wire [31:0]          M_AXI_RDATA,
    input  wire [1:0]           M_AXI_RRESP,
    input  wire                 M_AXI_RLAST,
    input  wire                 M_AXI_RVALID,
    output wire                 M_AXI_RREADY
);
    // -------------------------------------------------------------------------
    // Derived dimensions & strides
    // -------------------------------------------------------------------------
    wire [31:0] eff_stride_A = (cfg_stride_A == 32'd0) ? {16'd0, cfg_K} : cfg_stride_A;
    wire [31:0] eff_stride_C = (cfg_stride_C == 32'd0) ? {16'd0, cfg_N} : cfg_stride_C;
    wire [16:0] row_words_calc = ({1'b0, cfg_K} + 17'd3) >> 2;
    wire [11:0] row_words = row_words_calc[11:0]; // 1..2048 for K<=8192

    reg [4:0] max_row_groups; // 16, 8, 4, 2, 1
    reg [2:0] mblock_shift;   // 7,  6, 5, 4, 3 -> M_block = 1 << mblock_shift
    always @* begin
        if (row_words <= 12'd256) begin
            max_row_groups = 5'd16; // up to 128 rows (K <= 1024; capped by C_acc_buf)
            mblock_shift   = 3'd7;
        end else if (row_words <= 12'd512) begin
            max_row_groups = 5'd8;  // up to 64 rows (K <= 2048)
            mblock_shift   = 3'd6;
        end else if (row_words <= 12'd1024) begin
            max_row_groups = 5'd4;  // up to 32 rows (K <= 4096)
            mblock_shift   = 3'd5;
        end else begin
            max_row_groups = 5'd2;  // up to 16 rows (K <= 8192)
            mblock_shift   = 3'd4;
        end
    end

    wire [7:0]  max_m_block     = {max_row_groups, 3'b000};
    wire [31:0] a_mblock_stride = eff_stride_A << mblock_shift;
    wire [31:0] c_mblock_stride = eff_stride_C << mblock_shift;
    wire [31:0] b_ntile_stride  = {12'd0, cfg_K, 4'd0}; // 16 * cfg_K

    // -------------------------------------------------------------------------
    // Master Tile Scheduler
    // -------------------------------------------------------------------------
    localparam [3:0] ST_IDLE           = 4'd0,
                     ST_LOAD_BIAS      = 4'd1,
                     ST_WAIT_BIAS      = 4'd2,
                     ST_LOAD_A         = 4'd3,
                     ST_WAIT_A         = 4'd4,
                     ST_PRIME_B        = 4'd5,
                     ST_WAIT_PRIME_B   = 4'd6,
                     ST_LAUNCH_STEP    = 4'd7,
                     ST_WAIT_STEP      = 4'd8,
                     ST_LAUNCH_WB      = 4'd9,
                     ST_WAIT_MBLOCK_WB = 4'd10,
                     ST_FINISH_ERR     = 4'd11;

    reg [3:0]  sched_state;
    reg [15:0] m_base;
    reg [7:0]  m_block_rows;
    reg [4:0]  num_row_groups;
    reg [15:0] n_base;
    reg [15:0] k_base;
    reg [31:0] a_mblock_addr;
    reg [31:0] c_mblock_addr;
    reg [31:0] b_ntile_addr;
    reg [31:0] b_kslice_addr;
    reg        cur_b_buf;
    reg        cur_c_buf;
    reg        last_c_buf;
    reg        step_mac_done;
    reg        step_dma_done;
    reg        dma_err_sticky;
    reg        wb_err_sticky;

    wire [15:0] m_rem          = cfg_M - m_base;
    wire [7:0]  next_m_rows    = (m_rem >= {8'd0, max_m_block}) ? max_m_block : m_rem[7:0];
    wire [7:0]  next_m_rows_p7 = next_m_rows + 8'd7;
    wire [4:0]  next_row_grps  = next_m_rows_p7[7:3];
    wire [7:0]  init_m_rows    = (cfg_M >= {8'd0, max_m_block}) ? max_m_block : cfg_M[7:0];
    wire [7:0]  init_m_rows_p7 = init_m_rows + 8'd7;
    wire [4:0]  init_row_grps  = init_m_rows_p7[7:3];
    wire [15:0] n_rem          = cfg_N - n_base;
    wire [4:0]  cur_active_cols = (n_rem >= 16'd16) ? 5'd16 : n_rem[4:0];
    wire [15:0] k_rem          = cfg_K - k_base;
    wire [9:0]  cur_k_len      = (k_rem >= 16'd512) ? 10'd512 : k_rem[9:0];

    wire [15:0] next_k_base    = k_base + 16'd512;
    wire        is_last_k      = (next_k_base >= cfg_K);
    wire [15:0] next_n_base    = n_base + 16'd16;
    wire        is_last_n      = (next_n_base >= cfg_N);
    wire        has_next_step  = !is_last_k || !is_last_n;

    wire [15:0] nxt_n_base     = is_last_k ? next_n_base : n_base;
    wire [15:0] nxt_k_base     = is_last_k ? 16'd0 : next_k_base;
    wire [15:0] nxt_n_rem      = cfg_N - nxt_n_base;
    wire [4:0]  nxt_cols       = (nxt_n_rem >= 16'd16) ? 5'd16 : nxt_n_rem[4:0];
    wire [15:0] nxt_k_rem      = cfg_K - nxt_k_base;
    wire [9:0]  nxt_k_len      = (nxt_k_rem >= 16'd512) ? 10'd512 : nxt_k_rem[9:0];
    wire [31:0] nxt_b_addr     = is_last_k ? (b_ntile_addr + b_ntile_stride)
                                           : (b_kslice_addr + 32'd512);

    wire        skip_load_a    = (mode == 2'd2) || cfg_reuse_a;

    // -------------------------------------------------------------------------
    // AXI4 Read DMA & DMA Loader FSM
    // -------------------------------------------------------------------------
    localparam [2:0] DMA_IDLE  = 3'd0,
                     DMA_ISSUE = 3'd1,
                     DMA_WAIT  = 3'd2;
    localparam [1:0] JOB_BIAS = 2'd0,
                     JOB_A    = 2'd1,
                     JOB_B    = 2'd2;

    reg        dma_cmd_start;
    reg [1:0]  dma_cmd_job;
    reg [31:0] dma_cmd_addr;
    reg [7:0]  dma_cmd_count;    // rows (A) or cols (B)
    reg [15:0] dma_cmd_bytes;    // bytes per transfer
    reg [31:0] dma_cmd_stride;
    reg        dma_cmd_b_buf;

    reg [2:0]  dma_state;
    reg [1:0]  dma_job;
    reg [31:0] dma_cur_addr;
    reg [7:0]  dma_idx;
    reg [7:0]  dma_total;
    reg [15:0] dma_xfer_bytes;
    reg [31:0] dma_addr_stride;
    reg        dma_b_buf;
    reg [11:0] dma_a_rg_base;
    reg        dma_done;
    reg        dma_error;

    reg        axi_req_valid;
    wire       axi_req_ready;
    wire       axi_out_valid;
    wire [31:0] axi_out_data;
    wire [13:0] axi_out_word_idx;
    wire       axi_done;
    wire       axi_error;

    npu_axi_read_dma u_read_dma (
        .clk           (clk),
        .rst_n         (rst_n),
        .req_valid     (axi_req_valid),
        .req_ready     (axi_req_ready),
        .req_addr      (dma_cur_addr),
        .req_bytes     (dma_xfer_bytes),
        .out_valid     (axi_out_valid),
        .out_data      (axi_out_data),
        .out_word_idx  (axi_out_word_idx),
        .done          (axi_done),
        .error         (axi_error),
        .M_AXI_ARADDR  (M_AXI_ARADDR),
        .M_AXI_ARLEN   (M_AXI_ARLEN),
        .M_AXI_ARVALID (M_AXI_ARVALID),
        .M_AXI_ARREADY (M_AXI_ARREADY),
        .M_AXI_RID     (M_AXI_RID),
        .M_AXI_RDATA   (M_AXI_RDATA),
        .M_AXI_RRESP   (M_AXI_RRESP),
        .M_AXI_RLAST   (M_AXI_RLAST),
        .M_AXI_RVALID  (M_AXI_RVALID),
        .M_AXI_RREADY  (M_AXI_RREADY)
    );

    wire dma_busy = (dma_state != DMA_IDLE) || dma_cmd_start;

    // -------------------------------------------------------------------------
    // MAC + Drain FSM
    // -------------------------------------------------------------------------
    localparam [2:0] MAC_IDLE       = 3'd0,
                     MAC_EXEC       = 3'd1,
                     MAC_WAIT_PIPE  = 3'd2,
                     MAC_DRAIN      = 3'd3;

    reg        mac_cmd_start;
    reg        mac_cmd_b_buf;
    reg        mac_cmd_c_buf;
    reg        mac_cmd_c_accum;
    reg [4:0]  mac_cmd_row_groups;
    reg [7:0]  mac_cmd_rows;
    reg [4:0]  mac_cmd_cols;
    reg [9:0]  mac_cmd_k_len;
    reg [11:0] mac_cmd_k_word_base;

    reg [2:0]  mac_state;
    reg        mac_b_buf;
    reg        mac_c_buf;
    reg        mac_c_accum;
    reg [4:0]  mac_row_groups;
    reg [7:0]  mac_rows;
    reg [4:0]  mac_cols;
    reg [9:0]  mac_k_len;
    reg [4:0]  mac_rg;
    reg [11:0] mac_a_rg_base;
    reg [9:0]  mac_k;
    reg        mac_vld_d1;
    reg        mac_clr_d1;
    reg [1:0]  mac_k_byte_d1;
    reg [7:0]  mac_rg_mask;

    // Drain controls
    reg [2:0]  dr_r, dr_r_d1;
    reg [1:0]  dr_g, dr_g_d1;
    reg        dr_issue_active;
    reg        dr_vld_d1;
    reg        mac_done;

    wire       mac_busy = (mac_state != MAC_IDLE) || mac_cmd_start;
    wire       mac_arr_busy;
    wire       mac_issuing = (mac_state == MAC_EXEC) && (mac_k < mac_k_len);
    wire [11:0] mac_a_rd_addr = mac_a_rg_base + {5'd0, mac_k[8:2]};
    wire [7:0]  mac_b_rd_addr = {mac_b_buf, mac_k[8:2]};

    wire [7:0]  mac_rg_rows_rem = mac_rows - {mac_rg[3:0], 3'b000};
    wire [3:0]  mac_rg_active_rows = (mac_rg_rows_rem >= 8'd8) ? 4'd8 : mac_rg_rows_rem[3:0];
    wire [3:0]  mac_rg_active_rows_m1 = mac_rg_active_rows - 4'd1;
    wire [2:0]  dr_max_r = mac_rg_active_rows_m1[2:0];
    wire [4:0]  mac_cols_p3 = mac_cols + 5'd3;
    wire [2:0]  mac_col_grps = mac_cols_p3[4:2]; // 1..4
    wire [2:0]  mac_col_grps_m1 = mac_col_grps - 3'd1;
    wire [1:0]  dr_max_g = mac_col_grps_m1[1:0];
    wire        dr_last_pair = (dr_r == dr_max_r) && (dr_g == dr_max_g);

    wire [2:0]  arr_rd_row     = mac_c_accum ? dr_r_d1 : dr_r;
    wire [1:0]  arr_rd_col_grp = mac_c_accum ? dr_g_d1 : dr_g;
    wire signed [31:0] psum_rd0, psum_rd1, psum_rd2, psum_rd3;

    // -------------------------------------------------------------------------
    // On-Chip BRAMs (A-Buffer, B-Buffer, Bias BRAM, Ping-Pong C_acc_buf)
    // -------------------------------------------------------------------------
    // 1. A-Buffer: 8 banks x 4096 x 32-bit = 128 KiB (32 RAMB36)
    wire        a_wr_en   = axi_out_valid && (dma_job == JOB_A);
    wire [2:0]  a_wr_bank = dma_idx[2:0];
    wire [11:0] a_wr_addr = dma_a_rg_base + axi_out_word_idx[11:0];
    reg  [31:0] a_rd_q [0:7];
    wire [63:0] a_bytes_vec;

    genvar ab;
    generate
        for (ab = 0; ab < 8; ab = ab + 1) begin : gen_a_bank
            (* ram_style = "block" *) reg [31:0] a_mem [0:4095];
            always @(posedge clk) begin
                if (a_wr_en && (a_wr_bank == ab[2:0]))
                    a_mem[a_wr_addr] <= axi_out_data;
                if (mac_issuing)
                    a_rd_q[ab] <= a_mem[mac_a_rd_addr];
            end
            assign a_bytes_vec[ab*8 +: 8] = a_rd_q[ab][{mac_k_byte_d1, 3'b000} +: 8];
        end
    endgenerate

    // 2. Ping-Pong B-Buffer: 16 banks x 256 x 32-bit = 16 KiB (8 RAMB36)
    wire        b_wr_en   = axi_out_valid && (dma_job == JOB_B);
    wire [3:0]  b_wr_bank = dma_idx[3:0];
    wire [7:0]  b_wr_addr = {dma_b_buf, axi_out_word_idx[6:0]};
    reg  [31:0] b_rd_q [0:15];
    wire [127:0] b_bytes_vec;

    genvar bb;
    generate
        for (bb = 0; bb < 16; bb = bb + 1) begin : gen_b_bank
            (* ram_style = "block" *) reg [31:0] b_mem [0:255];
            always @(posedge clk) begin
                if (b_wr_en && (b_wr_bank == bb[3:0]))
                    b_mem[b_wr_addr] <= axi_out_data;
                if (mac_issuing)
                    b_rd_q[bb] <= b_mem[mac_b_rd_addr];
            end
            assign b_bytes_vec[bb*8 +: 8] = b_rd_q[bb][{mac_k_byte_d1, 3'b000} +: 8];
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 8x16 2D MAC Array Instance
    // -------------------------------------------------------------------------
    MAC_Array_8x16 u_mac_array (
        .clk         (clk),
        .rst_n       (rst_n),
        .valid_in    (mac_vld_d1),
        .clr_in      (mac_clr_d1),
        .row_mask_in (mac_rg_mask),
        .a_offset    (cfg_a_off),
        .b_offset    (cfg_b_off),
        .a_bytes_in  (a_bytes_vec),
        .b_bytes_in  (b_bytes_vec),
        .rd_row      (arr_rd_row),
        .rd_col_grp  (arr_rd_col_grp),
        .psum_rd0    (psum_rd0),
        .psum_rd1    (psum_rd1),
        .psum_rd2    (psum_rd2),
        .psum_rd3    (psum_rd3),
        .busy        (mac_arr_busy)
    );

    // -------------------------------------------------------------------------
    // WB Streamer FSM & Stall-Safe Bias / C_acc_buf Readout
    // -------------------------------------------------------------------------
    localparam [1:0] WB_IDLE       = 2'd0,
                     WB_ROW_START  = 2'd1,
                     WB_ROW_STREAM = 2'd2;

    reg        wb_cmd_start;
    reg        wb_cmd_c_buf;
    reg [7:0]  wb_cmd_rows;
    reg [4:0]  wb_cmd_cols;
    reg [31:0] wb_cmd_addr;
    reg [15:0] wb_cmd_n_base;

    reg [1:0]  wb_state;
    reg        wb_c_buf;
    reg [7:0]  wb_rows;
    reg [4:0]  wb_cols;
    reg [6:0]  wb_row;
    reg [4:0]  wb_col;
    reg [31:0] wb_row_addr;
    reg [15:0] wb_n_base;
    reg        wb_out_vld;
    reg [1:0]  wb_out_bank;

    wire       wb_busy     = (wb_state != WB_IDLE) || wb_cmd_start;
    wire       wb_can_step = !wb_out_vld || post_in_ready;
    wire       wb_bram_re  = (wb_state == WB_ROW_STREAM) && wb_can_step && (wb_col < wb_cols);

    // 3. Bias BRAM: 2048 x 32-bit = 8 KiB (2 RAMB36)
    wire        bias_wr_en   = axi_out_valid && (dma_job == JOB_BIAS);
    wire [10:0] wb_bias_addr = wb_n_base[10:0] + {6'd0, wb_col};
    (* ram_style = "block" *) reg [31:0] bias_mem [0:2047];
    reg [31:0] bias_wb_rdata;
    always @(posedge clk) begin
        if (bias_wr_en)
            bias_mem[axi_out_word_idx[10:0]] <= axi_out_data;
        if (wb_bram_re)
            bias_wb_rdata <= bias_mem[wb_bias_addr];
    end

    // 4. Ping-Pong C_acc_buf: 2 buffers x 4 banks x 512 x 32-bit = 16 KiB (4 RAMB36)
    wire        mac_c_rd_en   = (mac_state == MAC_DRAIN) && mac_c_accum && dr_issue_active;
    wire [8:0]  mac_c_rd_addr = {mac_rg[3:0], dr_r, dr_g};
    wire        mac_c_wr_en   = (mac_state == MAC_DRAIN) &&
                                (mac_c_accum ? dr_vld_d1 : dr_issue_active);
    wire [8:0]  mac_c_wr_addr = mac_c_accum ? {mac_rg[3:0], dr_r_d1, dr_g_d1}
                                            : {mac_rg[3:0], dr_r, dr_g};

    wire [8:0]  wb_c_rd_addr  = {wb_row, wb_col[3:2]};
    wire [8:0]  dbg_c_rd_addr = {dbg_rd_row, dbg_rd_col[3:2]};

    reg [31:0]  c0_rd_q [0:3];
    reg [31:0]  c1_rd_q [0:3];

    wire [31:0] mac_c_rmw_sum0 = $signed(c0_rd_q[0]) + psum_rd0;
    wire [31:0] mac_c_rmw_sum1 = $signed(c0_rd_q[1]) + psum_rd1;
    wire [31:0] mac_c_rmw_sum2 = $signed(c0_rd_q[2]) + psum_rd2;
    wire [31:0] mac_c_rmw_sum3 = $signed(c0_rd_q[3]) + psum_rd3;

    wire [31:0] mac_c1_rmw_sum0 = $signed(c1_rd_q[0]) + psum_rd0;
    wire [31:0] mac_c1_rmw_sum1 = $signed(c1_rd_q[1]) + psum_rd1;
    wire [31:0] mac_c1_rmw_sum2 = $signed(c1_rd_q[2]) + psum_rd2;
    wire [31:0] mac_c1_rmw_sum3 = $signed(c1_rd_q[3]) + psum_rd3;

    wire [31:0] c0_wr_data [0:3];
    wire [31:0] c1_wr_data [0:3];
    assign c0_wr_data[0] = mac_c_accum ? mac_c_rmw_sum0 : psum_rd0;
    assign c0_wr_data[1] = mac_c_accum ? mac_c_rmw_sum1 : psum_rd1;
    assign c0_wr_data[2] = mac_c_accum ? mac_c_rmw_sum2 : psum_rd2;
    assign c0_wr_data[3] = mac_c_accum ? mac_c_rmw_sum3 : psum_rd3;

    assign c1_wr_data[0] = mac_c_accum ? mac_c1_rmw_sum0 : psum_rd0;
    assign c1_wr_data[1] = mac_c_accum ? mac_c1_rmw_sum1 : psum_rd1;
    assign c1_wr_data[2] = mac_c_accum ? mac_c1_rmw_sum2 : psum_rd2;
    assign c1_wr_data[3] = mac_c_accum ? mac_c1_rmw_sum3 : psum_rd3;

    wire c0_wb_sel  = wb_busy && (wb_c_buf == 1'b0);
    wire c1_wb_sel  = wb_busy && (wb_c_buf == 1'b1);
    wire c0_dbg_sel = !busy && dbg_rd_en && (last_c_buf == 1'b0);
    wire c1_dbg_sel = !busy && dbg_rd_en && (last_c_buf == 1'b1);

    wire       c0_rd_en   = c0_wb_sel ? wb_bram_re : (c0_dbg_sel ? 1'b1 : (mac_c_rd_en && (mac_c_buf == 1'b0)));
    wire [8:0] c0_rd_addr = c0_wb_sel ? wb_c_rd_addr : (c0_dbg_sel ? dbg_c_rd_addr : mac_c_rd_addr);
    wire       c1_rd_en   = c1_wb_sel ? wb_bram_re : (c1_dbg_sel ? 1'b1 : (mac_c_rd_en && (mac_c_buf == 1'b1)));
    wire [8:0] c1_rd_addr = c1_wb_sel ? wb_c_rd_addr : (c1_dbg_sel ? dbg_c_rd_addr : mac_c_rd_addr);

    genvar cb;
    generate
        for (cb = 0; cb < 4; cb = cb + 1) begin : gen_c_bank
            (* ram_style = "block" *) reg [31:0] c_mem0 [0:511];
            (* ram_style = "block" *) reg [31:0] c_mem1 [0:511];

            always @(posedge clk) begin
                if (mac_c_wr_en && (mac_c_buf == 1'b0))
                    c_mem0[mac_c_wr_addr] <= c0_wr_data[cb];
                if (c0_rd_en)
                    c0_rd_q[cb] <= c_mem0[c0_rd_addr];

                if (mac_c_wr_en && (mac_c_buf == 1'b1))
                    c_mem1[mac_c_wr_addr] <= c1_wr_data[cb];
                if (c1_rd_en)
                    c1_rd_q[cb] <= c_mem1[c1_rd_addr];
            end
        end
    endgenerate

    reg [1:0] dbg_rd_col_d1;
    reg       dbg_rd_buf_d1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_rd_col_d1 <= 2'd0;
            dbg_rd_buf_d1 <= 1'b0;
        end else if (dbg_rd_en) begin
            dbg_rd_col_d1 <= dbg_rd_col[1:0];
            dbg_rd_buf_d1 <= last_c_buf;
        end
    end

    assign dbg_rd_data = dbg_rd_buf_d1 ? c1_rd_q[dbg_rd_col_d1] : c0_rd_q[dbg_rd_col_d1];

    // WB streamer outputs to M3
    assign post_rst_n     = (wb_state == WB_ROW_STREAM);
    assign post_in_valid  = (wb_state == WB_ROW_STREAM) && wb_out_vld;
    assign post_in_acc    = wb_c_buf ? c1_rd_q[wb_out_bank] : c0_rd_q[wb_out_bank];
    assign post_in_bias   = (cfg_has_bias && cfg_addr_bias != 32'd0) ? bias_wb_rdata : 32'sd0;
    assign wb_start_valid = (wb_state == WB_ROW_START);
    assign wb_start_addr  = wb_row_addr;
    assign wb_start_bytes = {27'd0, wb_cols};

    assign busy = (sched_state != ST_IDLE);

    // -------------------------------------------------------------------------
    // Sequential Logic: DMA Loader FSM
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dma_state       <= DMA_IDLE;
            dma_job         <= JOB_BIAS;
            dma_cur_addr    <= 32'd0;
            dma_idx         <= 8'd0;
            dma_total       <= 8'd0;
            dma_xfer_bytes  <= 16'd0;
            dma_addr_stride <= 32'd0;
            dma_b_buf       <= 1'b0;
            dma_a_rg_base   <= 12'd0;
            dma_done        <= 1'b0;
            dma_error       <= 1'b0;
            axi_req_valid   <= 1'b0;
        end else begin
            dma_done      <= 1'b0;
            axi_req_valid <= 1'b0;

            case (dma_state)
                DMA_IDLE: if (dma_cmd_start) begin
                    dma_job         <= dma_cmd_job;
                    dma_cur_addr    <= dma_cmd_addr;
                    dma_idx         <= 8'd0;
                    dma_total       <= dma_cmd_count;
                    dma_xfer_bytes  <= dma_cmd_bytes;
                    dma_addr_stride <= dma_cmd_stride;
                    dma_b_buf       <= dma_cmd_b_buf;
                    dma_a_rg_base   <= 12'd0;
                    dma_error       <= 1'b0;
                    dma_state       <= DMA_ISSUE;
                end

                DMA_ISSUE: if (axi_req_ready) begin
                    axi_req_valid <= 1'b1;
                    dma_state     <= DMA_WAIT;
                end

                DMA_WAIT: if (axi_done) begin
                    if (axi_error) begin
                        dma_error <= 1'b1;
                        dma_done  <= 1'b1;
                        dma_state <= DMA_IDLE;
                    end else if (dma_idx + 8'd1 == dma_total) begin
                        dma_error <= 1'b0;
                        dma_done  <= 1'b1;
                        dma_state <= DMA_IDLE;
                    end else begin
                        dma_idx      <= dma_idx + 8'd1;
                        dma_cur_addr <= dma_cur_addr + dma_addr_stride;
                        if (dma_job == JOB_A && dma_idx[2:0] == 3'd7)
                            dma_a_rg_base <= dma_a_rg_base + row_words;
                        dma_state    <= DMA_ISSUE;
                    end
                end

                default: dma_state <= DMA_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Sequential Logic: MAC + Drain FSM
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mac_state      <= MAC_IDLE;
            mac_b_buf      <= 1'b0;
            mac_c_buf      <= 1'b0;
            mac_c_accum    <= 1'b0;
            mac_row_groups <= 5'd0;
            mac_rows       <= 8'd0;
            mac_cols       <= 5'd0;
            mac_k_len      <= 10'd0;
            mac_rg         <= 5'd0;
            mac_a_rg_base  <= 12'd0;
            mac_k          <= 10'd0;
            mac_vld_d1     <= 1'b0;
            mac_clr_d1     <= 1'b0;
            mac_k_byte_d1  <= 2'd0;
            mac_rg_mask    <= 8'd0;
            dr_r           <= 3'd0;
            dr_r_d1        <= 3'd0;
            dr_g           <= 2'd0;
            dr_g_d1        <= 2'd0;
            dr_issue_active <= 1'b0;
            dr_vld_d1      <= 1'b0;
            mac_done       <= 1'b0;
        end else begin
            mac_done   <= 1'b0;
            mac_vld_d1 <= 1'b0;
            mac_clr_d1 <= 1'b0;

            case (mac_state)
                MAC_IDLE: if (mac_cmd_start) begin
                    mac_b_buf      <= mac_cmd_b_buf;
                    mac_c_buf      <= mac_cmd_c_buf;
                    mac_c_accum    <= mac_cmd_c_accum;
                    mac_row_groups <= mac_cmd_row_groups;
                    mac_rows       <= mac_cmd_rows;
                    mac_cols       <= mac_cmd_cols;
                    mac_k_len      <= mac_cmd_k_len;
                    mac_rg         <= 5'd0;
                    mac_a_rg_base  <= mac_cmd_k_word_base;
                    mac_k          <= 10'd0;
                    mac_state      <= MAC_EXEC;
                end

                MAC_EXEC: begin
                    mac_rg_mask <= 8'hFF >> (4'd8 - mac_rg_active_rows);
                    if (mac_issuing) begin
                        mac_vld_d1    <= 1'b1;
                        mac_clr_d1    <= (mac_k == 10'd0);
                        mac_k_byte_d1 <= mac_k[1:0];
                        mac_k         <= mac_k + 10'd1;
                    end else begin
                        mac_state <= MAC_WAIT_PIPE;
                    end
                end

                MAC_WAIT_PIPE: begin
                    if (!mac_vld_d1 && !mac_arr_busy) begin
                        dr_r            <= 3'd0;
                        dr_g            <= 2'd0;
                        dr_r_d1         <= 3'd0;
                        dr_g_d1         <= 2'd0;
                        dr_issue_active <= 1'b1;
                        dr_vld_d1       <= 1'b0;
                        mac_state       <= MAC_DRAIN;
                    end
                end

                MAC_DRAIN: begin
                    dr_vld_d1 <= mac_c_accum && dr_issue_active;
                    if (dr_issue_active) begin
                        dr_r_d1 <= dr_r;
                        dr_g_d1 <= dr_g;
                        if (dr_last_pair) begin
                            dr_issue_active <= 1'b0;
                        end else if (dr_g == dr_max_g) begin
                            dr_g <= 2'd0;
                            dr_r <= dr_r + 3'd1;
                        end else begin
                            dr_g <= dr_g + 2'd1;
                        end
                    end

                    if (!dr_issue_active && (!mac_c_accum || !dr_vld_d1)) begin
                        if (mac_rg + 5'd1 == mac_row_groups) begin
                            mac_done  <= 1'b1;
                            mac_state <= MAC_IDLE;
                        end else begin
                            mac_rg        <= mac_rg + 5'd1;
                            mac_a_rg_base <= mac_a_rg_base + row_words;
                            mac_k         <= 10'd0;
                            mac_state     <= MAC_EXEC;
                        end
                    end
                end

                default: mac_state <= MAC_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Sequential Logic: WB Streamer FSM
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wb_state      <= WB_IDLE;
            wb_c_buf      <= 1'b0;
            wb_rows       <= 8'd0;
            wb_cols       <= 5'd0;
            wb_row        <= 7'd0;
            wb_col        <= 5'd0;
            wb_row_addr   <= 32'd0;
            wb_n_base     <= 16'd0;
            wb_out_vld    <= 1'b0;
            wb_out_bank   <= 2'd0;
            wb_err_sticky <= 1'b0;
        end else begin
            if (start)
                wb_err_sticky <= 1'b0;

            case (wb_state)
                WB_IDLE: if (wb_cmd_start) begin
                    wb_c_buf    <= wb_cmd_c_buf;
                    wb_rows     <= wb_cmd_rows;
                    wb_cols     <= wb_cmd_cols;
                    wb_row      <= 7'd0;
                    wb_col      <= 5'd0;
                    wb_row_addr <= wb_cmd_addr;
                    wb_n_base   <= wb_cmd_n_base;
                    wb_out_vld  <= 1'b0;
                    wb_out_bank <= 2'd0;
                    wb_state    <= WB_ROW_START;
                end

                WB_ROW_START: if (wb_start_ready) begin
                    wb_col      <= 5'd0;
                    wb_out_vld  <= 1'b0;
                    wb_out_bank <= 2'd0;
                    wb_state    <= WB_ROW_STREAM;
                end

                WB_ROW_STREAM: begin
                    if (wb_can_step) begin
                        if (wb_col < wb_cols) begin
                            wb_out_vld  <= 1'b1;
                            wb_out_bank <= wb_col[1:0];
                            wb_col      <= wb_col + 5'd1;
                        end else begin
                            wb_out_vld <= 1'b0;
                        end
                    end

                    if (wb_done) begin
                        if (wb_error) begin
                            wb_err_sticky <= 1'b1;
                            wb_state      <= WB_IDLE;
                        end else if ({1'b0, wb_row} + 8'd1 == wb_rows) begin
                            wb_state <= WB_IDLE;
                        end else begin
                            wb_row      <= wb_row + 7'd1;
                            wb_row_addr <= wb_row_addr + eff_stride_C;
                            wb_state    <= WB_ROW_START;
                        end
                    end
                end

                default: wb_state <= WB_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Sequential Logic: Master Tile Scheduler & Performance Counters
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sched_state         <= ST_IDLE;
            done                <= 1'b0;
            error               <= 1'b0;
            m_base              <= 16'd0;
            m_block_rows        <= 8'd0;
            num_row_groups      <= 5'd0;
            n_base              <= 16'd0;
            k_base              <= 16'd0;
            a_mblock_addr       <= 32'd0;
            c_mblock_addr       <= 32'd0;
            b_ntile_addr        <= 32'd0;
            b_kslice_addr       <= 32'd0;
            cur_b_buf           <= 1'b0;
            cur_c_buf           <= 1'b0;
            last_c_buf          <= 1'b0;
            step_mac_done       <= 1'b0;
            step_dma_done       <= 1'b0;
            dma_err_sticky      <= 1'b0;

            dma_cmd_start       <= 1'b0;
            dma_cmd_job         <= JOB_BIAS;
            dma_cmd_addr        <= 32'd0;
            dma_cmd_count       <= 8'd0;
            dma_cmd_bytes       <= 16'd0;
            dma_cmd_stride      <= 32'd0;
            dma_cmd_b_buf       <= 1'b0;

            mac_cmd_start       <= 1'b0;
            mac_cmd_b_buf       <= 1'b0;
            mac_cmd_c_buf       <= 1'b0;
            mac_cmd_c_accum     <= 1'b0;
            mac_cmd_row_groups  <= 5'd0;
            mac_cmd_rows        <= 8'd0;
            mac_cmd_cols        <= 5'd0;
            mac_cmd_k_len       <= 10'd0;
            mac_cmd_k_word_base <= 12'd0;

            wb_cmd_start        <= 1'b0;
            wb_cmd_c_buf        <= 1'b0;
            wb_cmd_rows         <= 8'd0;
            wb_cmd_cols         <= 5'd0;
            wb_cmd_addr         <= 32'd0;
            wb_cmd_n_base       <= 16'd0;

            stat_dma_cycles     <= 32'd0;
            stat_mac_cycles     <= 32'd0;
            stat_wb_cycles      <= 32'd0;
            stat_overlap_cycles <= 32'd0;
            stat_total_cycles   <= 32'd0;
        end else begin
            done          <= 1'b0;
            dma_cmd_start <= 1'b0;
            mac_cmd_start <= 1'b0;
            wb_cmd_start  <= 1'b0;

            if (busy) begin
                stat_total_cycles <= stat_total_cycles + 32'd1;
                if (dma_busy) stat_dma_cycles <= stat_dma_cycles + 32'd1;
                if (mac_busy) stat_mac_cycles <= stat_mac_cycles + 32'd1;
                if (wb_busy)  stat_wb_cycles  <= stat_wb_cycles + 32'd1;
                if (dma_busy && mac_busy)
                    stat_overlap_cycles <= stat_overlap_cycles + 32'd1;
            end

            case (sched_state)
                ST_IDLE: if (start) begin
                    stat_dma_cycles     <= 32'd0;
                    stat_mac_cycles     <= 32'd0;
                    stat_wb_cycles      <= 32'd0;
                    stat_overlap_cycles <= 32'd0;
                    stat_total_cycles   <= 32'd0;
                    error               <= 1'b0;
                    dma_err_sticky      <= 1'b0;
                    m_base              <= 16'd0;
                    n_base              <= 16'd0;
                    k_base              <= 16'd0;
                    a_mblock_addr       <= cfg_addr_A;
                    c_mblock_addr       <= cfg_addr_C;
                    b_ntile_addr        <= cfg_addr_B;
                    b_kslice_addr       <= cfg_addr_B;
                    cur_b_buf           <= 1'b0;
                    cur_c_buf           <= 1'b0;

                    if (cfg_M == 16'd0 || cfg_N == 16'd0 || cfg_K == 16'd0 ||
                        cfg_K > 16'd8192 || (cfg_has_bias && cfg_N > 16'd2048)) begin
                        error <= 1'b1;
                        done  <= 1'b1;
                    end else begin
                        m_block_rows   <= init_m_rows;
                        num_row_groups <= init_row_grps;
                        if (mode != 2'd1 && cfg_has_bias && cfg_addr_bias != 32'd0)
                            sched_state <= ST_LOAD_BIAS;
                        else if (mode != 2'd1 && skip_load_a)
                            sched_state <= ST_PRIME_B;
                        else
                            sched_state <= ST_LOAD_A;
                    end
                end

                ST_LOAD_BIAS: begin
                    dma_cmd_start  <= 1'b1;
                    dma_cmd_job    <= JOB_BIAS;
                    dma_cmd_addr   <= cfg_addr_bias;
                    dma_cmd_count  <= 8'd1;
                    dma_cmd_bytes  <= {cfg_N[13:0], 2'b00};
                    dma_cmd_stride <= 32'd0;
                    sched_state    <= ST_WAIT_BIAS;
                end

                ST_WAIT_BIAS: if (dma_done) begin
                    if (dma_error) begin
                        error       <= 1'b1;
                        done        <= 1'b1;
                        sched_state <= ST_IDLE;
                    end else if (skip_load_a) begin
                        sched_state <= ST_PRIME_B;
                    end else begin
                        sched_state <= ST_LOAD_A;
                    end
                end

                ST_LOAD_A: begin
                    m_block_rows   <= next_m_rows;
                    num_row_groups <= next_row_grps;
                    dma_cmd_start  <= 1'b1;
                    dma_cmd_job    <= JOB_A;
                    dma_cmd_addr   <= a_mblock_addr;
                    dma_cmd_count  <= next_m_rows;
                    dma_cmd_bytes  <= cfg_K;
                    dma_cmd_stride <= eff_stride_A;
                    sched_state    <= ST_WAIT_A;
                end

                ST_WAIT_A: if (dma_done) begin
                    if (dma_error) begin
                        error       <= 1'b1;
                        done        <= 1'b1;
                        sched_state <= ST_IDLE;
                    end else if (mode == 2'd1) begin
                        error       <= 1'b0;
                        done        <= 1'b1;
                        sched_state <= ST_IDLE;
                    end else begin
                        sched_state <= ST_PRIME_B;
                    end
                end

                ST_PRIME_B: begin
                    n_base         <= 16'd0;
                    k_base         <= 16'd0;
                    b_ntile_addr   <= cfg_addr_B;
                    b_kslice_addr  <= cfg_addr_B;
                    cur_b_buf      <= 1'b0;
                    dma_cmd_start  <= 1'b1;
                    dma_cmd_job    <= JOB_B;
                    dma_cmd_addr   <= cfg_addr_B;
                    dma_cmd_count  <= (cfg_N >= 16'd16) ? 8'd16 : cfg_N[7:0];
                    dma_cmd_bytes  <= (cfg_K >= 16'd512) ? 16'd512 : cfg_K;
                    dma_cmd_stride <= {16'd0, cfg_K};
                    dma_cmd_b_buf  <= 1'b0;
                    sched_state    <= ST_WAIT_PRIME_B;
                end

                ST_WAIT_PRIME_B: if (dma_done) begin
                    if (dma_error) begin
                        sched_state <= ST_FINISH_ERR;
                    end else begin
                        sched_state <= ST_LAUNCH_STEP;
                    end
                end

                ST_LAUNCH_STEP: begin
                    mac_cmd_start       <= 1'b1;
                    mac_cmd_b_buf       <= cur_b_buf;
                    mac_cmd_c_buf       <= cur_c_buf;
                    mac_cmd_c_accum     <= (k_base != 16'd0) || !cfg_k_accum_init;
                    mac_cmd_row_groups  <= num_row_groups;
                    mac_cmd_rows        <= m_block_rows;
                    mac_cmd_cols        <= cur_active_cols;
                    mac_cmd_k_len       <= cur_k_len;
                    mac_cmd_k_word_base <= {1'b0, k_base[12:2]};

                    step_mac_done       <= 1'b0;
                    step_dma_done       <= !has_next_step;
                    dma_err_sticky      <= 1'b0;

                    if (has_next_step) begin
                        dma_cmd_start  <= 1'b1;
                        dma_cmd_job    <= JOB_B;
                        dma_cmd_addr   <= nxt_b_addr;
                        dma_cmd_count  <= {3'd0, nxt_cols};
                        dma_cmd_bytes  <= {6'd0, nxt_k_len};
                        dma_cmd_stride <= {16'd0, cfg_K};
                        dma_cmd_b_buf  <= ~cur_b_buf;
                    end

                    sched_state <= ST_WAIT_STEP;
                end

                ST_WAIT_STEP: begin
                    if (mac_done)
                        step_mac_done <= 1'b1;
                    if (dma_done) begin
                        step_dma_done <= 1'b1;
                        if (dma_error)
                            dma_err_sticky <= 1'b1;
                    end

                    if ((step_mac_done || mac_done) && (step_dma_done || dma_done)) begin
                        if (dma_err_sticky || (dma_done && dma_error)) begin
                            sched_state <= ST_FINISH_ERR;
                        end else if (is_last_k && cfg_wb_en && cfg_k_accum_last) begin
                            last_c_buf  <= cur_c_buf;
                            sched_state <= ST_LAUNCH_WB;
                        end else begin
                            if (is_last_k)
                                last_c_buf <= cur_c_buf;
                            cur_b_buf     <= ~cur_b_buf;
                            n_base        <= nxt_n_base;
                            k_base        <= nxt_k_base;
                            b_ntile_addr  <= is_last_k ? (b_ntile_addr + b_ntile_stride) : b_ntile_addr;
                            b_kslice_addr <= nxt_b_addr;
                            if (has_next_step)
                                sched_state <= ST_LAUNCH_STEP;
                            else
                                sched_state <= ST_WAIT_MBLOCK_WB;
                        end
                    end
                end

                ST_LAUNCH_WB: if (!wb_busy) begin
                    if (wb_err_sticky) begin
                        sched_state <= ST_FINISH_ERR;
                    end else begin
                        wb_cmd_start  <= 1'b1;
                        wb_cmd_c_buf  <= cur_c_buf;
                        wb_cmd_rows   <= m_block_rows;
                        wb_cmd_cols   <= cur_active_cols;
                        wb_cmd_addr   <= c_mblock_addr + {16'd0, n_base};
                        wb_cmd_n_base <= n_base;

                        cur_c_buf     <= ~cur_c_buf;
                        cur_b_buf     <= ~cur_b_buf;
                        n_base        <= nxt_n_base;
                        k_base        <= nxt_k_base;
                        b_ntile_addr  <= b_ntile_addr + b_ntile_stride;
                        b_kslice_addr <= nxt_b_addr;
                        if (has_next_step)
                            sched_state <= ST_LAUNCH_STEP;
                        else
                            sched_state <= ST_WAIT_MBLOCK_WB;
                    end
                end

                ST_WAIT_MBLOCK_WB: if (!wb_busy) begin
                    if (wb_err_sticky) begin
                        error       <= 1'b1;
                        done        <= 1'b1;
                        sched_state <= ST_IDLE;
                    end else if (m_base + {8'd0, m_block_rows} >= cfg_M) begin
                        error       <= 1'b0;
                        done        <= 1'b1;
                        sched_state <= ST_IDLE;
                    end else begin
                        m_base        <= m_base + {8'd0, m_block_rows};
                        a_mblock_addr <= a_mblock_addr + a_mblock_stride;
                        c_mblock_addr <= c_mblock_addr + c_mblock_stride;
                        sched_state   <= ST_LOAD_A;
                    end
                end

                ST_FINISH_ERR: if (!wb_busy) begin
                    error       <= 1'b1;
                    done        <= 1'b1;
                    sched_state <= ST_IDLE;
                end

                default: sched_state <= ST_IDLE;
            endcase
        end
    end
endmodule
