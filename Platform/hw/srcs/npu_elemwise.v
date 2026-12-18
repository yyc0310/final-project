`timescale 1ns / 1ps

// 4-Lane Pipelined INT8 Elementwise SIMD Engine (CUSTOM-0 funct3 = 1)
//
// Commands (funct7 = 1..9; funct7 = 0 or >= 10 returns 1):
//   1: ELEM_CFG_OUT    rs1 = out_mult (>=0), rs2 = {act_max, act_min, out_off, out_shift}
//   2: ELEM_CFG_MODE   rs1 = {25'd0, left_shift[4:0], op_mode[1:0]},
//                      rs2 = {14'd0, in2_off[8:0], in1_off[8:0]}
//                      op_mode: 0=MUL, 1=ADD, 2=SUB, 3=SQDIFF
//   3: ELEM_BUILD_LUT1 rs1 = in1_mult (>=0), rs2 = {24'd0, in1_shift[7:0]} (-31..0)
//   4: ELEM_BUILD_LUT2 rs1 = in2_mult (>=0), rs2 = {24'd0, in2_shift[7:0]} (-31..0)
//   5: ELEM_EXEC_SYNC  rs1 = packed 4x int8 in1, rs2 = packed 4x int8 in2 -> packed 4x int8 out
//   6: ELEM_PIPE_PRIME launch (rs1, rs2), return 0 immediately (1 NPU cycle)
//   7: ELEM_PIPE_STEP  return previous result (wait if in-flight) and launch (rs1, rs2)
//   8: ELEM_PIPE_DRAIN return previous result (wait if in-flight) and clear pipe_busy
//   9: ELEM_QUERY_LUT  rs1 = lut_sel (0/1), rs2 = idx (0..255) -> signed 32-bit LUT entry
module npu_elemwise (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        cmd_start,
    input  wire [31:0] cmd_funct7,
    input  wire [31:0] cmd_rs1,
    input  wire [31:0] cmd_rs2,
    output reg         cmd_done,
    output reg  [31:0] cmd_out
);
    localparam [2:0] ST_IDLE       = 3'd0,
                     ST_BUILD_LUT  = 3'd1,
                     ST_WAIT_SYNC  = 3'd2,
                     ST_WAIT_STEP  = 3'd3,
                     ST_WAIT_DRAIN = 3'd4,
                     ST_WAIT_FLUSH = 3'd5,
                     ST_QUERY_LUT  = 3'd6;

    localparam [1:0] OP_MUL    = 2'd0,
                     OP_ADD    = 2'd1,
                     OP_SUB    = 2'd2,
                     OP_SQDIFF = 2'd3;

    // Control registers (synchronous reset only)
    reg [2:0] state;
    reg       pipe_busy;
    reg       pipe_result_valid;
    reg       ex_s1_vld;
    reg       ex_add_vld;
    reg       ex_sq_vld;
    reg       ex_s2_vld;
    reg       ex_s3_vld;
    reg       ex_s3a_vld;
    reg       ex_s4_vld;
    reg       b_issue;
    reg       b_vld_s2;
    reg       b_vld_s3a;
    reg       b_vld_s3;
    reg       b_vld_s4;

    // Configuration & build datapath registers (no reset to avoid /CLR fanout)
    reg [1:0]         cfg_op_mode;
    reg [4:0]         cfg_left_shift;
    reg signed [8:0]  cfg_in1_off;
    reg signed [8:0]  cfg_in2_off;
    reg signed [31:0] cfg_out_mult;
    reg [4:0]         cfg_out_lshift;
    reg [4:0]         cfg_out_rshift;
    reg [31:0]        cfg_out_mask;
    reg signed [7:0]  cfg_out_off;
    reg signed [7:0]  cfg_act_min;
    reg signed [7:0]  cfg_act_max;

    reg               build_target; // 0 = LUT1, 1 = LUT2
    reg signed [31:0] build_mult;
    reg [4:0]         build_rshift;
    reg [31:0]        build_mask;
    reg signed [8:0]  build_off;
    reg [7:0]         b_idx;
    reg [7:0]         b_idx_s2;
    reg [7:0]         b_idx_s3a;
    reg [7:0]         b_idx_s3;
    reg [7:0]         b_idx_s4;

    reg               query_target;
    reg [31:0]        pending_funct7;
    reg [31:0]        pending_a;
    reg [31:0]        pending_b;
    reg [31:0]        pipe_result_reg;

    // Parameter validation helpers
    wire signed [7:0]  in_out_shift = cmd_rs2[7:0];
    wire signed [7:0]  in_act_min   = cmd_rs2[23:16];
    wire signed [7:0]  in_act_max   = cmd_rs2[31:24];
    wire               cfg_out_ok   = !cmd_rs1[31] &&
                                      (in_out_shift >= -8'sd31) &&
                                      (in_out_shift <= 8'sd30) &&
                                      (in_act_min <= in_act_max);
    wire [4:0]         out_lshift_w = cmd_rs2[7] ? 5'd0 : cmd_rs2[4:0];
    wire [4:0]         out_rshift_w = cmd_rs2[7] ? (~cmd_rs2[4:0] + 5'd1) : 5'd0;
    wire [31:0]        out_mask_w   = (32'd1 << out_rshift_w) - 32'd1;

    wire signed [9:0]  in_off1_s10  = $signed({cmd_rs2[8], cmd_rs2[8:0]});
    wire signed [9:0]  in_off2_s10  = $signed({cmd_rs2[17], cmd_rs2[17:9]});
    wire               cfg_mode_ok  = (cmd_rs1[31:7] == 25'd0) &&
                                      (cmd_rs1[6:2] <= 5'd20) &&
                                      (cmd_rs2[31:18] == 14'd0) &&
                                      (in_off1_s10 >= -10'sd128) && (in_off1_s10 <= 10'sd128) &&
                                      (in_off2_s10 >= -10'sd128) && (in_off2_s10 <= 10'sd128);

    wire signed [7:0]  in_lut_shift = cmd_rs2[7:0];
    wire               build_lut_ok = !cmd_rs1[31] &&
                                      (cmd_rs2[31:8] == 24'd0) &&
                                      (in_lut_shift >= -8'sd31) &&
                                      (in_lut_shift <= 8'sd0);
    wire [4:0]         bld_rshift_w = cmd_rs2[7] ? (~cmd_rs2[4:0] + 5'd1) : 5'd0;
    wire [31:0]        bld_mask_w   = (32'd1 << bld_rshift_w) - 32'd1;

    wire               query_lut_ok = (cmd_rs1 <= 32'd1) && (cmd_rs2 <= 32'd255);

    // 4-lane execution datapath storage
    reg signed [19:0] s1_mul        [0:3];
    reg signed [31:0] lut1_rd       [0:3];
    reg signed [31:0] lut2_rd       [0:3];
    reg signed [31:0] s1b_addsub    [0:3];
    reg signed [31:0] s2_req_in     [0:3];
    (* use_dsp = "yes" *) reg signed [33:0] s3a_ll [0:3];
    (* use_dsp = "yes" *) reg signed [32:0] s3a_hl [0:3];
    (* use_dsp = "yes" *) reg signed [32:0] s3a_lh [0:3];
    (* use_dsp = "yes" *) reg signed [31:0] s3a_hh [0:3];
    reg signed [63:0] s3_prod       [0:3];
    reg signed [31:0] s4_shifted_hm [0:3];
    reg               s4_round_up   [0:3];
    wire [31:0]       pipe_out_word;

    // Shared Stage 3/4/5 build signals (from Lane 0)
    wire signed [31:0] b_sum32 =
        $signed({{24{b_idx[7]}}, b_idx}) + $signed({{23{build_off[8]}}, build_off});
    wire signed [31:0] b_lut_val =
        s4_shifted_hm[0] + (s4_round_up[0] ? 32'sd1 : 32'sd0);
    wire lut1_we = (state == ST_BUILD_LUT) && b_vld_s4 && !build_target;
    wire lut2_we = (state == ST_BUILD_LUT) && b_vld_s4 && build_target;

    // Launch selection: live command vs pending (ST_WAIT_STEP / ST_WAIT_FLUSH)
    wire launch_from_idle = (state == ST_IDLE) && cmd_start &&
                            (!pipe_busy || ex_s4_vld) &&
                            ((cmd_funct7 == 32'd5) ||
                             (cmd_funct7 == 32'd6) ||
                             ((cmd_funct7 == 32'd7) && (pipe_result_valid || ex_s4_vld)));
    wire launch_from_step  = (state == ST_WAIT_STEP) && ex_s4_vld;
    wire launch_from_flush = (state == ST_WAIT_FLUSH) && ex_s4_vld &&
                             ((pending_funct7 == 32'd5) || (pending_funct7 == 32'd6));
    wire launch_en         = launch_from_idle || launch_from_step || launch_from_flush;
    wire [31:0] launch_a   = (launch_from_step || launch_from_flush) ? pending_a : cmd_rs1;
    wire [31:0] launch_b   = (launch_from_step || launch_from_flush) ? pending_b : cmd_rs2;

    wire query_from_idle   = (state == ST_IDLE) && cmd_start &&
                             (!pipe_busy || ex_s4_vld) &&
                             (cmd_funct7 == 32'd9) && query_lut_ok;
    wire query_from_flush  = (state == ST_WAIT_FLUSH) && ex_s4_vld &&
                             (pending_funct7 == 32'd9) &&
                             (pending_a <= 32'd1) && (pending_b <= 32'd255);
    wire query_launch      = query_from_idle || query_from_flush;
    wire [7:0] query_addr  = query_from_flush ? pending_b[7:0] : cmd_rs2[7:0];

    // Lane 0 builds LUT; all 4 lanes compute concurrently
    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : lane
            // Simple Dual-Port BRAM (1 write port, 1 registered read port, no reset)
            (* ram_style = "block" *) reg signed [31:0] lut1_mem [0:255];
            (* ram_style = "block" *) reg signed [31:0] lut2_mem [0:255];

            wire [7:0] lane_a_byte = launch_a[8*k +: 8];
            wire [7:0] lane_b_byte = launch_b[8*k +: 8];
            wire [7:0] raddr1 = (k == 0 && query_launch) ? query_addr : lane_a_byte;
            wire [7:0] raddr2 = (k == 0 && query_launch) ? query_addr : lane_b_byte;
            wire       re1    = launch_en || (k == 0 && query_launch);
            wire       re2    = launch_en || (k == 0 && query_launch);

            always @(posedge clk) begin
                if (lut1_we)
                    lut1_mem[b_idx_s4] <= b_lut_val;
                if (re1)
                    lut1_rd[k] <= lut1_mem[raddr1];
            end

            always @(posedge clk) begin
                if (lut2_we)
                    lut2_mem[b_idx_s4] <= b_lut_val;
                if (re2)
                    lut2_rd[k] <= lut2_mem[raddr2];
            end

            // Stage 1: MUL offset addition & 10x10 product
            wire signed [9:0] mul_a10 =
                $signed({{2{lane_a_byte[7]}}, lane_a_byte}) + $signed({cfg_in1_off[8], cfg_in1_off});
            wire signed [9:0] mul_b10 =
                $signed({{2{lane_b_byte[7]}}, lane_b_byte}) + $signed({cfg_in2_off[8], cfg_in2_off});

            always @(posedge clk) begin
                if (launch_en && (cfg_op_mode == OP_MUL))
                    s1_mul[k] <= mul_a10 * mul_b10;
            end

            // Stage 1b (ADD/SUB/SQDIFF): unified registered 32-bit add/sub directly after BRAM read
            wire is_sub_or_sq = (cfg_op_mode == OP_SUB) || (cfg_op_mode == OP_SQDIFF);
            always @(posedge clk) begin
                if (ex_s1_vld && (cfg_op_mode != OP_MUL))
                    s1b_addsub[k] <= is_sub_or_sq ? (lut1_rd[k] - lut2_rd[k])
                                                  : (lut1_rd[k] + lut2_rd[k]);
            end

            // Stage 1c (SQDIFF only): registered 18x18 signed square (DSP48E1 PREG=1;
            // prevents Vivado from absorbing Stage 2 mux into DSP C-port dynamic OPMODE)
            // Explicit signed wire avoids unsigned part-select semantics on s1b_addsub[k][17:0].
            wire signed [17:0] sq_diff_s1b = s1b_addsub[k][17:0];
            wire signed [35:0] sq_prod_36  = sq_diff_s1b * sq_diff_s1b;
            (* use_dsp = "yes" *) reg signed [31:0] s1c_sq_prod;
            always @(posedge clk) begin
                if (ex_add_vld && (cfg_op_mode == OP_SQDIFF))
                    s1c_sq_prod <= sq_prod_36[31:0];
            end

            // Stage 2: Combine registered operands + output left-shift (all inputs from FF or DSP PREG)
            wire signed [31:0] mul_ext32   = $signed({{12{s1_mul[k][19]}}, s1_mul[k]});
            wire               use_bld_s1  = (k == 0) && (state == ST_BUILD_LUT) && b_issue;
            wire               s2_load_en  = use_bld_s1 ||
                                             (ex_s1_vld && (cfg_op_mode == OP_MUL)) ||
                                             (ex_add_vld && (cfg_op_mode != OP_SQDIFF)) ||
                                             ex_sq_vld;
            wire signed [31:0] pre_shift_w = use_bld_s1              ? b_sum32 :
                                             ex_sq_vld               ? s1c_sq_prod :
                                             (cfg_op_mode == OP_MUL) ? mul_ext32 :
                                                                       s1b_addsub[k];
            wire [4:0]         shift_amt_w = use_bld_s1 ? cfg_left_shift : cfg_out_lshift;

            always @(posedge clk) begin
                if (s2_load_en)
                    s2_req_in[k] <= pre_shift_w <<< shift_amt_w;
            end

            // Stage 3a: 4 parallel 17x17 DSP48E1 partial products (lane_mult_s2 >= 0)
            wire               use_build_s2 = (k == 0) && b_vld_s2;
            wire signed [31:0] lane_mult_s2 = use_build_s2 ? build_mult : cfg_out_mult;
            wire signed [16:0] a_lo_s2 = $signed({1'b0, s2_req_in[k][15:0]});
            wire signed [15:0] a_hi_s2 = $signed(s2_req_in[k][31:16]);
            wire signed [16:0] b_lo_s2 = $signed({1'b0, lane_mult_s2[15:0]});
            wire signed [15:0] b_hi_s2 = $signed({1'b0, lane_mult_s2[30:16]});
            always @(posedge clk) begin
                if (ex_s2_vld || use_build_s2) begin
                    s3a_ll[k] <= a_lo_s2 * b_lo_s2;
                    s3a_hl[k] <= a_hi_s2 * b_lo_s2;
                    s3a_lh[k] <= a_lo_s2 * b_hi_s2;
                    s3a_hh[k] <= a_hi_s2 * b_hi_s2;
                end
            end

            // Stage 3b: Combine partial products into signed 64-bit product
            wire               use_build_s3a = (k == 0) && b_vld_s3a;
            wire signed [63:0] term_ll_s3a = $signed({{30{1'b0}}, s3a_ll[k]});
            wire signed [63:0] term_hl_s3a = $signed({{15{s3a_hl[k][32]}}, s3a_hl[k], 16'd0});
            wire signed [63:0] term_lh_s3a = $signed({{15{s3a_lh[k][32]}}, s3a_lh[k], 16'd0});
            wire signed [63:0] term_hh_s3a = $signed({s3a_hh[k], 32'd0});
            always @(posedge clk) begin
                if (ex_s3a_vld || use_build_s3a)
                    s3_prod[k] <= (term_ll_s3a + term_hh_s3a) + (term_hl_s3a + term_lh_s3a);
            end

            // Stage 4: Nudge, extract high 32 bits, arithmetic right-shift & POT rounding
            wire               use_build_s3   = (k == 0) && b_vld_s3;
            wire [4:0]         lane_rshift_s3 = use_build_s3 ? build_rshift : cfg_out_rshift;
            wire [31:0]        lane_mask_s3   = use_build_s3 ? build_mask   : cfg_out_mask;
            wire signed [63:0] nudged_s3      = s3_prod[k] + 64'sd1073741824;
            wire signed [31:0] hm_s3          = nudged_s3[62:31];
            wire [31:0]        rem_s3         = $unsigned(hm_s3) & lane_mask_s3;
            wire [31:0]        thr_s3         = (lane_mask_s3 >> 1) + {31'd0, hm_s3[31]};

            always @(posedge clk) begin
                if (ex_s3_vld || use_build_s3) begin
                    s4_shifted_hm[k] <= hm_s3 >>> lane_rshift_s3;
                    s4_round_up[k]   <= (rem_s3 > thr_s3);
                end
            end

            // Stage 5 (combinational from Stage 4 registers): round, add offset, clamp INT8
            wire signed [32:0] rounded_s4 =
                $signed({s4_shifted_hm[k][31], s4_shifted_hm[k]}) +
                (s4_round_up[k] ? 33'sd1 : 33'sd0);
            wire signed [32:0] adjusted_s4 =
                rounded_s4 + $signed({{25{cfg_out_off[7]}}, cfg_out_off});
            wire signed [32:0] min_ext_s4 = {{25{cfg_act_min[7]}}, cfg_act_min};
            wire signed [32:0] max_ext_s4 = {{25{cfg_act_max[7]}}, cfg_act_max};
            wire [7:0] clamped_s4 =
                (adjusted_s4 < min_ext_s4) ? cfg_act_min :
                (adjusted_s4 > max_ext_s4) ? cfg_act_max :
                                             adjusted_s4[7:0];

            assign pipe_out_word[8*k +: 8] = clamped_s4;
        end
    endgenerate

    // Helper task-like inline execution for configuration & LUT build commands
    always @(posedge clk) begin
        if (!rst_n) begin
            state             <= ST_IDLE;
            cmd_done          <= 1'b0;
            cmd_out           <= 32'd0;
            pipe_busy         <= 1'b0;
            pipe_result_valid <= 1'b0;
            ex_s1_vld         <= 1'b0;
            ex_add_vld        <= 1'b0;
            ex_sq_vld         <= 1'b0;
            ex_s2_vld         <= 1'b0;
            ex_s3a_vld        <= 1'b0;
            ex_s3_vld         <= 1'b0;
            ex_s4_vld         <= 1'b0;
            b_issue           <= 1'b0;
            b_vld_s2          <= 1'b0;
            b_vld_s3a         <= 1'b0;
            b_vld_s3          <= 1'b0;
            b_vld_s4          <= 1'b0;
        end else begin
            cmd_done  <= 1'b0;

            // Default execution pipeline advance
            // OP_MUL:        s1 -> s2 -> s3a -> s3 -> s4              (5 cycles)
            // OP_ADD/OP_SUB: s1 -> add -> s2 -> s3a -> s3 -> s4       (6 cycles)
            // OP_SQDIFF:     s1 -> add -> sq -> s2 -> s3a -> s3 -> s4 (7 cycles)
            ex_s1_vld  <= launch_en;
            ex_add_vld <= ex_s1_vld && (cfg_op_mode != OP_MUL);
            ex_sq_vld  <= ex_add_vld && (cfg_op_mode == OP_SQDIFF);
            ex_s2_vld  <= (ex_s1_vld && (cfg_op_mode == OP_MUL)) ||
                          (ex_add_vld && (cfg_op_mode != OP_SQDIFF)) ||
                          ex_sq_vld;
            ex_s3a_vld <= ex_s2_vld;
            ex_s3_vld  <= ex_s3a_vld;
            ex_s4_vld  <= ex_s3_vld;

            // Default LUT build pipeline advance
            b_vld_s2  <= 1'b0;
            b_vld_s3a <= b_vld_s2;
            b_vld_s3  <= b_vld_s3a;
            b_vld_s4  <= b_vld_s3;
            b_idx_s3a <= b_idx_s2;
            b_idx_s3  <= b_idx_s3a;
            b_idx_s4  <= b_idx_s3;

            case (state)
                ST_IDLE: begin
                    // Background completion of primed pipeline if not consumed by this cycle's cmd_start
                    if (ex_s4_vld && !(cmd_start && ((cmd_funct7 >= 32'd1 && cmd_funct7 <= 32'd9)))) begin
                        pipe_result_reg   <= pipe_out_word;
                        pipe_result_valid <= 1'b1;
                        pipe_busy         <= 1'b0;
                    end

                    if (cmd_start) begin
                        // If a pipeline op is still in-flight (not finishing on this cycle),
                        // drain it cleanly before servicing non-STEP/DRAIN commands.
                        if (pipe_busy && !ex_s4_vld &&
                            (cmd_funct7 != 32'd7) && (cmd_funct7 != 32'd8)) begin
                            if (cmd_funct7 >= 32'd1 && cmd_funct7 <= 32'd9) begin
                                pending_funct7 <= cmd_funct7;
                                pending_a      <= cmd_rs1;
                                pending_b      <= cmd_rs2;
                                state          <= ST_WAIT_FLUSH;
                            end else begin
                                cmd_out  <= 32'd1;
                                cmd_done <= 1'b1;
                            end
                        end else begin
                            case (cmd_funct7)
                                32'd1: begin // ELEM_CFG_OUT
                                    pipe_busy         <= 1'b0;
                                    pipe_result_valid <= 1'b0;
                                    if (cfg_out_ok) begin
                                        cfg_out_mult   <= cmd_rs1;
                                        cfg_out_lshift <= out_lshift_w;
                                        cfg_out_rshift <= out_rshift_w;
                                        cfg_out_mask   <= out_mask_w;
                                        cfg_out_off    <= cmd_rs2[15:8];
                                        cfg_act_min    <= in_act_min;
                                        cfg_act_max    <= in_act_max;
                                        cmd_out        <= 32'd0;
                                    end else begin
                                        cmd_out        <= 32'd1;
                                    end
                                    cmd_done <= 1'b1;
                                end

                                32'd2: begin // ELEM_CFG_MODE
                                    pipe_busy         <= 1'b0;
                                    pipe_result_valid <= 1'b0;
                                    if (cfg_mode_ok) begin
                                        cfg_op_mode    <= cmd_rs1[1:0];
                                        cfg_left_shift <= cmd_rs1[6:2];
                                        cfg_in1_off    <= cmd_rs2[8:0];
                                        cfg_in2_off    <= cmd_rs2[17:9];
                                        cmd_out        <= 32'd0;
                                    end else begin
                                        cmd_out        <= 32'd1;
                                    end
                                    cmd_done <= 1'b1;
                                end

                                32'd3, 32'd4: begin // ELEM_BUILD_LUT1 / LUT2
                                    pipe_busy         <= 1'b0;
                                    pipe_result_valid <= 1'b0;
                                    if (build_lut_ok) begin
                                        build_target <= (cmd_funct7 == 32'd4);
                                        build_mult   <= cmd_rs1;
                                        build_rshift <= bld_rshift_w;
                                        build_mask   <= bld_mask_w;
                                        build_off    <= (cmd_funct7 == 32'd4) ? cfg_in2_off : cfg_in1_off;
                                        b_idx        <= 8'd0;
                                        b_issue      <= 1'b1;
                                        state        <= ST_BUILD_LUT;
                                    end else begin
                                        cmd_out  <= 32'd1;
                                        cmd_done <= 1'b1;
                                    end
                                end

                                32'd5: begin // ELEM_EXEC_SYNC
                                    pipe_busy         <= 1'b0;
                                    pipe_result_valid <= 1'b0;
                                    state             <= ST_WAIT_SYNC;
                                end

                                32'd6: begin // ELEM_PIPE_PRIME
                                    pipe_busy         <= 1'b1;
                                    pipe_result_valid <= 1'b0;
                                    cmd_out           <= 32'd0;
                                    cmd_done          <= 1'b1;
                                end

                                32'd7: begin // ELEM_PIPE_STEP
                                    if (pipe_result_valid) begin
                                        cmd_out           <= pipe_result_reg;
                                        cmd_done          <= 1'b1;
                                        pipe_result_valid <= 1'b0;
                                        pipe_busy         <= 1'b1;
                                    end else if (ex_s4_vld) begin
                                        cmd_out           <= pipe_out_word;
                                        cmd_done          <= 1'b1;
                                        pipe_result_valid <= 1'b0;
                                        pipe_busy         <= 1'b1;
                                    end else if (pipe_busy) begin
                                        pending_a <= cmd_rs1;
                                        pending_b <= cmd_rs2;
                                        state     <= ST_WAIT_STEP;
                                    end else begin
                                        cmd_out  <= 32'd0;
                                        cmd_done <= 1'b1;
                                    end
                                end

                                32'd8: begin // ELEM_PIPE_DRAIN
                                    if (pipe_result_valid) begin
                                        cmd_out           <= pipe_result_reg;
                                        cmd_done          <= 1'b1;
                                        pipe_result_valid <= 1'b0;
                                        pipe_busy         <= 1'b0;
                                    end else if (ex_s4_vld) begin
                                        cmd_out           <= pipe_out_word;
                                        cmd_done          <= 1'b1;
                                        pipe_result_valid <= 1'b0;
                                        pipe_busy         <= 1'b0;
                                    end else if (pipe_busy) begin
                                        state <= ST_WAIT_DRAIN;
                                    end else begin
                                        cmd_out  <= 32'd0;
                                        cmd_done <= 1'b1;
                                    end
                                end

                                32'd9: begin // ELEM_QUERY_LUT
                                    pipe_busy         <= 1'b0;
                                    pipe_result_valid <= 1'b0;
                                    if (query_lut_ok) begin
                                        query_target <= cmd_rs1[0];
                                        state        <= ST_QUERY_LUT;
                                    end else begin
                                        cmd_out  <= 32'd1;
                                        cmd_done <= 1'b1;
                                    end
                                end

                                default: begin
                                    cmd_out  <= 32'd1;
                                    cmd_done <= 1'b1;
                                end
                            endcase
                        end
                    end
                end

                ST_BUILD_LUT: begin
                    if (b_issue) begin
                        b_vld_s2 <= 1'b1;
                        b_idx_s2 <= b_idx;
                        if (b_idx == 8'd255)
                            b_issue <= 1'b0;
                        else
                            b_idx <= b_idx + 8'd1;
                    end
                    if (b_vld_s4 && (b_idx_s4 == 8'd255)) begin
                        cmd_out  <= 32'd0;
                        cmd_done <= 1'b1;
                        state    <= ST_IDLE;
                    end
                end

                ST_WAIT_SYNC: begin
                    if (ex_s4_vld) begin
                        cmd_out  <= pipe_out_word;
                        cmd_done <= 1'b1;
                        state    <= ST_IDLE;
                    end
                end

                ST_WAIT_STEP: begin
                    if (ex_s4_vld) begin
                        cmd_out           <= pipe_out_word;
                        cmd_done          <= 1'b1;
                        pipe_busy         <= 1'b1;
                        pipe_result_valid <= 1'b0;
                        state             <= ST_IDLE;
                    end
                end

                ST_WAIT_DRAIN: begin
                    if (ex_s4_vld) begin
                        cmd_out           <= pipe_out_word;
                        cmd_done          <= 1'b1;
                        pipe_busy         <= 1'b0;
                        pipe_result_valid <= 1'b0;
                        state             <= ST_IDLE;
                    end
                end

                ST_WAIT_FLUSH: begin
                    if (ex_s4_vld) begin
                        pipe_busy         <= 1'b0;
                        pipe_result_valid <= 1'b0;
                        case (pending_funct7)
                            32'd1: begin
                                if (!pending_a[31] &&
                                    ($signed(pending_b[7:0]) >= -8'sd31) &&
                                    ($signed(pending_b[7:0]) <= 8'sd30) &&
                                    ($signed(pending_b[23:16]) <= $signed(pending_b[31:24]))) begin
                                    cfg_out_mult   <= pending_a;
                                    cfg_out_lshift <= pending_b[7] ? 5'd0 : pending_b[4:0];
                                    cfg_out_rshift <= pending_b[7] ? (~pending_b[4:0] + 5'd1) : 5'd0;
                                    cfg_out_mask   <= (32'd1 << (pending_b[7] ? (~pending_b[4:0] + 5'd1) : 5'd0)) - 32'd1;
                                    cfg_out_off    <= pending_b[15:8];
                                    cfg_act_min    <= pending_b[23:16];
                                    cfg_act_max    <= pending_b[31:24];
                                    cmd_out        <= 32'd0;
                                end else begin
                                    cmd_out        <= 32'd1;
                                end
                                cmd_done <= 1'b1;
                                state    <= ST_IDLE;
                            end

                            32'd2: begin
                                if ((pending_a[31:7] == 25'd0) &&
                                    (pending_a[6:2] <= 5'd20) &&
                                    (pending_b[31:18] == 14'd0) &&
                                    ($signed({pending_b[8], pending_b[8:0]}) >= -10'sd128) &&
                                    ($signed({pending_b[8], pending_b[8:0]}) <= 10'sd128) &&
                                    ($signed({pending_b[17], pending_b[17:9]}) >= -10'sd128) &&
                                    ($signed({pending_b[17], pending_b[17:9]}) <= 10'sd128)) begin
                                    cfg_op_mode    <= pending_a[1:0];
                                    cfg_left_shift <= pending_a[6:2];
                                    cfg_in1_off    <= pending_b[8:0];
                                    cfg_in2_off    <= pending_b[17:9];
                                    cmd_out        <= 32'd0;
                                end else begin
                                    cmd_out        <= 32'd1;
                                end
                                cmd_done <= 1'b1;
                                state    <= ST_IDLE;
                            end

                            32'd3, 32'd4: begin
                                if (!pending_a[31] &&
                                    (pending_b[31:8] == 24'd0) &&
                                    ($signed(pending_b[7:0]) >= -8'sd31) &&
                                    ($signed(pending_b[7:0]) <= 8'sd0)) begin
                                    build_target <= (pending_funct7 == 32'd4);
                                    build_mult   <= pending_a;
                                    build_rshift <= pending_b[7] ? (~pending_b[4:0] + 5'd1) : 5'd0;
                                    build_mask   <= (32'd1 << (pending_b[7] ? (~pending_b[4:0] + 5'd1) : 5'd0)) - 32'd1;
                                    build_off    <= (pending_funct7 == 32'd4) ? cfg_in2_off : cfg_in1_off;
                                    b_idx        <= 8'd0;
                                    b_issue      <= 1'b1;
                                    state        <= ST_BUILD_LUT;
                                end else begin
                                    cmd_out  <= 32'd1;
                                    cmd_done <= 1'b1;
                                    state    <= ST_IDLE;
                                end
                            end

                            32'd5: begin
                                state <= ST_WAIT_SYNC;
                            end

                            32'd6: begin
                                pipe_busy <= 1'b1;
                                cmd_out   <= 32'd0;
                                cmd_done  <= 1'b1;
                                state     <= ST_IDLE;
                            end

                            32'd9: begin
                                if ((pending_a <= 32'd1) && (pending_b <= 32'd255)) begin
                                    query_target <= pending_a[0];
                                    state        <= ST_QUERY_LUT;
                                end else begin
                                    cmd_out  <= 32'd1;
                                    cmd_done <= 1'b1;
                                    state    <= ST_IDLE;
                                end
                            end

                            default: begin
                                cmd_out  <= 32'd1;
                                cmd_done <= 1'b1;
                                state    <= ST_IDLE;
                            end
                        endcase
                    end
                end

                ST_QUERY_LUT: begin
                    cmd_out  <= query_target ? lut2_rd[0] : lut1_rd[0];
                    cmd_done <= 1'b1;
                    state    <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
