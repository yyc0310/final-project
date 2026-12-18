`timescale 1ns / 1ps

// 128 KiB 4-way set-associative D-Cache (1024 sets x 4 ways x 32 B) with
// synchronous BRAM tags & data arrays and 3-bit Tree-PLRU replacement.
module dcache_pro (
    input         clk,
    input         rst_n,

    // CPU / MEM interface
    input  [31:0] cpu_daddr_i,
    input  [31:0] cpu_data_i,
    input  [ 3:0] mask_i,
    input         cpu_req_wr,
    input         cpu_req_rd,
    output reg [31:0] cpu_data_o,
    output        dcache_rdy_o,
    output        dcache_data_vld_o,
    output reg [1:0] d_exception,
    output        hit_o,

    // MMU / CMO interface
    input         invalidate_i,
    input         flush_i,
    input         writeback_i,
    input         clean_all_i,
    output        clean_done_o,

    // Memory bus interface
    output reg [31:0]  mem_addr,
    input              rm_rdy,
    input      [255:0] rm_data,
    input              rm_success,
    input              rm_complete,
    output reg         rm_vld,

    input              wm_rdy,
    output reg [255:0] wm_data,
    output reg         wm_vld,
    input              wm_success,
    input              wm_complete
);
    localparam [3:0] IDLE     = 4'd0,
                     TAG_CHK  = 4'd1,
                     WM       = 4'd2,
                     WMEND    = 4'd3,
                     RM       = 4'd4,
                     RMEND    = 4'd5,
                     RECOMP   = 4'd6,
                     CBO_DONE = 4'd7,
                     CL_READ  = 4'd8,
                     CL_SCAN  = 4'd9,
                     CL_WM    = 4'd10,
                     CL_WMEND = 4'd11,
                     CL_DONE  = 4'd12;

    reg [3:0] cs, ns;

    // Address decomposition: 17-bit tag | 10-bit index | 3-bit word | 2-bit byte
    wire [16:0] tag_i;
    wire [ 9:0] idx_i;
    wire [ 2:0] word_ofs_i;
    assign {tag_i, idx_i, word_ofs_i} = cpu_daddr_i[31:2];

    // Edge-detect level-held CMO signals from mmu.v so one CMO never re-fires
    wire cbo_req_level = flush_i | writeback_i | invalidate_i;
    reg  cbo_seen;
    wire cbo_req_edge  = cbo_req_level & ~cbo_seen;

    // Latched request state
    reg [16:0] hold_tag_i;
    reg [ 9:0] hold_idx_i;
    reg [ 2:0] hold_word_ofs;
    reg [31:0] hold_data_i;
    reg [ 3:0] hold_mask;
    reg        hold_cpu_rd, hold_cpu_wr;
    reg        hold_flush, hold_wb, hold_inv, hold_is_cbo, hold_is_wb_fl;

    // Replacement / eviction / fill state
    reg [ 1:0] evict_way_r;
    reg [16:0] evict_tag_r;
    reg [ 2:0] hold_plru_r;
    reg [255:0] wm_data_r;
    reg [31:0] fill_word_r;

    // fence.i whole-cache walk state
    reg [ 9:0] walk_idx;
    reg [ 1:0] walk_way;
    reg [16:0] walk_tag;

    // Way array wires
    wire [16:0]  way_tag [0:3];
    wire         way_vld [0:3];
    wire         way_dty [0:3];
    wire [31:0]  way_cpu_data [0:3];
    wire [255:0] way_mem_data [0:3];

    reg  [ 3:0] cpu_wr, mem_wr, wr_vld, wr_dty;
    reg         vld_i, dty_i;
    reg  [16:0] cache_tag_i;
    reg  [ 9:0] cache_idx_i;
    reg  [ 2:0] cache_ofs_i;
    reg  [ 3:0] cache_mask;
    reg  [31:0] cache_cpu_data_i;
    reg  [255:0] cache_mem_data_i;

    reg         plru_we;
    reg  [ 2:0] plru_old_i;
    reg  [ 1:0] plru_used_way_i;
    wire [ 2:0] plru_q;

    // Combinational match & victim logic (evaluated in TAG_CHK / CL_SCAN)
    // Fold way_vld into the 18-bit tag equality compare and balance the hit-data mux.
    wire [3:0] match = {
        ({way_vld[3], way_tag[3]} == {1'b1, hold_tag_i}),
        ({way_vld[2], way_tag[2]} == {1'b1, hold_tag_i}),
        ({way_vld[1], way_tag[1]} == {1'b1, hold_tag_i}),
        ({way_vld[0], way_tag[0]} == {1'b1, hold_tag_i})
    };
    wire [3:0] vld_vec = {way_vld[3], way_vld[2], way_vld[1], way_vld[0]};
    wire [3:0] dty_vec = {way_dty[3], way_dty[2], way_dty[1], way_dty[0]};
    wire       hit_any = |match;
    wire       hit_dirty = |(match & dty_vec);

    // Dedicated low-fanout control comparator isolated from the 302-load data/WB match net.
    wire [3:0] ctrl_match;
    (* dont_touch = "yes" *) dcache_tag_cmp u_ctrl_tag_cmp (
        .tag0     (way_tag[0]),
        .tag1     (way_tag[1]),
        .tag2     (way_tag[2]),
        .tag3     (way_tag[3]),
        .vld_vec  (vld_vec),
        .hold_tag (hold_tag_i),
        .match_o  (ctrl_match)
    );
    wire ctrl_hit_any = |ctrl_match;
    wire dirty_01     = (ctrl_match[0] & dty_vec[0]) | (ctrl_match[1] & dty_vec[1]);
    wire dirty_23     = (ctrl_match[2] & dty_vec[2]) | (ctrl_match[3] & dty_vec[3]);
    reg  tag_chk_always_done_r, tag_chk_wb_fl_r, tag_chk_norm_r;

    reg [1:0] hit_way;
    always @(*) begin
        if (match[0])      hit_way = 2'd0;
        else if (match[1]) hit_way = 2'd1;
        else if (match[2]) hit_way = 2'd2;
        else               hit_way = 2'd3;
    end

    // Victim selection: prefer first invalid way, otherwise 3-bit Tree-PLRU
    reg [1:0] victim_way;
    always @(*) begin
        if (!vld_vec[0])      victim_way = 2'd0;
        else if (!vld_vec[1]) victim_way = 2'd1;
        else if (!vld_vec[2]) victim_way = 2'd2;
        else if (!vld_vec[3]) victim_way = 2'd3;
        else begin
            if (!plru_q[0])
                victim_way = plru_q[1] ? 2'd1 : 2'd0;
            else
                victim_way = plru_q[2] ? 2'd3 : 2'd2;
        end
    end
    wire victim_dirty = vld_vec[victim_way] & dty_vec[victim_way];

    // fence.i dirty scan
    wire [3:0] walk_dty = vld_vec & dty_vec;
    reg  [1:0] walk_first_dirty_way;
    always @(*) begin
        if (walk_dty[0])      walk_first_dirty_way = 2'd0;
        else if (walk_dty[1]) walk_first_dirty_way = 2'd1;
        else if (walk_dty[2]) walk_first_dirty_way = 2'd2;
        else                  walk_first_dirty_way = 2'd3;
    end

    assign clean_done_o = (cs == CL_DONE);
    assign dcache_rdy_o = (cs == IDLE);
    assign hit_o = (cs == TAG_CHK) & ~hold_is_cbo & ctrl_hit_any;

    assign dcache_data_vld_o =
        tag_chk_always_done_r |
        (tag_chk_wb_fl_r & ~dirty_01 & ~dirty_23) |
        (tag_chk_norm_r & ctrl_hit_any);

    wire [31:0] way01_data = match[1] ? way_cpu_data[1] : way_cpu_data[0];
    wire [31:0] way23_data = match[3] ? way_cpu_data[3] : way_cpu_data[2];
    wire        sel_hi_way = match[2] | match[3];
    wire [31:0] hit_data_w = sel_hi_way ? way23_data : way01_data;

    always @(*) begin
        if (cs == RECOMP)
            cpu_data_o = fill_word_r;
        else
            cpu_data_o = hit_data_w;
    end

    // State register
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            cs <= IDLE;
        else
            cs <= ns;
    end

    // Next-state logic
    always @(*) begin
        ns = IDLE;
        case (cs)
            IDLE: begin
                if (clean_all_i)
                    ns = CL_READ;
                else if (cbo_req_edge || cpu_req_rd || cpu_req_wr)
                    ns = TAG_CHK;
                else
                    ns = IDLE;
            end
            TAG_CHK: begin
                if (hold_inv)
                    ns = IDLE;
                else if (hold_flush || hold_wb)
                    ns = hit_dirty ? WM : IDLE;
                else if (hit_any)
                    ns = IDLE;
                else if (victim_dirty)
                    ns = WM;
                else
                    ns = RM;
            end
            WM: begin
                ns = wm_rdy ? WMEND : WM;
            end
            WMEND: begin
                if (wm_complete && wm_success)
                    ns = (hold_wb || hold_flush) ? CBO_DONE : RM;
                else if (wm_complete && !wm_success)
                    ns = IDLE;
                else
                    ns = WMEND;
            end
            CBO_DONE: begin
                ns = IDLE;
            end
            RM: begin
                ns = rm_rdy ? RMEND : RM;
            end
            RMEND: begin
                if (rm_complete)
                    ns = rm_success ? RECOMP : IDLE;
                else
                    ns = RMEND;
            end
            RECOMP: begin
                ns = IDLE;
            end
            CL_READ: begin
                ns = CL_SCAN;
            end
            CL_SCAN: begin
                if (|walk_dty)
                    ns = CL_WM;
                else if (walk_idx == 10'd1023)
                    ns = CL_DONE;
                else
                    ns = CL_READ;
            end
            CL_WM: begin
                ns = wm_rdy ? CL_WMEND : CL_WM;
            end
            CL_WMEND: begin
                ns = wm_complete ? CL_READ : CL_WMEND;
            end
            CL_DONE: begin
                ns = IDLE;
            end
            default: ns = IDLE;
        endcase
    end

    // Sequential capture & tracking registers
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cbo_seen      <= 1'b0;
            hold_tag_i    <= 17'd0;
            hold_idx_i    <= 10'd0;
            hold_word_ofs <= 3'd0;
            hold_data_i   <= 32'd0;
            hold_mask     <= 4'd0;
            hold_cpu_rd   <= 1'b0;
            hold_cpu_wr   <= 1'b0;
            hold_flush    <= 1'b0;
            hold_wb       <= 1'b0;
            hold_inv      <= 1'b0;
            hold_is_cbo   <= 1'b0;
            hold_is_wb_fl <= 1'b0;
            evict_way_r   <= 2'd0;
            evict_tag_r   <= 17'd0;
            hold_plru_r   <= 3'd0;
            wm_data_r     <= 256'd0;
            fill_word_r   <= 32'd0;
            walk_idx      <= 10'd0;
            walk_way      <= 2'd0;
            walk_tag      <= 17'd0;
            d_exception   <= 2'd0;
            tag_chk_always_done_r <= 1'b0;
            tag_chk_wb_fl_r       <= 1'b0;
            tag_chk_norm_r        <= 1'b0;
        end else begin
            tag_chk_always_done_r <= ((ns == TAG_CHK) && (invalidate_i & cbo_req_edge)) ||
                                     (ns == RECOMP) || (ns == CBO_DONE);
            tag_chk_wb_fl_r       <= (ns == TAG_CHK) && ((flush_i | writeback_i) & cbo_req_edge);
            tag_chk_norm_r        <= (ns == TAG_CHK) && ~cbo_req_edge;

            if (!cbo_req_level)
                cbo_seen <= 1'b0;
            else if ((cs == IDLE) && !clean_all_i && cbo_req_edge)
                cbo_seen <= 1'b1;

            d_exception <= 2'd0;

            case (cs)
                IDLE: begin
                    if (clean_all_i) begin
                        walk_idx <= 10'd0;
                    end else if (cbo_req_edge || cpu_req_rd || cpu_req_wr) begin
                        hold_tag_i    <= tag_i;
                        hold_idx_i    <= idx_i;
                        hold_word_ofs <= word_ofs_i;
                        hold_data_i   <= cpu_data_i;
                        hold_mask     <= mask_i;
                        hold_cpu_rd   <= cbo_req_edge ? 1'b0 : cpu_req_rd;
                        hold_cpu_wr   <= cbo_req_edge ? 1'b0 : cpu_req_wr;
                        hold_flush    <= flush_i & cbo_req_edge;
                        hold_wb       <= writeback_i & cbo_req_edge;
                        hold_inv      <= invalidate_i & cbo_req_edge;
                        hold_is_cbo   <= cbo_req_edge;
                        hold_is_wb_fl <= (flush_i | writeback_i) & cbo_req_edge;
                    end
                end
                TAG_CHK: begin
                    if (hold_flush || hold_wb) begin
                        if (hit_dirty) begin
                            evict_way_r <= hit_way;
                            evict_tag_r <= hold_tag_i;
                            wm_data_r   <= way_mem_data[hit_way];
                        end
                    end else if (!hold_inv && !hit_any) begin
                        evict_way_r <= victim_way;
                        hold_plru_r <= plru_q;
                        if (victim_dirty) begin
                            evict_tag_r <= way_tag[victim_way];
                            wm_data_r   <= way_mem_data[victim_way];
                        end
                    end
                end
                WMEND: begin
                    if (wm_complete && !wm_success)
                        d_exception <= {hold_cpu_wr, ~hold_cpu_wr};
                end
                RMEND: begin
                    if (rm_complete && rm_success)
                        fill_word_r <= rm_data[hold_word_ofs * 32 +: 32];
                    else if (rm_complete && !rm_success)
                        d_exception <= {hold_cpu_wr, ~hold_cpu_wr};
                end
                CL_SCAN: begin
                    if (|walk_dty) begin
                        walk_way  <= walk_first_dirty_way;
                        walk_tag  <= way_tag[walk_first_dirty_way];
                        wm_data_r <= way_mem_data[walk_first_dirty_way];
                    end else if (walk_idx != 10'd1023) begin
                        walk_idx <= walk_idx + 10'd1;
                    end
                end
                default: ;
            endcase
        end
    end

    // Array control & write-enable logic
    always @(*) begin
        cpu_wr           = 4'b0000;
        mem_wr           = 4'b0000;
        wr_vld           = 4'b0000;
        wr_dty           = 4'b0000;
        vld_i            = 1'b0;
        dty_i            = 1'b0;
        cache_tag_i      = hold_tag_i;
        cache_idx_i      = hold_idx_i;
        cache_ofs_i      = hold_word_ofs;
        cache_mask       = hold_mask;
        cache_cpu_data_i = hold_data_i;
        cache_mem_data_i = rm_data;
        plru_we          = 1'b0;
        plru_old_i       = plru_q;
        plru_used_way_i  = hit_way;

        case (cs)
            IDLE: begin
                cache_idx_i      = clean_all_i ? 10'd0 : idx_i;
                cache_ofs_i      = word_ofs_i;
                cache_tag_i      = tag_i;
                cache_mask       = 4'd0;
                cache_cpu_data_i = 32'd0;
            end
            TAG_CHK: begin
                if (hold_inv) begin
                    wr_vld = match;
                    wr_dty = match;
                    vld_i  = 1'b0;
                    dty_i  = 1'b0;
                end else if (hold_flush || hold_wb) begin
                    if (!hit_dirty && hold_flush) begin
                        wr_vld = match;
                        vld_i  = 1'b0;
                    end
                end else if (hit_any) begin
                    plru_we         = 1'b1;
                    plru_old_i      = plru_q;
                    plru_used_way_i = hit_way;
                    if (hold_cpu_wr) begin
                        cpu_wr = match;
                        wr_dty = match;
                        dty_i  = 1'b1;
                    end
                end
            end
            WMEND: begin
                if (wm_complete && wm_success) begin
                    wr_dty = (4'b0001 << evict_way_r);
                    dty_i  = 1'b0;
                    if (hold_flush) begin
                        wr_vld = (4'b0001 << evict_way_r);
                        vld_i  = 1'b0;
                    end
                end
            end
            RMEND: begin
                if (rm_complete && rm_success) begin
                    mem_wr = (4'b0001 << evict_way_r);
                    wr_vld = mem_wr;
                    wr_dty = mem_wr;
                    vld_i  = 1'b1;
                    dty_i  = 1'b0;
                end
            end
            RECOMP: begin
                plru_we         = 1'b1;
                plru_old_i      = hold_plru_r;
                plru_used_way_i = evict_way_r;
                if (hold_cpu_wr) begin
                    cpu_wr = (4'b0001 << evict_way_r);
                    wr_dty = cpu_wr;
                    dty_i  = 1'b1;
                end
            end
            CL_READ, CL_SCAN, CL_WM: begin
                cache_idx_i = walk_idx;
            end
            CL_WMEND: begin
                cache_idx_i = walk_idx;
                if (wm_complete) begin
                    wr_dty = (4'b0001 << walk_way);
                    dty_i  = 1'b0;
                end
            end
            default: ;
        endcase
    end

    // Memory interface outputs
    always @(*) begin
        rm_vld   = 1'b0;
        wm_vld   = 1'b0;
        wm_data  = 256'd0;
        mem_addr = 32'd0;
        if (cs == WM) begin
            wm_vld   = 1'b1;
            wm_data  = wm_data_r;
            mem_addr = {evict_tag_r, hold_idx_i, 5'd0};
        end else if (cs == CL_WM) begin
            wm_vld   = 1'b1;
            wm_data  = wm_data_r;
            mem_addr = {walk_tag, walk_idx, 5'd0};
        end else if (cs == RM) begin
            rm_vld   = 1'b1;
            mem_addr = {hold_tag_i, hold_idx_i, 5'd0};
        end
    end

    plru_3b plru_arr (
        .clk        (clk),
        .we         (plru_we),
        .index      (cache_idx_i),
        .old_plru_i (plru_old_i),
        .used_way_i (plru_used_way_i),
        .plru_o     (plru_q)
    );

    genvar w;
    generate
        for (w = 0; w < 4; w = w + 1) begin : gen_way
            way_32Bx1024 u_way (
                .clk         (clk),
                .cpu_wr      (cpu_wr[w]),
                .mem_wr      (mem_wr[w]),
                .wr_vld      (wr_vld[w]),
                .wr_dty      (wr_dty[w]),
                .mask        (cache_mask),
                .tag_i       (cache_tag_i),
                .index       (cache_idx_i),
                .word_offset (cache_ofs_i),
                .cpu_data_i  (cache_cpu_data_i),
                .mem_data_i  (cache_mem_data_i),
                .vld_i       (vld_i),
                .dty_i       (dty_i),
                .cpu_data_o  (way_cpu_data[w]),
                .mem_data_o  (way_mem_data[w]),
                .vld_o       (way_vld[w]),
                .dty_o       (way_dty[w]),
                .tag_o       (way_tag[w])
            );
        end
    endgenerate

endmodule

module dcache_tag_cmp (
    input  [16:0] tag0,
    input  [16:0] tag1,
    input  [16:0] tag2,
    input  [16:0] tag3,
    input  [ 3:0] vld_vec,
    input  [16:0] hold_tag,
    output [ 3:0] match_o
);
    assign match_o[0] = ({vld_vec[0], tag0} == {1'b1, hold_tag});
    assign match_o[1] = ({vld_vec[1], tag1} == {1'b1, hold_tag});
    assign match_o[2] = ({vld_vec[2], tag2} == {1'b1, hold_tag});
    assign match_o[3] = ({vld_vec[3], tag3} == {1'b1, hold_tag});
endmodule
