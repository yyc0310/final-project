`timescale 1ns / 1ps

// 0-bubble AR-lookahead AXI4 32-bit Read DMA with unaligned Byte Aligner,
// 4 KiB page splitting, and RRESP/RLAST/DRAIN error recovery.
module npu_axi_read_dma (
    input  wire         clk,
    input  wire         rst_n,

    // Request interface
    input  wire         req_valid,
    output wire         req_ready,
    input  wire [31:0]  req_addr,
    input  wire [15:0]  req_bytes,

    // Output 32-bit word stream (byte-aligned & tail-zero-masked)
    output reg          out_valid,
    output reg  [31:0]  out_data,
    output reg  [13:0]  out_word_idx,

    // Completion
    output reg          done,
    output reg          error,

    // AXI4 Read Address / Read Data channels
    output reg  [31:0]  M_AXI_ARADDR,
    output wire [7:0]   M_AXI_ARLEN,
    output wire         M_AXI_ARVALID,
    input  wire         M_AXI_ARREADY,
    input  wire [3:0]   M_AXI_RID,
    input  wire [31:0]  M_AXI_RDATA,
    input  wire [1:0]   M_AXI_RRESP,
    input  wire         M_AXI_RLAST,
    input  wire         M_AXI_RVALID,
    output wire         M_AXI_RREADY
);
    localparam [2:0] IDLE       = 3'd0,
                     ADDRESS    = 3'd1,
                     READ       = 3'd2,
                     FLUSH_TAIL = 3'd3,
                     DRAIN      = 3'd4;

    reg [2:0]  state;
    reg [1:0]  offset;
    reg [1:0]  tail_bytes;
    reg [14:0] out_words;
    reg [14:0] axi_words;
    reg [14:0] out_idx;
    reg [14:0] axi_idx;
    reg [8:0]  burst_left;
    reg [31:0] prev_word;
    reg        have_prev;
    reg        read_error;

    // Request-time calculations
    wire [16:0] req_bytes_ext  = {1'b0, req_bytes};
    wire [16:0] out_words_calc = (req_bytes_ext + 17'd3) >> 2;
    wire [16:0] axi_words_calc = (req_bytes_ext + {15'd0, req_addr[1:0]} + 17'd3) >> 2;
    wire [14:0] out_words_init = out_words_calc[14:0];
    wire [14:0] axi_words_init = axi_words_calc[14:0];
    wire [32:0] start_aligned  = {1'b0, req_addr[31:2], 2'b00};
    wire [32:0] end_aligned    = start_aligned + {16'd0, axi_words_init, 2'b00};
    wire        addr_overflow  = end_aligned > 33'h1_0000_0000;

    // 0-bubble AR lookahead (shared between IDLE->ADDRESS and READ->ADDRESS)
    wire [31:0] next_araddr     = M_AXI_ARADDR + 32'd4;
    wire [14:0] next_axi_idx    = axi_idx + 15'd1;
    wire [9:0]  burst_page_word = (state == IDLE) ? req_addr[11:2] : next_araddr[11:2];
    wire [14:0] axi_remaining   = (state == IDLE) ? axi_words_init : (axi_words - next_axi_idx);
    wire [10:0] to_boundary     = 11'd1024 - {1'b0, burst_page_word};
    wire [14:0] limited         = (axi_remaining < {4'd0, to_boundary})
                                  ? axi_remaining : {4'd0, to_boundary};
    wire [8:0]  burst_words     = (limited > 15'd256) ? 9'd256 : limited[8:0];

    // Byte-aligner combinational logic
    wire [31:0] last_mask = (tail_bytes == 2'd1) ? 32'h000000FF :
                            (tail_bytes == 2'd2) ? 32'h0000FFFF :
                            (tail_bytes == 2'd3) ? 32'h00FFFFFF : 32'hFFFFFFFF;

    reg [31:0] aligned_word;
    always @* begin
        case (offset)
            2'd0: aligned_word = M_AXI_RDATA;
            2'd1: aligned_word = {M_AXI_RDATA[7:0],  prev_word[31:8]};
            2'd2: aligned_word = {M_AXI_RDATA[15:0], prev_word[31:16]};
            2'd3: aligned_word = {M_AXI_RDATA[23:0], prev_word[31:24]};
        endcase
    end

    reg [31:0] tail_word;
    always @* begin
        case (offset)
            2'd1: tail_word = {8'd0,  prev_word[31:8]};
            2'd2: tail_word = {16'd0, prev_word[31:16]};
            2'd3: tail_word = {24'd0, prev_word[31:24]};
            default: tail_word = 32'd0;
        endcase
    end

    wire emit_in_read   = (offset == 2'd0) || have_prev;
    wire [14:0] next_out_idx = emit_in_read ? (out_idx + 15'd1) : out_idx;
    wire [31:0] masked_read_word = (out_idx + 15'd1 == out_words)
                                   ? (aligned_word & last_mask) : aligned_word;
    wire [31:0] masked_tail_word = (out_idx + 15'd1 == out_words)
                                   ? (tail_word & last_mask) : tail_word;

    wire beat_err_now = read_error || (M_AXI_RRESP != 2'b00) || (M_AXI_RID != 4'd0);

    assign req_ready     = (state == IDLE);
    assign M_AXI_ARLEN   = burst_left[7:0] - 8'd1;
    assign M_AXI_ARVALID = (state == ADDRESS);
    assign M_AXI_RREADY  = (state == READ) || (state == DRAIN);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= IDLE;
            out_valid    <= 1'b0;
            out_data     <= 32'd0;
            out_word_idx <= 14'd0;
            done         <= 1'b0;
            error        <= 1'b0;
            M_AXI_ARADDR <= 32'd0;
            offset       <= 2'd0;
            tail_bytes   <= 2'd0;
            out_words    <= 15'd0;
            axi_words    <= 15'd0;
            out_idx      <= 15'd0;
            axi_idx      <= 15'd0;
            burst_left   <= 9'd0;
            prev_word    <= 32'd0;
            have_prev    <= 1'b0;
            read_error   <= 1'b0;
        end else begin
            out_valid <= 1'b0;
            done      <= 1'b0;

            case (state)
                IDLE: if (req_valid) begin
                    if (req_bytes == 16'd0 || addr_overflow) begin
                        error <= 1'b1;
                        done  <= 1'b1;
                    end else begin
                        offset       <= req_addr[1:0];
                        tail_bytes   <= req_bytes[1:0];
                        out_words    <= out_words_init;
                        axi_words    <= axi_words_init;
                        out_idx      <= 15'd0;
                        axi_idx      <= 15'd0;
                        have_prev    <= 1'b0;
                        read_error   <= 1'b0;
                        error        <= 1'b0;
                        M_AXI_ARADDR <= {req_addr[31:2], 2'b00};
                        burst_left   <= burst_words;
                        state        <= ADDRESS;
                    end
                end

                ADDRESS: if (M_AXI_ARREADY) begin
                    state <= READ;
                end

                READ: if (M_AXI_RVALID) begin
                    if (M_AXI_RRESP != 2'b00 || M_AXI_RID != 4'd0)
                        read_error <= 1'b1;

                    axi_idx      <= next_axi_idx;
                    burst_left   <= burst_left - 9'd1;
                    M_AXI_ARADDR <= next_araddr;
                    prev_word    <= M_AXI_RDATA;
                    have_prev    <= 1'b1;

                    if (M_AXI_RLAST) begin
                        if (burst_left != 9'd1 || beat_err_now) begin
                            error <= 1'b1;
                            done  <= 1'b1;
                            state <= IDLE;
                        end else begin
                            if (emit_in_read) begin
                                out_valid    <= 1'b1;
                                out_word_idx <= out_idx[13:0];
                                out_data     <= masked_read_word;
                                out_idx      <= out_idx + 15'd1;
                            end
                            if (next_axi_idx == axi_words) begin
                                if (offset != 2'd0 && next_out_idx < out_words) begin
                                    state <= FLUSH_TAIL;
                                end else begin
                                    error <= 1'b0;
                                    done  <= 1'b1;
                                    state <= IDLE;
                                end
                            end else begin
                                burst_left <= burst_words;
                                state      <= ADDRESS;
                            end
                        end
                    end else if (burst_left == 9'd1) begin
                        read_error <= 1'b1;
                        state      <= DRAIN;
                    end else begin
                        if (emit_in_read) begin
                            out_valid    <= 1'b1;
                            out_word_idx <= out_idx[13:0];
                            out_data     <= masked_read_word;
                            out_idx      <= out_idx + 15'd1;
                        end
                    end
                end

                FLUSH_TAIL: begin
                    out_valid    <= 1'b1;
                    out_word_idx <= out_idx[13:0];
                    out_data     <= masked_tail_word;
                    out_idx      <= out_idx + 15'd1;
                    error        <= 1'b0;
                    done         <= 1'b1;
                    state        <= IDLE;
                end

                DRAIN: if (M_AXI_RVALID && M_AXI_RLAST) begin
                    error <= 1'b1;
                    done  <= 1'b1;
                    state <= IDLE;
                end

                default: state <= IDLE;
            endcase
        end
    end
endmodule
