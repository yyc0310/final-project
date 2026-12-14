`timescale 1ns / 1ps

// INT8 output arithmetic for TFLM's double-rounding requantization.
// Valid inputs have a nonnegative multiplier, a shift in [-31, 30],
// ordered activation bounds, and an INT32 bias sum and left-shifted sum.
// Supply a zero bias for BatchMatMul or FullyConnected without bias.
module npu_quantized_postprocess (
    input clk,
    input rst_n,
    input in_valid,
    output in_ready,
    input signed [31:0] in_accumulator,
    input signed [31:0] in_bias,
    input signed [31:0] in_multiplier,
    input signed [5:0] in_shift,
    input signed [7:0] in_output_offset,
    input signed [7:0] in_activation_min,
    input signed [7:0] in_activation_max,
    output out_valid,
    input out_ready,
    output reg signed [7:0] out_data
);
    reg [4:0] valid;
    reg signed [31:0] biased_sum, shifted_sum, shifted_hm;
    reg signed [31:0] multiplier [0:1];
    reg signed [63:0] product;
    reg [4:0] left_shift;
    reg [4:0] right_shift [0:1];
    reg [4:0] right_shift_s2;
    reg [31:0] mask_s2;
    reg round_up;
    reg [23:0] output_params [0:3];
    integer stage;

    // An output stall holds the whole pipeline, including its metadata.
    assign in_ready = !out_valid || out_ready;
    assign out_valid = valid[4];

    // Stage 3->4: For a nonnegative multiplier, floor((product + 2^30) / 2^31)
    // is equivalent to gemmlowp's signed nudge and truncating division.
    wire signed [63:0] nudged_product = product + 64'sd1073741824;
    wire signed [31:0] hm_next = nudged_product[62:31];
    wire [31:0] rem_s3 = $unsigned(hm_next) & mask_s2;
    wire [31:0] thr_s3 = (mask_s2 >> 1) + {31'd0, hm_next[31]};

    // Stage 4->5: Add round_up, output offset, and clamp to [lower, upper].
    wire signed [7:0] offset = output_params[3][23:16];
    wire signed [7:0] lower = output_params[3][15:8];
    wire signed [7:0] upper = output_params[3][7:0];
    wire signed [32:0] rounded_s4 =
        $signed({shifted_hm[31], shifted_hm}) + (round_up ? 33'sd1 : 33'sd0);
    wire signed [32:0] adjusted =
        rounded_s4 + $signed({{25{offset[7]}}, offset});
    wire signed [32:0] lower_extended = {{25{lower[7]}}, lower};
    wire signed [32:0] upper_extended = {{25{upper[7]}}, upper};

    always @(posedge clk) begin
        if (!rst_n) begin
            valid <= 0;
            out_data <= 0;
        end else if (in_ready) begin
            valid <= {valid[3:0], in_valid};
            biased_sum <= in_accumulator + in_bias;
            multiplier[0] <= in_multiplier;
            left_shift <= in_shift[5] ? 5'd0 : in_shift[4:0];
            right_shift[0] <= in_shift[5] ? -in_shift[4:0] : 5'd0;
            output_params[0] <= {in_output_offset, in_activation_min,
                                 in_activation_max};

            shifted_sum <= biased_sum <<< left_shift;
            multiplier[1] <= multiplier[0];
            right_shift[1] <= right_shift[0];

            product <= shifted_sum * multiplier[1];
            right_shift_s2 <= right_shift[1];
            mask_s2 <= (32'd1 << right_shift[1]) - 32'd1;

            shifted_hm <= hm_next >>> right_shift_s2;
            round_up <= (rem_s3 > thr_s3);

            for (stage = 1; stage < 4; stage = stage + 1) begin
                output_params[stage] <= output_params[stage - 1];
            end

            if (adjusted < lower_extended)
                out_data <= lower;
            else if (adjusted > upper_extended)
                out_data <= upper;
            else
                out_data <= adjusted[7:0];
        end
    end
endmodule
