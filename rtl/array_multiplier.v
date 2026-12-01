`timescale 1ns/1ps

// shift-and-add array multiplier, low WIDTH bits (device 7)
module array_multiplier #(
    parameter WIDTH = 32
) (
    input  wire [WIDTH-1:0] a,
    input  wire [WIDTH-1:0] b,
    output wire [WIDTH-1:0] product
);
    wire [WIDTH-1:0] acc [0:WIDTH];
    assign acc[0] = {WIDTH{1'b0}};

    genvar i;
    generate
        for (i = 0; i < WIDTH; i = i + 1) begin : row
            wire [WIDTH-1:0] shifted = a << i;
            wire [WIDTH-1:0] partial;
            and g_pp [WIDTH-1:0] (partial, shifted, {WIDTH{b[i]}});
            ripple_adder #(.WIDTH(WIDTH)) adder (
                .a(acc[i]), .b(partial), .cin(1'b0), .sum(acc[i+1]), .cout());
        end
    endgenerate

    assign product = acc[WIDTH];
endmodule
