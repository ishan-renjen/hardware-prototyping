`timescale 1ns/1ps
`include "gate_delays.vh"

// Shift-and-add array multiplier (device 7, "array_multiplier"), low WIDTH bits
// of the product. Row i gates the partial product (a << i) with bit i of b and
// accumulates it through its own ripple-carry adder, so the rows form a
// WIDTH x WIDTH array of full adders. The low bits of a two's-complement
// product are the same signed or unsigned, so this is also int32 multiply.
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
            and #(`T_AND) g_pp [WIDTH-1:0] (partial, shifted, {WIDTH{b[i]}});
            ripple_adder #(.WIDTH(WIDTH)) adder (
                .a(acc[i]), .b(partial), .cin(1'b0), .sum(acc[i+1]), .cout());
        end
    endgenerate

    assign product = acc[WIDTH];
endmodule
