`timescale 1ns/1ps

// a + ~b + 1 on the ripple-carry adder (device 6)
module ripple_subtractor #(
    parameter WIDTH = 32
) (
    input  wire [WIDTH-1:0] a,
    input  wire [WIDTH-1:0] b,
    output wire [WIDTH-1:0] diff
);
    wire [WIDTH-1:0] b_inv;
    not g_inv [WIDTH-1:0] (b_inv, b);

    ripple_adder #(.WIDTH(WIDTH)) adder (
        .a(a), .b(b_inv), .cin(1'b1), .sum(diff), .cout());
endmodule
