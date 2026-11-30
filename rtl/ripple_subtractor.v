`timescale 1ns/1ps
`include "gate_delays.vh"

// a - b on the ripple-carry adder (device 6, "ripple_subtractor"): invert b and
// set the carry-in, i.e. a + ~b + 1 in two's complement.
module ripple_subtractor #(
    parameter WIDTH = 32
) (
    input  wire [WIDTH-1:0] a,
    input  wire [WIDTH-1:0] b,
    output wire [WIDTH-1:0] diff
);
    wire [WIDTH-1:0] b_inv;
    not #(`T_NOT) g_inv [WIDTH-1:0] (b_inv, b);

    ripple_adder #(.WIDTH(WIDTH)) adder (
        .a(a), .b(b_inv), .cin(1'b1), .sum(diff), .cout());
endmodule
