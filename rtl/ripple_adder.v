`timescale 1ns/1ps

// WIDTH-bit ripple-carry adder (device 5, "ripple_adder"). The carry ripples
// from bit 0 to bit WIDTH-1 through one full adder per bit; c[i] is the carry
// into bit i, so the testbench can watch the chain.
module ripple_adder #(
    parameter WIDTH = 32
) (
    input  wire [WIDTH-1:0] a,
    input  wire [WIDTH-1:0] b,
    input  wire             cin,
    output wire [WIDTH-1:0] sum,
    output wire             cout
);
    wire [WIDTH:0] c;
    assign c[0] = cin;

    genvar i;
    generate
        for (i = 0; i < WIDTH; i = i + 1) begin : bit_slice
            full_adder fa (.a(a[i]), .b(b[i]), .cin(c[i]), .s(sum[i]), .cout(c[i+1]));
        end
    endgenerate

    assign cout = c[WIDTH];
endmodule
