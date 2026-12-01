`timescale 1ns/1ps

// One full adder from five gates, the same equations as
// grpc-server/arithmetic_units.py:full_adder.
module full_adder (
    input  wire a,
    input  wire b,
    input  wire cin,
    output wire s,
    output wire cout
);
    wire axb, ab, axb_cin;
    xor g_axb  (axb, a, b);
    xor g_sum  (s, axb, cin);
    and g_gen  (ab, a, b);
    and g_prop (axb_cin, axb, cin);
    or  g_cout (cout, ab, axb_cin);
endmodule
