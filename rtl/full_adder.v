`timescale 1ns/1ps
`include "gate_delays.vh"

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
    xor #(`T_XOR) g_axb  (axb, a, b);
    xor #(`T_XOR) g_sum  (s, axb, cin);
    and #(`T_AND) g_gen  (ab, a, b);
    and #(`T_AND) g_prop (axb_cin, axb, cin);
    or  #(`T_OR)  g_cout (cout, ab, axb_cin);
endmodule
