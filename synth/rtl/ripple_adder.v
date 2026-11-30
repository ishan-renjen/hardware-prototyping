// Behavioural 32-bit adder (device 5). Same ports as rtl/ripple_adder.v, but the
// architecture is left to synthesis: Yosys chooses how to build the carry chain.
module ripple_adder #(
    parameter WIDTH = 32
) (
    input  wire [WIDTH-1:0] a,
    input  wire [WIDTH-1:0] b,
    input  wire             cin,
    output wire [WIDTH-1:0] sum,
    output wire             cout
);
    assign {cout, sum} = a + b + cin;
endmodule
