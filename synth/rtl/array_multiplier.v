// Behavioural 32-bit multiplier (device 7): the low 32 bits of a * b, which are the
// same for signed and unsigned operands, so this is int32 multiply.
module array_multiplier #(
    parameter WIDTH = 32
) (
    input  wire [WIDTH-1:0] a,
    input  wire [WIDTH-1:0] b,
    output wire [WIDTH-1:0] product
);
    assign product = a * b;
endmodule
