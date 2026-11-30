// Gate propagation delays for the timing simulation (timescale 1ns/1ps).
// Illustrative values for a generic standard-cell process, not from a real
// cell library: change them here and every unit picks them up.
`ifndef GATE_DELAYS_VH
`define GATE_DELAYS_VH
`define T_XOR 0.030
`define T_AND 0.020
`define T_OR  0.020
`define T_NOT 0.010
`endif
