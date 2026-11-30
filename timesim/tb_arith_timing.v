`timescale 1ns/1ps

// Timing simulation of the arithmetic units (devices 5-7) with gate delays.
//
// Reads vectors "a b sum diff product" (hex, one per line, expected values from
// the gateway's Python models), applies one vector every PERIOD ns to all three
// units at once, and checks each output at the end of the period. For every
// vector it logs, per unit, the settle time (last output change after the
// inputs changed) and the number of distinct output changes (1 = clean,
// more = glitches while the carries ripple).
//
// plusargs: +vectors=<file> +log=<file> +vcd=<file>
module tb_arith_timing;
    parameter real PERIOD = 20.0;  // ns per vector; must exceed the slowest settle time

    reg  [31:0] a, b;
    wire [31:0] sum, diff, product;
    wire        add_cout;

    ripple_adder      #(.WIDTH(32)) u_add (.a(a), .b(b), .cin(1'b0), .sum(sum), .cout(add_cout));
    ripple_subtractor #(.WIDTH(32)) u_sub (.a(a), .b(b), .diff(diff));
    array_multiplier  #(.WIDTH(32)) u_mul (.a(a), .b(b), .product(product));

    // Carry chain of the adder, c[i] = carry into bit i, for the waveform.
`ifndef NETLIST  // a synthesized netlist has no carry chain named c
    wire [32:0] add_carry = u_add.c;
`endif

    integer   vec_idx;      // index of the vector being applied (shown in the waveform)
    reg       checked;      // pulses when outputs are sampled
    reg       mismatch;     // high for a period whose outputs were wrong

    realtime  t_apply, t_sum, t_diff, t_prod;
    integer   n_sum, n_diff, n_prod;

    always @(sum)     if ($realtime != t_sum)  begin t_sum  = $realtime; n_sum  = n_sum  + 1; end
    always @(diff)    if ($realtime != t_diff) begin t_diff = $realtime; n_diff = n_diff + 1; end
    always @(product) if ($realtime != t_prod) begin t_prod = $realtime; n_prod = n_prod + 1; end

    function real settle(input realtime t_last, input integer n);
        settle = (n == 0) ? 0.0 : t_last - t_apply;
    endfunction

    reg [1023:0] vec_file, log_file, vcd_file;
    integer fd, log, got, errors, count;
    reg [31:0] va, vb, e_sum, e_diff, e_prod;
    real s_sum, s_diff, s_prod, max_sum, max_diff, max_prod;

    initial begin
        if (!$value$plusargs("vectors=%s", vec_file)) vec_file = "vectors.hex";
        if (!$value$plusargs("log=%s", log_file))     log_file = "timing.csv";
        if (!$value$plusargs("vcd=%s", vcd_file))     vcd_file = "arith_timing.vcd";

        $dumpfile(vcd_file);
        $dumpvars(1, tb_arith_timing);

        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FATAL: cannot open %0s", vec_file);
            $finish;
        end
        log = $fopen(log_file, "w");
        $fdisplay(log, "idx,a,b,sum,diff,product,ok,settle_add_ns,changes_add,settle_sub_ns,changes_sub,settle_mul_ns,changes_mul");

        errors = 0; count = 0; vec_idx = -1; checked = 0; mismatch = 0;
        max_sum = 0; max_diff = 0; max_prod = 0;
        t_sum = -1; t_diff = -1; t_prod = -1;
        a = 32'd0; b = 32'd0;
        #(PERIOD);  // let the all-zero reset state settle before the first vector

        while (!$feof(fd)) begin
            got = $fscanf(fd, "%h %h %h %h %h\n", va, vb, e_sum, e_diff, e_prod);
            if (got == 5) begin
                vec_idx = count;
                n_sum = 0; n_diff = 0; n_prod = 0;
                mismatch = 0;
                t_apply = $realtime;
                a = va; b = vb;

                #(PERIOD - 0.001);
                checked = 1;
                s_sum = settle(t_sum, n_sum); s_diff = settle(t_diff, n_diff); s_prod = settle(t_prod, n_prod);
                if (s_sum > max_sum)   max_sum = s_sum;
                if (s_diff > max_diff) max_diff = s_diff;
                if (s_prod > max_prod) max_prod = s_prod;
                if (sum !== e_sum || diff !== e_diff || product !== e_prod) begin
                    mismatch = 1;
                    errors = errors + 1;
                    $display("MISMATCH vector %0d: a=%h b=%h  sum %h/%h  diff %h/%h  product %h/%h",
                             count, va, vb, sum, e_sum, diff, e_diff, product, e_prod);
                end
                $fdisplay(log, "%0d,%h,%h,%h,%h,%h,%0d,%0.3f,%0d,%0.3f,%0d,%0.3f,%0d",
                          count, va, vb, sum, diff, product, !mismatch,
                          s_sum, n_sum, s_diff, n_diff, s_prod, n_prod);
                #0.001;
                checked = 0;
                count = count + 1;
            end
        end

        $display("timesim: %0d vectors, %0d mismatches, worst settle add %0.3f ns, sub %0.3f ns, mul %0.3f ns (period %0.1f ns)",
                 count, errors, max_sum, max_diff, max_prod, PERIOD);
        $fclose(fd);
        $fclose(log);
        #(PERIOD / 4);
        $finish;
    end
endmodule
