`timescale 1ns/1ps

// one unit per simulation; UNIT 0 add, 1 sub, 2 mul
module tb_unit;
    parameter integer UNIT = 0;
    parameter real PERIOD = 20.0;  // ns per vector

    reg  [31:0] a, b;
    wire [31:0] y;

    generate
        if (UNIT == 0) begin : add
            ripple_adder #(.WIDTH(32)) dut (.a(a), .b(b), .cin(1'b0), .sum(y), .cout());
        end else if (UNIT == 1) begin : sub
            ripple_subtractor #(.WIDTH(32)) dut (.a(a), .b(b), .diff(y));
        end else begin : mul
            array_multiplier #(.WIDTH(32)) dut (.a(a), .b(b), .product(y));
        end
    endgenerate

    reg [1023:0] vec_file, log_file, vcd_file;
    integer fd, log, got, count, errors;
    reg [31:0] va, vb, want;

    initial begin
        if (!$value$plusargs("vectors=%s", vec_file)) vec_file = "vectors.hex";
        if (!$value$plusargs("log=%s", log_file))     log_file = "out.hex";
        if ($value$plusargs("vcd=%s", vcd_file)) begin
            $dumpfile(vcd_file);
            $dumpvars(1, tb_unit);
        end

        fd = $fopen(vec_file, "r");
        if (fd == 0) begin
            $display("FATAL: cannot open %0s", vec_file);
            $finish;
        end
        log = $fopen(log_file, "w");

        count = 0; errors = 0;
        a = 32'd0; b = 32'd0;
        #(PERIOD);  // settle reset state

        while (!$feof(fd)) begin
            got = $fscanf(fd, "%h %h %h\n", va, vb, want);
            if (got == 3) begin
                a = va; b = vb;
                #(PERIOD);
                if (y !== want) begin
                    errors = errors + 1;
                    $display("MISMATCH vector %0d: a=%h b=%h got %h want %h", count, va, vb, y, want);
                end
                $fdisplay(log, "%h", y);
                count = count + 1;
            end
        end

        $fclose(fd);
        $fclose(log);
        $finish;
    end
endmodule
