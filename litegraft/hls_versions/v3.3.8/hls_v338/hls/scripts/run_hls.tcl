# Vitis HLS 2020.2 -- LiteGRAFT v2 shared-engine accelerator (lg_accel_top)
# Run from the hls/ directory:
#   HLS_STEP=csim   vitis_hls -f scripts/run_hls.tcl  # 25 randomised per-op tests
#   HLS_STEP=csimfull vitis_hls -f scripts/run_hls.tcl  # whole program, ../generated_small
#   HLS_STEP=csynth vitis_hls -f scripts/run_hls.tcl
#   HLS_STEP=cosim  vitis_hls -f scripts/run_hls.tcl  # csynth + RTL cosim of whole program (small res)
#   HLS_STEP=export vitis_hls -f scripts/run_hls.tcl  # after csynth: IP catalog for Vivado
#   HLS_STEP=impl   vitis_hls -f scripts/run_hls.tcl  # after csynth: Vivado place & route, real timing
#   HLS_CLK=4 HLS_STEP=csynth vitis_hls -f scripts/run_hls.tcl  # 250 MHz build (project lg_accel_4ns)
# generated_small: python3 ../tools/lg_program.py --height 32 --width 96 --out ../generated_small
set step csim
if {[info exists ::env(HLS_STEP)]} {set step $::env(HLS_STEP)}
# Pipeline style (config_compile -pipeline_style, Vitis HLS 2020.2: stp | frp).
# frp = free-running pipelines: no global stall-enable net, so the 30k+ fanout
# of ap_block_pp0_stage0 in pw_stage/dw3_rows goes away (costs some FFs).
set pstyle stp
if {[info exists ::env(HLS_PIPE_STYLE)]} {set pstyle $::env(HLS_PIPE_STYLE)}
# v3.3.5: clock target in ns (HLS_CLK=4 -> 250 MHz build, own project dir).
# Clock uncertainty stays at 27% of the period (1.35 ns at 5 ns).
set clk 5.0
if {[info exists ::env(HLS_CLK)]} {set clk $::env(HLS_CLK)}
set clkname [string map {. p} [format %g $clk]]
set proj lg_accel_${clkname}ns
if {$pstyle ne "stp"} {set proj lg_accel_${clkname}ns_$pstyle}
set cf "-std=c++11"
# absolute path: csim and cosim run from different sub-directories
set gen [file normalize ../generated_small]
# full-size C-sim:  HLS_GEN=../generated_full HLS_STEP=csimfull vitis_hls -f scripts/run_hls.tcl
if {[info exists ::env(HLS_GEN)]} {set gen [file normalize $::env(HLS_GEN)]}

if {$step eq "export" || $step eq "impl"} {
    # reuse the csynth result in $proj/solution1 (run HLS_STEP=csynth first)
    open_project $proj
    open_solution solution1
    if {$step eq "impl"} {
        # out-of-context Vivado synthesis + place + route at the solution clock
        # (5 ns); phys_opt replicates the high-fanout pipeline-enable nets
        config_export -format ip_catalog -rtl verilog -vivado_optimization_level 2 \
            -vivado_phys_opt all -vivado_report_level 2
        export_design -flow impl -rtl verilog -format ip_catalog
    } else {
        export_design -format ip_catalog -rtl verilog
    }
    exit
}
open_project -reset $proj
set_top lg_accel_top
if {$step eq "cosim"} {
    # LG_COSIM only shrinks the m_axi depths (cosim memory model); RTL is unchanged
    add_files src/lg_accel.cpp -cflags "$cf -DLG_COSIM"
} else {
    add_files src/lg_accel.cpp -cflags $cf
}
if {$step eq "cosim"} {
    add_files -tb tb/tb_full.cpp -cflags "$cf -DLG_COSIM"
} elseif {$step eq "csimfull"} {
    add_files -tb tb/tb_full.cpp -cflags $cf
} else {
    add_files -tb tb/tb_ops.cpp -cflags $cf
}
add_files -tb tb/ref_model.cpp -cflags $cf
open_solution -reset solution1 -flow_target vivado
set_part {xczu9eg-ffvb1156-2-e}
create_clock -period $clk -name default
set_clock_uncertainty [format %.3f [expr {$clk * 0.27}]]
config_compile -pipeline_style $pstyle
config_interface -m_axi_addr64=true -m_axi_alignment_byte_size 32 -m_axi_max_widen_bitwidth 256
if {$step eq "csim"}     {csim_design}
if {$step eq "csimfull"} {csim_design -argv $gen}
if {$step eq "csynth"}   {csynth_design}
if {$step eq "cosim"}    {csynth_design; cosim_design -rtl verilog -tool xsim -argv $gen}
exit
