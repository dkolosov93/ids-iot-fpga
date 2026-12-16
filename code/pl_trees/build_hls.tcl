# Vitis HLS 2025.2 (build PC):  cd <dir with pl_trees.{h,cpp}, tb.cpp>; \
#   PLT_BUILD=multi PLT_CLK=3.33 PLT_STEPS=csim,csynth PLT_TB="image.u64 bins.u16 pred.i32 20 2000" \
#   vitis-run --mode hls --tcl build_hls.tcl
# PLT_BUILD multi = 32 engines x 8192 words, single = 1 engine x 262144 words (pl_trees.h).
set build [expr {[info exists ::env(PLT_BUILD)] ? $::env(PLT_BUILD) : "multi"}]
set clk   [expr {[info exists ::env(PLT_CLK)] ? $::env(PLT_CLK) : "3.33"}]
set steps [split [expr {[info exists ::env(PLT_STEPS)] ? $::env(PLT_STEPS) : "csynth"}] ,]
set tb    [expr {[info exists ::env(PLT_TB)] ? $::env(PLT_TB) : ""}]
# clock uncertainty (ns): more makes HLS register more; v3 at the default 0.9 missed 300 MHz by 1.4 ns in Vivado
set unc   [expr {[info exists ::env(PLT_UNC)] ? $::env(PLT_UNC) : ""}]
if {$build eq "multi"} { set defs "-DENGINES=32 -DDEPTH=8192 -DMAX_ROOTS=512" } else { set defs "-DENGINES=1 -DDEPTH=262144 -DMAX_ROOTS=2 -DMEM_LAT3" }

open_project -reset pl_trees_${build}
set_top pl_trees
add_files pl_trees.cpp -cflags "$defs"
add_files -tb tb.cpp -cflags "$defs"
open_solution -reset sol_[string map {. _} $clk] -flow_target vivado
set_part xck26-sfvc784-2LV-c
create_clock -period $clk -name default
if {$unc ne ""} { set_clock_uncertainty $unc }
if {[lsearch $steps csim] >= 0} { csim_design -argv $tb }
if {[lsearch $steps csynth] >= 0} { csynth_design }
if {[lsearch $steps export] >= 0} { export_design -format ip_catalog -vendor ids -library pl_trees -version 1.0 }
exit
