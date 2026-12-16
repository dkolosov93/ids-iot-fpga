# Vivado 2025.2 (build PC): KV260 block design around the exported pl_trees HLS IP -> bitstream + XSA.
#   PLT_BUILD=multi PLT_MHZ=300 PLT_IP=<dir with component.xml> vivado -mode batch -source build_bit.tcl
# PS: kv260_som preset; kernel control on M_AXI_HPM0_FPD, its two m_axi masters into S_AXI_HP0_FPD (128 bit, the AFI
# setting the FINN overlays use, so the same mkoverlay packaging applies); everything on pl_clk0 = PLT_MHZ.
set build $::env(PLT_BUILD)
set mhz   $::env(PLT_MHZ)
set ip    [file normalize $::env(PLT_IP)]
set name  pltrees_${build}_${mhz}[expr {[info exists ::env(PLT_EXPLORE)] && $::env(PLT_EXPLORE) ? "_x" : ""}]

create_project $name vivado_$name -part xck26-sfvc784-2LV-c -force
set_property board_part xilinx.com:kv260_som:part0:1.4 [current_project]
set_property ip_repo_paths $ip [current_project]
update_ip_catalog
create_bd_design design_1

create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells ps]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0} \
  CONFIG.PSU__USE__S_AXI_GP2 {1} CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
  CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $mhz] [get_bd_cells ps]

create_bd_cell -type ip -vlnv [lindex [get_ipdefs -filter {NAME == pl_trees}] 0] plt
apply_bd_automation -rule xilinx.com:bd_rule:axi4 -config {Clk_master {/ps/pl_clk0} Clk_slave {/ps/pl_clk0} \
  Clk_xbar {/ps/pl_clk0} Master {/ps/M_AXI_HPM0_FPD} Slave {/plt/s_axi_control} ddr_seg {Auto} \
  intc_ip {New AXI SmartConnect} master_apm {0}} [get_bd_intf_pins plt/s_axi_control]
# both masters -> one SmartConnect -> HP0 (explicit: the automation rule finds no slave for an HLS master pin)
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 sc_hp0
set_property CONFIG.NUM_SI {2} [get_bd_cells sc_hp0]
connect_bd_intf_net [get_bd_intf_pins plt/m_axi_gmem0] [get_bd_intf_pins sc_hp0/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins plt/m_axi_gmem1] [get_bd_intf_pins sc_hp0/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins sc_hp0/M00_AXI] [get_bd_intf_pins ps/S_AXI_HP0_FPD]
connect_bd_net [get_bd_pins ps/pl_clk0] [get_bd_pins sc_hp0/aclk] [get_bd_pins ps/saxihp0_fpd_aclk]
connect_bd_net [get_bd_pins plt/ap_rst_n] [get_bd_pins sc_hp0/aresetn]
assign_bd_address
validate_bd_design
save_bd_design
make_wrapper -files [get_files design_1.bd] -top
add_files -norecurse [glob vivado_$name/$name.gen/sources_1/bd/design_1/hdl/design_1_wrapper.v]
set_property top design_1_wrapper [current_fileset]

# PLT_EXPLORE=1: Performance_Explore + post-route phys_opt (timing closure only; the design is unchanged)
if {[info exists ::env(PLT_EXPLORE)] && $::env(PLT_EXPLORE)} {
  set_property strategy Performance_Explore [get_runs impl_1]
  set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true [get_runs impl_1]
}
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
report_timing_summary -file $name.timing.rpt
report_utilization -file $name.util.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "PLT_RESULT name=$name wns=$wns"
write_hw_platform -fixed -include_bit -force -file $name.xsa
exit
