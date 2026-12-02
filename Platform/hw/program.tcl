# program.tcl
if { $argc != 1 } {
    puts "Usage: vivado -mode batch -source program.tcl -tclargs <bitstream_file>"
    exit 1
}

set bit_file [lindex $argv 0]

open_hw_manager
set hw_args [list -url localhost:3121]
if {[info exists ::env(PLATFORM_CS_SERVER)] && $::env(PLATFORM_CS_SERVER) ne ""} {
    lappend hw_args -cs_url $::env(PLATFORM_CS_SERVER)
}
connect_hw_server {*}$hw_args
open_hw_target

set device [get_hw_devices xc7a100t_0]
current_hw_device $device

set_property PROGRAM.FILE $bit_file $device
program_hw_devices $device

close_hw_target
disconnect_hw_server
close_hw_manager
