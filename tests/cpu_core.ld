ENTRY(_start)
MEMORY {
  DDR (rwx) : ORIGIN = 0x60000000, LENGTH = 0x00400000
}
SECTIONS {
  .text : {
    *(.text.boot)
    *(.text*)
  } > DDR
  .rodata : ALIGN(32) {
    *(.rodata*)
  } > DDR
  .data : ALIGN(32) {
    *(.data*)
    *(.sdata*)
  } > DDR
  .bss : ALIGN(32) {
    __bss_start = .;
    *(.bss*)
    *(.sbss*)
    *(COMMON)
    __bss_end = .;
  } > DDR
  . = ALIGN(32);
  _stack_top = 0x603F0000;
}
