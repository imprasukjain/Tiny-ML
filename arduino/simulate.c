// Exercise an ATmega328P with simavr. stdin is a stream of 784-byte frames.
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <sim_avr.h>
#include <sim_elf.h>
#include <avr_uart.h>
static int ready;
static void uart(avr_irq_t *irq, uint32_t value, void *param) {
    static char line[128];
    static unsigned pos;
    if (value=='\n') {
        line[pos]=0;
        if (!strcmp(line,"READY")) ready=1;
        else puts(line);
        pos=0;
    } else if (value!='\r' && pos<sizeof(line)-1) line[pos++]=(char)value;
}
int main(int argc,char **argv) {
    elf_firmware_t fw={0};
    if (argc!=2 || elf_read_firmware(argv[1],&fw)<0) return 2;
    avr_t *cpu=avr_make_mcu_by_name("atmega328p");
    avr_init(cpu);
    cpu->frequency=16000000;
    avr_load_firmware(cpu,&fw);
    uint32_t flags=0;
    avr_ioctl(cpu,AVR_IOCTL_UART_SET_FLAGS('0'),&flags);
    avr_irq_register_notify(avr_io_getirq(cpu,AVR_IOCTL_UART_GETIRQ('0'),UART_IRQ_OUTPUT),uart,NULL);
    avr_irq_t *rx=avr_io_getirq(cpu,AVR_IOCTL_UART_GETIRQ('0'),UART_IRQ_INPUT);
    unsigned low=cpu->ramend;
    uint8_t frame[784];
    unsigned sent=784;
    uint64_t when=0,deadline=cpu->frequency*5;
    for (;;) {
        int status=avr_run(cpu);
        if (cpu->cycle>deadline || status==cpu_Crashed || status==cpu_Done) return 3;
        unsigned sp=cpu->data[R_SPL]+256U*cpu->data[R_SPH];
        if (sp>=0x100 && sp<low) low=sp;
        if (ready) {
            ready=0;
            if (fread(frame,1,sizeof frame,stdin)!=sizeof frame) break;
            deadline=cpu->cycle+cpu->frequency*5;
            sent=0;
            when=cpu->cycle+16000;
        }
        if (sent<784 && cpu->cycle>=when) {
            avr_raise_irq(rx,frame[sent++]);
            when=cpu->cycle+1600;
        }
    }
    printf("Max observed stack depth %u bytes\n",cpu->ramend-low);
    avr_terminate(cpu);
}
