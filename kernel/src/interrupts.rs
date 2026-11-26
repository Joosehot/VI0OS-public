//! Interrupts: our own GDT and IDT, the two 8259 interrupt controllers moved to
//! vectors 32..48, the timer at 100 Hz and the PS/2 keyboard. A CPU exception
//! says what happened and stops the machine, instead of resetting it.
use core::arch::{asm, global_asm};
use core::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering::Relaxed};
use vi0_arch::cpu::{self, IdtEntry};
use vi0_arch::rtc::{self, Time};

pub const TIMER_HZ: u64 = 100;
const TIMER: u64 = 32;
const KEYBOARD: u64 = 33;
/// IRQ 7 can fire with nothing behind it; then it must not be acknowledged.
const SPURIOUS: u64 = 39;
/// What every vector without a stub of its own arrives as.
const UNEXPECTED: u64 = 255;

static TICKS: AtomicU64 = AtomicU64::new(0);
static KEYS: AtomicU64 = AtomicU64::new(0);
static UNEXPECTED_SEEN: AtomicU64 = AtomicU64::new(0);
/// Scancodes from the keyboard interrupt to the shell: one writer, one reader.
static CODES: [AtomicU8; 256] = [const { AtomicU8::new(0) }; 256];
static HEAD: AtomicUsize = AtomicUsize::new(0);
static TAIL: AtomicUsize = AtomicUsize::new(0);
/// The local APIC's registers, when it is there in its memory-mapped mode.
static LAPIC: AtomicUsize = AtomicUsize::new(0);

pub fn outb(port: u16, value: u8) {
    unsafe { asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack)) };
}

pub fn inb(port: u16) -> u8 {
    let v: u8;
    unsafe { asm!("in al, dx", out("al") v, in("dx") port, options(nomem, nostack)) };
    v
}

pub fn outl(port: u16, value: u32) {
    unsafe { asm!("out dx, eax", in("dx") port, in("eax") value, options(nomem, nostack)) };
}

pub fn inl(port: u16) -> u32 {
    let v: u32;
    unsafe { asm!("in eax, dx", out("eax") v, in("dx") port, options(nomem, nostack)) };
    v
}

/// Timer interrupts since `init`.
pub fn ticks() -> u64 {
    TICKS.load(Relaxed)
}

/// Bytes the keyboard has sent since `init`.
pub fn keys() -> u64 {
    KEYS.load(Relaxed)
}

pub fn unexpected() -> u64 {
    UNEXPECTED_SEEN.load(Relaxed)
}

/// What the real-time clock says now; None when it gives no sensible time.
pub fn clock() -> Option<Time> {
    let read = |register: u8| {
        outb(0x70, register);
        inb(0x71)
    };
    let mut last = None;
    for _ in 0..5 {
        // Not while the clock is changing its registers, and twice the same to be sure.
        for _ in 0..100_000 {
            if read(rtc::STATUS_A) & 0x80 == 0 {
                break;
            }
        }
        let time = rtc::decode(rtc::REGISTERS.map(read), read(rtc::STATUS_B));
        if time.is_some() && time == last {
            return time;
        }
        last = time;
    }
    last
}

/// The next scancode the keyboard sent, if any.
pub fn scancode() -> Option<u8> {
    let tail = TAIL.load(Relaxed);
    if tail == HEAD.load(Relaxed) {
        return None;
    }
    let code = CODES[tail % CODES.len()].load(Relaxed);
    TAIL.store(tail.wrapping_add(1), Relaxed);
    Some(code)
}

/// What an interrupt stub leaves on the stack: the registers, the vector, the error
/// code (0 where the CPU gives none), and what the CPU pushed.
#[repr(C)]
pub struct Frame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rbp: u64,
    pub rbx: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub vector: u64,
    pub error: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

// One stub per vector 0..48: it pushes an error code of 0 where the CPU pushes none,
// then the vector, and goes to the common part. That saves every register and the
// FPU/SSE state (Rust code may use SSE), calls `isr_handler(frame)` and returns.
global_asm!(
    r#"
.text
.macro isr_noerr n
isr_\n:
    push 0
    push \n
    jmp isr_common
.endm
.macro isr_err n
isr_\n:
    push \n
    jmp isr_common
.endm
    isr_noerr 0
    isr_noerr 1
    isr_noerr 2
    isr_noerr 3
    isr_noerr 4
    isr_noerr 5
    isr_noerr 6
    isr_noerr 7
    isr_err   8
    isr_noerr 9
    isr_err   10
    isr_err   11
    isr_err   12
    isr_err   13
    isr_err   14
    isr_noerr 15
    isr_noerr 16
    isr_err   17
    isr_noerr 18
    isr_noerr 19
    isr_noerr 20
    isr_err   21
    isr_noerr 22
    isr_noerr 23
    isr_noerr 24
    isr_noerr 25
    isr_noerr 26
    isr_noerr 27
    isr_noerr 28
    isr_err   29
    isr_err   30
    isr_noerr 31
    isr_noerr 32
    isr_noerr 33
    isr_noerr 34
    isr_noerr 35
    isr_noerr 36
    isr_noerr 37
    isr_noerr 38
    isr_noerr 39
    isr_noerr 40
    isr_noerr 41
    isr_noerr 42
    isr_noerr 43
    isr_noerr 44
    isr_noerr 45
    isr_noerr 46
    isr_noerr 47
    isr_noerr 255

isr_common:
    push rax
    push rcx
    push rdx
    push rbx
    push rbp
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    mov rdi, rsp
    mov rbp, rsp
    sub rsp, 512
    and rsp, -16
    fxsave64 [rsp]
    cld
    call isr_handler
    fxrstor64 [rsp]
    mov rsp, rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    pop rdx
    pop rcx
    pop rax
    add rsp, 16
    iretq

.section .rdata,"dr"
.global isr_table
isr_table:
    .quad isr_0, isr_1, isr_2, isr_3, isr_4, isr_5, isr_6, isr_7
    .quad isr_8, isr_9, isr_10, isr_11, isr_12, isr_13, isr_14, isr_15
    .quad isr_16, isr_17, isr_18, isr_19, isr_20, isr_21, isr_22, isr_23
    .quad isr_24, isr_25, isr_26, isr_27, isr_28, isr_29, isr_30, isr_31
    .quad isr_32, isr_33, isr_34, isr_35, isr_36, isr_37, isr_38, isr_39
    .quad isr_40, isr_41, isr_42, isr_43, isr_44, isr_45, isr_46, isr_47
    .quad isr_255
.text
"#
);

extern "C" {
    static isr_table: [u64; 49];
}

fn end_of_interrupt(irq: u8) {
    if irq >= 8 {
        outb(0xA0, 0x20);
    }
    outb(0x20, 0x20);
}

#[no_mangle]
extern "sysv64" fn isr_handler(f: &mut Frame) {
    match f.vector {
        TIMER => {
            TICKS.fetch_add(1, Relaxed);
            end_of_interrupt(0);
        }
        KEYBOARD => {
            let code = inb(0x60);
            let head = HEAD.load(Relaxed);
            // A full buffer drops the newest byte: nobody types 256 keys in 10 ms.
            if head.wrapping_sub(TAIL.load(Relaxed)) < CODES.len() {
                CODES[head % CODES.len()].store(code, Relaxed);
                HEAD.store(head.wrapping_add(1), Relaxed);
            }
            KEYS.fetch_add(1, Relaxed);
            end_of_interrupt(1);
        }
        SPURIOUS => {
            // In service register of the first controller: bit 7 set means it was real.
            outb(0x20, 0x0B);
            if inb(0x20) & 0x80 != 0 {
                end_of_interrupt(7);
            }
        }
        34..=47 => end_of_interrupt((f.vector - 32) as u8),
        UNEXPECTED => {
            UNEXPECTED_SEEN.fetch_add(1, Relaxed);
            let lapic = LAPIC.load(Relaxed);
            if lapic != 0 {
                // SAFETY: the local APIC's end-of-interrupt register.
                unsafe { ((lapic + 0xB0) as *mut u32).write_volatile(0) };
            }
        }
        _ => crate::exception(f),
    }
}

static mut GDT: [u64; 7] = [0; 7];
const NO_GATE: IdtEntry = IdtEntry { offset_low: 0, selector: 0, ist: 0, type_attr: 0, offset_mid: 0, offset_high: 0, reserved: 0 };
static mut IDT: [IdtEntry; 256] = [NO_GATE; 256];

/// The operand of lgdt and lidt.
#[repr(C, packed)]
struct TablePointer {
    limit: u16,
    base: u64,
}

fn wait() {
    // A write to an unused port: time for an old controller to take a command.
    outb(0x80, 0);
}

fn read_msr(msr: u32) -> u64 {
    let (lo, hi): (u32, u32);
    unsafe { asm!("rdmsr", in("ecx") msr, out("eax") lo, out("edx") hi, options(nomem, nostack)) };
    (hi as u64) << 32 | lo as u64
}

/// Waits until the keyboard controller takes a byte (or gives up: no controller).
fn ps2_ready_to_write() {
    for _ in 0..100_000 {
        if inb(0x64) & 2 == 0 {
            return;
        }
    }
}

fn ps2_read() -> Option<u8> {
    for _ in 0..100_000 {
        if inb(0x64) & 1 != 0 {
            return Some(inb(0x60));
        }
    }
    None
}

/// Takes the machine's interrupts over. Call once, with interrupts as the firmware left
/// them; returns with interrupts on.
///
/// # Safety
/// Boot services must be gone: from here on the tables of the firmware are not used.
pub unsafe fn init() {
    asm!("cli", options(nomem, nostack));

    // Our own segments: the firmware's table lies in memory we will hand out.
    let gdt = core::ptr::addr_of_mut!(GDT);
    *gdt = cpu::gdt(0);
    let pointer = TablePointer { limit: (core::mem::size_of::<[u64; 7]>() - 1) as u16, base: gdt as u64 };
    asm!(
        "lgdt [{p}]",
        "push {code}",
        "lea {tmp}, [rip + 2f]",
        "push {tmp}",
        "retfq",
        "2:",
        "mov ds, {data:x}",
        "mov es, {data:x}",
        "mov ss, {data:x}",
        "mov fs, {data:x}",
        "mov gs, {data:x}",
        p = in(reg) &pointer,
        code = in(reg) cpu::KERNEL_CODE as u64,
        data = in(reg) cpu::KERNEL_DATA as u64,
        tmp = out(reg) _,
    );

    let idt = core::ptr::addr_of_mut!(IDT);
    let stubs = &*core::ptr::addr_of!(isr_table);
    for v in 0..256 {
        // Interrupt gates: the CPU turns interrupts off on the way in.
        (*idt)[v] = IdtEntry::new(stubs[v.min(48)], cpu::KERNEL_CODE, 0, 0, false);
    }
    let pointer = TablePointer { limit: (core::mem::size_of::<[IdtEntry; 256]>() - 1) as u16, base: idt as u64 };
    asm!("lidt [{p}]", p = in(reg) &pointer, options(nostack));

    // The two 8259 controllers: start, vectors 32 and 40, how they are chained, 8086 mode.
    for (port, vector, chain) in [(0x20u16, 32u8, 4u8), (0xA0, 40, 2)] {
        outb(port, 0x11);
        wait();
        outb(port + 1, vector);
        wait();
        outb(port + 1, chain);
        wait();
        outb(port + 1, 0x01);
        wait();
    }
    // Only the timer (IRQ 0) and the keyboard (IRQ 1) are let through.
    outb(0x21, 0xFC);
    outb(0xA1, 0xFF);

    // The local APIC passes the 8259's interrupts through (LINT0 as ExtINT), takes NMI on
    // LINT1, and its own timer, which the firmware may have used, is masked.
    let base = read_msr(0x1B);
    if base & (1 << 11) != 0 && base & (1 << 10) == 0 {
        let lapic = (base & 0xFFFF_F000) as usize;
        LAPIC.store(lapic, Relaxed);
        let reg = |offset: usize| (lapic + offset) as *mut u32;
        reg(0x320).write_volatile(0x0001_0000);
        reg(0xF0).write_volatile(reg(0xF0).read_volatile() | 0x1FF);
        reg(0x350).write_volatile(0x700);
        reg(0x360).write_volatile(0x400);
    }

    // The timer chip: channel 0, square wave, 1 193 182 Hz divided down to TIMER_HZ.
    let divisor = (1_193_182 / TIMER_HZ) as u16;
    outb(0x43, 0x36);
    outb(0x40, divisor as u8);
    outb(0x40, (divisor >> 8) as u8);

    // The keyboard controller: empty it, turn the keyboard's port on, and in its
    // configuration byte turn on the interrupt and the translation to scancode set 1.
    // A machine without the controller answers with ones: then there is nothing to set up
    // (a USB keyboard needs a driver VO does not have yet).
    if inb(0x64) == 0xFF {
        asm!("sti", options(nomem, nostack));
        return;
    }
    for _ in 0..1000 {
        if inb(0x64) & 1 == 0 {
            break;
        }
        inb(0x60);
    }
    ps2_ready_to_write();
    outb(0x64, 0xAE);
    ps2_ready_to_write();
    outb(0x64, 0x20);
    let config = (ps2_read().unwrap_or(0x45) | 0x41) & !0x10;
    ps2_ready_to_write();
    outb(0x64, 0x60);
    ps2_ready_to_write();
    outb(0x60, config);
    // "Start sending keys." Its answer (0xFA) arrives as an interrupt and types nothing.
    ps2_ready_to_write();
    outb(0x60, 0xF4);

    asm!("sti", options(nomem, nostack));
}
