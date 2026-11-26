//! Links the driver against the Windows kernel: the newest Windows Driver Kit's
//! kernel libraries, no C runtime, the driver's entry point.
use std::path::PathBuf;

fn main() {
    let kits = PathBuf::from(std::env::var("ProgramFiles(x86)").unwrap_or_else(|_| "C:\\Program Files (x86)".into())).join("Windows Kits\\10\\Lib");
    let mut versions: Vec<PathBuf> = std::fs::read_dir(&kits)
        .map(|d| d.flatten().map(|e| e.path().join("km\\x64")).filter(|p| p.join("ntoskrnl.lib").exists()).collect())
        .unwrap_or_default();
    versions.sort();
    let Some(km) = versions.pop() else {
        panic!("no kernel libraries under {}: install the Windows Driver Kit (winget install Microsoft.WindowsWDK.10.0.26100)", kits.display());
    };
    println!("cargo:rustc-link-search=native={}", km.display());
    // wdmsec is built with stack checks: their kernel support, and the entry point that sets them up.
    for lib in ["ntoskrnl", "hal", "wdmsec", "BufferOverflowFastFailK"] {
        println!("cargo:rustc-link-lib=static={lib}");
    }
    for arg in ["/NODEFAULTLIB", "/SUBSYSTEM:NATIVE", "/DRIVER", "/ENTRY:GsDriverEntry", "/NXCOMPAT", "/DYNAMICBASE", "/MANIFEST:NO"] {
        println!("cargo:rustc-link-arg-bins={arg}");
    }
}
