use std::collections::BTreeMap;
use vi0_arch::pci::*;

struct Mock(BTreeMap<(u8, u8, u8, u8), u32>);
impl ConfigSpace for Mock {
    fn read32(&mut self, b: u8, d: u8, f: u8, o: u8) -> u32 {
        *self.0.get(&(b, d, f, o)).unwrap_or(&0xFFFF_FFFF)
    }
}

fn dev(bars: [u32; 6]) -> PciDevice {
    PciDevice { bus: 0, device: 0, function: 0, vendor: 0x10DE, device_id: 0x2786, class: 0x03, subclass: 0, prog_if: 0, header_type: 0, bars }
}

#[test]
fn address_and_names() {
    assert_eq!(config_address(1, 2, 3, 0x10), 0x8001_1310);
    assert_eq!(class_name(0x03, 0x02), "3D controller");
    assert_eq!(class_name(0x77, 0x01), "Unknown device");
}

#[test]
fn bars_decode() {
    let g = dev([0x0000_000C, 0x60, 0, 0, 0, 0]);
    assert_eq!(bar(&g, 0), Some(Bar::Memory { address: 0x0000_0060_0000_0000, prefetchable: true, is64: true }));
    assert_eq!(bar(&g, 1), None);
    assert_eq!(bar(&g, 9), None);
    assert_eq!(bar(&dev([0xC001, 0, 0, 0, 0, 0]), 0), Some(Bar::Io { port: 0xC000 }));
    assert!(is_nvidia_gpu(&g));
    assert!(!is_nvme(&g));
}

#[test]
fn enumerate_bus() {
    let mut m = BTreeMap::new();
    let mut add = |b: u8, d: u8, f: u8, id: u32, class: u32, ht: u32, bar0: u32, bar1: u32| {
        m.insert((b, d, f, 0), id);
        m.insert((b, d, f, 8), class << 24);
        m.insert((b, d, f, 0x0C), ht << 16);
        m.insert((b, d, f, 0x10), bar0);
        m.insert((b, d, f, 0x14), bar1);
    };
    add(0, 0, 0, 0x1234_8086, 0x06, 0, 0, 0);
    add(0, 2, 0, 0x0001_8086, 0x0C, 0x80, 0, 0);
    add(0, 2, 1, 0x0002_8086, 0x0C, 0x00, 0, 0);
    add(1, 0, 0, 0x2786_10DE, 0x03, 0, 0xC, 0x60);
    let v = enumerate(&mut Mock(m));
    let at: Vec<_> = v.iter().map(|d| (d.bus, d.device, d.function)).collect();
    assert_eq!(at, vec![(0, 0, 0), (0, 2, 0), (0, 2, 1), (1, 0, 0)]);
    assert!(is_nvidia_gpu(&v[3]));
    assert_eq!(bar(&v[3], 0), Some(Bar::Memory { address: 0x60_0000_0000, prefetchable: true, is64: true }));
}
