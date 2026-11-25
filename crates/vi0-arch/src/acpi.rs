//! ACPI table parsing from byte slices: RSDP, SDT headers, XSDT/RSDT, MADT.
#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcpiError {
    TooShort,
    BadSignature,
    BadChecksum,
    BadLength,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rsdp {
    pub revision: u8,
    pub oem_id: String,
    pub rsdt: u32,
    pub xsdt: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdtHeader {
    pub signature: [u8; 4],
    pub length: u32,
    pub revision: u8,
    pub oem_id: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Madt {
    pub local_apic: u64,
    pub cpus: Vec<u8>,
    pub io_apics: Vec<(u8, u32, u32)>,
    pub overrides: Vec<(u8, u32, u16)>,
}

pub fn checksum_ok(bytes: &[u8]) -> bool {
    bytes.iter().fold(0u8, |a, &b| a.wrapping_add(b)) == 0
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u32_at(b, o) as u64 | (u32_at(b, o + 4) as u64) << 32
}

fn oem(b: &[u8]) -> String {
    String::from_utf8_lossy(b)
        .trim_end_matches(|c| c == ' ' || c == '\0')
        .to_string()
}

pub fn parse_rsdp(bytes: &[u8]) -> Result<Rsdp, AcpiError> {
    if bytes.len() < 20 {
        return Err(AcpiError::TooShort);
    }
    if &bytes[0..8] != b"RSD PTR " {
        return Err(AcpiError::BadSignature);
    }
    if !checksum_ok(&bytes[0..20]) {
        return Err(AcpiError::BadChecksum);
    }
    let revision = bytes[15];
    let mut xsdt = 0;
    if revision >= 2 {
        if bytes.len() < 36 {
            return Err(AcpiError::TooShort);
        }
        let len = u32_at(bytes, 20) as usize;
        if bytes.len() < len {
            return Err(AcpiError::TooShort);
        }
        if len < 36 {
            return Err(AcpiError::BadLength);
        }
        if !checksum_ok(&bytes[..len]) {
            return Err(AcpiError::BadChecksum);
        }
        xsdt = u64_at(bytes, 24);
    }
    Ok(Rsdp { revision, oem_id: oem(&bytes[9..15]), rsdt: u32_at(bytes, 16), xsdt })
}

pub fn parse_header(bytes: &[u8]) -> Result<SdtHeader, AcpiError> {
    if bytes.len() < 36 {
        return Err(AcpiError::TooShort);
    }
    let length = u32_at(bytes, 4);
    if (bytes.len() as u64) < length as u64 {
        return Err(AcpiError::TooShort);
    }
    if length < 36 {
        return Err(AcpiError::BadLength);
    }
    if !checksum_ok(&bytes[..length as usize]) {
        return Err(AcpiError::BadChecksum);
    }
    let mut signature = [0u8; 4];
    signature.copy_from_slice(&bytes[0..4]);
    Ok(SdtHeader { signature, length, revision: bytes[8], oem_id: oem(&bytes[10..16]) })
}

fn table<'a>(bytes: &'a [u8], sig: &[u8; 4]) -> Result<&'a [u8], AcpiError> {
    let h = parse_header(bytes)?;
    if &h.signature != sig {
        return Err(AcpiError::BadSignature);
    }
    Ok(&bytes[..h.length as usize])
}

pub fn xsdt_entries(bytes: &[u8]) -> Result<Vec<u64>, AcpiError> {
    let t = table(bytes, b"XSDT")?;
    Ok(t[36..].chunks_exact(8).map(|c| u64_at(c, 0)).collect())
}

pub fn rsdt_entries(bytes: &[u8]) -> Result<Vec<u32>, AcpiError> {
    let t = table(bytes, b"RSDT")?;
    Ok(t[36..].chunks_exact(4).map(|c| u32_at(c, 0)).collect())
}

pub fn parse_madt(bytes: &[u8]) -> Result<Madt, AcpiError> {
    let t = table(bytes, b"APIC")?;
    if t.len() < 44 {
        return Err(AcpiError::BadLength);
    }
    let mut m = Madt { local_apic: u32_at(t, 36) as u64, ..Madt::default() };
    let mut o = 44;
    while o + 2 <= t.len() {
        let len = t[o + 1] as usize;
        if len < 2 || o + len > t.len() {
            break;
        }
        let e = &t[o..o + len];
        match e[0] {
            0 if len >= 8 => {
                if u32_at(e, 4) & 3 != 0 {
                    m.cpus.push(e[3]);
                }
            }
            1 if len >= 12 => m.io_apics.push((e[2], u32_at(e, 4), u32_at(e, 8))),
            2 if len >= 10 => m.overrides.push((e[3], u32_at(e, 4), u16_at(e, 8))),
            5 if len >= 12 => m.local_apic = u64_at(e, 4),
            _ => {}
        }
        o += len;
    }
    Ok(m)
}
