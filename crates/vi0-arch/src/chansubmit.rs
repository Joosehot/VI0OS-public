//! Handing the card a job: the doorbell that tells it a channel's GP_PUT moved, and
//! waiting until GP_GET catches up. As nouveau's tu102_chan_start (fifo_tu102.c)
//! rings it, with the usermode block of tu102_vfn (vfn_tu102.c) and the handle of
//! tu102_chan_doorbell_handle, which rm_ga1xx.c selects under GSP-RM.

use alloc::string::String;
use core::fmt;

/// The usermode block: vfn base 0xb80000 (tu102_vfn_new) + user 0x030000 (tu102_vfn.user).
pub const USERMODE: u32 = 0x00BB_0000;
/// The doorbell register: usermode + 0x0090, as tu102_chan_start writes it.
pub const DOORBELL: u32 = USERMODE + 0x90;
/// Reads with a clock that does not move before the wait gives up.
pub const MAX_STALLED_READS: u32 = 1_000_000;

/// tu102_chan_doorbell_handle: (runlist id << 16) | chid.
pub fn doorbell_handle_on(runlist: u32, chid: u32) -> u32 {
    (runlist << 16) | chid
}

/// The handle with runlist id 0 (the runlist is not known here).
pub fn doorbell_handle(chid: u32) -> u32 {
    doorbell_handle_on(0, chid)
}

/// Writes the channel's handle to the doorbell, the only write.
pub fn ring_on(io: &mut impl crate::nvidia::Mmio, runlist: u32, chid: u32) {
    io.write32(DOORBELL, doorbell_handle_on(runlist, chid));
}

/// Rings the doorbell for `chid` on runlist 0.
pub fn ring(io: &mut impl crate::nvidia::Mmio, chid: u32) {
    ring_on(io, 0, chid);
}

/// The channel's GPFIFO get and put pointers (USERD GP_GET / GP_PUT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub gp_get: u32,
    pub gp_put: u32,
}

impl Progress {
    /// True when the card has consumed every entry put.
    pub fn done(&self) -> bool {
        self.gp_get == self.gp_put
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Read { why: String, last_get: Option<u32>, put: u32 },
    Timeout { get: u32, put: u32, elapsed_us: u64 },
    Stalled { get: u32, put: u32, reads: u32 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Read { why, last_get, put } => match last_get {
                Some(g) => write!(f, "reading GP_GET failed: {why} (last get {g}, put {put})"),
                None => write!(f, "reading GP_GET failed: {why} (no get read yet, put {put})"),
            },
            Error::Timeout { get, put, elapsed_us } => write!(
                f,
                "the channel did not consume its entries: GP_GET {get}, GP_PUT {put} after {elapsed_us} us"
            ),
            Error::Stalled { get, put, reads } => write!(
                f,
                "the clock did not move in {reads} reads of GP_GET (get {get}, put {put})"
            ),
        }
    }
}

/// Reads GP_GET until it equals `put`; returns the microseconds it took.
pub fn wait_consumed(
    read_get: &mut dyn FnMut() -> Result<u32, String>,
    micros: &mut dyn FnMut() -> u64,
    put: u32,
    timeout_us: u64,
) -> Result<u64, Error> {
    let start = micros();
    let (mut prev, mut stalled, mut last) = (start, 0u32, None);
    loop {
        let get = read_get().map_err(|why| Error::Read { why, last_get: last, put })?;
        last = Some(get);
        let now = micros();
        let elapsed = now.saturating_sub(start);
        if get == put {
            return Ok(elapsed);
        }
        if elapsed > timeout_us {
            return Err(Error::Timeout { get, put, elapsed_us: elapsed });
        }
        stalled = if now == prev { stalled + 1 } else { 0 };
        if stalled >= MAX_STALLED_READS {
            return Err(Error::Stalled { get, put, reads: stalled });
        }
        prev = now;
    }
}
