#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use core::cell::RefCell;
use alloc::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SeqId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvError {
    OutOfBlocks,
    UnknownSeq,
    BadPosition,
}

pub struct KvPages {
    block_tokens: u32,
    refs: Vec<u32>,
    seqs: BTreeMap<SeqId, (u32, Vec<u32>)>,
    pending: RefCell<Vec<(u32, u32)>>,
}

impl KvPages {
    pub fn new(total_blocks: u32, block_tokens: u32) -> KvPages {
        KvPages {
            block_tokens: block_tokens.max(1),
            refs: vec![0; total_blocks as usize],
            seqs: BTreeMap::new(),
            pending: RefCell::new(Vec::new()),
        }
    }

    pub fn block_tokens(&self) -> u32 {
        self.block_tokens
    }

    pub fn free_blocks(&self) -> u32 {
        self.refs.iter().filter(|&&r| r == 0).count() as u32
    }

    pub fn used_blocks(&self) -> u32 {
        self.refs.len() as u32 - self.free_blocks()
    }

    fn need(&self, tokens: u32) -> usize {
        let bt = self.block_tokens as u64;
        ((tokens as u64 + bt - 1) / bt) as usize
    }

    fn take(&mut self) -> Option<u32> {
        let b = self.refs.iter().position(|&r| r == 0)?;
        self.refs[b] = 1;
        Some(b as u32)
    }

    fn unref(&mut self, b: u32) {
        if let Some(r) = self.refs.get_mut(b as usize) {
            *r = r.saturating_sub(1);
        }
    }

    pub fn create(&mut self, seq: SeqId) -> Result<(), KvError> {
        self.seqs.entry(seq).or_insert((0, Vec::new()));
        Ok(())
    }

    pub fn append(&mut self, seq: SeqId, tokens: u32) -> Result<(), KvError> {
        let (len, have) = match self.seqs.get(&seq) {
            Some((l, b)) => (*l, b.len()),
            None => return Err(KvError::UnknownSeq),
        };
        let new_len = len.checked_add(tokens).ok_or(KvError::OutOfBlocks)?;
        let extra = self.need(new_len).saturating_sub(have);
        if extra > self.free_blocks() as usize {
            return Err(KvError::OutOfBlocks);
        }
        let mut got = Vec::with_capacity(extra);
        for _ in 0..extra {
            match self.take() {
                Some(b) => got.push(b),
                None => return Err(KvError::OutOfBlocks),
            }
        }
        if let Some(e) = self.seqs.get_mut(&seq) {
            e.0 = new_len;
            e.1.extend(got);
        }
        Ok(())
    }

    pub fn len(&self, seq: SeqId) -> Option<u32> {
        self.seqs.get(&seq).map(|e| e.0)
    }

    pub fn blocks(&self, seq: SeqId) -> Option<&[u32]> {
        self.seqs.get(&seq).map(|e| &e.1[..])
    }

    pub fn slot(&self, seq: SeqId, pos: u32) -> Result<(u32, u32), KvError> {
        let (len, blocks) = self.seqs.get(&seq).ok_or(KvError::UnknownSeq)?;
        if pos >= *len {
            return Err(KvError::BadPosition);
        }
        let i = (pos / self.block_tokens) as usize;
        let b = *blocks.get(i).ok_or(KvError::BadPosition)?;
        Ok((b, pos % self.block_tokens))
    }

    pub fn truncate(&mut self, seq: SeqId, tokens: u32) -> Result<(), KvError> {
        let keep = self.need(tokens);
        let e = self.seqs.get_mut(&seq).ok_or(KvError::UnknownSeq)?;
        if tokens > e.0 {
            return Err(KvError::BadPosition);
        }
        e.0 = tokens;
        let gone: Vec<u32> = if e.1.len() > keep { e.1.split_off(keep) } else { Vec::new() };
        for b in gone {
            self.unref(b);
        }
        Ok(())
    }

    pub fn fork(&mut self, from: SeqId, to: SeqId) -> Result<(), KvError> {
        let (len, mut blocks) = self.seqs.get(&from).cloned().ok_or(KvError::UnknownSeq)?;
        if from == to {
            return Ok(());
        }
        if self.seqs.contains_key(&to) {
            self.release(to)?;
        }
        let copy = len % self.block_tokens != 0 && !blocks.is_empty();
        if copy {
            let nb = self.take().ok_or(KvError::OutOfBlocks)?;
            if let Some(last) = blocks.last_mut() {
                self.pending.borrow_mut().push((*last, nb));
                *last = nb;
            }
        }
        let shared = if copy { blocks.len() - 1 } else { blocks.len() };
        for &b in &blocks[..shared] {
            if let Some(r) = self.refs.get_mut(b as usize) {
                *r += 1;
            }
        }
        self.seqs.insert(to, (len, blocks));
        Ok(())
    }

    pub fn copies(&self) -> Vec<(u32, u32)> {
        core::mem::take(&mut *self.pending.borrow_mut())
    }

    pub fn release(&mut self, seq: SeqId) -> Result<(), KvError> {
        let (_, blocks) = self.seqs.remove(&seq).ok_or(KvError::UnknownSeq)?;
        for b in blocks {
            self.unref(b);
        }
        Ok(())
    }

    pub fn seqs(&self) -> Vec<SeqId> {
        self.seqs.keys().copied().collect()
    }
}
