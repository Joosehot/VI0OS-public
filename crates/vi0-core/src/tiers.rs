#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use alloc::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier { Vram, Pinned, Disk }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move { pub model: u32, pub page: u32, pub from: Tier, pub to: Tier, pub bytes: u64 }

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TierError { UnknownModel, TooBig, Locked }

#[derive(Clone, Debug)]
struct ModelState { pages: Vec<(u64, Tier)>, last: u64, locks: u32 }

#[derive(Clone, Debug)]
pub struct TierManager { vram_cap: u64, pinned_cap: u64, models: BTreeMap<u32, ModelState> }

impl TierManager {
    pub fn new(vram_bytes: u64, pinned_bytes: u64) -> TierManager {
        TierManager { vram_cap: vram_bytes, pinned_cap: pinned_bytes, models: BTreeMap::new() }
    }

    pub fn add_model(&mut self, model: u32, page_bytes: Vec<u64>) {
        let pages = page_bytes.into_iter().map(|b| (b, Tier::Disk)).collect();
        self.models.insert(model, ModelState { pages, last: 0, locks: 0 });
    }

    pub fn tier(&self, model: u32, page: u32) -> Option<Tier> {
        self.models.get(&model)?.pages.get(page as usize).map(|p| p.1)
    }

    pub fn used(&self, tier: Tier) -> u64 {
        self.models.values().flat_map(|m| m.pages.iter())
            .filter(|p| p.1 == tier)
            .fold(0u64, |a, p| a.saturating_add(p.0))
    }

    pub fn capacity(&self, tier: Tier) -> u64 {
        match tier { Tier::Vram => self.vram_cap, Tier::Pinned => self.pinned_cap, Tier::Disk => u64::MAX }
    }

    pub fn resident(&self, model: u32) -> bool {
        self.models.get(&model).map_or(false, |m| m.pages.iter().all(|p| p.1 == Tier::Vram))
    }

    pub fn touch(&mut self, model: u32, now_ns: u64) {
        if let Some(m) = self.models.get_mut(&model) { m.last = now_ns; }
    }

    pub fn lock(&mut self, model: u32) {
        if let Some(m) = self.models.get_mut(&model) { m.locks = m.locks.saturating_add(1); }
    }

    pub fn unlock(&mut self, model: u32) {
        if let Some(m) = self.models.get_mut(&model) { m.locks = m.locks.saturating_sub(1); }
    }

    pub fn apply(&mut self, m: &Move) {
        let bytes = match self.models.get(&m.model).and_then(|s| s.pages.get(m.page as usize)) {
            Some(&(b, t)) if t == m.from => b,
            _ => return,
        };
        if m.to != m.from && m.to != Tier::Disk
            && self.used(m.to).saturating_add(bytes) > self.capacity(m.to) {
            return;
        }
        if let Some(s) = self.models.get_mut(&m.model) { s.pages[m.page as usize].1 = m.to; }
    }

    pub fn drop_model(&mut self, model: u32) {
        self.models.remove(&model);
    }
}

impl TierManager {
    pub fn plan_resident(&self, model: u32, now_ns: u64) -> Result<Vec<Move>, TierError> {
        let _ = now_ns;
        let st = self.models.get(&model).ok_or(TierError::UnknownModel)?;
        let total = st.pages.iter().fold(0u64, |a, p| a.saturating_add(p.0));
        if total > self.vram_cap {
            return Err(TierError::TooBig);
        }
        let need = st
            .pages
            .iter()
            .filter(|p| p.1 != Tier::Vram)
            .fold(0u64, |a, p| a.saturating_add(p.0));

        fn pick(sim: &TierManager, exclude: &[u32], tier: Tier) -> Option<u32> {
            sim.models
                .iter()
                .filter(|(id, s)| {
                    s.locks == 0 && !exclude.contains(id) && s.pages.iter().any(|p| p.1 == tier)
                })
                .min_by_key(|(id, s)| (s.last, **id))
                .map(|(id, _)| *id)
        }
        fn pages_in(sim: &TierManager, m: u32, tier: Tier) -> Vec<(u32, u64)> {
            sim.models.get(&m).map_or(Vec::new(), |s| {
                s.pages
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.1 == tier)
                    .map(|(i, p)| (i as u32, p.0))
                    .collect()
            })
        }

        let mut sim = self.clone();
        let mut moves = Vec::new();
        let mut go = |sim: &mut TierManager, m: u32, page: u32, from: Tier, to: Tier, bytes: u64| {
            let mv = Move { model: m, page, from, to, bytes };
            sim.apply(&mv);
            moves.push(mv);
        };

        while sim.used(Tier::Vram).saturating_add(need) > sim.vram_cap {
            let victim = pick(&sim, &[model], Tier::Vram).ok_or(TierError::Locked)?;
            for (page, b) in pages_in(&sim, victim, Tier::Vram) {
                if b <= sim.pinned_cap {
                    while sim.used(Tier::Pinned).saturating_add(b) > sim.pinned_cap {
                        let other = match pick(&sim, &[model, victim], Tier::Pinned) {
                            Some(o) => o,
                            None => break,
                        };
                        for (op, ob) in pages_in(&sim, other, Tier::Pinned) {
                            if sim.used(Tier::Pinned).saturating_add(b) <= sim.pinned_cap {
                                break;
                            }
                            go(&mut sim, other, op, Tier::Pinned, Tier::Disk, ob);
                        }
                    }
                }
                let to = if sim.used(Tier::Pinned).saturating_add(b) <= sim.pinned_cap {
                    Tier::Pinned
                } else {
                    Tier::Disk
                };
                go(&mut sim, victim, page, Tier::Vram, to, b);
            }
        }

        let own: Vec<(u32, Tier, u64)> = sim.models.get(&model).map_or(Vec::new(), |s| {
            s.pages
                .iter()
                .enumerate()
                .filter(|(_, p)| p.1 != Tier::Vram)
                .map(|(i, p)| (i as u32, p.1, p.0))
                .collect()
        });
        for (page, from, b) in own {
            go(&mut sim, model, page, from, Tier::Vram, b);
        }
        Ok(moves)
    }

    pub fn make_resident(&mut self, model: u32, now_ns: u64) -> Result<Vec<Move>, TierError> {
        let moves = self.plan_resident(model, now_ns)?;
        for m in &moves {
            self.apply(m);
        }
        self.touch(model, now_ns);
        Ok(moves)
    }

    pub fn prefetch(&mut self, model: u32) -> Vec<Move> {
        let pages: Vec<(u32, u64)> = match self.models.get(&model) {
            Some(s) => s
                .pages
                .iter()
                .enumerate()
                .filter(|(_, p)| p.1 == Tier::Disk)
                .map(|(i, p)| (i as u32, p.0))
                .collect(),
            None => return Vec::new(),
        };
        let mut moves = Vec::new();
        for (page, b) in pages {
            if self.used(Tier::Pinned).saturating_add(b) <= self.pinned_cap {
                let mv = Move { model, page, from: Tier::Disk, to: Tier::Pinned, bytes: b };
                self.apply(&mv);
                moves.push(mv);
            }
        }
        moves
    }
}
