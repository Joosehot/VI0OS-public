#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
use alloc::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub u32);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TaskKind {
    Kernel,
    Model,
    Request { model: TaskId },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Ready,
    Running,
    Blocked,
    Dead,
}

#[derive(Clone, Debug)]
pub struct Task {
    pub id: TaskId,
    pub name: String,
    pub kind: TaskKind,
    pub priority: u8,
    pub state: State,
    pub ready_since_ns: u64,
    pub cpu_ns: u64,
    pub runs: u64,
}

pub const QUANTUM_NS: u64 = 10_000_000;

pub struct Scheduler {
    tasks: BTreeMap<TaskId, Task>,
    next_id: u32,
    running: Option<TaskId>,
    picked_at_ns: u64,
}

impl Default for Scheduler {
    fn default() -> Self {
        Scheduler::new()
    }
}

impl Scheduler {
    pub fn new() -> Scheduler {
        Scheduler { tasks: BTreeMap::new(), next_id: 1, running: None, picked_at_ns: 0 }
    }

    pub fn spawn(&mut self, name: &str, kind: TaskKind, priority: u8, now_ns: u64) -> Result<TaskId, String> {
        if let TaskKind::Request { model } = &kind {
            let ok = matches!(self.tasks.get(model), Some(t) if t.kind == TaskKind::Model && t.state != State::Dead);
            if !ok {
                return Err("no such model".to_string());
            }
        }
        let id = TaskId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        self.tasks.insert(id, Task {
            id,
            name: name.to_string(),
            kind,
            priority,
            state: State::Ready,
            ready_since_ns: now_ns,
            cpu_ns: 0,
            runs: 0,
        });
        Ok(id)
    }

    pub fn get(&self, id: TaskId) -> Option<&Task> {
        self.tasks.get(&id)
    }

    /// Stops the running task (if `id` matches or `id` is None), counting its time.
    fn stop(&mut self, id: Option<TaskId>, now_ns: u64, new_state: State) {
        if let Some(r) = self.running {
            if id.is_none() || id == Some(r) {
                if let Some(t) = self.tasks.get_mut(&r) {
                    t.cpu_ns = t.cpu_ns.saturating_add(now_ns.saturating_sub(self.picked_at_ns));
                    t.state = new_state;
                    t.ready_since_ns = now_ns;
                }
                self.running = None;
            }
        }
    }

    pub fn pick_next(&mut self, now_ns: u64) -> Option<TaskId> {
        self.stop(None, now_ns, State::Ready);
        let best = self
            .tasks
            .values()
            .filter(|t| t.state == State::Ready)
            .max_by(|a, b| {
                let ea = a.priority as u64 * 1000 + now_ns.saturating_sub(a.ready_since_ns) / 1_000_000;
                let eb = b.priority as u64 * 1000 + now_ns.saturating_sub(b.ready_since_ns) / 1_000_000;
                ea.cmp(&eb)
                    .then(b.ready_since_ns.cmp(&a.ready_since_ns))
                    .then(b.id.cmp(&a.id))
            })
            .map(|t| t.id)?;
        let t = self.tasks.get_mut(&best)?;
        t.state = State::Running;
        t.runs += 1;
        self.running = Some(best);
        self.picked_at_ns = now_ns;
        Some(best)
    }

    pub fn running(&self) -> Option<TaskId> {
        self.running
    }

    pub fn tick(&mut self, now_ns: u64) -> bool {
        self.running.is_some() && now_ns.saturating_sub(self.picked_at_ns) >= QUANTUM_NS
    }

    pub fn block(&mut self, id: TaskId, now_ns: u64) {
        if self.running == Some(id) {
            self.stop(Some(id), now_ns, State::Blocked);
        } else if let Some(t) = self.tasks.get_mut(&id) {
            if t.state == State::Ready {
                t.state = State::Blocked;
            }
        }
    }

    pub fn wake(&mut self, id: TaskId, now_ns: u64) {
        if let Some(t) = self.tasks.get_mut(&id) {
            if t.state == State::Blocked {
                t.state = State::Ready;
                t.ready_since_ns = now_ns;
            }
        }
    }

    pub fn kill(&mut self, id: TaskId, now_ns: u64) -> Vec<TaskId> {
        let is_model = match self.tasks.get(&id) {
            Some(t) if t.state != State::Dead => t.kind == TaskKind::Model,
            _ => return Vec::new(),
        };
        let mut victims = vec![id];
        if is_model {
            victims.extend(self.requests_of(id));
        }
        for &v in &victims {
            self.stop(Some(v), now_ns, State::Dead);
            if let Some(t) = self.tasks.get_mut(&v) {
                t.state = State::Dead;
            }
        }
        victims
    }

    pub fn reap(&mut self) -> Vec<Task> {
        let dead: Vec<TaskId> = self.tasks.values().filter(|t| t.state == State::Dead).map(|t| t.id).collect();
        dead.iter().filter_map(|id| self.tasks.remove(id)).collect()
    }

    pub fn requests_of(&self, model: TaskId) -> Vec<TaskId> {
        self.tasks
            .values()
            .filter(|t| t.state != State::Dead && t.kind == TaskKind::Request { model })
            .map(|t| t.id)
            .collect()
    }

    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    pub fn counts(&self) -> [usize; 4] {
        let mut c = [0usize; 4];
        for t in self.tasks.values() {
            let i = match t.state {
                State::Ready => 0,
                State::Running => 1,
                State::Blocked => 2,
                State::Dead => 3,
            };
            c[i] += 1;
        }
        c
    }
}
