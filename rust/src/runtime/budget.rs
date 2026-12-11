use crate::api::{RemeError, RemeErrorCode, RemeResult};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

pub(crate) struct EngineState {
    pub closed: AtomicBool,
    pub active_streams: AtomicUsize,
    pub allocated_bytes: AtomicUsize,
    pub max_total_bytes: usize,
}
impl EngineState {
    pub fn check(&self) -> RemeResult<()> {
        if self.closed.load(Ordering::Acquire) {
            Err(RemeError::new(
                RemeErrorCode::EngineClosed,
                "ReMe engine is closed",
            ))
        } else {
            Ok(())
        }
    }
}
#[derive(Clone)]
pub(crate) struct MemoryAccount {
    engine: Arc<EngineState>,
    local: Arc<AtomicUsize>,
    limit: usize,
}
impl MemoryAccount {
    pub fn new(engine: Arc<EngineState>, limit: usize) -> Self {
        Self {
            engine,
            local: Arc::new(AtomicUsize::new(0)),
            limit,
        }
    }
    pub fn reserve(&self, bytes: usize) -> RemeResult<MemoryLease> {
        self.charge(bytes)?;
        Ok(MemoryLease {
            account: self.clone(),
            bytes,
        })
    }
    fn charge(&self, bytes: usize) -> RemeResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        if !bounded_add(&self.local, bytes, self.limit) {
            return Err(RemeError::limit("stream state"));
        }
        if !bounded_add(
            &self.engine.allocated_bytes,
            bytes,
            self.engine.max_total_bytes,
        ) {
            self.local.fetch_sub(bytes, Ordering::AcqRel);
            return Err(RemeError::limit("engine state"));
        }
        Ok(())
    }
    fn release(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        self.local.fetch_sub(bytes, Ordering::AcqRel);
        self.engine
            .allocated_bytes
            .fetch_sub(bytes, Ordering::AcqRel);
    }
}
pub(crate) struct MemoryLease {
    account: MemoryAccount,
    bytes: usize,
}
impl MemoryLease {
    pub fn grow(&mut self, bytes: usize) -> RemeResult<()> {
        let next = self
            .bytes
            .checked_add(bytes)
            .ok_or_else(|| RemeError::limit("allocation"))?;
        self.resize(next)
    }
    pub fn resize(&mut self, bytes: usize) -> RemeResult<()> {
        if bytes > self.bytes {
            self.account.charge(bytes - self.bytes)?;
        } else {
            self.account.release(self.bytes - bytes);
        }
        self.bytes = bytes;
        Ok(())
    }
}
impl Drop for MemoryLease {
    fn drop(&mut self) {
        self.account.release(self.bytes);
    }
}
pub(crate) struct ActiveStream(pub Arc<EngineState>);
impl Drop for ActiveStream {
    fn drop(&mut self) {
        self.0.active_streams.fetch_sub(1, Ordering::AcqRel);
    }
}
pub(crate) struct OwnedBytes {
    pub bytes: Vec<u8>,
    pub(crate) lease: MemoryLease,
}
impl OwnedBytes {
    pub fn copy(bytes: &[u8], memory: &MemoryAccount) -> RemeResult<Self> {
        let lease = memory.reserve(bytes.len() + 32)?;
        Ok(Self {
            bytes: bytes.to_vec(),
            lease,
        })
    }
    pub fn empty(memory: &MemoryAccount) -> RemeResult<Self> {
        Self::copy(&[], memory)
    }
    pub fn append(&mut self, bytes: &[u8]) -> RemeResult<()> {
        let needed = self
            .bytes
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| RemeError::limit("allocation"))?;
        let capacity = self.bytes.capacity();
        if needed > capacity {
            // Charge spare capacity once. Near the limit grow only as far as required.
            let mut target = needed.max(capacity.saturating_mul(2));
            if self.lease.grow(target - capacity).is_err() {
                target = needed;
                self.lease.grow(target - capacity)?;
            }
            self.bytes
                .try_reserve_exact(target - self.bytes.len())
                .map_err(|_| RemeError::limit("allocation"))?;
            self.lease.grow(self.bytes.capacity() - target)?;
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
}

pub(crate) fn bounded_add(cell: &AtomicUsize, delta: usize, limit: usize) -> bool {
    let mut current = cell.load(Ordering::Acquire);
    loop {
        let Some(next) = current.checked_add(delta).filter(|n| *n <= limit) else {
            return false;
        };
        match cell.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(actual) => current = actual,
        }
    }
}
