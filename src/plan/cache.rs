//! The per-thread plan caches, one pair per blade-set type, and their keys.

use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::rc::Rc;

use super::tree_plan::TreePlan;
use super::{Op, ProductPlan, Sandwich};
use crate::blade::Grades;
use crate::blade::sealed::Sealed;
use crate::error::PlanError;

/// Plans kept per thread and set type. A program that keeps meeting new blade-set pairs, such as
/// one fed random structures, is bounded by clearing the cache when it is full.
const CACHE_CAPACITY: usize = 4096;

/// Bytes of plans kept per thread and set type, before the cache is cleared. One plan at the entry
/// cap is 128 MiB of entries, and as much again for the sign-grouped copy the SIMD backend runs,
/// so the budget holds one such plan with room to spare.
const CACHE_BYTES: usize = 512 << 20;

/// What a plan depends on: the operation, the grades it keeps, the signature and both operands'
/// structure keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlanKey<K> {
    op: Op,
    kept: Grades,
    signature: [u8; 3],
    lhs: K,
    rhs: K,
}

impl<K: Hash> Hash for PlanKey<K> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let [p, q, r] = self.signature;
        state.write_u64(
            u64::from(self.kept.bits()) << 32
                | (self.op as u64) << 24
                | u64::from(p) << 16
                | u64::from(q) << 8
                | u64::from(r),
        );
        self.lhs.hash(state);
        self.rhs.hash(state);
    }
}

/// The Fx hash from rustc: one rotate, xor and multiply per word. Plan keys are a few machine
/// words chosen by the program, not by an adversary, so a fast non-cryptographic hash is enough.
#[derive(Default)]
pub(crate) struct FxHasher(u64);

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }

    #[inline]
    fn write_u64(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, word: usize) {
        self.write_u64(word as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// The memory a cached plan holds, for the cache's byte budget.
pub(crate) trait PlanBytes {
    /// The heap bytes of the plan.
    fn bytes(&self) -> usize;
}

/// A per-thread plan cache: a hash map, plus the last plan used for each operation, so a loop
/// that repeats one product compares the two structures with the last ones instead of hashing.
pub(crate) struct PlanCache<K, P> {
    // Plans are shared, not borrowed: sandwiches, tree tasks and queued GPU work keep the plans
    // they were built from after the cache's `RefCell` borrow ends, and after a full cache
    // clears.
    plans: HashMap<PlanKey<K>, Rc<P>, BuildHasherDefault<FxHasher>>,
    recent: [Option<(PlanKey<K>, Rc<P>)>; 6],
    bytes: usize,
}

impl<K, P> Default for PlanCache<K, P> {
    fn default() -> Self {
        Self {
            plans: HashMap::default(),
            recent: Default::default(),
            bytes: 0,
        }
    }
}

impl<K: Clone + Eq + Hash, P: PlanBytes> PlanCache<K, P> {
    /// The plan of `op` keeping the grades `kept`, for these operands, built by `build` the first
    /// time. The last plan of each operation is found by comparing the operands with its key,
    /// without building a key.
    ///
    /// # Errors
    ///
    /// The error of `build`, which is not cached.
    #[inline]
    pub(crate) fn get<B: Sealed<Key = K>>(
        &mut self,
        op: Op,
        kept: Grades,
        signature: [u8; 3],
        lhs: &B,
        rhs: &B,
        build: impl FnOnce() -> Result<P, PlanError>,
    ) -> Result<&P, PlanError> {
        let slot = op as usize;
        let hit = matches!(
            &self.recent[slot],
            Some((key, _)) if key.op == op
                && key.kept == kept
                && key.signature == signature
                && lhs.matches_key(&key.lhs)
                && rhs.matches_key(&key.rhs)
        );
        if !hit {
            let key = PlanKey {
                op,
                kept,
                signature,
                lhs: lhs.key(),
                rhs: rhs.key(),
            };
            let plan = self.lookup(key.clone(), build)?;
            self.recent[slot] = Some((key, plan));
        }
        match &self.recent[slot] {
            Some((_, plan)) => Ok(plan),
            None => unreachable!("the slot was just filled"),
        }
    }

    /// Like [`get`](Self::get), sharing the plan, for callers that keep plans while building
    /// others.
    ///
    /// # Errors
    ///
    /// The error of `build`, which is not cached.
    pub(crate) fn get_shared<B: Sealed<Key = K>>(
        &mut self,
        op: Op,
        kept: Grades,
        signature: [u8; 3],
        lhs: &B,
        rhs: &B,
        build: impl FnOnce() -> Result<P, PlanError>,
    ) -> Result<Rc<P>, PlanError> {
        self.get(op, kept, signature, lhs, rhs, build)?;
        match &self.recent[op as usize] {
            Some((_, plan)) => Ok(Rc::clone(plan)),
            None => unreachable!("the slot was just filled"),
        }
    }

    /// The plan for `key` from the map, or built and stored.
    #[inline(never)]
    fn lookup(
        &mut self,
        key: PlanKey<K>,
        build: impl FnOnce() -> Result<P, PlanError>,
    ) -> Result<Rc<P>, PlanError> {
        if let Some(plan) = self.plans.get(&key) {
            return Ok(Rc::clone(plan));
        }
        let plan = Rc::new(build()?);
        let bytes = plan.bytes();
        if self.plans.len() >= CACHE_CAPACITY || self.bytes + bytes > CACHE_BYTES {
            self.plans.clear();
            self.bytes = 0;
        }
        self.bytes += bytes;
        self.plans.insert(key, Rc::clone(&plan));
        Ok(plan)
    }
}

/// One thread's plan caches for one blade-set type: bilinear products, sandwiches, and the tree
/// form of product plans, which only trees have and only the GPU asks for.
pub struct Caches<B: Sealed> {
    pub(crate) product: RefCell<PlanCache<B::Key, ProductPlan<B>>>,
    pub(crate) sandwich: RefCell<PlanCache<B::Key, Sandwich<B>>>,
    pub(crate) tree: RefCell<PlanCache<B::Key, TreePlan>>,
}

impl<B: Sealed> Default for Caches<B> {
    fn default() -> Self {
        Self {
            product: RefCell::default(),
            sandwich: RefCell::default(),
            tree: RefCell::default(),
        }
    }
}
