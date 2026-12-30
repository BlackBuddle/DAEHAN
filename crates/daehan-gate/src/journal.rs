use std::collections::{HashSet, VecDeque};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::cfg::FileMutationOp;
use crate::confinement::{strip_suid_sgid, sync_dir, FileSecurityInfo, SandboxRoot};
use crate::crypto::{crc32c, from_hex_32, sha256, to_hex};
use crate::error::GateError;
use crate::storage::{
    check_enospc_and_inode_guard, AtomicCowDirDriver, DiskQuotaSnapshot, QuotaPolicy,
    RollbackStorage, SnapshotEntry, SnapshotEntryKind, SnapshotHandle, StagingCleanupGuard,
    StorageDriverKind,
};

/// Phase of a two-phase `TxJournal` transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxPhase {
    Prep,
    Open,
    Committed,
    Reverted,
}

/// Recorded post-mutation image for safe explicit undo verification (`[B4]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostImageRecord {
    pub rel_path: String,
    pub existed_after: bool,
    pub post_sha256: Option<[u8; 32]>,
    pub post_mode: Option<u32>,
}

/// Persistent transaction WAL record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxRecord {
    pub tx_id: String,
    pub snapshot_id: String,
    pub phase: TxPhase,
    pub pinned: bool,
    pub snapshot_bytes: u64,
    pub created_mono_ms: u64,
    pub entries: Vec<SnapshotEntry>,
    pub post_images: Vec<PostImageRecord>,
}

/// Result returned when a transaction commits cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitReceipt {
    pub tx_id: String,
    pub snapshot_id: String,
    pub snapshot_bytes: u64,
    pub mutated_count: usize,
}

/// Summary produced by startup / `daehand`-disconnect crash recovery (`< 1 s` SLO).
#[derive(Debug, Clone, PartialEq)]
pub struct RecoveryReport {
    pub cleaned_prep: usize,
    pub reverted_open: usize,
    pub restored_existed: usize,
    pub unlinked_created: usize,
    pub loaded_committed: usize,
    pub elapsed_ms: f64,
}

/// Injection point for deterministic crash-isolation testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimulatedCrashPoint {
    AfterPrepBeforeOpen,
    AfterOpenBeforeMutate,
    AfterHalfMutateBeforeCommit,
    AfterFullMutateBeforeCommit,
}

/// Two-phase `TxJournal` WAL manager backed by `AtomicCowDirDriver` (`#![forbid(unsafe_code)]`).
pub struct TxJournal {
    journal_dir: PathBuf,
    driver: AtomicCowDirDriver,
    policy: QuotaPolicy,
    quota_telemetry: DiskQuotaSnapshot,
    strict_fsync: bool,
    ring: VecDeque<TxRecord>,
    cumulative_snapshot_bytes: u64,
    tx_counter: u64,
    reverted_history: Vec<String>,
}

impl TxJournal {
    pub fn open(
        sandbox_root: impl AsRef<Path>,
        state_root: impl AsRef<Path>,
        policy: QuotaPolicy,
    ) -> Result<Self, GateError> {
        let sandbox = SandboxRoot::new(sandbox_root)?;
        let state = state_root.as_ref().to_path_buf();
        let journal_dir = state.join("journal");
        let snapshots_dir = state.join("snapshots");
        fs::create_dir_all(&journal_dir)?;
        fs::create_dir_all(&snapshots_dir)?;
        let driver = AtomicCowDirDriver::new(sandbox, snapshots_dir)?;

        let mut j = Self {
            journal_dir,
            driver,
            policy,
            quota_telemetry: DiskQuotaSnapshot::healthy_default(),
            strict_fsync: true,
            ring: VecDeque::new(),
            cumulative_snapshot_bytes: 0,
            tx_counter: 0,
            reverted_history: Vec::new(),
        };
        let _ = j.recover_on_startup()?;
        Ok(j)
    }

    pub fn set_quota_telemetry(&mut self, quota: DiskQuotaSnapshot) {
        self.quota_telemetry = quota;
    }

    pub fn set_strict_fsync(&mut self, strict: bool) {
        self.strict_fsync = strict;
    }

    pub fn sandbox(&self) -> &SandboxRoot {
        self.driver.sandbox()
    }

    pub fn journal_dir(&self) -> &Path {
        &self.journal_dir
    }

    pub fn active_snapshot_count(&self) -> usize {
        self.ring.len()
    }

    pub fn pinned_snapshot_count(&self) -> usize {
        self.ring.iter().filter(|r| r.pinned).count()
    }

    pub fn cumulative_snapshot_bytes(&self) -> u64 {
        self.cumulative_snapshot_bytes
    }

    pub fn policy(&self) -> &QuotaPolicy {
        &self.policy
    }

    /// Returns a cloned copy of recorded pre-image snapshot entries for a committed transaction,
    /// enabling post-rollback SHA-256 and zero-tombstone parity verification.
    #[must_use]
    pub fn find_committed_entries(
        &self,
        tx_id: &str,
        snapshot_id: &str,
    ) -> Option<Vec<SnapshotEntry>> {
        self.ring
            .iter()
            .find(|r| r.tx_id == tx_id && r.snapshot_id == snapshot_id)
            .map(|r| r.entries.clone())
    }

    /// Reads recorded pre-image snapshot entries for an `.open` WAL transaction on disk, if present.
    #[must_use]
    pub fn find_open_entries_on_disk(&self, tx_id: &str) -> Option<Vec<SnapshotEntry>> {
        let open_path = self.journal_dir.join(format!("{tx_id}.open"));
        let content = fs::read_to_string(&open_path).ok()?;
        let rec = deserialize_tx_record(&content, TxPhase::Open).ok()?;
        Some(rec.entries)
    }

    /// Pins an existing committed snapshot (bounded by `max_pinned_snapshots <= 8`) and
    /// atomically persists `PINNED=1` to its `.committed` WAL file (`GATE-24`).
    pub fn pin_snapshot(&mut self, tx_id: &str) -> Result<(), GateError> {
        let already_pinned = self
            .ring
            .iter()
            .find(|r| r.tx_id == tx_id)
            .map(|r| r.pinned)
            .ok_or_else(|| GateError::JournalError(format!("unknown tx_id '{tx_id}'")))?;
        if already_pinned {
            return Ok(());
        }
        if self.pinned_snapshot_count() >= self.policy.max_pinned_snapshots {
            return Err(GateError::QuotaExceeded(format!(
                "max_pinned_snapshots ({}) reached",
                self.policy.max_pinned_snapshots
            )));
        }
        let updated_rec = {
            let rec = self
                .ring
                .iter_mut()
                .find(|r| r.tx_id == tx_id)
                .ok_or_else(|| GateError::JournalError(format!("unknown tx_id '{tx_id}'")))?;
            rec.pinned = true;
            rec.clone()
        };
        let committed_path = self.journal_dir.join(format!("{tx_id}.committed"));
        let tmp_path = self.journal_dir.join(format!("{tx_id}.committed.pin_tmp"));
        write_wal_file(&tmp_path, &serialize_tx_record(&updated_rec), self.strict_fsync)?;
        fs::rename(&tmp_path, &committed_path)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }
        Ok(())
    }

    /// Executes a complete two-phase transactional mutation:
    /// `prep` (`sync_all`+dir sync) -> snapshot pre-images -> `open` (`rename`+dir sync) ->
    /// mutate + parent `sync_all` -> `committed` (`rename`+dir sync).
    pub fn execute_transaction(
        &mut self,
        ops: &[FileMutationOp],
        now_mono_ms: u64,
    ) -> Result<CommitReceipt, GateError> {
        self.execute_transaction_with_fault(ops, now_mono_ms, None)
    }

    /// Executes a transaction with an optional simulated crash injection point for fault-isolation
    /// testing (leaving `.prep` or `.open` WAL artifacts on disk for `recover_on_startup`).
    pub fn execute_transaction_with_fault(
        &mut self,
        ops: &[FileMutationOp],
        now_mono_ms: u64,
        crash_at: Option<SimulatedCrashPoint>,
    ) -> Result<CommitReceipt, GateError> {
        if ops.is_empty() {
            return Err(GateError::InvalidCfg("empty transaction ops".into()));
        }

        // Deduplicate target relative paths in deterministic order while validating confinement.
        let mut seen = HashSet::new();
        let mut rel_targets = Vec::new();
        let mut projected_bytes = 0u64;
        for op in ops {
            let (rel, extra_bytes) = match op {
                FileMutationOp::WriteFile {
                    rel_path, contents, ..
                } => (rel_path.as_str(), contents.len() as u64),
                FileMutationOp::DeleteFile { rel_path } => (rel_path.as_str(), 0u64),
            };
            let confined = self.driver.sandbox().confine_relative(rel, true)?;
            if seen.insert(rel.to_string()) {
                if confined.exists() {
                    let meta = fs::symlink_metadata(&confined)?;
                    projected_bytes = projected_bytes.saturating_add(meta.len());
                }
                rel_targets.push(rel.to_string());
            }
            projected_bytes = projected_bytes.saturating_add(extra_bytes);
        }

        // Enforce bounded ring (evicting oldest unpinned if full) BEFORE checking byte cap.
        self.ensure_ring_capacity()?;

        let projected_inodes = (rel_targets.len() as u64).saturating_add(3);
        // Check dual ENOSPC / inode / cumulative snapshot byte guard BEFORE creating staging files.
        check_enospc_and_inode_guard(
            &self.quota_telemetry,
            self.cumulative_snapshot_bytes,
            projected_bytes,
            projected_inodes,
            &self.policy,
        )?;

        self.tx_counter = self.tx_counter.saturating_add(1);
        let tx_id = format!("tx_{now_mono_ms}_{:06}", self.tx_counter);
        let snapshot_id = format!("snap_{now_mono_ms}_{:06}", self.tx_counter);

        let prep_path = self.journal_dir.join(format!("{tx_id}.prep"));
        let open_path = self.journal_dir.join(format!("{tx_id}.open"));
        let post_path = self.journal_dir.join(format!("{tx_id}.post"));
        let committed_path = self.journal_dir.join(format!("{tx_id}.committed"));

        let mut prep_guard = StagingCleanupGuard::new(prep_path.clone());

        // Phase 1a: Write initial .prep marker + sync_all + journal_dir sync_all.
        let initial_rec = TxRecord {
            tx_id: tx_id.clone(),
            snapshot_id: snapshot_id.clone(),
            phase: TxPhase::Prep,
            pinned: false,
            snapshot_bytes: 0,
            created_mono_ms: now_mono_ms,
            entries: Vec::new(),
            post_images: Vec::new(),
        };
        write_wal_file(&prep_path, &serialize_tx_record(&initial_rec), self.strict_fsync)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }

        if crash_at == Some(SimulatedCrashPoint::AfterPrepBeforeOpen) {
            // Simulate abrupt kill leaving .prep orphan behind.
            prep_guard.commit_keep();
            return Err(GateError::JournalError(
                "SIMULATED_CRASH: AfterPrepBeforeOpen".into(),
            ));
        }

        // Phase 1b: Capture pre-image snapshot (Existed + AbsentCreated tombstones).
        let snap_handle = self.driver.capture_snapshot(
            &tx_id,
            &snapshot_id,
            &rel_targets,
            self.strict_fsync,
        )?;
        let mut snap_dir_guard = StagingCleanupGuard::new(snap_handle.storage_dir.clone());

        // Re-check byte quota with exact captured snapshot bytes.
        check_enospc_and_inode_guard(
            &self.quota_telemetry,
            self.cumulative_snapshot_bytes,
            snap_handle.total_bytes,
            projected_inodes,
            &self.policy,
        )?;

        let mut tx_rec = TxRecord {
            tx_id: tx_id.clone(),
            snapshot_id: snapshot_id.clone(),
            phase: TxPhase::Open,
            pinned: false,
            snapshot_bytes: snap_handle.total_bytes,
            created_mono_ms: now_mono_ms,
            entries: snap_handle.entries.clone(),
            post_images: Vec::new(),
        };

        // Write full pre-images into .prep + sync_all, then atomically rename .prep -> .open + dir sync.
        write_wal_file(&prep_path, &serialize_tx_record(&tx_rec), self.strict_fsync)?;
        fs::rename(&prep_path, &open_path)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }
        // Disarm RAII guards: ownership now belongs to the durable .open WAL entry!
        prep_guard.commit_keep();
        snap_dir_guard.commit_keep();

        if crash_at == Some(SimulatedCrashPoint::AfterOpenBeforeMutate) {
            return Err(GateError::JournalError(
                "SIMULATED_CRASH: AfterOpenBeforeMutate".into(),
            ));
        }

        // Phase 2: Apply mutations to confined target paths.
        // GATE-10: On a genuine mid-batch I/O or confinement error (NOT a SimulatedCrashPoint),
        // immediately roll back the `.open` transaction so zero dirty state lingers on disk!
        let half = (ops.len() / 2).max(1);
        for (idx, op) in ops.iter().enumerate() {
            let step_res: Result<(), GateError> = match op {
                FileMutationOp::WriteFile {
                    rel_path,
                    contents,
                    mode,
                } => (|| {
                    let confined = self.driver.sandbox().confine_relative(rel_path, true)?;
                    AtomicCowDirDriver::atomic_write_file(
                        &confined,
                        contents,
                        *mode,
                        self.strict_fsync,
                    )
                })(),
                FileMutationOp::DeleteFile { rel_path } => (|| {
                    let confined = self.driver.sandbox().confine_relative(rel_path, true)?;
                    if confined.exists() {
                        fs::remove_file(&confined)?;
                        if self.strict_fsync {
                            if let Some(p) = confined.parent() {
                                sync_dir(p)?;
                            }
                        }
                    }
                    Ok(())
                })(),
            };
            if let Err(err) = step_res {
                let _ = self.driver.restore_snapshot(&snap_handle, self.strict_fsync);
                self.record_reverted_tx(&tx_id);
                let _ = self.write_reverted_json_atomic();
                let _ = fs::remove_file(&open_path);
                let _ = fs::remove_file(&post_path);
                let _ = self.driver.delete_snapshot(&snap_handle);
                if self.strict_fsync {
                    let _ = sync_dir(&self.journal_dir);
                }
                return Err(err);
            }
            if crash_at == Some(SimulatedCrashPoint::AfterHalfMutateBeforeCommit)
                && idx + 1 == half
            {
                return Err(GateError::JournalError(
                    "SIMULATED_CRASH: AfterHalfMutateBeforeCommit".into(),
                ));
            }
        }

        if crash_at == Some(SimulatedCrashPoint::AfterFullMutateBeforeCommit) {
            return Err(GateError::JournalError(
                "SIMULATED_CRASH: AfterFullMutateBeforeCommit".into(),
            ));
        }

        // Record post-images for safe explicit user undo verification.
        let mut post_images = Vec::with_capacity(rel_targets.len());
        for rel in &rel_targets {
            let confined = self.driver.sandbox().confine_relative(rel, true)?;
            if confined.exists() {
                let meta = fs::symlink_metadata(&confined)?;
                let sec = FileSecurityInfo::from_metadata(&meta);
                let data = fs::read(&confined)?;
                post_images.push(PostImageRecord {
                    rel_path: rel.clone(),
                    existed_after: true,
                    post_sha256: Some(sha256(&data)),
                    post_mode: Some(strip_suid_sgid(sec.mode)),
                });
            } else {
                post_images.push(PostImageRecord {
                    rel_path: rel.clone(),
                    existed_after: false,
                    post_sha256: None,
                    post_mode: None,
                });
            }
        }

        // Persist post-images sidecar + atomic rename .open -> .committed + journal_dir sync_all.
        tx_rec.phase = TxPhase::Committed;
        tx_rec.post_images = post_images;
        write_wal_file(&post_path, &serialize_post_images(&tx_rec.post_images), self.strict_fsync)?;
        fs::rename(&open_path, &committed_path)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }

        self.cumulative_snapshot_bytes = self
            .cumulative_snapshot_bytes
            .saturating_add(tx_rec.snapshot_bytes);
        self.ring.push_back(tx_rec);

        Ok(CommitReceipt {
            tx_id,
            snapshot_id,
            snapshot_bytes: snap_handle.total_bytes,
            mutated_count: ops.len(),
        })
    }

    /// Startup / `daehand`-disconnect crash recovery (`< 1 s` SLO):
    /// 1. Removes orphaned `.prep` staging files and unused snapshot dirs.
    /// 2. Restores every `.open` transaction (unlinking `AbsentCreated` first, restoring `Existed`
    ///    with `0o6000` stripped, atomically updating `reverted.json` via `rename`).
    /// 3. Reloads `.committed` transactions into the bounded ring.
    pub fn recover_on_startup(&mut self) -> Result<RecoveryReport, GateError> {
        let t0 = Instant::now();
        let mut cleaned_prep = 0usize;
        let mut reverted_open = 0usize;
        let mut restored_existed = 0usize;
        let mut unlinked_created = 0usize;
        let mut loaded_committed = 0usize;

        self.ring.clear();
        self.cumulative_snapshot_bytes = 0;

        // GATE-24: Reload persisted reverted.json instead of wiping history on restart.
        for prev_id in load_reverted_history(&self.journal_dir.join("reverted.json")) {
            if let Some((_, ctr)) = parse_tx_id_order(&prev_id) {
                self.tx_counter = self.tx_counter.max(ctr);
            }
            self.record_reverted_tx(&prev_id);
        }

        let mut prep_files = Vec::new();
        let mut open_files = Vec::new();
        let mut committed_files = Vec::new();

        for entry in fs::read_dir(&self.journal_dir)? {
            let entry = entry?;
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if let Some((_, ctr)) = parse_tx_filename_order(name) {
                    self.tx_counter = self.tx_counter.max(ctr);
                }
                if name.ends_with(".prep") {
                    prep_files.push(path);
                } else if name.ends_with(".open") {
                    open_files.push(path);
                } else if name.ends_with(".committed") {
                    committed_files.push(path);
                }
            }
        }
        // GATE-10: Sort `.open` numerically DESCENDING by (created_mono_ms, counter) so newer
        // overlapping transactions revert before older ones; sort `.committed` numerically ASCENDING.
        prep_files.sort();
        open_files.sort_by(|a, b| {
            let ka = parse_path_order(a);
            let kb = parse_path_order(b);
            kb.cmp(&ka).then_with(|| b.cmp(a))
        });
        committed_files.sort_by(|a, b| {
            let ka = parse_path_order(a);
            let kb = parse_path_order(b);
            ka.cmp(&kb).then_with(|| a.cmp(b))
        });

        // 1. Clean orphaned .prep files and any half-created staging snapshot dirs.
        for p in prep_files {
            if let Ok(content) = fs::read_to_string(&p) {
                if let Ok(rec) = deserialize_tx_record(&content, TxPhase::Prep) {
                    let snap_dir = self.driver.snapshots_root().join(&rec.snapshot_id);
                    if snap_dir.exists() {
                        let _ = fs::remove_dir_all(&snap_dir);
                    }
                }
            }
            let _ = fs::remove_file(&p);
            cleaned_prep += 1;
        }

        // 2. Revert every `.open` transaction atomically; quarantine corrupt `.open` files
        // instead of bricking startup (`GATE-10`).
        for p in open_files {
            let content = match fs::read_to_string(&p) {
                Ok(c) => c,
                Err(_) => {
                    quarantine_corrupt_wal(&p);
                    continue;
                }
            };
            let rec = match deserialize_tx_record(&content, TxPhase::Open) {
                Ok(r) => r,
                Err(_) => {
                    quarantine_corrupt_wal(&p);
                    continue;
                }
            };
            if let Some((_, ctr)) = parse_tx_id_order(&rec.tx_id) {
                self.tx_counter = self.tx_counter.max(ctr);
            }
            let snap_dir = self.driver.snapshots_root().join(&rec.snapshot_id);
            let handle = SnapshotHandle {
                snapshot_id: rec.snapshot_id.clone(),
                tx_id: rec.tx_id.clone(),
                driver: StorageDriverKind::AtomicCowDir,
                storage_dir: snap_dir,
                entries: rec.entries.clone(),
                total_bytes: rec.snapshot_bytes,
            };

            let r = match self.driver.restore_snapshot(&handle, self.strict_fsync) {
                Ok(rep) => rep,
                Err(_) => {
                    quarantine_corrupt_wal(&p);
                    continue;
                }
            };
            restored_existed += r.restored_existed;
            unlinked_created += r.unlinked_created;
            reverted_open += 1;

            self.record_reverted_tx(&rec.tx_id);
            self.write_reverted_json_atomic()?;

            let _ = fs::remove_file(&p);
            let stray_post = self.journal_dir.join(format!("{}.post", rec.tx_id));
            let _ = fs::remove_file(&stray_post);
            let _ = self.driver.delete_snapshot(&handle);
        }

        // 3. Reload .committed records into the bounded ring.
        for p in committed_files {
            let Ok(content) = fs::read_to_string(&p) else {
                continue;
            };
            if let Ok(mut rec) = deserialize_tx_record(&content, TxPhase::Committed) {
                if let Some((_, ctr)) = parse_tx_id_order(&rec.tx_id) {
                    self.tx_counter = self.tx_counter.max(ctr);
                }
                let post_path = self.journal_dir.join(format!("{}.post", rec.tx_id));
                if let Ok(post_text) = fs::read_to_string(&post_path) {
                    if let Ok(posts) = deserialize_post_images(&post_text) {
                        rec.post_images = posts;
                    }
                }
                self.cumulative_snapshot_bytes = self
                    .cumulative_snapshot_bytes
                    .saturating_add(rec.snapshot_bytes);
                self.ring.push_back(rec);
                loaded_committed += 1;
            }
        }

        if self.strict_fsync && (cleaned_prep > 0 || reverted_open > 0) {
            sync_dir(&self.journal_dir)?;
        }

        Ok(RecoveryReport {
            cleaned_prep,
            reverted_open,
            restored_existed,
            unlinked_created,
            loaded_committed,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Explicit operator undo strictly verifying BOTH `(tx_id, snapshot_id)` AND that every
    /// live target file still matches `post_sha256` & `post_mode` (refusing to silently overwrite
    /// post-transaction user edits!).
    pub fn undo_committed(
        &mut self,
        tx_id: &str,
        snapshot_id: &str,
    ) -> Result<crate::storage::RestoreReport, GateError> {
        let pos = self
            .ring
            .iter()
            .position(|r| r.tx_id == tx_id && r.snapshot_id == snapshot_id)
            .ok_or_else(|| {
                GateError::JournalError(format!(
                    "undo rejected: no committed tx matching (tx_id='{tx_id}', snapshot_id='{snapshot_id}')"
                ))
            })?;

        let rec = self.ring[pos].clone();

        // GATE-10: Fail closed if post_images metadata is missing/corrupt so user-edit
        // protection can never be bypassed!
        if !rec.entries.is_empty() && rec.post_images.is_empty() {
            return Err(GateError::JournalError(format!(
                "undo refused: missing or corrupt post-image sidecar for tx '{tx_id}'"
            )));
        }

        // Pre-flight verification: EVERY target must still match recorded post_sha256 & post_mode!
        for post in &rec.post_images {
            let confined = self.driver.sandbox().confine_relative(&post.rel_path, true)?;
            if post.existed_after {
                if !confined.exists() {
                    return Err(GateError::PostTxModified(format!(
                        "undo refused: '{}' was deleted after tx '{}'",
                        post.rel_path, tx_id
                    )));
                }
                let meta = fs::symlink_metadata(&confined)?;
                let sec = FileSecurityInfo::from_metadata(&meta);
                let live_mode = strip_suid_sgid(sec.mode);
                let live_hash = sha256(&fs::read(&confined)?);

                if post.post_sha256 != Some(live_hash) {
                    return Err(GateError::PostTxModified(format!(
                        "undo refused: '{}' live SHA-256 differs from post_sha256 (post-tx user edit detected)",
                        post.rel_path
                    )));
                }
                if let Some(expected_mode) = post.post_mode {
                    if live_mode != expected_mode {
                        return Err(GateError::PostTxModified(format!(
                            "undo refused: '{}' live mode {:o} differs from post_mode {:o}",
                            post.rel_path, live_mode, expected_mode
                        )));
                    }
                }
            } else if confined.exists() {
                return Err(GateError::PostTxModified(format!(
                    "undo refused: '{}' was recreated after tx '{}'",
                    post.rel_path, tx_id
                )));
            }
        }

        let handle = SnapshotHandle {
            snapshot_id: rec.snapshot_id.clone(),
            tx_id: rec.tx_id.clone(),
            driver: StorageDriverKind::AtomicCowDir,
            storage_dir: self.driver.snapshots_root().join(&rec.snapshot_id),
            entries: rec.entries.clone(),
            total_bytes: rec.snapshot_bytes,
        };

        let report = self.driver.restore_snapshot(&handle, self.strict_fsync)?;

        self.record_reverted_tx(&rec.tx_id);
        self.write_reverted_json_atomic()?;

        let committed_path = self.journal_dir.join(format!("{}.committed", rec.tx_id));
        let post_path = self.journal_dir.join(format!("{}.post", rec.tx_id));
        let _ = fs::remove_file(&committed_path);
        let _ = fs::remove_file(&post_path);
        let _ = self.driver.delete_snapshot(&handle);
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }

        if let Some(removed) = self.ring.remove(pos) {
            self.cumulative_snapshot_bytes = self
                .cumulative_snapshot_bytes
                .saturating_sub(removed.snapshot_bytes);
        }

        Ok(report)
    }

    fn ensure_ring_capacity(&mut self) -> Result<(), GateError> {
        while self.ring.len() >= self.policy.max_snapshots {
            let evict_pos = self.ring.iter().position(|r| !r.pinned).ok_or_else(|| {
                GateError::QuotaExceeded(
                    "snapshot ring full and all active snapshots are pinned".into(),
                )
            })?;
            if let Some(evicted) = self.ring.remove(evict_pos) {
                let committed_path = self
                    .journal_dir
                    .join(format!("{}.committed", evicted.tx_id));
                let post_path = self.journal_dir.join(format!("{}.post", evicted.tx_id));
                let snap_dir = self.driver.snapshots_root().join(&evicted.snapshot_id);
                let _ = fs::remove_file(&committed_path);
                let _ = fs::remove_file(&post_path);
                if snap_dir.exists() {
                    let _ = fs::remove_dir_all(&snap_dir);
                }
                self.cumulative_snapshot_bytes = self
                    .cumulative_snapshot_bytes
                    .saturating_sub(evicted.snapshot_bytes);
            }
        }
        Ok(())
    }

    fn record_reverted_tx(&mut self, tx_id: &str) {
        if !self.reverted_history.iter().any(|existing| existing == tx_id) {
            self.reverted_history.push(tx_id.to_owned());
        }
    }

    fn write_reverted_json_atomic(&self) -> Result<(), GateError> {
        let mut json = String::from("{\"reverted_tx_ids\":[");
        for (i, id) in self.reverted_history.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push('"');
            json.push_str(id);
            json.push('"');
        }
        json.push_str("]}\n");

        let tmp = self.journal_dir.join("reverted.json.tmp");
        let dst = self.journal_dir.join("reverted.json");
        write_wal_file(&tmp, &json, self.strict_fsync)?;
        fs::rename(&tmp, &dst)?;
        if self.strict_fsync {
            sync_dir(&self.journal_dir)?;
        }
        Ok(())
    }
}

fn parse_tx_id_order(tx_id: &str) -> Option<(u64, u64)> {
    let rest = tx_id.strip_prefix("tx_")?;
    let (ms_s, ctr_s) = rest.rsplit_once('_')?;
    let ms = ms_s.parse::<u64>().ok()?;
    let ctr = ctr_s.parse::<u64>().ok()?;
    Some((ms, ctr))
}

fn parse_tx_filename_order(file_name: &str) -> Option<(u64, u64)> {
    let stem = file_name.split('.').next()?;
    parse_tx_id_order(stem)
}

fn parse_path_order(path: &Path) -> (u64, u64) {
    path.file_name()
        .and_then(|s| s.to_str())
        .and_then(parse_tx_filename_order)
        .unwrap_or((0, 0))
}

fn quarantine_corrupt_wal(path: &Path) {
    let mut os = path.as_os_str().to_os_string();
    os.push(".corrupt");
    let target = PathBuf::from(os);
    let _ = fs::rename(path, &target);
}

fn load_reverted_history(path: &Path) -> Vec<String> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Some(start) = raw.find('[') else {
        return Vec::new();
    };
    let Some(end) = raw[start..].find(']') else {
        return Vec::new();
    };
    let inner = &raw[start + 1..start + end];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let trimmed = part.trim().trim_matches('"');
        if !trimmed.is_empty() {
            out.push(trimmed.to_owned());
        }
    }
    out
}

fn write_wal_file(path: &Path, text: &str, strict_fsync: bool) -> Result<(), GateError> {
    let mut f = File::create(path)?;
    f.write_all(text.as_bytes())?;
    if strict_fsync {
        f.sync_all()?;
    }
    Ok(())
}

fn serialize_tx_record(rec: &TxRecord) -> String {
    let mut body = String::new();
    body.push_str(&format!("TX_ID={}\n", rec.tx_id));
    body.push_str(&format!("SNAPSHOT_ID={}\n", rec.snapshot_id));
    body.push_str(&format!("PINNED={}\n", if rec.pinned { 1 } else { 0 }));
    body.push_str(&format!("SNAPSHOT_BYTES={}\n", rec.snapshot_bytes));
    body.push_str(&format!("CREATED_MS={}\n", rec.created_mono_ms));
    for e in &rec.entries {
        match &e.kind {
            SnapshotEntryKind::Existed {
                pre_sha256,
                pre_mode,
                backup_file_name,
                byte_len,
            } => {
                body.push_str(&format!(
                    "ENTRY=EXISTED|{}|{}|{:o}|{}|{}\n",
                    e.rel_path,
                    to_hex(pre_sha256),
                    pre_mode,
                    backup_file_name,
                    byte_len
                ));
            }
            SnapshotEntryKind::AbsentCreated => {
                body.push_str(&format!("ENTRY=ABSENT|{}\n", e.rel_path));
            }
        }
    }
    let csum = crc32c(body.as_bytes());
    body.push_str(&format!("CRC32C={csum:08x}\n"));
    body
}

fn deserialize_tx_record(raw: &str, phase: TxPhase) -> Result<TxRecord, GateError> {
    let mut body = String::new();
    let mut expected_crc: Option<u32> = None;

    let mut tx_id = String::new();
    let mut snapshot_id = String::new();
    let mut pinned = false;
    let mut snapshot_bytes = 0u64;
    let mut created_mono_ms = 0u64;
    let mut entries = Vec::new();

    for line in raw.lines() {
        if let Some(hex) = line.strip_prefix("CRC32C=") {
            expected_crc = u32::from_str_radix(hex.trim(), 16).ok();
            continue;
        }
        body.push_str(line);
        body.push('\n');

        if let Some(v) = line.strip_prefix("TX_ID=") {
            tx_id = v.to_string();
        } else if let Some(v) = line.strip_prefix("SNAPSHOT_ID=") {
            snapshot_id = v.to_string();
        } else if let Some(v) = line.strip_prefix("PINNED=") {
            pinned = v.trim() == "1";
        } else if let Some(v) = line.strip_prefix("SNAPSHOT_BYTES=") {
            snapshot_bytes = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("CREATED_MS=") {
            created_mono_ms = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("ENTRY=EXISTED|") {
            let parts: Vec<&str> = v.split('|').collect();
            if parts.len() != 5 {
                return Err(GateError::JournalError("corrupt EXISTED WAL entry".into()));
            }
            let pre_sha256 = from_hex_32(parts[1])
                .ok_or_else(|| GateError::JournalError("invalid pre_sha256 hex".into()))?;
            let pre_mode = u32::from_str_radix(parts[2], 8)
                .map_err(|_| GateError::JournalError("invalid pre_mode octal".into()))?;
            let byte_len: u64 = parts[4]
                .parse()
                .map_err(|_| GateError::JournalError("invalid byte_len".into()))?;
            entries.push(SnapshotEntry {
                rel_path: parts[0].to_string(),
                kind: SnapshotEntryKind::Existed {
                    pre_sha256,
                    pre_mode,
                    backup_file_name: parts[3].to_string(),
                    byte_len,
                },
            });
        } else if let Some(v) = line.strip_prefix("ENTRY=ABSENT|") {
            entries.push(SnapshotEntry {
                rel_path: v.to_string(),
                kind: SnapshotEntryKind::AbsentCreated,
            });
        }
    }

    let got_crc = crc32c(body.as_bytes());
    if expected_crc != Some(got_crc) {
        return Err(GateError::JournalError(format!(
            "WAL CRC32C mismatch (expected {expected_crc:?}, got {got_crc:08x})"
        )));
    }
    if tx_id.is_empty() || snapshot_id.is_empty() {
        return Err(GateError::JournalError("WAL missing TX_ID or SNAPSHOT_ID".into()));
    }

    Ok(TxRecord {
        tx_id,
        snapshot_id,
        phase,
        pinned,
        snapshot_bytes,
        created_mono_ms,
        entries,
        post_images: Vec::new(),
    })
}

fn serialize_post_images(posts: &[PostImageRecord]) -> String {
    let mut body = String::new();
    for p in posts {
        if p.existed_after {
            let hex = p.post_sha256.map(|h| to_hex(&h)).unwrap_or_default();
            let mode = p.post_mode.unwrap_or(0o644);
            body.push_str(&format!("POST=EXISTED|{}|{}|{:o}\n", p.rel_path, hex, mode));
        } else {
            body.push_str(&format!("POST=DELETED|{}\n", p.rel_path));
        }
    }
    let csum = crc32c(body.as_bytes());
    body.push_str(&format!("CRC32C={csum:08x}\n"));
    body
}

fn deserialize_post_images(raw: &str) -> Result<Vec<PostImageRecord>, GateError> {
    let mut body = String::new();
    let mut expected_crc: Option<u32> = None;
    let mut out = Vec::new();

    for line in raw.lines() {
        if let Some(hex) = line.strip_prefix("CRC32C=") {
            expected_crc = u32::from_str_radix(hex.trim(), 16).ok();
            continue;
        }
        body.push_str(line);
        body.push('\n');

        if let Some(v) = line.strip_prefix("POST=EXISTED|") {
            let parts: Vec<&str> = v.split('|').collect();
            if parts.len() != 3 {
                return Err(GateError::JournalError("corrupt POST=EXISTED line".into()));
            }
            let h = from_hex_32(parts[1])
                .ok_or_else(|| GateError::JournalError("invalid post_sha256".into()))?;
            let m = u32::from_str_radix(parts[2], 8)
                .map_err(|_| GateError::JournalError("invalid post_mode".into()))?;
            out.push(PostImageRecord {
                rel_path: parts[0].to_string(),
                existed_after: true,
                post_sha256: Some(h),
                post_mode: Some(m),
            });
        } else if let Some(v) = line.strip_prefix("POST=DELETED|") {
            out.push(PostImageRecord {
                rel_path: v.to_string(),
                existed_after: false,
                post_sha256: None,
                post_mode: None,
            });
        }
    }

    let got_crc = crc32c(body.as_bytes());
    if expected_crc != Some(got_crc) {
        return Err(GateError::JournalError("POST sidecar CRC32C mismatch".into()));
    }
    Ok(out)
}
