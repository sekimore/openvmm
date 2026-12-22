// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Virtio memory balloon device with free page reporting.
//!
//! Implements the virtio balloon device (device ID 5) as specified in the
//! VIRTIO 1.2 specification, §5.5 "Traditional Memory Balloon Device", with
//! the free page reporting feature (`VIRTIO_BALLOON_F_REPORTING`, §5.5.6.6).
//!
//! The guest reports ranges of free memory on the reporting queue, and the
//! device discards them with [`GuestMemory::discard`], returning the memory to
//! the host. The guest may reuse a reported page at any time without telling
//! the device; the page then reads as zeros or its previous contents.
//!
//! The host never asks the guest to inflate (`num_pages` stays zero), but
//! pages the guest does put on the inflate queue are discarded too, and the
//! deflate queue is accepted. No device state outlives a stop beyond the queue
//! indices, so the device supports save and restore.

#![cfg_attr(not(test), forbid(unsafe_code))]

pub mod resolver;

#[cfg(test)]
mod tests;

use anyhow::Context as _;
use futures::StreamExt;
use guestmem::GuestMemory;
use inspect::Inspect;
use inspect::InspectMut;
use inspect_counters::SharedCounter;
use pal_async::wait::PolledWait;
use std::sync::Arc;
use task_control::AsyncRun;
use task_control::Cancelled;
use task_control::InspectTaskMut;
use task_control::StopTask;
use task_control::TaskControl;
use virtio::DeviceTraits;
use virtio::DeviceTraitsSharedMemory;
use virtio::QueueResources;
use virtio::VirtioDevice;
use virtio::VirtioQueue;
use virtio::VirtioQueueCallbackWork;
use virtio::queue::QueueState;
use virtio::spec::VirtioDeviceFeatures;
use virtio::spec::VirtioDeviceType;
use vmcore::vm_task::VmTaskDriver;
use vmcore::vm_task::VmTaskDriverSource;
use zerocopy::Immutable;
use zerocopy::IntoBytes;
use zerocopy::KnownLayout;

/// Queue indices when only `VIRTIO_BALLOON_F_REPORTING` is offered: the stats
/// and free page hinting queues are absent, so reporting follows deflate.
const INFLATE_QUEUE: u16 = 0;
const DEFLATE_QUEUE: u16 = 1;
const REPORTING_QUEUE: u16 = 2;
const QUEUE_COUNT: u16 = 3;

/// `VIRTIO_BALLOON_F_REPORTING` (§5.5.3).
const FEATURE_REPORTING: u32 = 1 << 5;

/// Balloon page frame numbers are always in 4 KiB units (§5.5.6).
const PFN_SHIFT: u32 = 12;
const BALLOON_PAGE_SIZE: u64 = 1 << PFN_SHIFT;

/// The most bytes of PFNs read from one inflate request, to bound host memory.
/// Linux sends at most 256 PFNs (1 KiB) per request.
const MAX_INFLATE_BYTES: u64 = 64 * 1024;

/// The device configuration layout (§5.5.4), without the fields that belong
/// to features this device does not offer.
#[repr(C)]
#[derive(IntoBytes, Immutable, KnownLayout)]
struct BalloonConfig {
    num_pages: u32,
    actual: u32,
}

/// Counters shared by the queue workers.
#[derive(Debug, Default, Inspect)]
struct Stats {
    /// Bytes the guest reported free.
    reported_bytes: SharedCounter,
    /// Bytes the guest put on the inflate queue.
    inflated_bytes: SharedCounter,
    /// Bytes the guest took back on the deflate queue.
    deflated_bytes: SharedCounter,
    /// Bytes released to the host.
    discarded_bytes: SharedCounter,
    /// Bytes not released because the memory backing does not support it.
    unsupported_bytes: SharedCounter,
    /// Ranges that failed to discard, or were malformed.
    errors: SharedCounter,
}

/// Virtio balloon device.
#[derive(InspectMut)]
pub struct VirtioBalloonDevice {
    driver: VmTaskDriver,
    #[inspect(flatten)]
    stats: Arc<Stats>,
    #[inspect(skip)]
    workers: Vec<TaskControl<BalloonWorker, BalloonQueue>>,
}

impl VirtioBalloonDevice {
    /// Creates a new balloon device.
    pub fn new(driver_source: &VmTaskDriverSource) -> Self {
        let stats = Arc::new(Stats::default());
        Self {
            driver: driver_source.simple(),
            workers: (0..QUEUE_COUNT)
                .map(|index| {
                    TaskControl::new(BalloonWorker {
                        kind: QueueKind::from_index(index),
                        stats: stats.clone(),
                    })
                })
                .collect(),
            stats,
        }
    }
}

impl VirtioDevice for VirtioBalloonDevice {
    fn traits(&self) -> DeviceTraits {
        DeviceTraits {
            device_id: VirtioDeviceType::BALLOON,
            device_features: VirtioDeviceFeatures::new()
                .with_ring_event_idx(true)
                .with_ring_indirect_desc(true)
                .with_device_specific_low(FEATURE_REPORTING),
            max_queues: QUEUE_COUNT,
            device_register_length: size_of::<BalloonConfig>() as u32,
            shared_memory: DeviceTraitsSharedMemory::default(),
        }
    }

    async fn read_config(&mut self, offset: u16, dst: &mut [u8]) -> virtio::ConfigRevision {
        // The host never requests pages, and `actual` is informational for the
        // host, so the configuration never changes.
        let config = BalloonConfig {
            num_pages: 0,
            actual: 0,
        };
        virtio::read_config_bytes(config.as_bytes(), offset, dst);
        virtio::ConfigRevision::FIXED
    }

    async fn write_registers_u32(&mut self, offset: u16, val: u32) {
        tracing::trace!(offset, val, "balloon config write ignored");
    }

    async fn start_queue(
        &mut self,
        idx: u16,
        resources: QueueResources,
        features: &VirtioDeviceFeatures,
        initial_state: Option<QueueState>,
    ) -> anyhow::Result<()> {
        let worker = self
            .workers
            .get_mut(usize::from(idx))
            .with_context(|| format!("invalid queue index {idx}"))?;
        anyhow::ensure!(!worker.has_state(), "virtio queue already started");

        let queue_event = PolledWait::new(&self.driver, resources.event)
            .context("failed to create polled wait")?;
        let queue = VirtioQueue::new(
            *features,
            resources.params,
            resources.guest_memory.clone(),
            resources.notify,
            queue_event,
            initial_state,
        )
        .context("failed to create virtio queue")?;

        worker.insert(
            self.driver.clone(),
            "virtio-balloon-queue",
            BalloonQueue {
                queue,
                mem: resources.guest_memory,
            },
        );
        worker.start();
        Ok(())
    }

    async fn stop_queue(&mut self, idx: u16) -> Option<QueueState> {
        let worker = self.workers.get_mut(usize::from(idx))?;
        if !worker.has_state() {
            return None;
        }
        worker.stop().await;
        Some(worker.remove().queue.queue_state())
    }

    fn supports_save_restore(&self) -> bool {
        true
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Inspect)]
enum QueueKind {
    Inflate,
    Deflate,
    Reporting,
}

impl QueueKind {
    fn from_index(index: u16) -> Self {
        match index {
            INFLATE_QUEUE => Self::Inflate,
            DEFLATE_QUEUE => Self::Deflate,
            REPORTING_QUEUE => Self::Reporting,
            _ => unreachable!(),
        }
    }
}

#[derive(InspectMut)]
struct BalloonWorker {
    kind: QueueKind,
    #[inspect(skip)]
    stats: Arc<Stats>,
}

#[derive(InspectMut)]
struct BalloonQueue {
    queue: VirtioQueue,
    #[inspect(skip)]
    mem: GuestMemory,
}

impl InspectTaskMut<BalloonQueue> for BalloonWorker {
    fn inspect_mut(&mut self, req: inspect::Request<'_>, state: Option<&mut BalloonQueue>) {
        req.respond().merge(self).merge(state);
    }
}

impl AsyncRun<BalloonQueue> for BalloonWorker {
    async fn run(
        &mut self,
        stop: &mut StopTask<'_>,
        state: &mut BalloonQueue,
    ) -> Result<(), Cancelled> {
        loop {
            let work = stop.until_stopped(state.queue.next()).await?;
            let Some(work) = work else { break };
            match work {
                Ok(work) => {
                    self.process(&state.mem, &work);
                    state.queue.complete(work, 0);
                }
                Err(err) => {
                    tracelimit::error_ratelimited!(
                        err = &err as &dyn std::error::Error,
                        "balloon queue error"
                    );
                    break;
                }
            }
        }
        Ok(())
    }
}

impl BalloonWorker {
    fn process(&self, mem: &GuestMemory, work: &VirtioQueueCallbackWork) {
        match self.kind {
            QueueKind::Reporting => {
                // Each buffer describes one free range (§5.5.6.6).
                for range in &work.payload {
                    let len = u64::from(range.length);
                    self.stats.reported_bytes.add(len);
                    self.discard(mem, range.address, len);
                }
            }
            QueueKind::Inflate => {
                for (start, len) in read_pfn_ranges(mem, work, &self.stats) {
                    self.stats.inflated_bytes.add(len);
                    self.discard(mem, start, len);
                }
            }
            QueueKind::Deflate => {
                // The guest may use deflated pages right away: without
                // VIRTIO_BALLOON_F_MUST_TELL_HOST there is nothing to do.
                for (_, len) in read_pfn_ranges(mem, work, &self.stats) {
                    self.stats.deflated_bytes.add(len);
                }
            }
        }
    }

    fn discard(&self, mem: &GuestMemory, gpa: u64, len: u64) {
        match mem.discard(gpa, len) {
            Ok(true) => self.stats.discarded_bytes.add(len),
            Ok(false) => self.stats.unsupported_bytes.add(len),
            Err(err) => {
                self.stats.errors.increment();
                tracelimit::warn_ratelimited!(
                    error = &err as &dyn std::error::Error,
                    gpa,
                    len,
                    "failed to discard balloon pages"
                );
            }
        }
    }
}

/// Reads the PFN array of an inflate or deflate request and merges adjacent
/// pages into `(gpa, len)` ranges.
fn read_pfn_ranges(
    mem: &GuestMemory,
    work: &VirtioQueueCallbackWork,
    stats: &Stats,
) -> Vec<(u64, u64)> {
    let len = work.get_payload_length(false).min(MAX_INFLATE_BYTES);
    let mut buf = vec![0u8; len as usize];
    match work.read(mem, &mut buf) {
        Ok(n) => buf.truncate(n),
        Err(err) => {
            stats.errors.increment();
            tracelimit::warn_ratelimited!(
                error = &err as &dyn std::error::Error,
                "failed to read balloon pfns"
            );
            return Vec::new();
        }
    }
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for pfn in buf.chunks_exact(4) {
        let gpa = u64::from(u32::from_le_bytes(pfn.try_into().unwrap())) << PFN_SHIFT;
        match ranges.last_mut() {
            Some((start, len)) if *start + *len == gpa => *len += BALLOON_PAGE_SIZE,
            _ => ranges.push((gpa, BALLOON_PAGE_SIZE)),
        }
    }
    ranges
}
