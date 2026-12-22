// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

// UNSAFETY: implementing GuestMemoryAccess for a recording test backing.
#![expect(unsafe_code)]

use super::*;
use guestmem::GuestMemoryAccess;
use guestmem::GuestMemoryBackingError;
use pal_async::DefaultDriver;
use pal_async::async_test;
use pal_event::Event;
use parking_lot::Mutex;
use std::ptr::NonNull;
use virtio::queue::QueueParams;
use virtio::spec::queue::DescriptorFlags;
use virtio::test_helpers::init_avail_ring;
use virtio::test_helpers::init_used_ring;
use virtio::test_helpers::make_available;
use virtio::test_helpers::read_used_idx;
use virtio::test_helpers::wait_for_used;
use virtio::test_helpers::write_descriptor;
use vmcore::interrupt::Interrupt;
use vmcore::vm_task::SingleDriverBackend;

const QUEUE_SIZE: u16 = 16;
const DESC_ADDR: u64 = 0x0000;
const AVAIL_ADDR: u64 = 0x1000;
const USED_ADDR: u64 = 0x2000;
const DATA_ADDR: u64 = 0x3000;
const MEM_SIZE: usize = 0x400000;

/// Heap memory that records discards instead of releasing anything.
struct RecordingMemory {
    memory: GuestMemory,
    discards: Arc<Mutex<Vec<(u64, u64)>>>,
}

// SAFETY: the backing owns the fully allocated heap mapping for its lifetime.
unsafe impl GuestMemoryAccess for RecordingMemory {
    fn mapping(&self) -> Option<NonNull<u8>> {
        NonNull::new(self.memory.full_mapping().unwrap().0)
    }

    fn max_address(&self) -> u64 {
        self.memory.full_mapping().unwrap().1 as u64
    }

    fn discard(&self, address: u64, len: u64) -> Result<bool, GuestMemoryBackingError> {
        self.discards.lock().push((address, len));
        Ok(true)
    }
}

struct Harness {
    device: VirtioBalloonDevice,
    mem: GuestMemory,
    driver: DefaultDriver,
    queue_event: Event,
    interrupt: Event,
    avail_idx: u16,
    used_idx: u16,
    next_desc: u16,
}

impl Harness {
    fn new(driver: &DefaultDriver, mem: GuestMemory) -> Self {
        init_avail_ring(&mem, AVAIL_ADDR);
        init_used_ring(&mem, USED_ADDR);
        Self {
            device: VirtioBalloonDevice::new(&VmTaskDriverSource::new(SingleDriverBackend::new(
                driver.clone(),
            ))),
            mem,
            driver: driver.clone(),
            queue_event: Event::new(),
            interrupt: Event::new(),
            avail_idx: 0,
            used_idx: 0,
            next_desc: 0,
        }
    }

    fn recording(driver: &DefaultDriver) -> (Self, Arc<Mutex<Vec<(u64, u64)>>>) {
        let discards = Arc::new(Mutex::new(Vec::new()));
        let mem = GuestMemory::new(
            "balloon test",
            RecordingMemory {
                memory: GuestMemory::allocate(MEM_SIZE),
                discards: discards.clone(),
            },
        );
        (Self::new(driver, mem), discards)
    }

    async fn start(&mut self, idx: u16, initial_state: Option<QueueState>) {
        self.device
            .start_queue(
                idx,
                QueueResources {
                    params: QueueParams {
                        size: QUEUE_SIZE,
                        enable: true,
                        desc_addr: DESC_ADDR,
                        avail_addr: AVAIL_ADDR,
                        used_addr: USED_ADDR,
                    },
                    notify: Interrupt::from_event(self.interrupt.clone()),
                    event: self.queue_event.clone(),
                    guest_memory: self.mem.clone(),
                },
                &VirtioDeviceFeatures::new(),
                initial_state,
            )
            .await
            .unwrap();
    }

    /// Posts one chain of `(address, length)` buffers and waits for it to be
    /// returned.
    async fn submit(&mut self, buffers: &[(u64, u32)], writable: bool) {
        let head = self.next_desc;
        for (i, &(address, length)) in buffers.iter().enumerate() {
            let last = i + 1 == buffers.len();
            let index = self.next_desc;
            self.next_desc += 1;
            write_descriptor(
                &self.mem,
                DESC_ADDR,
                index,
                address,
                length,
                DescriptorFlags::new().with_write(writable).with_next(!last),
                if last { 0 } else { index + 1 },
            );
        }
        make_available(&self.mem, AVAIL_ADDR, QUEUE_SIZE, head, &mut self.avail_idx);
        self.queue_event.signal();
        let (id, len) = wait_for_used(
            &self.driver,
            &self.interrupt,
            &self.mem,
            USED_ADDR,
            QUEUE_SIZE,
            &mut self.used_idx,
        )
        .await;
        assert_eq!((id, len), (head, 0));
    }

    /// Writes PFNs to guest memory and submits them on the current queue.
    async fn submit_pfns(&mut self, pfns: &[u32]) {
        let bytes: Vec<u8> = pfns.iter().flat_map(|pfn| pfn.to_le_bytes()).collect();
        self.mem.write_at(DATA_ADDR, &bytes).unwrap();
        self.submit(&[(DATA_ADDR, bytes.len() as u32)], false).await;
    }
}

#[async_test]
async fn advertises_free_page_reporting(driver: DefaultDriver) {
    let traits = Harness::new(&driver, GuestMemory::allocate(MEM_SIZE))
        .device
        .traits();
    assert_eq!(traits.device_id, VirtioDeviceType::BALLOON);
    assert_eq!(traits.max_queues, 3);
    assert_eq!(
        traits.device_features.bank(0) & FEATURE_REPORTING,
        FEATURE_REPORTING
    );
}

#[async_test]
async fn config_requests_no_pages(driver: DefaultDriver) {
    let mut harness = Harness::new(&driver, GuestMemory::allocate(MEM_SIZE));
    let mut config = [0xffu8; 8];
    harness.device.read_config(0, &mut config).await;
    assert_eq!(config, [0; 8]);
    // Writes to `actual` are accepted and do not change the configuration.
    harness.device.write_registers_u32(4, 7).await;
    harness.device.read_config(4, &mut config[..4]).await;
    assert_eq!(config[..4], [0; 4]);
}

#[async_test]
async fn reported_ranges_are_discarded(driver: DefaultDriver) {
    let (mut harness, discards) = Harness::recording(&driver);
    harness.start(REPORTING_QUEUE, None).await;
    harness
        .submit(&[(0x200000, 0x200000), (0x10000, 0x1000)], true)
        .await;
    assert_eq!(*discards.lock(), [(0x200000, 0x200000), (0x10000, 0x1000)]);
    assert_eq!(harness.device.stats.reported_bytes.get(), 0x201000);
    assert_eq!(harness.device.stats.discarded_bytes.get(), 0x201000);
    assert_eq!(harness.device.stats.errors.get(), 0);
}

#[async_test]
async fn unaligned_or_out_of_range_reports_are_completed_and_counted(driver: DefaultDriver) {
    let (mut harness, discards) = Harness::recording(&driver);
    harness.start(REPORTING_QUEUE, None).await;
    harness
        .submit(
            &[
                (0x10800, 0x1000),
                (MEM_SIZE as u64 - 0x1000, 0x2000),
                (0x20000, 0x1000),
            ],
            true,
        )
        .await;
    // Only the valid range reaches the backing; the request still completes.
    assert_eq!(*discards.lock(), [(0x20000, 0x1000)]);
    assert_eq!(harness.device.stats.errors.get(), 2);
}

#[async_test]
async fn unsupported_backing_counts_bytes(driver: DefaultDriver) {
    let mut harness = Harness::new(&driver, GuestMemory::allocate(MEM_SIZE));
    harness.start(REPORTING_QUEUE, None).await;
    harness.submit(&[(0x200000, 0x200000)], true).await;
    assert_eq!(harness.device.stats.unsupported_bytes.get(), 0x200000);
    assert_eq!(harness.device.stats.discarded_bytes.get(), 0);
}

#[async_test]
async fn inflated_pages_are_merged_and_discarded(driver: DefaultDriver) {
    let (mut harness, discards) = Harness::recording(&driver);
    harness.start(INFLATE_QUEUE, None).await;
    harness.submit_pfns(&[0x100, 0x101, 0x102, 0x200]).await;
    assert_eq!(*discards.lock(), [(0x100000, 0x3000), (0x200000, 0x1000)]);
    assert_eq!(harness.device.stats.inflated_bytes.get(), 0x4000);
}

#[async_test]
async fn deflated_pages_are_not_discarded(driver: DefaultDriver) {
    let (mut harness, discards) = Harness::recording(&driver);
    harness.start(DEFLATE_QUEUE, None).await;
    harness.submit_pfns(&[0x100, 0x101]).await;
    assert!(discards.lock().is_empty());
    assert_eq!(harness.device.stats.deflated_bytes.get(), 0x2000);
}

#[async_test]
async fn restore_continues_from_saved_queue_state(driver: DefaultDriver) {
    let (mut harness, discards) = Harness::recording(&driver);
    assert!(harness.device.supports_save_restore());
    harness.start(REPORTING_QUEUE, None).await;
    harness.submit(&[(0x200000, 0x1000)], true).await;
    let state = harness
        .device
        .stop_queue(REPORTING_QUEUE)
        .await
        .expect("queue was started");
    assert!(harness.device.stop_queue(REPORTING_QUEUE).await.is_none());

    // A new device, as after restoring a snapshot in a new process.
    harness.device = VirtioBalloonDevice::new(&VmTaskDriverSource::new(SingleDriverBackend::new(
        driver.clone(),
    )));
    harness.start(REPORTING_QUEUE, Some(state)).await;
    harness.submit(&[(0x300000, 0x1000)], true).await;
    assert_eq!(*discards.lock(), [(0x200000, 0x1000), (0x300000, 0x1000)]);
    assert_eq!(read_used_idx(&harness.mem, USED_ADDR), 2);
}
