use anyhow::{ensure, Result};
use cudarc::driver::sys;
use std::ffi::c_void;

fn check(err: sys::CUresult, msg: &str) -> Result<()> {
    ensure!(err == sys::CUresult::CUDA_SUCCESS, "{msg}: {err:?}");
    Ok(())
}

// Buffers freed on a stream stay in the device's default pool, not counted as
// free memory. Return them to the driver.
pub fn release_pool(stream: &std::sync::Arc<cudarc::driver::CudaStream>) -> Result<()> {
    stream.synchronize()?;
    let mut pool = std::ptr::null_mut();
    let device = stream.context().cu_device();
    check(
        unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, device) },
        "cuDeviceGetDefaultMemPool",
    )?;
    check(unsafe { sys::cuMemPoolTrimTo(pool, 0) }, "cuMemPoolTrimTo")
}

fn device_memory() -> sys::CUmemAllocationProp {
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    prop
}

// Copy between device addresses that no CudaSlice owns.
pub fn copy_device(dst: u64, src: u64, bytes: usize, stream: sys::CUstream) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let err = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream) };
    check(err, "cuMemcpyDtoDAsync")
}

pub struct VirtualKv {
    ptrs: [u64; 10],
    part: usize,
    gran: usize,
    mapped: Vec<usize>,
    handles: Vec<sys::CUmemGenericAllocationHandle>,
}

// 10 sparse-attention layers, each reserving virtual address space for the
// K/V rows of one or more sequences while mapping physical chunks on demand.
impl VirtualKv {
    // One sequence of CONTEXT rows (512 MiB per layer), its first rows mapped.
    pub fn new(bytes_per_layer: usize) -> Result<Self> {
        let mut kv = Self::partitioned(bytes_per_layer, 1, 16 << 20)?;
        kv.ensure_tokens(0, 8192)?;
        Ok(kv)
    }

    // `parts` sequences side by side in each layer's address range, mapped
    // in steps of at least `min_step` bytes. Nothing is mapped at first.
    pub fn partitioned(part_bytes: usize, parts: usize, min_step: usize) -> Result<Self> {
        let mut gran = 0usize;
        unsafe {
            check(
                sys::cuMemGetAllocationGranularity(
                    &mut gran,
                    &device_memory(),
                    sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                ),
                "cuMemGetAllocationGranularity",
            )?;
        }
        let step = gran.max(min_step).next_multiple_of(gran);
        let part = part_bytes.next_multiple_of(step);
        let mut ptrs = [0u64; 10];
        for p in &mut ptrs {
            let mut dptr: sys::CUdeviceptr = 0;
            unsafe {
                check(
                    sys::cuMemAddressReserve(&mut dptr, part * parts, step, 0, 0),
                    "cuMemAddressReserve",
                )?;
            }
            *p = dptr;
        }
        Ok(Self {
            ptrs,
            part,
            gran: step,
            mapped: vec![0; parts],
            handles: Vec::new(),
        })
    }

    pub fn mapped_mib(&self) -> usize {
        (self.ptrs.len() * self.mapped.iter().sum::<usize>()) >> 20
    }
    pub fn ptrs(&self) -> [u64; 10] {
        self.ptrs
    }
    // Address space of one sequence in one layer.
    pub fn part_bytes(&self) -> usize {
        self.part
    }

    pub fn ensure_tokens(&mut self, part: usize, tokens: usize) -> Result<()> {
        let needed = (tokens * 1024 * 2).min(self.part);
        if needed <= self.mapped[part] {
            return Ok(());
        }
        let target = needed.next_multiple_of(self.gran).min(self.part);
        let prop = device_memory();
        let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        access.location = prop.location;
        access.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        while self.mapped[part] < target {
            let off = (part * self.part + self.mapped[part]) as u64;
            let len = self.gran;
            for &base in &self.ptrs {
                let mut h: sys::CUmemGenericAllocationHandle = 0;
                unsafe {
                    check(sys::cuMemCreate(&mut h, len, &prop, 0), "cuMemCreate")?;
                    if let Err(e) = check(sys::cuMemMap(base + off, len, 0, h, 0), "cuMemMap") {
                        let _ = sys::cuMemRelease(h);
                        return Err(e);
                    }
                    self.handles.push(h);
                    check(
                        sys::cuMemSetAccess(base + off, len, &access, 1),
                        "cuMemSetAccess",
                    )?;
                    check(sys::cuMemsetD8_v2(base + off, 0, len), "cuMemsetD8")?;
                }
            }
            self.mapped[part] += len;
        }
        Ok(())
    }
}

impl Drop for VirtualKv {
    fn drop(&mut self) {
        unsafe {
            for (part, &bytes) in self.mapped.iter().enumerate() {
                for &base in self.ptrs.iter().filter(|_| bytes > 0) {
                    let _ = sys::cuMemUnmap(base + (part * self.part) as u64, bytes);
                }
            }
            for &h in &self.handles {
                let _ = sys::cuMemRelease(h);
            }
            for &base in &self.ptrs {
                if base != 0 {
                    let _ = sys::cuMemAddressFree(base, self.part * self.mapped.len());
                }
            }
        }
    }
}

pub struct PinnedBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for PinnedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedBuf<T> {}

impl<T: Copy> PinnedBuf<T> {
    pub fn new(len: usize) -> Result<Self> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).unwrap().max(4096);
        let mut raw: *mut c_void = std::ptr::null_mut();
        unsafe {
            check(sys::cuMemAllocHost_v2(&mut raw, bytes), "cuMemAllocHost")?;
            std::ptr::write_bytes(raw as *mut u8, 0, bytes);
        }
        Ok(Self {
            ptr: raw as *mut T,
            len,
        })
    }
    // The fused graph can read just the miss segments from the pinned
    // packet. The graph owns the packet until its stream completes.
    pub fn mapped(&self) -> Result<u64> {
        let mut p = 0;
        unsafe {
            check(
                sys::cuMemHostGetDevicePointer_v2(&mut p, self.ptr.cast(), 0),
                "map pinned PLE input",
            )?;
        }
        Ok(p)
    }
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub unsafe fn copy_from_device(&mut self, src: u64, stream: sys::CUstream) -> Result<()> {
        self.copy_slice_from_device(0, src, self.len, stream)
    }
    pub unsafe fn copy_slice_from_device(
        &mut self,
        offset: usize,
        src: u64,
        count: usize,
        stream: sys::CUstream,
    ) -> Result<()> {
        ensure!(offset + count <= self.len);
        check(
            sys::cuMemcpyDtoHAsync_v2(
                self.ptr.add(offset).cast(),
                src,
                count * std::mem::size_of::<T>(),
                stream,
            ),
            "D2H pinned",
        )
    }
    pub unsafe fn copy_slice_to_device(
        &self,
        offset: usize,
        dst: u64,
        count: usize,
        stream: sys::CUstream,
    ) -> Result<()> {
        ensure!(offset + count <= self.len);
        check(
            sys::cuMemcpyHtoDAsync_v2(
                dst,
                self.ptr.add(offset) as *const c_void,
                count * std::mem::size_of::<T>(),
                stream,
            ),
            "cuMemcpyHtoDAsync",
        )
    }
}

impl<T: Copy> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr as *mut c_void);
            }
        }
    }
}

#[cfg(windows)]
pub fn upload_unbuffered(
    path: &std::path::Path,
    items: &[(&String, usize, usize)],
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
) -> Result<std::collections::HashMap<String, cudarc::driver::CudaSlice<u8>>> {
    use cudarc::driver::DevicePtr;
    let mut out = std::collections::HashMap::with_capacity(items.len());
    let mut ranges = Vec::with_capacity(items.len());
    for &(name, offset, len) in items {
        let dev = unsafe { stream.alloc::<u8>(len) }?;
        ranges.push((offset, offset + len, dev.device_ptr(stream).0));
        out.insert(name.clone(), dev);
    }
    read_to_device(path, &ranges, stream)?;
    Ok(out)
}

// Copies file ranges (start, end, device pointer), sorted by start and not
// overlapping, to device memory.
#[cfg(windows)]
pub fn read_to_device(
    path: &std::path::Path,
    ranges: &[(usize, usize, u64)],
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
) -> Result<()> {
    use std::os::windows::fs::{FileExt, OpenOptionsExt};
    const CHUNK: usize = 64 << 20;
    const ALIGN: usize = 4096;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x20000000) // FILE_FLAG_NO_BUFFERING
        .open(path)?;
    let file_len = file.metadata()?.len() as usize;
    for &(lo, hi, _) in ranges {
        ensure!(lo < hi && hi <= file_len);
    }
    // Keep one read in flight on the host while the previous slab is
    // being uploaded. The sorted ranges often share a 4 KiB sector.
    let mut slots = [
        (PinnedBuf::<u8>::new(CHUNK)?, stream.record_event(None)?),
        (PinnedBuf::<u8>::new(CHUNK)?, stream.record_event(None)?),
    ];
    let copy = (|| -> Result<()> {
        let mut first = 0;
        let mut cursor = 0;
        let mut turn = 0;
        while first < ranges.len() {
            let start = cursor.max(ranges[first].0 & !(ALIGN - 1));
            let (stage, event) = &mut slots[turn];
            event.synchronize()?;
            let want = CHUNK.min((file_len - start).next_multiple_of(ALIGN));
            let got = file.seek_read(&mut stage.as_mut_slice()[..want], start as u64)?;
            ensure!(
                got == want.min(file_len - start),
                "short model read at {start}"
            );
            cursor = start + got;
            while let Some(&(lo, hi, dst)) = ranges.get(first) {
                if lo >= cursor {
                    break;
                }
                let from = start.max(lo);
                let n = cursor.min(hi) - from;
                unsafe {
                    stage.copy_slice_to_device(
                        from - start,
                        dst + (from - lo) as u64,
                        n,
                        stream.cu_stream(),
                    )?;
                }
                if hi > cursor {
                    break;
                }
                first += 1;
            }
            event.record(stream)?;
            turn ^= 1;
        }
        Ok(())
    })();
    // Also drain on short reads and driver errors before freeing pinned memory.
    stream.synchronize()?;
    copy
}

pub fn warm_mmap(bytes: &[u8]) {
    let pages = bytes.len() / 4096;
    if pages == 0 {
        return;
    }
    let threads = 16usize.min(pages);
    let per = pages.div_ceil(threads);
    std::thread::scope(|s| {
        for t in 0..threads {
            let start = t * per;
            let end = ((t + 1) * per).min(pages);
            s.spawn(move || {
                let mut acc = 0u8;
                for p in start..end {
                    acc ^= unsafe { std::ptr::read_volatile(&bytes[p * 4096]) };
                }
                std::hint::black_box(acc);
            });
        }
    });
}
