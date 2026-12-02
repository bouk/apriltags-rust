//! Data stacks in the style of Goose, on the `Allocator` API of Rust 1.100.
//!
//! Goose has no heap: each dynamic value is on one of some data stacks.
//! Growth moves a pointer, and the end of a scope puts the pointer back.
//! [`Stack`] gives the same to `Vec<T, &Stack>` and `Box<T, &Stack>`:
//!
//! - `allocate` moves the top of the stack up.
//! - `deallocate` of the top block moves the top down (locals drop in
//!   reverse order, so a scope gives its memory back as it ends).
//! - `grow` of the top block moves the top up: the data does not move.
//! - When the last block of a stack is released, the stack is empty again.
//!
//! The Goose compiler puts values that grow at the same time on different
//! stacks. Here the program selects the stack: [`Stacks`] is a set of
//! lanes, and each array that grows while others grow gets its own lane.
//!
//! As in the Goose runtime (`gs_os_reserve`), a stack is one large region
//! of address space (2 GB, `MAP_NORESERVE`): the system commits a page
//! when the program first writes to it. So growth never moves data, and
//! the committed pages stay with the stack: the next frame uses the same
//! (cached) memory and no call to the system allocator is made. Where
//! the system gives no such region, the stack uses chunks from the global
//! allocator, which grow by a factor of 2.

use std::alloc::{AllocError, Allocator, Global, Layout};
use std::cell::{Cell, RefCell};
use std::ptr::NonNull;

/// Block sizes are multiples of this, and blocks start on a multiple of
/// it: each array starts on its own cache line.
const GRAIN: usize = 64;
const MIN_CHUNK: usize = 1 << 16;
/// The address space of a stack (the Goose default, GS_STACK_RESERVE).
const RESERVE: usize = 2048 << 20;

/// Address space for one stack, committed on use.
#[cfg(all(target_pointer_width = "64", any(target_os = "linux", target_os = "android", target_os = "macos")))]
fn os_reserve(size: usize) -> Option<*mut u8> {
    // SAFETY: an anonymous private mapping at an address that the system selects.
    let p = unsafe {
        libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0)
    };
    if p == libc::MAP_FAILED {
        return None;
    }
    // Most stacks hold a few bytes, which a transparent huge page at the
    // start would commit 2 MB for.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    // SAFETY: the range is in the new mapping.
    unsafe {
        libc::madvise(p, 2 << 20, libc::MADV_NOHUGEPAGE)
    };
    Some(p as *mut u8)
}

#[cfg(not(all(target_pointer_width = "64", any(target_os = "linux", target_os = "android", target_os = "macos"))))]
fn os_reserve(_size: usize) -> Option<*mut u8> {
    None
}

/// SAFETY: (p, size) is a region from os_reserve that nothing uses.
unsafe fn os_release(p: *mut u8, size: usize) {
    #[cfg(unix)]
    // SAFETY: the caller's contract.
    unsafe {
        libc::munmap(p as *mut _, size)
    };
    #[cfg(not(unix))]
    let _ = (p, size);
}

#[inline(always)]
fn round(n: usize) -> usize {
    (n + GRAIN - 1) & !(GRAIN - 1)
}

/// One data stack. Not `Sync`: each thread has its own stacks.
pub struct Stack {
    base: Cell<*mut u8>,
    cap: Cell<usize>,
    top: Cell<usize>,
    /// Blocks that are in use (in the chunk and in the retired chunks).
    live: Cell<usize>,
    /// The chunk is a region from the system, not from the global allocator.
    region: Cell<bool>,
    has_retired: Cell<bool>,
    /// Full chunks that still hold blocks. They go when the stack is empty.
    retired: RefCell<Vec<(*mut u8, usize, bool)>>,
}

// A stack owns its memory. A move to another thread is possible only when
// no value borrows the stack.
unsafe impl Send for Stack {}

impl Default for Stack {
    fn default() -> Self {
        Self::new()
    }
}

impl Stack {
    pub const fn new() -> Stack {
        Stack {
            base: Cell::new(std::ptr::null_mut()),
            cap: Cell::new(0),
            top: Cell::new(0),
            live: Cell::new(0),
            region: Cell::new(false),
            has_retired: Cell::new(false),
            retired: RefCell::new(Vec::new()),
        }
    }

    /// The bytes in use.
    pub fn used(&self) -> usize {
        self.top.get()
    }

    /// The bytes that the stack holds.
    pub fn capacity(&self) -> usize {
        self.cap.get()
    }

    #[inline(always)]
    fn block(&self, off: usize, size: usize) -> NonNull<[u8]> {
        // SAFETY: off is in the chunk, so the pointer is not null.
        let p = unsafe { NonNull::new_unchecked(self.base.get().add(off)) };
        NonNull::slice_from_raw_parts(p, size)
    }

    /// Whether the block at `ptr` of `size` bytes is the top block; its
    /// offset.
    #[inline(always)]
    fn is_top(&self, ptr: NonNull<u8>, size: usize) -> (bool, usize) {
        let off = (ptr.as_ptr() as usize).wrapping_sub(self.base.get() as usize);
        let top = self.top.get();
        (off < top && off + round(size) == top, off)
    }

    #[cold]
    #[inline(never)]
    fn allocate_slow(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if layout.align() > GRAIN {
            return Err(AllocError);
        }
        let need = round(layout.size());
        if self.cap.get() == 0
            && need <= RESERVE
            && let Some(p) = os_reserve(RESERVE)
        {
            // the first use: one region for the life of the stack
            self.base.set(p);
            self.cap.set(RESERVE);
            self.region.set(true);
            self.top.set(need);
            self.live.set(self.live.get() + 1);
            return Ok(self.block(0, layout.size()));
        }
        let new_cap = need.max(self.cap.get().saturating_mul(2)).max(MIN_CHUNK);
        let chunk = Global.allocate(Layout::from_size_align(new_cap, GRAIN).map_err(|_| AllocError)?)?;
        let old = (self.base.get(), self.cap.get(), self.region.get());
        self.region.set(false);
        if old.1 != 0 {
            if self.live.get() == 0 {
                // SAFETY: the chunk came from Global with this layout, and no block is in use.
                unsafe { free_chunk(old) };
            } else {
                self.retired.borrow_mut().push(old);
                self.has_retired.set(true);
            }
        }
        self.base.set(chunk.as_ptr() as *mut u8);
        self.cap.set(new_cap);
        self.top.set(need);
        self.live.set(self.live.get() + 1);
        Ok(self.block(0, layout.size()))
    }

    /// The stack is empty: release the retired chunks, and get one chunk
    /// that holds all that was in use.
    #[cold]
    #[inline(never)]
    fn merge_chunks(&self) {
        let mut total = self.cap.get();
        for c in self.retired.borrow_mut().drain(..) {
            total += c.1;
            // SAFETY: the chunk came from Global with this layout, and no block is in use.
            unsafe { free_chunk(c) };
        }
        self.has_retired.set(false);
        // SAFETY: as above.
        unsafe { free_chunk((self.base.get(), self.cap.get(), self.region.get())) };
        self.base.set(std::ptr::null_mut());
        self.cap.set(0);
        self.region.set(false);
        if let Ok(l) = Layout::from_size_align(round(total), GRAIN)
            && let Ok(chunk) = Global.allocate(l)
        {
            self.base.set(chunk.as_ptr() as *mut u8);
            self.cap.set(l.size());
        }
    }
}

/// SAFETY: c is a chunk of a stack (address, size, from the system) that
/// nothing uses.
unsafe fn free_chunk(c: (*mut u8, usize, bool)) {
    if c.1 == 0 {
        return;
    }
    // SAFETY: the caller's contract.
    unsafe {
        if c.2 {
            os_release(c.0, c.1);
        } else {
            Global.deallocate(NonNull::new_unchecked(c.0), Layout::from_size_align_unchecked(c.1, GRAIN));
        }
    }
}

impl Drop for Stack {
    fn drop(&mut self) {
        for c in self.retired.get_mut().drain(..) {
            // SAFETY: no value can borrow the stack now.
            unsafe { free_chunk(c) };
        }
        // SAFETY: as above.
        unsafe { free_chunk((self.base.get(), self.cap.get(), self.region.get())) };
    }
}

#[inline(always)]
fn dangling(layout: Layout) -> NonNull<[u8]> {
    // SAFETY: an alignment is not zero.
    let p = unsafe { NonNull::new_unchecked(std::ptr::without_provenance_mut::<u8>(layout.align())) };
    NonNull::slice_from_raw_parts(p, 0)
}

// SAFETY: a block stays valid until it is deallocated: the top moves down
// only for the top block, the stack is reset only when no block is in use,
// and a chunk is released only then. A `&Stack` copy is the same allocator.
unsafe impl Allocator for Stack {
    #[inline]
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let size = layout.size();
        if size == 0 {
            return Ok(dangling(layout));
        }
        let top = self.top.get();
        let end = top + round(size);
        if end <= self.cap.get() && layout.align() <= GRAIN {
            self.top.set(end);
            self.live.set(self.live.get() + 1);
            return Ok(self.block(top, size));
        }
        self.allocate_slow(layout)
    }

    #[inline]
    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let b = self.allocate(layout)?;
        // SAFETY: the block has layout.size() bytes. The memory was in use before, so it is not zero.
        unsafe { (b.as_ptr() as *mut u8).write_bytes(0, layout.size()) };
        Ok(b)
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        let size = layout.size();
        if size == 0 {
            return;
        }
        let (top, off) = self.is_top(ptr, size);
        if top {
            self.top.set(off);
        }
        let live = self.live.get() - 1;
        self.live.set(live);
        if live == 0 {
            self.top.set(0);
            if self.has_retired.get() {
                self.merge_chunks();
            }
        }
    }

    #[inline]
    unsafe fn grow(&self, ptr: NonNull<u8>, old: Layout, new: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let osz = old.size();
        if osz != 0 && new.align() <= GRAIN {
            let (top, off) = self.is_top(ptr, osz);
            if top {
                // growth moves the top: the data stays where it is
                let end = off + round(new.size());
                if end <= self.cap.get() {
                    self.top.set(end);
                    return Ok(NonNull::slice_from_raw_parts(ptr, new.size()));
                }
            }
        }
        let b = self.allocate(new)?;
        // SAFETY: both blocks hold osz bytes, and they are different blocks.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.as_ptr(), b.as_ptr() as *mut u8, osz);
            self.deallocate(ptr, old);
        }
        Ok(b)
    }

    #[inline]
    unsafe fn grow_zeroed(&self, ptr: NonNull<u8>, old: Layout, new: Layout) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: the caller's contract is that of grow.
        let b = unsafe { self.grow(ptr, old, new)? };
        // SAFETY: the block has new.size() bytes.
        unsafe { (b.as_ptr() as *mut u8).add(old.size()).write_bytes(0, new.size() - old.size()) };
        Ok(b)
    }

    #[inline]
    unsafe fn shrink(&self, ptr: NonNull<u8>, old: Layout, new: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if new.size() == 0 {
            // SAFETY: the caller gives a block of this stack.
            unsafe { self.deallocate(ptr, old) };
            return Ok(dangling(new));
        }
        if new.align() > GRAIN {
            return Err(AllocError);
        }
        let (top, off) = self.is_top(ptr, old.size());
        if top {
            self.top.set(off + round(new.size()));
        }
        Ok(NonNull::slice_from_raw_parts(ptr, new.size()))
    }
}

/// A `Vec` on a data stack.
pub type SVec<'a, T> = Vec<T, &'a Stack>;

/// A vector of `n` copies of `v` on the stack.
#[inline]
pub fn filled<T: Copy>(st: &Stack, n: usize, v: T) -> SVec<'_, T> {
    let mut x = Vec::with_capacity_in(n, st);
    x.resize(n, v);
    x
}

/// An empty vector on the stack, with room for `n` elements.
#[inline]
pub fn with_cap<T>(st: &Stack, n: usize) -> SVec<'_, T> {
    Vec::with_capacity_in(n, st)
}

/// The number of lanes of [`Stacks`].
pub const LANES: usize = 8;

/// The data stacks of one thread. Lane 0 is for scratch arrays of a known
/// size; give each array that grows its own lane.
#[derive(Default)]
pub struct Stacks {
    lanes: [Stack; LANES],
}

impl Stacks {
    pub const fn new() -> Stacks {
        Stacks { lanes: [const { Stack::new() }; LANES] }
    }

    #[inline(always)]
    pub fn lane(&self, i: usize) -> &Stack {
        &self.lanes[i]
    }

    /// The lane for scratch arrays.
    #[inline(always)]
    pub fn scratch(&self) -> &Stack {
        &self.lanes[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifo_gives_memory_back() {
        let st = Stack::new();
        {
            let a = filled(&st, 100, 1u8);
            let b = filled(&st, 1000, 2.0f64);
            assert_eq!(st.used(), 128 + 8000);
            assert_eq!(a[99], 1);
            assert_eq!(b[999], 2.0);
        }
        assert_eq!(st.used(), 0);
        let cap = st.capacity();
        for _ in 0..10 {
            let _c = filled(&st, 4000, 7u32);
        }
        assert_eq!(st.capacity(), cap);
    }

    #[test]
    fn top_grows_in_place() {
        let st = Stack::new();
        let _a = filled(&st, 10, 0u8);
        let mut v: SVec<u32> = Vec::new_in(&st);
        v.push(1);
        let p = v.as_ptr();
        for i in 0..1000 {
            v.push(i);
        }
        assert_eq!(p, v.as_ptr());
        assert_eq!(v[1000], 999);
    }

    #[test]
    fn grows_past_the_chunk() {
        let st = Stack::new();
        let a = filled(&st, 1000, 3u8);
        let mut v: SVec<u64> = Vec::new_in(&st);
        for i in 0..100_000u64 {
            v.push(i);
        }
        assert!(a.iter().all(|&x| x == 3));
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as u64));
        drop(v);
        drop(a);
        assert_eq!(st.used(), 0);
        // one chunk now holds all
        let cap = st.capacity();
        let mut v: SVec<u64> = Vec::new_in(&st);
        for i in 0..100_000u64 {
            v.push(i);
        }
        assert_eq!(st.capacity(), cap);
    }

    #[test]
    fn middle_block_stays_until_empty() {
        let st = Stack::new();
        let a = filled(&st, 64, 1u8);
        let b = filled(&st, 64, 2u8);
        drop(a);
        assert_eq!(st.used(), 128);
        assert_eq!(b[0], 2);
        drop(b);
        assert_eq!(st.used(), 0);
    }

    #[test]
    fn zeroed_and_boxes() {
        let st = Stack::new();
        {
            let _dirty = filled(&st, 256, 0xffu8);
        }
        let b: Box<[u64; 32], &Stack> = Box::new_in([0; 32], &st);
        assert!(b.iter().all(|&x| x == 0));
        let mut v: SVec<u8> = Vec::new_in(&st);
        v.resize(10, 5);
        v.shrink_to_fit();
        assert_eq!(v.len(), 10);
    }
}
