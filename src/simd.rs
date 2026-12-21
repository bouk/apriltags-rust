//! Functions built once per instruction-set level, as a Goose `simd fn`:
//! a base version, an AVX2 version and an AVX-512 version, selected when
//! the program runs. The body is plain Rust; the compiler vectorizes it.
//! No version contracts `a * b + c` (Rust never does), so all versions
//! give the same bits.

#[cfg(target_arch = "x86_64")]
use std::sync::atomic::{AtomicU8, Ordering};

// Other processors have one version: the base (NEON on aarch64).
#[cfg(target_arch = "x86_64")]
static LEVEL: AtomicU8 = AtomicU8::new(0xff);

/// 0: base, 1: AVX2, 2: AVX-512.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn level() -> u8 {
    let l = LEVEL.load(Ordering::Relaxed);
    if l != 0xff { l } else { detect() }
}

#[cfg(target_arch = "x86_64")]
#[cold]
fn detect() -> u8 {
    let mut l = {
        let v3 = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt");
        let v4 = v3
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512cd")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl");
        if v4 {
            2
        } else if v3 {
            1
        } else {
            0
        }
    };
    // APRILTAG_SIMD=0|1|2 sets a lower level (for tests)
    if let Ok(s) = std::env::var("APRILTAG_SIMD")
        && let Ok(v) = s.parse::<u8>()
    {
        l = l.min(v);
    }
    LEVEL.store(l, Ordering::Relaxed);
    l
}

/// Define a function with a version per instruction-set level. The
/// functions that the body calls must be `#[inline(always)]` to get the
/// level of the version.
macro_rules! simd_fn {
    ($(#[$m:meta])* $vis:vis fn $name:ident($($arg:ident : $ty:ty),* $(,)?) $(-> $ret:ty)? $body:block) => {
        $(#[$m])*
        #[inline]
        $vis fn $name($($arg: $ty),*) $(-> $ret)? {
            #[inline(always)]
            fn imp($($arg: $ty),*) $(-> $ret)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx2,fma,bmi1,bmi2,lzcnt,popcnt")]
                fn v4($($arg: $ty),*) $(-> $ret)? { imp($($arg),*) }
                #[target_feature(enable = "avx2,fma,bmi1,bmi2,lzcnt,popcnt")]
                fn v3($($arg: $ty),*) $(-> $ret)? { imp($($arg),*) }
                match $crate::simd::level() {
                    // SAFETY: level() found the features of the version.
                    2 => return unsafe { v4($($arg),*) },
                    1 => return unsafe { v3($($arg),*) },
                    _ => {}
                }
            }
            imp($($arg),*)
        }
    };
}
pub(crate) use simd_fn;

/// Element `i` of `s`. The caller makes sure that it exists.
#[inline(always)]
pub(crate) unsafe fn at<T: Copy>(s: &[T], i: usize) -> T {
    debug_assert!(i < s.len());
    // SAFETY: the caller's contract.
    unsafe { *s.get_unchecked(i) }
}

/// Set element `i` of `s`. The caller makes sure that it exists.
#[inline(always)]
pub(crate) unsafe fn set<T>(s: &mut [T], i: usize, v: T) {
    debug_assert!(i < s.len());
    // SAFETY: the caller's contract.
    unsafe { *s.get_unchecked_mut(i) = v };
}

/// Prefetch element `i` of `s` (a hint; nothing if `i` is out of range).
#[inline(always)]
pub(crate) fn prefetch<T>(s: &[T], i: usize) {
    #[cfg(target_arch = "x86_64")]
    if i < s.len() {
        // SAFETY: the element exists, and a prefetch reads nothing.
        unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(s.as_ptr().add(i) as *const i8) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (s, i);
}
