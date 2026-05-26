//! SIMD-accelerated sorted set operations on `u16` arrays.
//!
//! Ports CRoaring's `intersect_vector16` / `difference_vector16` algorithms
//! to safe Rust using archmage. Matches CRoaring's performance by:
//! 1. Using `_mm_cmpistrm` (fast, implicit-length) for the main loop
//! 2. Handling leading zeros separately to avoid the null-terminator issue
//! 3. Writing directly to pre-allocated output buffers (no Vec::push)

use archmage::prelude::*;

// 256-entry shuffle table for compacting u16 lanes based on a bitmask.
static SHUFFLE_TABLE: [[u8; 16]; 256] = {
    let mut table = [[0xFFu8; 16]; 256];
    let mut mask: usize = 0;
    while mask < 256 {
        let mut out_pos = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if (mask >> bit) & 1 == 1 {
                table[mask][out_pos * 2] = (bit * 2) as u8;
                table[mask][out_pos * 2 + 1] = (bit * 2 + 1) as u8;
                out_pos += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
};

// ============================================================================
// Helpers
// ============================================================================

#[arcane]
#[inline(always)]
fn load_u16x8(_: X64V2Token, data: &[u16]) -> __m128i {
    debug_assert!(data.len() >= 8);
    let ptr = data.as_ptr() as *const [u16; 8];
    let arr: &[u16; 8] = unsafe { &*ptr };
    _mm_loadu_si128(arr)
}

/// Store compacted u16 elements directly into a raw output buffer.
/// Returns the number of elements written.
#[arcane]
#[inline(always)]
fn store_masked_direct(_: X64V2Token, out: *mut u16, v: __m128i, mask: u8) -> usize {
    if mask == 0 {
        return 0;
    }
    let count = (mask.count_ones()) as usize;
    let shuffle = &SHUFFLE_TABLE[mask as usize];
    let shuf_vec = _mm_loadu_si128(shuffle);
    let compacted = _mm_shuffle_epi8(v, shuf_vec);
    // Write directly — caller guarantees sufficient space (up to 8 u16s)
    unsafe {
        core::arch::x86_64::_mm_storeu_si128(out as *mut __m128i, compacted);
    }
    count
}

// ============================================================================
// Intersection
// ============================================================================

/// SIMD intersection using CRoaring's exact algorithm:
/// - Handle leading zeros with _mm_cmpestrm (explicit length)
/// - Main loop uses _mm_cmpistrm (implicit length, ~40% faster)
/// - Direct writes to pre-allocated buffer
#[arcane]
fn intersect_v2(token: X64V2Token, a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    let vec_len = 8usize;
    let st_a = (a.len() / vec_len) * vec_len;
    let st_b = (b.len() / vec_len) * vec_len;

    // Pre-allocate max possible output + 8 for SIMD overwrite
    out.reserve(a.len().min(b.len()) + 8);
    let out_base = out.as_mut_ptr();
    let mut count = out.len();

    let mut i = 0usize;
    let mut j = 0usize;

    if i < st_a && j < st_b {
        let mut v_a = load_u16x8(token, &a[i..]);
        let mut v_b = load_u16x8(token, &b[j..]);

        // Phase 1: Handle leading zeros with explicit-length comparison
        while a[i] == 0 || b[j] == 0 {
            let res = _mm_cmpestrm(
                v_b, 8,
                v_a, 8,
                _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK,
            );
            let mask = _mm_extract_epi32(res, 0) as u8;
            unsafe {
                count += store_masked_direct(token, out_base.add(count), v_a, mask);
            }

            let a_max = a[i + vec_len - 1];
            let b_max = b[j + vec_len - 1];
            if a_max <= b_max {
                i += vec_len;
                if i >= st_a { break; }
                v_a = load_u16x8(token, &a[i..]);
            }
            if b_max <= a_max {
                j += vec_len;
                if j >= st_b { break; }
                v_b = load_u16x8(token, &b[j..]);
            }
        }

        // Phase 2: Main loop with fast implicit-length comparison
        if i < st_a && j < st_b {
            loop {
                let res = _mm_cmpistrm(
                    v_b,
                    v_a,
                    _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK,
                );
                let mask = _mm_extract_epi32(res, 0) as u8;
                unsafe {
                    count += store_masked_direct(token, out_base.add(count), v_a, mask);
                }

                let a_max = a[i + vec_len - 1];
                let b_max = b[j + vec_len - 1];
                if a_max <= b_max {
                    i += vec_len;
                    if i >= st_a { break; }
                    v_a = load_u16x8(token, &a[i..]);
                }
                if b_max <= a_max {
                    j += vec_len;
                    if j >= st_b { break; }
                    v_b = load_u16x8(token, &b[j..]);
                }
            }
        }
    }

    unsafe { out.set_len(count); }

    // Scalar tail
    scalar_intersect_tail(&a[i..], &b[j..], out);
}

fn scalar_intersect_tail(a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        let av = a[i];
        let bv = b[j];
        if av < bv {
            i += 1;
        } else if av > bv {
            j += 1;
        } else {
            out.push(av);
            i += 1;
            j += 1;
        }
    }
}

fn intersect_scalar(_: ScalarToken, a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    scalar_intersect_tail(a, b, out);
}

/// Intersect two sorted `u16` slices, returning matching elements.
pub fn intersect_sorted(a: &[u16], b: &[u16]) -> Vec<u16> {
    let mut out = Vec::new();
    incant!(intersect(a, b, &mut out), [v2, scalar]);
    out
}

/// Intersect into a pre-allocated Vec (clears it first, reuses capacity).
pub fn intersect_sorted_into(a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    out.clear();
    incant!(intersect(a, b, out), [v2, scalar]);
}

// ============================================================================
// Difference (a - b)
// ============================================================================

#[arcane]
fn difference_v2(token: X64V2Token, a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    // Handle leading zeros by removing them, exactly like CRoaring
    let mut a_start = 0usize;
    let mut b_start = 0usize;

    if !a.is_empty() && !b.is_empty() && (a[0] == 0 || b[0] == 0) {
        if a[0] == 0 && b[0] == 0 {
            a_start = 1;
            b_start = 1;
        } else if a[0] == 0 {
            out.push(0);
            a_start = 1;
        } else {
            b_start = 1;
        }
    }

    let a = &a[a_start..];
    let b = &b[b_start..];

    let vec_len = 8usize;
    let st_a = (a.len() / vec_len) * vec_len;
    let st_b = (b.len() / vec_len) * vec_len;

    // Pre-allocate + 8 for SIMD overwrite
    out.reserve(a.len() + 8);
    let out_base = out.as_mut_ptr();
    let mut count = out.len();

    let mut i = 0usize;
    let mut j = 0usize;

    if i < st_a && j < st_b {
        let mut v_a = load_u16x8(token, &a[i..]);
        let mut v_b = load_u16x8(token, &b[j..]);
        let mut running_mask: u8 = 0;

        loop {
            let a_found_in_b = _mm_cmpistrm(
                v_b,
                v_a,
                _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK,
            );
            running_mask |= _mm_extract_epi32(a_found_in_b, 0) as u8;

            let a_max = a[i + vec_len - 1];
            let b_max = b[j + vec_len - 1];

            if a_max <= b_max {
                // v_a is fully compared — emit elements NOT found in b.
                let diff_mask = running_mask ^ 0xFF;
                unsafe {
                    count += store_masked_direct(token, out_base.add(count), v_a, diff_mask);
                }
                i += vec_len;
                if i >= st_a { break; }
                running_mask = 0;
                v_a = load_u16x8(token, &a[i..]);
            }
            if b_max <= a_max {
                j += vec_len;
                if j >= st_b {
                    // b's SIMD blocks are exhausted but b may have a scalar tail.
                    // Compare remaining b elements against current v_a block,
                    // combining with running_mask from earlier b-blocks.
                    let remaining_b = &b[j..];
                    let mut bk = 0;
                    for bit in 0..vec_len {
                        let av = a[i + bit];
                        while bk < remaining_b.len() && remaining_b[bk] < av {
                            bk += 1;
                        }
                        if bk < remaining_b.len() && remaining_b[bk] == av {
                            running_mask |= 1 << bit;
                            bk += 1;
                        }
                    }
                    let diff_mask = running_mask ^ 0xFF;
                    unsafe {
                        count += store_masked_direct(token, out_base.add(count), v_a, diff_mask);
                    }
                    i += vec_len;
                    j += bk;
                    break;
                }
                v_b = load_u16x8(token, &b[j..]);
            }
        }
    }

    unsafe { out.set_len(count); }
    scalar_difference_tail(&a[i..], &b[j..], out);
}

fn scalar_difference_tail(a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        let av = a[i];
        let bv = b[j];
        if av < bv {
            out.push(av);
            i += 1;
        } else if av > bv {
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
}

fn difference_scalar(_: ScalarToken, a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    scalar_difference_tail(a, b, out);
}

/// Compute `a - b` for two sorted `u16` slices.
pub fn difference_sorted(a: &[u16], b: &[u16]) -> Vec<u16> {
    let mut out = Vec::new();
    incant!(difference(a, b, &mut out), [v2, scalar]);
    out
}

/// Difference into a pre-allocated Vec (clears it first, reuses capacity).
pub fn difference_sorted_into(a: &[u16], b: &[u16], out: &mut Vec<u16>) {
    out.clear();
    incant!(difference(a, b, out), [v2, scalar]);
}

// ============================================================================
// Intersection cardinality (count only)
// ============================================================================

#[arcane]
fn intersect_count_v2(_: X64V2Token, a: &[u16], b: &[u16]) -> usize {
    let mut count = 0usize;

    // Handle leading zeros before entering the SIMD loop,
    // exactly like CRoaring's intersect_vector16_cardinality.
    let mut a_start = 0usize;
    let mut b_start = 0usize;
    if !a.is_empty() && !b.is_empty() && (a[0] == 0 || b[0] == 0) {
        if a[0] == 0 && b[0] == 0 {
            count = 1;
            a_start = 1;
            b_start = 1;
        } else if a[0] == 0 {
            a_start = 1;
        } else {
            b_start = 1;
        }
    }
    let a = &a[a_start..];
    let b = &b[b_start..];

    let vec_len = 8usize;
    let st_a = (a.len() / vec_len) * vec_len;
    let st_b = (b.len() / vec_len) * vec_len;
    let mut i = 0usize;
    let mut j = 0usize;

    // SAFETY: i < st_a => i + 7 < a.len(), j < st_b => j + 7 < b.len()
    unsafe {
        if i < st_a && j < st_b {
            let mut v_a = core::arch::x86_64::_mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
            let mut v_b = core::arch::x86_64::_mm_loadu_si128(b.as_ptr().add(j) as *const __m128i);

            // Pure cmpistrm loop — no zeros in data, so implicit-length is safe
            loop {
                let res = _mm_cmpistrm(
                    v_b, v_a,
                    _SIDD_UWORD_OPS | _SIDD_CMP_EQUAL_ANY | _SIDD_BIT_MASK,
                );
                count += (_mm_extract_epi32(res, 0) as u32).count_ones() as usize;

                let a_max = *a.get_unchecked(i + vec_len - 1);
                let b_max = *b.get_unchecked(j + vec_len - 1);
                if a_max <= b_max {
                    i += vec_len;
                    if i >= st_a { break; }
                    v_a = core::arch::x86_64::_mm_loadu_si128(a.as_ptr().add(i) as *const __m128i);
                }
                if b_max <= a_max {
                    j += vec_len;
                    if j >= st_b { break; }
                    v_b = core::arch::x86_64::_mm_loadu_si128(b.as_ptr().add(j) as *const __m128i);
                }
            }
        }
    }

    // Scalar tail
    while i < a.len() && j < b.len() {
        let av = a[i];
        let bv = b[j];
        if av < bv {
            i += 1;
        } else if av > bv {
            j += 1;
        } else {
            count += 1;
            i += 1;
            j += 1;
        }
    }
    count
}

fn intersect_count_scalar(_: ScalarToken, a: &[u16], b: &[u16]) -> usize {
    let mut count = 0;
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        let av = a[i];
        let bv = b[j];
        if av < bv {
            i += 1;
        } else if av > bv {
            j += 1;
        } else {
            count += 1;
            i += 1;
            j += 1;
        }
    }
    count
}

/// Count elements in the intersection of two sorted `u16` slices.
pub fn intersect_count_sorted(a: &[u16], b: &[u16]) -> usize {
    incant!(intersect_count(a, b), [v2, scalar])
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_intersect() {
        let a = vec![1, 3, 5, 7, 9, 11, 13, 15, 17, 19];
        let b = vec![2, 3, 5, 8, 9, 12, 13, 18, 19, 20];
        let result = intersect_sorted(&a, &b);
        assert_eq!(result, vec![3, 5, 9, 13, 19]);
    }

    #[test]
    fn test_intersect_with_zeros() {
        let a: Vec<u16> = (0..100).collect();
        let b: Vec<u16> = (0..100).map(|i| i * 2).collect();
        let result = intersect_sorted(&a, &b);
        let expected: Vec<u16> = (0..100).filter(|x| x % 2 == 0).collect();
        assert_eq!(result, expected);
    }

    #[test]
    fn test_intersect_large() {
        let a: Vec<u16> = (0..1000).map(|i| i * 3).collect();
        let b: Vec<u16> = (0..1000).map(|i| i * 5).collect();
        let result = intersect_sorted(&a, &b);
        let expected: Vec<u16> = (0..1000).map(|i| i * 3).filter(|x| x % 5 == 0).collect();
        assert_eq!(result, expected);
    }

    #[test]
    fn test_difference() {
        let a = vec![1, 3, 5, 7, 9, 11, 13, 15, 17, 19];
        let b = vec![2, 3, 5, 8, 9, 12, 13, 18, 19, 20];
        let result = difference_sorted(&a, &b);
        assert_eq!(result, vec![1, 7, 11, 15, 17]);
    }

    #[test]
    fn test_difference_with_zeros() {
        let a: Vec<u16> = (0..100).collect();
        let b: Vec<u16> = (0..100).map(|i| i * 2).collect();
        let result = difference_sorted(&a, &b);
        let expected: Vec<u16> = (0..100).filter(|x| x % 2 != 0).collect();
        assert_eq!(result, expected);
    }

    #[test]
    fn test_difference_large() {
        let a: Vec<u16> = (0..1000).map(|i| i * 3).collect();
        let b: Vec<u16> = (0..1000).map(|i| i * 5).collect();
        let result = difference_sorted(&a, &b);
        let expected: Vec<u16> = (0..1000).map(|i| i * 3).filter(|x| x % 5 != 0).collect();
        assert_eq!(result, expected);
    }

    #[test]
    fn test_intersect_count() {
        let a = vec![1, 3, 5, 7, 9, 11, 13, 15, 17, 19];
        let b = vec![2, 3, 5, 8, 9, 12, 13, 18, 19, 20];
        assert_eq!(intersect_count_sorted(&a, &b), 5);
    }

    #[test]
    fn test_intersect_count_with_zeros() {
        let a: Vec<u16> = (0..100).collect();
        let b: Vec<u16> = (0..100).map(|i| i * 2).collect();
        let expected = (0..100u16).filter(|x| x % 2 == 0).count();
        assert_eq!(intersect_count_sorted(&a, &b), expected);
    }

    #[test]
    fn test_intersect_count_large() {
        let a: Vec<u16> = (0..1000).map(|i| i * 3).collect();
        let b: Vec<u16> = (0..1000).map(|i| i * 5).collect();
        let expected = (0..1000u16).map(|i| i * 3).filter(|x| x % 5 == 0).count();
        assert_eq!(intersect_count_sorted(&a, &b), expected);
    }

    #[test]
    fn test_empty() {
        let empty: Vec<u16> = vec![];
        let a = vec![1, 2, 3];
        assert_eq!(intersect_sorted(&a, &empty), Vec::<u16>::new());
        assert_eq!(intersect_sorted(&empty, &a), Vec::<u16>::new());
        assert_eq!(difference_sorted(&a, &empty), vec![1, 2, 3]);
        assert_eq!(difference_sorted(&empty, &a), Vec::<u16>::new());
        assert_eq!(intersect_count_sorted(&a, &empty), 0);
    }

    #[test]
    fn test_all_zeros() {
        let a = vec![0u16];
        let b = vec![0u16];
        assert_eq!(intersect_sorted(&a, &b), vec![0]);
        assert_eq!(difference_sorted(&a, &b), Vec::<u16>::new());
        assert_eq!(intersect_count_sorted(&a, &b), 1);
    }
}
