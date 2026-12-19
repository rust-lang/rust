use super::*;

#[test]
fn test_zst_sift_down_range_overflow() {
    let mut heap = BinaryHeap { data: vec![(); usize::MAX] };

    // SAFETY: Each `pos < usize::MAX == heap.len()`.
    unsafe {
        assert_eq!(heap.sift_down_range(usize::MAX - 1, usize::MAX), usize::MAX - 1);
        assert_eq!(
            heap.sift_down_range((isize::MAX as usize) + 1, usize::MAX),
            (isize::MAX as usize) + 1,
        );
        assert_eq!(heap.sift_down_range(isize::MAX as usize, usize::MAX), isize::MAX as usize);
        assert_eq!(
            heap.sift_down_range((isize::MAX as usize) - 1, usize::MAX),
            (isize::MAX as usize) - 1,
        );
    }
}

#[test]
fn test_zst_sift_down_to_bottom_overflow() {
    let mut heap = BinaryHeap { data: vec![(); usize::MAX] };

    // SAFETY: Each `pos < heap.len()`.
    unsafe {
        heap.sift_down_to_bottom(0);
        heap.sift_down_to_bottom(usize::MAX - 1);
        heap.sift_down_to_bottom((isize::MAX as usize) + 1);
    }
    assert_eq!(heap.len(), usize::MAX);

    let mut heap = BinaryHeap { data: vec![(); usize::MAX - 1] };
    // SAFETY: `1 < heap.len()`.
    unsafe {
        heap.sift_down_to_bottom(1);
    }
    assert_eq!(heap.len(), usize::MAX - 1);
}

#[test]
fn test_zst_pop_large() {
    let mut heap = BinaryHeap { data: vec![(); usize::MAX] };
    assert_eq!(heap.pop(), Some(()));
    assert_eq!(heap.len(), usize::MAX - 1);

    let mut heap = BinaryHeap { data: vec![(); (isize::MAX as usize) + 2] };
    assert_eq!(heap.pop(), Some(()));
    assert_eq!(heap.len(), (isize::MAX as usize) + 1);
}
