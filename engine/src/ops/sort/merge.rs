//! Bottom-up merge over record indexes: each comparison is a resumable step.
use std::cmp::Ordering;
pub(crate) struct Merge {
    pub order: Vec<usize>,
    temporary: Vec<usize>,
    width: usize,
    start: usize,
    left: usize,
    right: usize,
    middle: usize,
    end: usize,
    out: usize,
    done: bool,
}
impl Merge {
    pub fn new(length: usize) -> Self {
        let mut result = Self {
            order: (0..length).collect(),
            temporary: vec![0; length],
            width: 1,
            start: 0,
            left: 0,
            right: 0,
            middle: 0,
            end: 0,
            out: 0,
            done: length < 2,
        };
        result.reset_run();
        result
    }
    fn reset_run(&mut self) {
        self.left = self.start;
        self.middle = (self.start + self.width).min(self.order.len());
        self.right = self.middle;
        self.end = (self.middle + self.width).min(self.order.len());
        self.out = self.start;
    }
    pub fn advance(
        &mut self,
        mut work: usize,
        mut compare: impl FnMut(usize, usize) -> (Ordering, usize),
    ) -> usize {
        let initial = work;
        while !self.done && work > 0 {
            if self.out == self.end {
                self.start = self.end;
                if self.start == self.order.len() {
                    std::mem::swap(&mut self.order, &mut self.temporary);
                    self.width = self.width.saturating_mul(2);
                    self.start = 0;
                    if self.width >= self.order.len() {
                        self.done = true;
                        break;
                    }
                }
                self.reset_run();
                continue;
            }
            let take_left = if self.right == self.end {
                true
            } else if self.left == self.middle {
                false
            } else {
                let (order, cost) = compare(self.order[self.left], self.order[self.right]);
                work = work.saturating_sub(cost.max(1));
                order != Ordering::Greater
            };
            if take_left {
                self.temporary[self.out] = self.order[self.left];
                self.left += 1
            } else {
                self.temporary[self.out] = self.order[self.right];
                self.right += 1
            }
            self.out += 1;
            work = work.saturating_sub(1);
        }
        initial - work
    }
    pub fn done(&self) -> bool {
        self.done
    }
}
