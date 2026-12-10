use std::cmp::Ordering;
struct Decimal<'a> {
    negative: bool,
    whole: &'a [u8],
    fraction: &'a [u8],
}
fn decimal(mut bytes: &[u8]) -> Decimal<'_> {
    while bytes.first().is_some_and(u8::is_ascii_whitespace) {
        bytes = &bytes[1..]
    }
    let negative = bytes.first() == Some(&b'-');
    if bytes.first().is_some_and(|b| *b == b'-' || *b == b'+') {
        bytes = &bytes[1..]
    }
    let whole_end = bytes
        .iter()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(bytes.len());
    let mut whole = &bytes[..whole_end];
    while whole.first() == Some(&b'0') {
        whole = &whole[1..]
    }
    let mut fraction = if bytes.get(whole_end) == Some(&b'.') {
        let bytes = &bytes[whole_end + 1..];
        &bytes[..bytes
            .iter()
            .position(|b| !b.is_ascii_digit())
            .unwrap_or(bytes.len())]
    } else {
        &[]
    };
    while fraction.last() == Some(&b'0') {
        fraction = &fraction[..fraction.len() - 1]
    }
    Decimal {
        negative: negative && (!whole.is_empty() || !fraction.is_empty()),
        whole,
        fraction,
    }
}
pub(crate) fn compare(left: &[u8], right: &[u8]) -> Ordering {
    let (left, right) = (decimal(left), decimal(right));
    if left.negative != right.negative {
        return if left.negative {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    let mut order = left
        .whole
        .len()
        .cmp(&right.whole.len())
        .then_with(|| left.whole.cmp(right.whole));
    if order == Ordering::Equal {
        for i in 0..left.fraction.len().max(right.fraction.len()) {
            order = left
                .fraction
                .get(i)
                .unwrap_or(&b'0')
                .cmp(right.fraction.get(i).unwrap_or(&b'0'));
            if order != Ordering::Equal {
                break;
            }
        }
    }
    if left.negative {
        order.reverse()
    } else {
        order
    }
}
