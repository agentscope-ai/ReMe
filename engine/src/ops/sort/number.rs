use std::cmp::Ordering;
struct Decimal<'a> {
    negative: bool,
    unit: Option<u8>,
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
    let unit = bytes
        .get(whole_end + usize::from(bytes.get(whole_end) == Some(&b'.')) + fraction.len())
        .copied();
    while fraction.last() == Some(&b'0') {
        fraction = &fraction[..fraction.len() - 1]
    }
    Decimal {
        negative: negative && (!whole.is_empty() || !fraction.is_empty()),
        whole,
        fraction,
        unit,
    }
}
pub(crate) fn compare(left: &[u8], right: &[u8]) -> Ordering {
    compare_decimal(decimal(left), decimal(right))
}

// GNU sort -h orders by sign, unit prefix, then the exact decimal mantissa.
pub(crate) fn human_compare(left: &[u8], right: &[u8]) -> Ordering {
    fn rank(value: &Decimal<'_>) -> i32 {
        if value.whole.is_empty() && value.fraction.is_empty() {
            return 0;
        }
        let unit = value.unit.unwrap_or_default().to_ascii_uppercase();
        let rank = b"KMGTPEZYRQ"
            .iter()
            .position(|&u| u == unit)
            .map_or(1, |i| i as i32 + 2);
        if value.negative { -rank } else { rank }
    }
    let (left, right) = (decimal(left), decimal(right));
    rank(&left)
        .cmp(&rank(&right))
        .then_with(|| compare_decimal(left, right))
}

fn compare_decimal(left: Decimal<'_>, right: Decimal<'_>) -> Ordering {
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
