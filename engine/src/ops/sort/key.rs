use crate::api::config::*;
pub(crate) fn bytes<'a>(record: &'a [u8], key: &RemeSortKey, delimiter: Option<u8>) -> &'a [u8] {
    fn field(record: &[u8], index: usize, delimiter: Option<u8>) -> (usize, usize) {
        let mut position = 0;
        let mut number = 1;
        if let Some(delimiter) = delimiter {
            let mut start = 0;
            for (end, &byte) in record.iter().enumerate() {
                if byte == delimiter {
                    if number == index {
                        return (start, end);
                    }
                    number += 1;
                    start = end + 1;
                }
            }
            if number == index {
                (start, record.len())
            } else {
                (record.len(), record.len())
            }
        } else {
            while position < record.len() {
                while position < record.len() && record[position].is_ascii_whitespace() {
                    position += 1
                }
                let start = position;
                while position < record.len() && !record[position].is_ascii_whitespace() {
                    position += 1
                }
                if number == index {
                    return (start, position);
                }
                number += 1;
            }
            (record.len(), record.len())
        }
    }
    let (start, end) = field(record, key.start_field, delimiter);
    let start = start.saturating_add(key.start_char - 1).min(end);
    let end = match key.end_field {
        None => record.len(),
        Some(index) => {
            let (a, b) = field(record, index, delimiter);
            key.end_char.map_or(b, |n| a.saturating_add(n).min(b))
        }
    };
    &record[start..end.max(start)]
}
