use super::{RemeIndex, index::DocId};
use crate::api::{RemeError, RemeResult};
use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet},
};

#[derive(Debug, Clone, PartialEq)]
pub struct RemeIndexHit {
    pub document: String,
    pub score: f64,
    pub coverage: f64,
    pub lines: Vec<u32>,
    pub lines_truncated: bool,
}
struct Ranked<'a> {
    id: DocId,
    coverage: u64,
    key: &'a str,
    score: f64,
}
impl PartialEq for Ranked<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Ranked<'_> {}
impl PartialOrd for Ranked<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Ranked<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.coverage
            .cmp(&other.coverage)
            .then_with(|| self.score.total_cmp(&other.score))
            .then_with(|| other.key.cmp(self.key))
    }
}
impl RemeIndex {
    pub fn search(
        &self,
        query: &str,
        limit: usize,
        allowed_documents: Option<&[String]>,
    ) -> RemeResult<Vec<RemeIndexHit>> {
        self.search_ranked(query, limit, allowed_documents, None, 0.0)
    }

    /// Rank eligible documents by their strongest local term coverage, then by global BM25.
    pub fn search_ranked(
        &self,
        query: &str,
        limit: usize,
        keys: Option<&[String]>,
        window_lines: Option<u32>,
        min_score: f64,
    ) -> RemeResult<Vec<RemeIndexHit>> {
        if window_lines == Some(0) || !min_score.is_finite() {
            return Err(RemeError::config(
                "invalid ranking window or score threshold",
            ));
        }
        self.check()?;
        if query.trim().is_empty() {
            return Err(RemeError::config("query cannot be empty"));
        }
        if query.len() > self.limits.max_query_bytes {
            return Err(RemeError::limit("query bytes"));
        }
        if limit == 0 || limit > self.limits.max_results {
            return Err(RemeError::config("limit outside configured result range"));
        }
        let mut query_terms = BTreeSet::new();
        self.tokenizer.scan(query, &self.limits, |word, _| {
            if let Some((word, _)) = self.terms.get_key_value(word.as_ref()) {
                query_terms.insert(word.clone());
            }
            Ok(())
        })?;
        if let Some(keys) = keys {
            if keys.len() > self.limits.max_documents {
                return Err(RemeError::limit("allowed documents"));
            }
            let mut bytes = 0usize;
            for key in keys {
                Self::validate_key(key)?;
                bytes = bytes
                    .checked_add(key.len())
                    .filter(|n| *n <= self.limits.max_index_bytes)
                    .ok_or_else(|| RemeError::limit("allowed document bytes"))?;
            }
        }
        if self.documents.is_empty() || keys.is_some_and(|k| k.is_empty()) {
            return Ok(Vec::new());
        }
        let allowed: Option<HashSet<&str>> =
            keys.map(|keys| keys.iter().map(String::as_str).collect());
        let limit = limit.min(self.documents.len());
        let n = self.documents.len() as f64;
        let average = self.total_tokens as f64 / n;
        let mut scores: HashMap<DocId, Candidate> = HashMap::new();
        let window = window_lines.filter(|_| query_terms.len() > 1);
        for word in &query_terms {
            let postings = &self.terms[word];
            let df = postings.len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for (&id, posting) in postings {
                let doc = &self.documents[&id];
                if allowed
                    .as_ref()
                    .is_some_and(|selected| !selected.contains(doc.key.as_ref()))
                {
                    continue;
                }
                let length = doc.length as f64;
                let tf = posting.tf as f64;
                let norm = 1.0 - self.config.b + self.config.b * length / average;
                // Scale by k1 when it is large, avoiding overflow for finite parameters.
                let weight = if self.config.k1 >= 1.0 {
                    tf * (1.0 + 1.0 / self.config.k1) / (tf / self.config.k1 + norm)
                } else {
                    tf * (self.config.k1 + 1.0) / (tf + self.config.k1 * norm)
                };
                let candidate = scores.entry(id).or_default();
                candidate.score += idf * weight;
                if window.is_some() {
                    candidate.terms.push((idf_weight(idf), &posting.lines));
                }
            }
        }
        // Rank only documents reached through postings; never allocate a whole-corpus score array.
        let mut top = BinaryHeap::with_capacity(limit.min(scores.len()));
        for (id, candidate) in &scores {
            if candidate.score < min_score {
                continue;
            }
            let coverage = match (window, candidate.terms.as_slice()) {
                (Some(_), [(weight, _)]) => *weight,
                (Some(width), terms) => scan_windows(terms, width, |_, _, _| {}),
                _ => 0,
            };
            let candidate = Reverse(Ranked {
                id: *id,
                key: &self.documents[id].key,
                coverage,
                score: candidate.score,
            });
            if top.len() < limit {
                top.push(candidate);
            } else if let Some(mut worst) = top.peek_mut()
                && candidate < *worst
            {
                *worst = candidate;
            }
        }
        let mut ranked: Vec<_> = top.into_iter().map(|Reverse(hit)| hit).collect();
        ranked.sort_unstable_by(|a, b| b.cmp(a));
        Ok(ranked
            .into_iter()
            .map(|hit| {
                let terms = &scores[&hit.id].terms;
                if let Some(width) = window
                    && terms.len() > 1
                {
                    let (lines, truncated) =
                        strongest_lines(terms, width, self.limits.max_lines_per_hit);
                    return RemeIndexHit {
                        document: hit.key.into(),
                        score: hit.score,
                        coverage: hit.coverage as f64 / IDF_SCALE,
                        lines,
                        lines_truncated: truncated,
                    };
                }
                let mut lines = BTreeSet::new();
                let mut truncated = false;
                for word in &query_terms {
                    if let Some(posting) = self.terms[word].get(&hit.id) {
                        for &line in &posting.lines {
                            lines.insert(line);
                            if lines.len() > self.limits.max_lines_per_hit {
                                truncated = true;
                                if lines.pop_last() == Some(line) {
                                    // Later lines in this posting cannot enter the earliest K.
                                    break;
                                }
                            }
                        }
                    }
                }
                RemeIndexHit {
                    document: hit.key.into(),
                    score: hit.score,
                    coverage: hit.coverage as f64 / IDF_SCALE,
                    lines: lines.into_iter().collect(),
                    lines_truncated: truncated,
                }
            })
            .collect())
    }
}

// Fixed point keeps identical term sets tied regardless of the order in which lines enter the window.
const IDF_SCALE: f64 = 1_000_000_000.0;
fn idf_weight(idf: f64) -> u64 {
    (idf * IDF_SCALE).round() as u64
}

type WeightedLines<'a> = (u64, &'a [u32]);

#[derive(Default)]
struct Candidate<'a> {
    score: f64,
    terms: Vec<WeightedLines<'a>>,
}

/// Visit the window ending on each matching line. Count each distinct query term once.
fn scan_windows(terms: &[WeightedLines], width: u32, mut visit: impl FnMut(u32, u32, u64)) -> u64 {
    let mut events: Vec<_> = terms
        .iter()
        .enumerate()
        .flat_map(|(term, (_, lines))| lines.iter().map(move |&line| (line, term)))
        .collect();
    events.sort_unstable();
    let mut counts = vec![0; terms.len()];
    let (mut left, mut right, mut weight, mut best) = (0, 0, 0, 0);
    while right < events.len() {
        let end = events[right].0;
        while end - events[left].0 >= width {
            let term = events[left].1;
            counts[term] -= 1;
            if counts[term] == 0 {
                weight -= terms[term].0;
            }
            left += 1;
        }
        while right < events.len() && events[right].0 == end {
            let term = events[right].1;
            if counts[term] == 0 {
                weight += terms[term].0;
            }
            counts[term] += 1;
            right += 1;
        }
        visit(events[left].0, end, weight);
        best = best.max(weight);
    }
    best
}

// Each hit line inherits the strongest window containing it. Keep the strongest evidence first
// even when the caller's line cap is smaller than the number of matches.
fn strongest_lines(terms: &[WeightedLines], width: u32, cap: usize) -> (Vec<u32>, bool) {
    let mut windows = Vec::new();
    scan_windows(terms, width, |start, end, weight| {
        windows.push((start, end, weight))
    });
    // Reserve an occurrence of each distinct term from the strongest, tightest window.
    // Otherwise repetitions of one term can exhaust the line cap and hide its companion.
    let &(start, end, _) = windows
        .iter()
        .min_by_key(|&&(a, b, w)| (Reverse(w), b - a, a))
        .expect("multiple matching postings");
    let mut anchors = HashMap::<u32, u64>::new();
    for &(weight, occurrences) in terms {
        let until = occurrences.partition_point(|&line| line <= end);
        if let Some(&line) = occurrences[..until].last()
            && line >= start
        {
            *anchors.entry(line).or_default() += weight;
        }
    }
    // Both window boundaries increase. A monotonic queue gives each line its best covering window.
    let mut active = std::collections::VecDeque::<usize>::new();
    let mut next = 0;
    let mut lines = Vec::with_capacity(windows.len());
    for &(_, line, _) in &windows {
        while next < windows.len() && windows[next].0 <= line {
            while active
                .back()
                .is_some_and(|&i| windows[i].2 <= windows[next].2)
            {
                active.pop_back();
            }
            active.push_back(next);
            next += 1;
        }
        while active.front().is_some_and(|&i| windows[i].1 < line) {
            active.pop_front();
        }
        lines.push((
            Reverse(windows[active[0]].2),
            Reverse(anchors.get(&line).copied().unwrap_or_default()),
            line,
        ));
    }
    let truncated = lines.len() > cap;
    if truncated {
        lines.select_nth_unstable(cap);
        lines.truncate(cap);
    }
    lines.sort_unstable();
    (
        lines.into_iter().map(|(_, _, line)| line).collect(),
        truncated,
    )
}
