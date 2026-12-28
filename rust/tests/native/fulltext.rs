use reme_engine::{RemeIndex, RemeIndexConfig, RemeIndexLimits, RemeTokenizer};
use sha2::{Digest, Sha256};

fn index() -> RemeIndex {
    RemeIndex::new(RemeIndexConfig::default(), RemeIndexLimits::default()).unwrap()
}

#[test]
fn occurrences_drive_tf_while_lines_are_unique_and_one_based() {
    let mut index = index();
    index
        .upsert_text("notes/a.md", "apple apple\r\n\nAPPLE pear\napple")
        .unwrap();
    let hits = index.search("Apple apple", 5, None).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document, "notes/a.md");
    assert_eq!(hits[0].lines, [1, 3, 4]);
    assert_eq!(index.stats().unwrap().tokens, 5);
    let expected = (1.0 + 0.5f64 / 1.5).ln() * 4.0 * 2.2 / (4.0 + 1.2);
    assert!((hits[0].score - expected).abs() < 1e-12);
    assert_eq!(hits, index.search("apple", 5, None).unwrap());
}

#[test]
fn replacements_deletions_and_empty_documents_leave_no_stale_postings() {
    let mut index = index();
    index.upsert_text("a", "apple").unwrap();
    index.upsert_text("a", "pear pear").unwrap();
    assert!(index.search("apple", 5, None).unwrap().is_empty());
    assert_eq!(index.stats().unwrap().tokens, 2);
    assert_eq!(index.stats().unwrap().terms, 1);
    assert!(!index.delete("missing").unwrap());
    index.upsert_text("a", " ").unwrap();
    assert_eq!(index.stats().unwrap().documents, 0);
    assert_eq!(index.stats().unwrap().terms, 0);
    assert_eq!(index.stats().unwrap().allocated_bytes, 0);
}

#[test]
fn empty_updates_can_remove_documents_even_when_the_index_is_full() {
    let mut index = RemeIndex::new(
        RemeIndexConfig {
            stopwords: vec!["the".into()],
            ..Default::default()
        },
        RemeIndexLimits {
            max_index_bytes: 523,
            max_documents: 1,
            ..Default::default()
        },
    )
    .unwrap();
    index.upsert_text("a", "apple").unwrap();
    assert_eq!(index.stats().unwrap().allocated_bytes, 523);
    index.upsert_text("missing", "").unwrap();
    index.upsert_text("a", "the").unwrap();
    assert_eq!(index.stats().unwrap().allocated_bytes, 0);
    assert_eq!(index.stats().unwrap().documents, 0);
}

#[test]
fn unicode_case_and_identifier_parts_share_one_analysis_policy() {
    let mut index = index();
    index
        .upsert_text("a", "ǅelta İFile XMLParser get__user.name 你好")
        .unwrap();
    for word in [
        "ǆelta", "i\u{307}", "file", "xml", "parser", "user", "name", "你好",
    ] {
        assert_eq!(index.search(word, 1, None).unwrap().len(), 1, "{word}");
    }
}

#[test]
fn failed_updates_are_atomic_and_count_limits_are_enforced() {
    let limits = RemeIndexLimits {
        max_tokens_per_document: 3,
        max_documents: 1,
        ..Default::default()
    };
    let mut index = RemeIndex::new(Default::default(), limits).unwrap();
    index.upsert_text("a", "old").unwrap();
    let original = index.export_bytes().unwrap();
    assert!(index.upsert_text("a", "new new new new").is_err());
    assert!(index.upsert_text("b", "new").is_err());
    assert!(index.upsert("a", &[0xff]).is_err());
    assert_eq!(index.export_bytes().unwrap(), original);
    assert_eq!(index.search("old", 1, None).unwrap().len(), 1);
    let limits = RemeIndexLimits {
        max_index_bytes: 600,
        ..Default::default()
    };
    let mut index = RemeIndex::new(Default::default(), limits).unwrap();
    index.upsert_text("a", "old").unwrap();
    assert!(index.upsert_text("a", "new").is_err());
    assert_eq!(index.search("old", 1, None).unwrap().len(), 1);
    index.delete("a").unwrap();
    index.upsert_text("a", "new").unwrap();
}

#[test]
fn identifiers_and_short_technical_words_remain_searchable() {
    let mut index = index();
    index
        .upsert_text(
            "code",
            "BaseFileSystem get_user_name XMLParser v1.2 C++ C# R",
        )
        .unwrap();
    for query in [
        "base",
        "file",
        "system",
        "user",
        "name",
        "xml",
        "parser",
        "v1.2",
        "C++",
        "C#",
        "R",
        "BaseFileSystem",
    ] {
        assert_eq!(index.search(query, 1, None).unwrap().len(), 1, "{query}");
    }
    assert!(index.search("C", 1, None).unwrap().is_empty());
    let config = RemeIndexConfig {
        lowercase: false,
        split_identifiers: false,
        ..Default::default()
    };
    let mut index = RemeIndex::new(config, Default::default()).unwrap();
    index.upsert_text("code", "BaseFileSystem").unwrap();
    assert!(index.search("base", 1, None).unwrap().is_empty());
    assert_eq!(index.search("BaseFileSystem", 1, None).unwrap().len(), 1);
}

#[test]
fn chinese_regex_and_native_jieba_use_consistent_query_analysis() {
    for tokenizer in [RemeTokenizer::Regex, RemeTokenizer::Jieba] {
        let config = RemeIndexConfig {
            tokenizer,
            ..Default::default()
        };
        let mut index = RemeIndex::new(config, Default::default()).unwrap();
        index
            .upsert_text("中文.md", "第一行\n南京市长江大桥 Rust 中文检索")
            .unwrap();
        let hits = index.search("长江大桥 Rust", 5, None).unwrap();
        assert_eq!(hits[0].document, "中文.md");
        assert_eq!(hits[0].lines, [2]);
    }
}

#[test]
fn stopwords_encoding_and_empty_queries() {
    let config = RemeIndexConfig {
        stopwords: vec![" THE ".into()],
        encoding: "gbk".into(),
        ..Default::default()
    };
    let mut index = RemeIndex::new(config, Default::default()).unwrap();
    let (bytes, _, _) = encoding_rs::GBK.encode("你好 Rust the");
    index.upsert("a", &bytes).unwrap();
    assert_eq!(index.search("你好", 5, None).unwrap().len(), 1);
    assert!(index.search("the", 5, None).unwrap().is_empty());
    assert!(index.search("!!!", 5, None).unwrap().is_empty());
    assert!(index.search(" ", 5, None).is_err());
    // Already-decoded Unicode ignores the configured byte encoding.
    index.upsert_text("b", "😀你好").unwrap();
    let mut utf8 = self::index();
    utf8.upsert("a", b"\xef\xbb\xbfRust").unwrap();
    assert_eq!(utf8.search("Rust", 1, None).unwrap().len(), 1);
}

#[test]
fn filters_ties_and_line_limits_are_predictable() {
    let mut index = RemeIndex::new(
        Default::default(),
        RemeIndexLimits {
            max_lines_per_hit: 2,
            ..Default::default()
        },
    )
    .unwrap();
    for key in ["c", "a", "b"] {
        index
            .upsert_text(key, "apple\npear\napple pear\napple")
            .unwrap();
    }
    let hits = index.search("apple pear", 2, None).unwrap();
    assert_eq!(
        hits.iter()
            .map(|hit| hit.document.as_str())
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert_eq!(hits[0].lines, [1, 2]);
    assert!(hits[0].lines_truncated);
    let filtered = index
        .search("apple pear", 5, Some(&["c".into(), "missing".into()]))
        .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].score, hits[0].score); // Filters do not change corpus statistics.
    assert!(index.search("apple", 5, Some(&[])).unwrap().is_empty());
}

#[test]
fn snapshots_are_deterministic_and_restore_the_same_search() {
    let mut first = index();
    let mut second = index();
    for key in ["b", "a"] {
        first.upsert_text(key, "apple pear apple\npear").unwrap();
    }
    for key in ["a", "b"] {
        second.upsert_text(key, "apple pear apple\npear").unwrap();
    }
    let bytes = first.export_bytes().unwrap();
    assert_eq!(bytes, second.export_bytes().unwrap());
    second.upsert_text("stale", "stale").unwrap();
    second.import_bytes(&bytes).unwrap();
    assert_eq!(
        second.search("apple pear", 5, None).unwrap(),
        first.search("apple pear", 5, None).unwrap()
    );
    assert_eq!(second.export_bytes().unwrap(), bytes);
    assert_eq!(
        second.stats().unwrap().allocated_bytes,
        first.stats().unwrap().allocated_bytes
    );
    second.upsert_text("a", "new").unwrap();
    assert!(second.delete("b").unwrap());
    assert!(second.search("apple", 5, None).unwrap().is_empty());
}

#[test]
fn invalid_imports_never_change_live_state() {
    let mut index = index();
    index.upsert_text("a", "original").unwrap();
    let valid = index.export_bytes().unwrap();
    for length in 0..valid.len() {
        assert!(index.import_bytes(&valid[..length]).is_err());
    }
    // A checksum is corruption detection, not a substitute for structural validation.
    let mut forged = valid[..valid.len() - 32].to_vec();
    forged[8..12].copy_from_slice(&9u32.to_le_bytes());
    forged.extend_from_slice(&Sha256::digest(&forged));
    assert!(index.import_bytes(&forged).is_err());
    // Exercise structural decoding too: recompute the checksum after each mutation.
    for offset in 0..valid.len() - 32 {
        let mut changed = valid[..valid.len() - 32].to_vec();
        changed[offset] ^= 0xff;
        changed.extend_from_slice(&Sha256::digest(&changed));
        let before = index.export_bytes().unwrap();
        if index.import_bytes(&changed).is_err() {
            assert_eq!(index.export_bytes().unwrap(), before);
        }
        index.import_bytes(&valid).unwrap();
    }
    let mut other = RemeIndex::new(
        RemeIndexConfig {
            lowercase: false,
            ..Default::default()
        },
        Default::default(),
    )
    .unwrap();
    assert!(other.import_bytes(&valid).is_err());
    assert_eq!(index.export_bytes().unwrap(), valid);
    let limits = RemeIndexLimits {
        max_snapshot_bytes: 16,
        ..Default::default()
    };
    assert!(
        RemeIndex::new(Default::default(), limits)
            .unwrap()
            .export_bytes()
            .is_err()
    );
}

#[test]
fn escaped_configuration_can_be_exported_and_imported() {
    let stopwords = (0..250)
        .map(|i| format!("{}{:03}", "\0".repeat(4000), i))
        .collect();
    let config = RemeIndexConfig {
        stopwords,
        ..Default::default()
    };
    let first = RemeIndex::new(config.clone(), Default::default()).unwrap();
    let bytes = first.export_bytes().unwrap();
    let mut second = RemeIndex::new(config, Default::default()).unwrap();
    second.import_bytes(&bytes).unwrap();
    assert_eq!(second.export_bytes().unwrap(), bytes);
}

#[test]
fn sparse_results_match_an_independent_bm25_reference() {
    let mut index = index();
    let mut corpus = Vec::new();
    let mut seed = 7u64;
    for id in 0..80 {
        let mut frequencies = [0u32; 7];
        let mut words = Vec::new();
        for _ in 0..(id % 19 + 1) {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let term = (seed >> 32) as usize % 7;
            frequencies[term] += 1;
            words.push(format!("term{term}"));
        }
        let key = format!("doc{id:03}");
        index.upsert_text(&key, &words.join(" ")).unwrap();
        corpus.push((key, frequencies, words.len() as f64));
    }
    let average = corpus.iter().map(|doc| doc.2).sum::<f64>() / corpus.len() as f64;
    for query in [[0, 2], [3, 6], [1, 5]] {
        let mut expected = Vec::new();
        for (key, counts, length) in &corpus {
            let mut score = 0.0;
            for term in query {
                let tf = counts[term] as f64;
                if tf == 0.0 {
                    continue;
                }
                let df = corpus.iter().filter(|doc| doc.1[term] != 0).count() as f64;
                let idf = (1.0 + (corpus.len() as f64 - df + 0.5) / (df + 0.5)).ln();
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / average));
            }
            if score > 0.0 {
                expected.push((key.as_str(), score));
            }
        }
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        let hits = index
            .search(&format!("term{} term{}", query[0], query[1]), 11, None)
            .unwrap();
        for (actual, expected) in hits.iter().zip(expected.iter().take(11)) {
            assert_eq!(actual.document, expected.0);
            assert!((actual.score - expected.1).abs() < 1e-12);
        }
        assert_eq!(hits.len(), 11);
    }
}

#[test]
fn configuration_and_closed_state_fail_explicitly() {
    for k1 in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            RemeIndex::new(
                RemeIndexConfig {
                    k1,
                    ..Default::default()
                },
                Default::default()
            )
            .is_err()
        );
    }
    let mut huge_k1 = RemeIndex::new(
        RemeIndexConfig {
            k1: f64::MAX,
            ..Default::default()
        },
        Default::default(),
    )
    .unwrap();
    huge_k1.upsert_text("a", "apple apple").unwrap();
    assert!(
        huge_k1.search("apple", 1, None).unwrap()[0]
            .score
            .is_finite()
    );
    let mut index = index();
    assert!(index.upsert_text("", "text").is_err());
    assert!(index.search("word", 0, None).is_err());
    index.close();
    index.close();
    assert!(index.upsert_text("a", "text").is_err());
    assert!(index.delete("a").is_err());
    assert!(index.stats().is_err());
    assert!(index.export_bytes().is_err());
}

#[test]
fn prepared_line_updates_preserve_global_ranking_and_leave_failed_batches_invisible() {
    let mut corpus = index();
    corpus.upsert_text("existing", "bird blue sky").unwrap();
    corpus.upsert_text("retired", "green").unwrap();
    let mut part = corpus.empty_like().unwrap();
    let uri = "remefs://project/a.md";
    part.upsert_text(uri, "blue bird\n\nblue\n").unwrap();
    let page = part.export_bytes().unwrap();
    assert!(corpus.prepare_update(vec![], &[&page, &page]).is_err());
    assert!(corpus.contains_document("retired").unwrap());
    let update = corpus
        .prepare_update(vec!["retired".into()], &[&page])
        .unwrap();
    assert_eq!(corpus.stats().unwrap().documents, 2);
    corpus.apply_update(update).unwrap();
    let mut rebuilt = index();
    rebuilt.upsert_text("existing", "bird blue sky").unwrap();
    rebuilt.upsert_text(uri, "blue bird\n\nblue\n").unwrap();
    assert_eq!(
        corpus.search("blue bird", 3, None).unwrap(),
        rebuilt.search("blue bird", 3, None).unwrap()
    );
    let keys = vec![uri.to_owned()];
    assert_eq!(corpus.export_documents(&keys).unwrap(), page);
}

#[test]
fn nearby_distinct_terms_rank_before_top_k_and_evidence_survives_the_line_cap() {
    let mut idx = RemeIndex::new(
        Default::default(),
        RemeIndexLimits {
            max_lines_per_hit: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let mut distant = vec!["check"; 80];
    distant[0] = "sqlite";
    distant[1] = "sqlite";
    distant[39] = "sqlite";
    distant[47] = "rollback";
    idx.upsert_text("far", &distant.join("\n")).unwrap();
    distant.swap(46, 47);
    idx.upsert_text("near", &distant.join("\n")).unwrap();
    idx.upsert_text("short", "sqlite").unwrap();
    let hits = idx
        .search_ranked("sqlite rollback", 1, None, Some(8), 0.0)
        .unwrap();
    assert_eq!(hits[0].document, "near");
    let mut lines = hits[0].lines.clone();
    lines.sort_unstable();
    assert_eq!(lines, [40, 47]);
    assert!(hits[0].lines_truncated);
    let allowed = vec!["far".into()];
    let far = idx
        .search_ranked("sqlite rollback", 1, Some(&allowed), Some(8), 0.0)
        .unwrap();
    assert!(far[0].coverage < hits[0].coverage);
    assert_eq!(
        idx.search_ranked("sqlite", 1, None, Some(8), 0.0).unwrap()[0].coverage,
        0.0
    );
}

#[test]
fn document_batches_validate_all_keys_before_use() {
    let limits = RemeIndexLimits {
        max_documents: 2,
        max_index_bytes: 4096,
        ..Default::default()
    };
    let mut index = RemeIndex::new(Default::default(), limits).unwrap();
    index.upsert_text("a", "sample").unwrap();
    let original = index.export_bytes().unwrap();
    for keys in [
        vec!["a".into(), String::new()],
        vec!["a".into(), "b\0c".into()],
        vec!["a".into(), "b".into(), "c".into()],
        vec!["a".into(), "é".repeat(2048)],
        vec!["x".repeat(4129)],
    ] {
        assert!(index.search("sample", 1, Some(&keys)).is_err());
        assert!(index.export_documents(&keys).is_err());
        assert!(index.prepare_update(keys, &[]).is_err());
        assert_eq!(index.export_bytes().unwrap(), original);
    }
    for keys in [vec![], vec!["unknown".into()]] {
        assert!(index.search("sample", 1, Some(&keys)).unwrap().is_empty());
        assert_eq!(
            index.export_documents(&keys).unwrap(),
            index.empty_like().unwrap().export_bytes().unwrap()
        );
        let update = index.prepare_update(keys, &[]).unwrap();
        index.apply_update(update).unwrap();
        assert_eq!(index.export_bytes().unwrap(), original);
    }
}
