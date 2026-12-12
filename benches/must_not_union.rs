// Benchmarks a selective query with a large exclusion list written as `NOT (A OR B OR ...)`.
//
// This pattern is common in log search: a few cheap filters (service, level, time range)
// followed by a long list of phrases to hide noisy messages.
//
// What's measured:
// - `+sel -(p_0 OR p_1 OR ... OR p_n)`: the exclusion is a single nested should-only boolean query.
// - `+sel -p_0 -p_1 ... -p_n`: the same query with the exclusions listed as separate clauses.
//
// Both queries match the same documents. The phrases use common terms, so phrase matching
// (reading positions) dominates the cost.
//
// Run with: cargo bench --bench must_not_union

use binggan::{black_box, BenchRunner};
use rand::prelude::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use tantivy::collector::Count;
use tantivy::query::{BooleanQuery, Occur, PhraseQuery, Query, TermQuery};
use tantivy::schema::{Field, IndexRecordOption, Schema, TEXT};
use tantivy::{doc, Index, ReloadPolicy, Searcher, Term};

const NUM_DOCS: usize = 1_000_000;
const NUM_PHRASES: usize = 40;
const NUM_TOKENS_PER_DOC: usize = 20;

struct BenchIndex {
    searcher: Searcher,
    body: Field,
}

/// Builds an index where:
/// - `sel` appears in a fraction `p_sel` of the documents.
/// - `common` is ~20% of the tokens, so it appears in almost every document.
/// - `w0` .. `w{NUM_PHRASES-1}` are each ~1% of the tokens.
///
/// The phrase `common wK` therefore requires position checks in many documents,
/// but only matches a small fraction of them.
fn build_index(p_sel: f64) -> BenchIndex {
    let mut schema_builder = Schema::builder();
    let body = schema_builder.add_text_field("body", TEXT);
    let schema = schema_builder.build();
    let index = Index::create_in_ram(schema);

    let mut rng = StdRng::from_seed([42u8; 32]);
    let words: Vec<String> = (0..NUM_PHRASES)
        .map(|word_id| format!("w{word_id}"))
        .collect();
    {
        let mut writer = index.writer_with_num_threads(1, 500_000_000).unwrap();
        let mut tokens: Vec<&str> = Vec::with_capacity(NUM_TOKENS_PER_DOC + 1);
        for _ in 0..NUM_DOCS {
            tokens.clear();
            if rng.random_bool(p_sel) {
                tokens.push("sel");
            }
            for _ in 0..NUM_TOKENS_PER_DOC {
                let roll: f64 = rng.random();
                if roll < 0.2 {
                    tokens.push("common");
                } else if roll < 0.6 {
                    let word_id = rng.random_range(0..NUM_PHRASES);
                    tokens.push(&words[word_id]);
                } else {
                    tokens.push("filler");
                }
            }
            writer.add_document(doc!(body => tokens.join(" "))).unwrap();
        }
        writer.commit().unwrap();
    }

    let reader = index
        .reader_builder()
        .reload_policy(ReloadPolicy::Manual)
        .try_into()
        .unwrap();
    BenchIndex {
        searcher: reader.searcher(),
        body,
    }
}

fn phrase_queries(body: Field) -> Vec<Box<dyn Query>> {
    let mut phrases: Vec<Box<dyn Query>> = Vec::with_capacity(NUM_PHRASES);
    for word_id in 0..NUM_PHRASES {
        let terms = vec![
            Term::from_field_text(body, "common"),
            Term::from_field_text(body, &format!("w{word_id}")),
        ];
        phrases.push(Box::new(PhraseQuery::new(terms)));
    }
    phrases
}

fn sel_query(body: Field) -> Box<dyn Query> {
    Box::new(TermQuery::new(
        Term::from_field_text(body, "sel"),
        IndexRecordOption::Basic,
    ))
}

/// `+sel -(p_0 OR p_1 OR ...)`
fn nested_query(body: Field) -> BooleanQuery {
    let exclusion: Box<dyn Query> = Box::new(BooleanQuery::union(phrase_queries(body)));
    BooleanQuery::new(vec![
        (Occur::Must, sel_query(body)),
        (Occur::MustNot, exclusion),
    ])
}

/// `+sel -p_0 -p_1 ...`
fn flat_query(body: Field) -> BooleanQuery {
    let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(NUM_PHRASES + 1);
    clauses.push((Occur::Must, sel_query(body)));
    for phrase in phrase_queries(body) {
        clauses.push((Occur::MustNot, phrase));
    }
    BooleanQuery::new(clauses)
}

fn main() {
    let scenarios: Vec<(&str, f64)> = vec![
        ("sel_0.1%", 0.001),
        ("sel_1%", 0.01),
        ("sel_10%", 0.1),
        ("sel_50%", 0.5),
    ];

    let mut runner = BenchRunner::new();
    for (label, p_sel) in &scenarios {
        let bench_index = build_index(*p_sel);
        let body = bench_index.body;

        let nested = nested_query(body);
        let flat = flat_query(body);
        let nested_count = bench_index.searcher.search(&nested, &Count).unwrap();
        let flat_count = bench_index.searcher.search(&flat, &Count).unwrap();
        assert_eq!(nested_count, flat_count);

        let mut group = runner.new_group();
        group.set_name(format!("must_not_union — {label} ({nested_count} hits)"));

        let searcher = bench_index.searcher.clone();
        group.register("+sel -(p_0 OR ... OR p_n)", move |_| {
            black_box(searcher.search(&nested, &Count).unwrap());
            1usize
        });
        let searcher = bench_index.searcher.clone();
        group.register("+sel -p_0 ... -p_n", move |_| {
            black_box(searcher.search(&flat, &Count).unwrap());
            1usize
        });
        group.run();
    }
}
