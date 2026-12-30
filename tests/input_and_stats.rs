use ordbench::dataset::{Dataset, Split};
use ordbench::graph::Graph;
use ordbench::matrix_market::read;
use ordbench::stats::{expected_best_of, family_bootstrap, geomean, mean_sd};
use std::collections::{HashMap, HashSet};
use std::path::Path;

fn parse(text: &str) -> anyhow::Result<Graph> {
    read(text.as_bytes()).map(|p| p.graph)
}

#[test]
fn symmetric_and_general_files_give_the_same_graph() {
    let triangle = Graph::from_entries(3, &[(0, 1), (1, 2)]).unwrap();
    let symmetric = "%%MatrixMarket matrix coordinate real symmetric\n% note\n\n3 3 4\n\
                     1 1 5.0\n2 1 -1\n3 2 1e-3\n3 3 2\n";
    let general = "%%MatrixMarket matrix coordinate pattern general\n3 3 5\n\
                   1 1\n1 2\n2 1\n2 3\n3 2\n";
    // Upper triangle only: the pattern of A + Aᵀ is what counts.
    let one_sided = "%%MatrixMarket matrix coordinate complex general\n3 3 2\n1 2 0 1\n2 3 1 0\n";
    for text in [symmetric, general, one_sided] {
        assert_eq!(parse(text).unwrap(), triangle);
    }
}

#[test]
fn broken_files_are_errors() {
    let head = "%%MatrixMarket matrix coordinate real general\n";
    for body in [
        "",
        "3 4 0\n",
        "3 3 2\n1 1 1\n",
        "3 3 1\n1 1 1\n2 2 1\n",
        "3 3 1\n4 1 1\n",
        "3 3 1\n0 1 1\n",
        "3 3 1\nx 1 1\n",
        "3 3\n",
    ] {
        assert!(parse(&format!("{head}{body}")).is_err(), "{body:?}");
    }
    assert!(parse("").is_err());
    assert!(parse("%%MatrixMarket matrix array real general\n1 1\n1\n").is_err());
}

#[test]
fn expected_best_matches_enumeration() {
    let x = [5.0, 1.0, 4.0, 2.0, 8.0];
    for k in 1..=5 {
        let (mut sum, mut count) = (0.0, 0.0);
        for set in (0u32..32).filter(|s| s.count_ones() as usize == k) {
            let chosen = (0..5).filter(|i| set >> i & 1 == 1).map(|i| x[i]);
            sum += chosen.fold(f64::INFINITY, f64::min);
            count += 1.0;
        }
        assert!((expected_best_of(&x, k) - sum / count).abs() < 1e-12);
    }
}

#[test]
fn summary_statistics() {
    assert!((geomean([0.5, 2.0]) - 1.0).abs() < 1e-12);
    let (mean, sd) = mean_sd(&[1.0, 2.0, 3.0]);
    assert!((mean - 2.0).abs() < 1e-12 && (sd - 1.0).abs() < 1e-12);

    // One family is one piece of evidence, however many matrices it has.
    let one = [("a", 0.8), ("a", 1.0), ("a", 1.2)];
    let (low, high) = family_bootstrap(&one);
    assert!((high - low).abs() < 1e-12);
    let (low, high) = family_bootstrap(&[("a", 0.8), ("b", 1.0), ("c", 1.2)]);
    assert!(low < 0.9 && high > 1.1);
}

#[test]
fn families_never_straddle_the_split() {
    let data = Dataset::open(Path::new("data")).unwrap();
    let mut split_of = HashMap::new();
    let mut ids = HashSet::new();
    for e in &data.entries {
        // The later sets could not avoid all known families, only known matrices.
        if !matches!(e.split, Split::Fresh | Split::Final) {
            assert_eq!(
                *split_of.entry(&e.family).or_insert(e.split),
                e.split,
                "{}",
                e.family
            );
        }
        assert!(ids.insert(e.id()), "{} listed twice", e.id());
    }
}

#[test]
fn holdout_needs_a_reason() {
    let data = Dataset::open(Path::new("data")).unwrap();
    let log = || std::fs::read("data/holdout_log.txt").ok();
    let before = log();
    for split in [Split::Holdout, Split::Fresh, Split::Final] {
        for reason in [None, Some(""), Some("  ")] {
            let error = data.load(split, reason).err().unwrap();
            assert!(error.to_string().contains("locked"));
        }
    }
    assert_eq!(
        log(),
        before,
        "a refused request must not be logged as a look"
    );
}
