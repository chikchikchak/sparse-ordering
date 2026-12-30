//! Shows how a variant works through one matrix, next to AMD.

use crate::dataset::Matrix;
use crate::min_degree::{Pivot, Stock};
use crate::variants::Variant;

pub fn run(matrix: &Matrix, variant: &Variant) {
    let g = &matrix.graph;
    println!("{}: {} rows, {} edges", matrix.entry.id(), g.n(), g.edges());
    println!("Averages over pivots, for each tenth of the elimination.");
    show("amd", &crate::min_degree::trace(g, &Stock));
    show(crate::orderings::Ordering::name(variant), &variant.trace(g));
}

fn show(name: &str, pivots: &[Pivot]) {
    // Work of one step: the sum of squared column counts it creates.
    let work = |p: &Pivot| -> f64 {
        let front = p.true_degree + p.chosen.weight;
        (0..p.eliminated)
            .map(|k| (front.saturating_sub(k) as f64).powi(2))
            .sum()
    };
    let total: f64 = pivots.iter().map(work).sum();
    let vertices: usize = pivots.iter().map(|p| p.eliminated).sum();
    let largest = pivots.iter().map(|p| p.true_degree + p.chosen.weight).max();
    println!(
        "\n{name}: {} pivots, about {total:.3e} flops, largest front {}",
        pivots.len(),
        largest.unwrap_or(0)
    );
    println!(
        "{:>6}{:>8}{:>9}{:>10}{:>10}{:>9}{:>13}",
        "done", "work", "weight", "degree", "estimate", "clique", "max. degree"
    );
    let (mut at, mut done) = (0, 0);
    for tenth in 1..=10 {
        let begin = at;
        while at < pivots.len() && done < vertices * tenth / 10 {
            done += pivots[at].eliminated;
            at += 1;
        }
        let part = &pivots[begin..at];
        let Some(max_degree) = part.iter().map(|p| p.true_degree).max() else {
            continue;
        };
        let mean = |f: fn(&Pivot) -> usize| {
            part.iter().map(|p| f(p) as f64).sum::<f64>() / part.len() as f64
        };
        println!(
            "{:>5}%{:>7.1}%{:>9.1}{:>10.1}{:>10.1}{:>9.1}{:>13}",
            tenth * 10,
            100.0 * part.iter().map(work).sum::<f64>() / total,
            mean(|p| p.chosen.weight),
            mean(|p| p.true_degree),
            mean(|p| p.chosen.degree),
            mean(|p| p.chosen.clique),
            max_degree
        );
    }
}
