//! A family of scoring rules with numbers to tune, for `ordbench search`.
//!
//! ```text
//!            pairs(degree) - joined * J + linear * degree
//!   score = ---------------------------------------------- * (degree + weight)^size
//!                         weight ^ per
//! ```
//!
//! `pairs(k) = k (k-1) / 2` and `J` is the number of neighbour pairs known to be
//! joined already, so with `joined=1` the first two terms are the new fill.
//! Known rules are special cases: `joined=0 per=0` orders like minimum degree,
//! `joined=1 per=0` is approximate minimum fill, `joined=1 per=1` approximate
//! minimum mean fill (Rothberg & Eisenstat 1998).

use crate::graph::{Graph, Perm};
use crate::min_degree::{End, Policy, Variable, logarithmic};
use crate::variants::{cuthill_mckee, reversed};
use anyhow::{Context, Result, bail};
use std::fmt;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    /// Merge identical vertices before starting.
    pub merge: bool,
    /// Count pairs joined by any element, not just by the newest.
    pub all: bool,
    pub joined: f64,
    pub per: f64,
    pub linear: f64,
    pub size: f64,
    /// Start from reverse Cuthill-McKee.
    pub rcm: bool,
    /// Equal scores: least recently touched first.
    pub oldest: bool,
}

impl Default for Rule {
    /// Approximate minimum mean fill, with the merge and the better count.
    fn default() -> Self {
        Rule {
            merge: true,
            all: true,
            joined: 1.0,
            per: 1.0,
            linear: 0.0,
            size: 0.0,
            rcm: false,
            oldest: false,
        }
    }
}

/// Parses `key=value` pairs separated by spaces; anything left out keeps its
/// default. The empty string is the default rule.
impl FromStr for Rule {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        let mut rule = Rule::default();
        for word in text.split_whitespace() {
            let (key, value) = word.split_once('=').context("expected key=value")?;
            let number: f64 = value
                .parse()
                .with_context(|| format!("bad number in {word:?}"))?;
            match key {
                "merge" => rule.merge = number != 0.0,
                "all" => rule.all = number != 0.0,
                "joined" => rule.joined = number,
                "per" => rule.per = number,
                "linear" => rule.linear = number,
                "size" => rule.size = number,
                "rcm" => rule.rcm = number != 0.0,
                "oldest" => rule.oldest = number != 0.0,
                _ => bail!("unknown key {key:?}"),
            }
        }
        Ok(rule)
    }
}

/// Lists only what differs from the default.
impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let base = Rule::default();
        let flag = |b: bool| f64::from(u8::from(b));
        let words: Vec<String> = [
            ("merge", flag(self.merge), flag(base.merge)),
            ("all", flag(self.all), flag(base.all)),
            ("joined", self.joined, base.joined),
            ("per", self.per, base.per),
            ("linear", self.linear, base.linear),
            ("size", self.size, base.size),
            ("rcm", flag(self.rcm), flag(base.rcm)),
            ("oldest", flag(self.oldest), flag(base.oldest)),
        ]
        .into_iter()
        .filter(|(_, value, default)| value != default)
        .map(|(key, value, _)| format!("{key}={value}"))
        .collect();
        match words.is_empty() {
            true => f.write_str("(default)"),
            false => f.write_str(&words.join(" ")),
        }
    }
}

pub fn pairs(k: usize) -> f64 {
    (k * k.saturating_sub(1) / 2) as f64
}

impl Policy for Rule {
    const COUNT_JOINED: bool = true;

    fn merge_first(&self) -> bool {
        self.merge
    }

    fn start(&self, graph: &Graph) -> Option<Perm> {
        self.rcm.then(|| reversed(cuthill_mckee(graph)))
    }

    fn bucket(&self, v: &Variable) -> usize {
        let joined = match self.all {
            true => v.joined as f64,
            false => pairs(v.clique.saturating_sub(v.weight)),
        };
        let fill = pairs(v.degree) - self.joined * joined + self.linear * v.degree as f64;
        let mut score = fill.max(0.0);
        if self.per != 0.0 {
            score /= (v.weight as f64).powf(self.per);
        }
        if self.size != 0.0 {
            score *= ((v.degree + v.weight) as f64).powf(self.size);
        }
        // Eighths, so that dividing by the weight does not create false ties.
        logarithmic((score * 8.0) as u64)
    }

    fn end(&self, _: &Variable) -> End {
        if self.oldest { End::Back } else { End::Front }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_survive_a_round_trip() {
        for text in [
            "joined=0.5 per=1.5",
            "merge=0 all=0 linear=2 size=-0.25",
            "rcm=1 oldest=1",
        ] {
            let rule: Rule = text.parse().unwrap();
            assert_eq!(rule.to_string(), text);
        }
        assert_eq!("".parse::<Rule>().unwrap(), Rule::default());
        assert!("per".parse::<Rule>().is_err());
        assert!("per=x".parse::<Rule>().is_err());
        assert!("nope=1".parse::<Rule>().is_err());
    }
}
