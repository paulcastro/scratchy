// SPDX-License-Identifier: Apache-2.0
//! Exact host geometry, keyed by the row count of its compiled workload.

use std::collections::{BTreeMap, btree_map::Entry};

use serde_json::Value;

use crate::dim::Dim;

#[derive(Clone, Debug)]
pub(crate) struct Workloads(pub BTreeMap<u32, Binding>);

#[derive(Clone, Debug)]
pub(crate) struct Binding {
    pub grid: Option<[u64; 4]>,
    symbols: BTreeMap<String, u64>,
}

impl Workloads {
    pub fn parse(value: &Value) -> Result<Self, String> {
        let entries = value
            .as_array()
            .filter(|list| !list.is_empty())
            .ok_or("`workloads` must be a non-empty list")?;
        let maps = entries[0].is_object();
        let mut workloads = BTreeMap::new();
        for entry in entries {
            let (rows, binding) = if maps {
                let symbols: BTreeMap<_, _> = entry
                    .as_object()
                    .ok_or("`workloads` cannot mix grids and symbol maps")?
                    .iter()
                    .map(|(key, value)| Ok((key.clone(), positive(value)?)))
                    .collect::<Result<_, String>>()?;
                let rows = *symbols
                    .get("num_tokens")
                    .ok_or("workload needs `num_tokens`")?;
                (
                    rows,
                    Binding {
                        grid: None,
                        symbols,
                    },
                )
            } else {
                let [t, h, w, c] = entry.as_array().map(Vec::as_slice).unwrap_or_default() else {
                    return Err("each grid workload needs [T, H, W, C]".into());
                };
                let grid = [positive(t)?, positive(h)?, positive(w)?, positive(c)?];
                let [t, h, w, c] = grid;
                let rows = t
                    .checked_mul(h)
                    .and_then(|th| th.checked_mul(w))
                    .ok_or("workload token count overflow")?;
                let symbols = BTreeMap::from([
                    ("num_tokens".into(), rows),
                    ("input0_t".into(), t),
                    ("input0_h".into(), h),
                    ("input0_w".into(), w),
                    ("input0_c".into(), c),
                ]);
                (
                    rows,
                    Binding {
                        grid: Some(grid),
                        symbols,
                    },
                )
            };
            let rows = u32::try_from(rows).map_err(|_| "workload token count exceeds u32")?;
            match workloads.entry(rows) {
                Entry::Vacant(slot) => slot.insert(binding),
                Entry::Occupied(_) => return Err(format!("duplicate workload token count {rows}")),
            };
        }
        Ok(Self(workloads))
    }
}

fn positive(value: &Value) -> Result<u64, String> {
    value
        .as_u64()
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("workload dimensions must be positive integers, got {value}"))
}

impl Binding {
    pub fn bounds(&self, fixed: &BTreeMap<String, u64>) -> Result<BTreeMap<String, u64>, String> {
        let mut bounds = fixed.clone();
        for (name, &value) in &self.symbols {
            if let Some(old) = bounds.insert(name.clone(), value)
                && old != value
            {
                return Err(format!(
                    "workload binds `{name}` to {value}, but the config binds it to {old}"
                ));
            }
        }
        Ok(bounds)
    }
}

pub(crate) fn concrete_shape(
    name: &str,
    shape: &[Dim],
    bounds: &BTreeMap<String, u64>,
) -> Result<Vec<usize>, String> {
    if !(1..=5).contains(&shape.len()) {
        return Err(format!(
            "tensor `{name}` has unsupported rank {}",
            shape.len()
        ));
    }
    let axes = shape
        .iter()
        .map(|dim| {
            crate::shape::eval_closed_dim(dim, bounds)
                .filter(|&n| n != 0)
                .and_then(|n| u32::try_from(n).ok())
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    format!("tensor `{name}` has an unbound or invalid dimension {dim:?}")
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    axes.iter()
        .try_fold(size_of::<f32>(), |bytes, &n| bytes.checked_mul(n))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .ok_or_else(|| format!("tensor `{name}` exceeds the host allocation limit"))?;
    Ok(axes)
}
