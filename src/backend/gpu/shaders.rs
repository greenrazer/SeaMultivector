//! The WGSL source of the specialized and matrix shaders, and the workgroup geometry every kernel
//! shares.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::blade::BladeSet;
use crate::plan::{PlanEntry, PlanTerm, ProductPlan, SandwichPlan, Slot, ValueMatrix};

/// Threads per workgroup.
pub(super) const WORKGROUP: u32 = 256;

/// The most workgroups along one dispatch dimension.
pub(super) const MAX_GROUPS: u32 = 65_535;

/// Elements per workgroup of a staged kernel: one per lane of a row of 32 threads.
pub(super) const TILE: u32 = 32;

/// Rows of 32 threads in a staged workgroup; each row sums its own outputs.
pub(super) const ROWS: u32 = WORKGROUP / TILE;

/// The most planes a staged kernel holds in workgroup memory: tasks name their slots with 10 bits.
pub(super) const MAX_BUDGET: u32 = 1 << 10;

/// Workgroups for a kernel with one thread per element.
pub(super) fn threads(len: usize) -> u32 {
    (len as u32).div_ceil(WORKGROUP)
}

/// Workgroups for a staged kernel, which takes [`TILE`] elements per workgroup.
pub(super) fn tiles(len: usize) -> u32 {
    (len as u32).div_ceil(TILE)
}

/// A dispatch of `groups` workgroups, in two dimensions when one does not hold them.
pub(super) fn grid(groups: u32) -> (u32, u32, u32) {
    (groups.min(MAX_GROUPS), groups.div_ceil(MAX_GROUPS), 1)
}

/// The bindings every shader declares. `a`, `b` and `o` hold planes of `n` elements; `plan`, for
/// the interpreters, holds the plan.
pub(super) fn bindings(with_plan: bool) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "@group(0) @binding(0) var<storage, read> a: array<f32>;");
    let _ = writeln!(s, "@group(0) @binding(1) var<storage, read> b: array<f32>;");
    let _ = writeln!(
        s,
        "@group(0) @binding(2) var<storage, read_write> o: array<f32>;"
    );
    if with_plan {
        let _ = writeln!(
            s,
            "@group(0) @binding(3) var<storage, read> plan: array<vec4<u32>>;"
        );
    }
    s
}

/// The bindings and thread index of a shader with one thread per element; `n` comes from the
/// output's length and the number of output planes.
fn shader_header(out_planes: usize) -> String {
    let mut s = bindings(/* with_plan= */ false);
    let _ = writeln!(s, "@compute @workgroup_size({WORKGROUP})");
    let _ = writeln!(
        s,
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {{"
    );
    let _ = writeln!(s, "    let i = gid.x + gid.y * groups.x * {WORKGROUP}u;");
    let _ = writeln!(s, "    let n = arrayLength(&o) / {out_planes}u;");
    let _ = writeln!(s, "    if (i >= n) {{ return; }}");
    s
}

/// Terms per statement in a generated sum. naga's parser and lowering recurse once per operator,
/// so one expression of thousands of terms can overflow them.
const TERMS_PER_STATEMENT: usize = 64;

/// `± factors`, the term of a sum with an integer coefficient, written after `previous` terms.
fn term_text(previous: usize, coefficient: i32, factors: &str) -> String {
    let magnitude = coefficient.unsigned_abs();
    let scaled = if magnitude == 1 {
        factors.to_owned()
    } else {
        format!("{magnitude}.0 * {factors}")
    };
    match (previous == 0, coefficient < 0) {
        (true, false) => scaled,
        (true, true) => format!("-{scaled}"),
        (false, false) => format!(" + {scaled}"),
        (false, true) => format!(" - {scaled}"),
    }
}

/// Writes `target = sum` for terms `(coefficient, factors)`, cut into statements of at most
/// [`TERMS_PER_STATEMENT`] terms that accumulate into a local.
fn emit_sum(s: &mut String, target: &str, terms: &[(i32, String)]) {
    let sum = |terms: &[(i32, String)]| -> String {
        let mut out = String::new();
        for (k, (coefficient, factors)) in terms.iter().enumerate() {
            out.push_str(&term_text(k, *coefficient, factors));
        }
        out
    };
    if terms.is_empty() {
        let _ = writeln!(s, "    {target} = 0.0;");
    } else if terms.len() <= TERMS_PER_STATEMENT {
        let _ = writeln!(s, "    {target} = {};", sum(terms));
    } else {
        let _ = writeln!(s, "    {{");
        for (c, chunk) in terms.chunks(TERMS_PER_STATEMENT).enumerate() {
            if c == 0 {
                let _ = writeln!(s, "        var s = {};", sum(chunk));
            } else {
                let _ = writeln!(s, "        s = s + ({});", sum(chunk));
            }
        }
        let _ = writeln!(s, "        {target} = s;");
        let _ = writeln!(s, "    }}");
    }
}

/// A shader for one product plan, with every multiply-add written out.
pub(super) fn product_shader<B: BladeSet>(plan: &ProductPlan<B>) -> String {
    let outputs = plan.outputs();
    let mut s = shader_header(outputs.len());
    let mut loaded = (BTreeSet::new(), BTreeSet::new());
    let mut body = String::new();
    for (k, entries) in outputs.enumerate() {
        let terms: Vec<(i32, String)> = entries
            .iter()
            .map(|entry| {
                let (lhs, rhs) = (entry.lhs().index(), entry.rhs().index());
                loaded.0.insert(lhs);
                loaded.1.insert(rhs);
                let sign = if entry.negative() { -1 } else { 1 };
                (sign, format!("a{lhs} * b{rhs}"))
            })
            .collect();
        emit_sum(&mut body, &format!("o[{k}u * n + i]"), &terms);
    }
    for slot in loaded.0 {
        let _ = writeln!(s, "    let a{slot} = a[{slot}u * n + i];");
    }
    for slot in loaded.1 {
        let _ = writeln!(s, "    let b{slot} = b[{slot}u * n + i];");
    }
    s.push_str(&body);
    s.push_str("}\n");
    s
}

/// A shader for one matrix structure: `a` holds the coefficients, row by row, which every
/// thread reads at the same index, and `b` the operands.
pub(super) fn matrix_shader<B: BladeSet>(matrix: &ValueMatrix<f32, B>) -> String {
    let rows = matrix.rows();
    let mut s = shader_header(rows.len());
    let mut loaded = BTreeSet::new();
    let mut body = String::new();
    let mut entry = 0;
    for (k, row) in rows.enumerate() {
        let terms: Vec<(i32, String)> = row
            .iter()
            .map(|&(slot, _)| {
                loaded.insert(slot);
                entry += 1;
                (1, format!("a[{}u] * x{slot}", entry - 1))
            })
            .collect();
        emit_sum(&mut body, &format!("o[{k}u * n + i]"), &terms);
    }
    for slot in loaded {
        let _ = writeln!(s, "    let x{slot} = b[{slot}u * n + i];");
    }
    s.push_str(&body);
    s.push_str("}\n");
    s
}

/// A shader for one sandwich plan: `a` holds the versors and `b` the operands.
pub(super) fn sandwich_shader<B: BladeSet>(plan: &SandwichPlan<B>) -> String {
    let outputs = plan.outputs();
    let mut s = shader_header(outputs.len());
    let mut loaded = (BTreeSet::new(), BTreeSet::new());
    let mut body = String::new();
    for (k, terms) in outputs.enumerate() {
        let terms: Vec<(i32, String)> = terms
            .iter()
            .map(|term| {
                let (first, operand, second) = (
                    term.first().index(),
                    term.operand().index(),
                    term.second().index(),
                );
                loaded.0.insert(first);
                loaded.0.insert(second);
                loaded.1.insert(operand);
                let factors = format!("m{first} * x{operand} * m{second}");
                (i32::from(term.coefficient()), factors)
            })
            .collect();
        emit_sum(&mut body, &format!("o[{k}u * n + i]"), &terms);
    }
    for slot in loaded.0 {
        let _ = writeln!(s, "    let m{slot} = a[{slot}u * n + i];");
    }
    for slot in loaded.1 {
        let _ = writeln!(s, "    let x{slot} = b[{slot}u * n + i];");
    }
    s.push_str(&body);
    s.push_str("}\n");
    s
}
