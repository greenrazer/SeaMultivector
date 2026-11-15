//! The references the plans are tested against.
//!
//! The per-call product loops that plans replaced find their pairs and signs with the bitset
//! tricks on every call. The sandwich plan builder that worked on bitsets is kept as the reference
//! for the builder that works from two product plans. And the plain products work pair by pair on
//! 32-bit indices, with no tricks and no tree: the reference for every dimension.

use std::collections::BTreeMap;

use crate::blade::sealed::Sealed;
use crate::blade::{BladeIndex, BladeSet, Grades, WordSet};
use crate::coefficient::Coefficient;
use crate::metric::{Metric, ProductConstants};
use crate::multivector::Multivector;
use crate::plan::{self, Op, PlanEntry, PlanTerm, ProductPlan, Sandwich, TermOf};

/// The product constants of a value's metric.
fn constants<T: Coefficient, M: Metric>(a: &Multivector<T, M>) -> ProductConstants {
    ProductConstants::from_signature(a.signature())
}

/// Whether blades `x` and `y` pair up in `op`: always in the geometric product, when disjoint in
/// the outer product, x inside y in the left contraction and y inside x in the right.
fn pairs_up(op: Op, x: u32, y: u32) -> bool {
    match op {
        Op::Geometric => true,
        Op::Outer => x & y == 0,
        Op::LeftContraction => x & !y == 0,
        Op::RightContraction => y & !x == 0,
        Op::Inner | Op::Sandwich => unreachable!("not a pair rule"),
    }
}

/// The sign of `e_x e_y` in the signature `[p, q, r]`: the parity of the swaps that sort the
/// vectors, flipped by each shared negative vector; zero when the blades share a null vector.
pub(crate) fn blade_sign(x: u32, y: u32, [p, q, _]: [u8; 3]) -> i8 {
    let shared = x & y;
    if shared >> (p + q) != 0 {
        return 0;
    }
    // Each vector of x passes every lower vector of y on its way into place.
    let mut swaps = 0;
    let mut higher = x >> 1;
    while higher != 0 {
        swaps += (higher & y).count_ones();
        higher >>= 1;
    }
    let negatives = (shared >> p) & ((1 << q) - 1);
    if (swaps + negatives.count_ones()) % 2 == 1 {
        -1
    } else {
        1
    }
}

/// The product `op` the plain way: for every pair of stored blades, in ascending order of the lhs
/// blade, its sign from [`blade_sign`], added to the output it lands on. The inner product adds
/// the left contraction's pairs and then the right contraction's, without its scalar pairs.
pub(crate) fn plain_product<T: Coefficient, M: Metric>(
    op: Op,
    a: &Multivector<T, M>,
    b: &Multivector<T, M>,
) -> Multivector<T, M> {
    let signature = a.signature();
    let mut sums: BTreeMap<u32, T> = BTreeMap::new();
    let mut add = |op: Op, skip_scalar: bool| {
        for (x, &ca) in a.iter() {
            for (y, &cb) in b.iter() {
                let (x, y) = (x.bits(), y.bits());
                if !pairs_up(op, x, y) || (skip_scalar && x == y) {
                    continue;
                }
                let sign = blade_sign(x, y, signature);
                if sign == 0 {
                    continue;
                }
                let sum = sums.entry(x ^ y).or_insert(T::zero());
                if sign < 0 {
                    *sum -= ca * cb;
                } else {
                    *sum += ca * cb;
                }
            }
        }
    };
    match op {
        Op::Inner => {
            add(Op::LeftContraction, /* skip_scalar= */ false);
            add(Op::RightContraction, /* skip_scalar= */ true);
        }
        _ => add(op, false),
    }
    let blades = M::Bits::from_sorted(sums.keys().map(|&o| BladeIndex::new(o)));
    Multivector::from_raw(a.metric, blades, sums.into_values().collect())
}

/// The sum over the left blades x in `pairs` of `±a[x] * b[x XOR output]`, negated where
/// `signs` holds x.
fn dot<T: Coefficient, W: WordSet>(
    (a_blades, a): (W, &[T]),
    (b_blades, b): (W, &[T]),
    pairs: W,
    signs: W,
    output: BladeIndex,
) -> T {
    let mut out = T::zero();
    for x in pairs.iter() {
        let mut c =
            a[a_blades.count_below(x) as usize] * b[b_blades.count_below(x ^ output) as usize];
        if signs.has(x) {
            c = -c;
        }
        out += c;
    }
    out
}

/// Runs one product the per-call way: `structure` gives the output blades and `pairs` the pair
/// masks and signs of each output blade.
fn per_call<T: Coefficient, M: Metric>(
    a: &Multivector<T, M>,
    b: &Multivector<T, M>,
    structure: impl Fn(M::Bits, M::Bits, ProductConstants) -> M::Bits,
    pairs: impl Fn(M::Bits, M::Bits, BladeIndex, ProductConstants) -> Vec<(M::Bits, M::Bits)>,
) -> Multivector<T, M>
where
    M::Bits: WordSet,
{
    let constants = constants(a);
    let output = structure(a.blades, b.blades, constants);
    let coefficients = output
        .iter()
        .map(|o| {
            let mut c = T::zero();
            let found = pairs(a.blades, b.blades, o, constants);
            for (n, (pairs, signs)) in found.into_iter().enumerate() {
                let term = dot(
                    (a.blades, &a.coefficients),
                    (b.blades, &b.coefficients),
                    pairs,
                    signs,
                    o,
                );
                c = if n == 0 { term } else { c + term };
            }
            c
        })
        .collect();
    Multivector::from_raw(a.metric, output, coefficients)
}

pub(crate) fn geometric<T: Coefficient, M: Metric>(
    a: &Multivector<T, M>,
    b: &Multivector<T, M>,
) -> Multivector<T, M>
where
    M::Bits: WordSet,
{
    per_call(
        a,
        b,
        |a, b, c| a.geometric_structure(b, c.non_null_count),
        |a, b, o, c| {
            vec![(
                a & b.geometric_pairs(o, c.non_null),
                M::Bits::product_signs(o, c.negative),
            )]
        },
    )
}

pub(crate) fn outer<T: Coefficient, M: Metric>(
    a: &Multivector<T, M>,
    b: &Multivector<T, M>,
) -> Multivector<T, M>
where
    M::Bits: WordSet,
{
    per_call(
        a,
        b,
        |a, b, _| a.outer_structure(b),
        |a, b, o, _| {
            vec![(
                a & b.reverse_bits().outer_pairs(o),
                M::Bits::reorder_signs(o),
            )]
        },
    )
}

pub(crate) fn left_contraction<T: Coefficient, M: Metric>(
    a: &Multivector<T, M>,
    b: &Multivector<T, M>,
) -> Multivector<T, M>
where
    M::Bits: WordSet,
{
    per_call(
        a,
        b,
        |a, b, c| a.left_contraction_structure(b, c.non_null_count),
        |a, b, o, c| {
            vec![(
                a & b.left_contraction_pairs(o, c.non_null),
                M::Bits::product_signs(o, c.negative),
            )]
        },
    )
}

pub(crate) fn right_contraction<T: Coefficient, M: Metric>(
    a: &Multivector<T, M>,
    b: &Multivector<T, M>,
) -> Multivector<T, M>
where
    M::Bits: WordSet,
{
    per_call(
        a,
        b,
        |a, b, c| a.right_contraction_structure(b, c.non_null_count),
        |a, b, o, c| {
            vec![(
                a & b.right_contraction_pairs(o, c.non_null),
                M::Bits::product_signs(o, c.negative),
            )]
        },
    )
}

pub(crate) fn inner<T: Coefficient, M: Metric>(
    a: &Multivector<T, M>,
    b: &Multivector<T, M>,
) -> Multivector<T, M>
where
    M::Bits: WordSet,
{
    per_call(
        a,
        b,
        |a, b, c| a.inner_structure(b, c.non_null_count),
        |a, b, o, c| {
            let signs = M::Bits::product_signs(o, c.negative);
            let mut out = vec![(a & b.left_contraction_pairs(o, c.non_null), signs)];
            if o != BladeIndex::SCALAR {
                out.push((a & b.right_contraction_pairs(o, c.non_null), signs));
            }
            out
        },
    )
}

/// The two-stage sandwich, with the reverse of `m` folded into the second product's signs and
/// numerically zero blades removed.
pub(crate) fn sandwich<T: Coefficient, M: Metric>(
    m: &Multivector<T, M>,
    x: &Multivector<T, M>,
) -> Multivector<T, M>
where
    M::Bits: WordSet,
{
    let first = geometric(m, x);
    let constants = constants(m);
    let output = first
        .blades
        .geometric_structure(m.blades, constants.non_null_count);
    let coefficients = output
        .iter()
        .map(|o| {
            let pairs = first.blades & m.blades.geometric_pairs(o, constants.non_null);
            let signs = M::Bits::product_signs(o, constants.negative)
                ^ M::Bits::REVERSE_SIGNS.geometric_pairs(o, constants.non_null);
            dot(
                (first.blades, &first.coefficients),
                (m.blades, &m.coefficients),
                pairs,
                signs,
                o,
            )
        })
        .collect();
    let mut out = Multivector::from_raw(m.metric, output, coefficients);
    out.remove_zeros();
    out
}

/// The flattened sandwich plan's result, without the removal of numeric zeros.
pub(crate) fn sandwich_plan_only<T: Coefficient, M: Metric>(
    m: &Multivector<T, M>,
    x: &Multivector<T, M>,
) -> Multivector<T, M> {
    plan::with_sandwich_plan(
        Grades::ALL,
        &m.metric,
        &m.blades,
        &x.blades,
        |plan: &Sandwich<M::Bits>| {
            Multivector::from_raw(
                m.metric,
                plan.output().clone(),
                plan.run(&m.coefficients, &x.coefficients),
            )
        },
    )
}

/// The merged sandwich terms as the bitset builder derived them, before sandwich plans were built
/// from two product plans: the output blades, and the terms of each in order.
pub(crate) fn sandwich_terms<W: WordSet>(
    signature: [u8; 3],
    versor: W,
    operand: W,
) -> (W, Vec<Vec<TermOf<W>>>) {
    let constants = ProductConstants::from_signature(signature);
    let first = ProductPlan::build_words(Op::Geometric, Grades::ALL, constants, versor, operand);
    let first_blades = *first.output();
    let output = first_blades.geometric_structure(versor, constants.non_null_count);

    // (output blade, i, j, k) with i <= k -> summed integer coefficient, in sorted order.
    let mut sums = BTreeMap::<(u32, u8, u8, u8), i32>::new();
    for o in output.iter() {
        let pairs = first_blades & versor.geometric_pairs(o, constants.non_null);
        let signs = W::product_signs(o, constants.negative)
            ^ W::REVERSE_SIGNS.geometric_pairs(o, constants.non_null);
        for t in pairs.iter() {
            let k = versor.count_below(t ^ o) as u8;
            let outer_sign = if signs.has(t) { -1 } else { 1 };
            let slot = first_blades.count_below(t) as usize;
            for entry in first.output_entries(slot) {
                let inner_sign = if entry.negative() { -1 } else { 1 };
                let (lo, hi) = (entry.lhs().min(k), entry.lhs().max(k));
                *sums.entry((o.bits(), lo, entry.rhs(), hi)).or_default() +=
                    outer_sign * inner_sign;
            }
        }
    }

    let mut blades = W::EMPTY;
    let mut terms: Vec<Vec<TermOf<W>>> = Vec::new();
    let mut current = None;
    for ((o, first, operand, second), coefficient) in sums {
        if coefficient == 0 {
            continue;
        }
        if current != Some(o) {
            blades |= W::from_index(BladeIndex::new(o));
            terms.push(Vec::new());
            current = Some(o);
        }
        let coefficient = i8::try_from(coefficient).expect("a merged term sums two triples");
        terms
            .last_mut()
            .expect("a list per output")
            .push(TermOf::<W>::new(
                first.into(),
                operand.into(),
                second.into(),
                coefficient,
            ));
    }
    (blades, terms)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::blade::BladeTree;
    use crate::metric::Dynamic;
    use crate::traits::{
        GeometricProduct, InnerProduct, LeftContraction, OuterProduct, RightContraction,
        SandwichProduct, ScalarProduct,
    };

    /// A small deterministic generator, so failures reproduce.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A coefficient in [-2, 2) with a few significant bits, so products are rarely exact.
        fn coefficient(&mut self) -> f64 {
            (self.next() % 4_000_001) as f64 / 1_000_000.0 - 2.0
        }

        /// A random blade set; the density of stored blades varies from case to case.
        fn blades<W: WordSet>(&mut self) -> W {
            let mut blades = self.next();
            for _ in 0..self.next() % 3 {
                blades &= self.next();
            }
            W::from_u64(blades)
        }

        /// A random multivector.
        fn multivector<W: WordSet>(&mut self, metric: Dynamic<W>) -> Multivector<f64, Dynamic<W>> {
            let blades: W = self.blades();
            let coefficients = blades.iter().map(|_| self.coefficient()).collect();
            Multivector::from_raw(metric, blades, coefficients)
        }
    }

    fn assert_identical<W: WordSet>(
        plan: &Multivector<f64, Dynamic<W>>,
        reference: &Multivector<f64, Dynamic<W>>,
        what: &str,
    ) {
        assert_eq!(plan.blades, reference.blades, "{what}: stored blades");
        for (p, r) in plan.coefficients.iter().zip(&reference.coefficients) {
            assert_eq!(p.to_bits(), r.to_bits(), "{what}: {p} != {r}");
        }
    }

    /// Values agree blade by blade within `tol` times the largest coefficient; blades only one
    /// side stores must be within `tol` of zero.
    fn assert_close<W: WordSet>(
        plan: &Multivector<f64, Dynamic<W>>,
        reference: &Multivector<f64, Dynamic<W>>,
        tol: f64,
        what: &str,
    ) {
        let scale = reference
            .coefficients
            .iter()
            .fold(1.0_f64, |m, c| m.max(c.abs()));
        for index in (plan.blades | reference.blades).iter() {
            let (p, r) = (plan.get(index), reference.get(index));
            assert!(
                (p - r).abs() <= tol * scale,
                "{what}: blade {index}: {p} != {r}"
            );
        }
    }

    fn check_every_signature<W: WordSet>(cases: usize) {
        let mut rng = XorShift(0x9e37_79b9_7f4a_7c15 ^ u64::from(W::DIM));
        let dim = W::DIM;
        for p in 0..=dim {
            for q in 0..=dim - p {
                let metric = Dynamic::<W>::try_new(p, q, dim - p - q).unwrap();
                for case in 0..cases {
                    let (a, b) = (rng.multivector(metric), rng.multivector(metric));
                    let what = |op: &str| format!("{op} in ({p},{q},{}) case {case}", dim - p - q);
                    assert_identical(
                        &a.geometric_product(&b),
                        &geometric(&a, &b),
                        &what("geometric"),
                    );
                    assert_identical(&a.outer_product(&b), &outer(&a, &b), &what("outer"));
                    assert_identical(
                        &a.left_contraction(&b),
                        &left_contraction(&a, &b),
                        &what("left"),
                    );
                    assert_identical(
                        &a.right_contraction(&b),
                        &right_contraction(&a, &b),
                        &what("right"),
                    );
                    // The plan sums the left and right contraction pairs in one running sum.
                    let inner_plan = a.inner_product(&b);
                    assert_eq!(inner_plan.blades, inner(&a, &b).blades, "{}", what("inner"));
                    assert_close(&inner_plan, &inner(&a, &b), 1e-14, &what("inner"));
                    // The flattened sandwich multiplies in a different order and drops blades
                    // whose terms cancel symbolically.
                    let sandwich_plan = a.sandwich_product(&b);
                    let reference = sandwich(&a, &b);
                    assert_close(&sandwich_plan, &reference, 1e-13, &what("sandwich"));
                    assert!(
                        (sandwich_plan_only(&a, &b).blades
                            & !geometric(&geometric(&a, &b), &a).blades)
                            .is_empty(),
                        "{}",
                        what("sandwich structure")
                    );
                }
            }
        }
    }

    #[test]
    fn plans_match_the_per_call_products_in_every_3d_signature() {
        check_every_signature::<u8>(200);
    }

    #[test]
    fn plans_match_the_per_call_products_in_every_4d_signature() {
        check_every_signature::<u16>(120);
    }

    #[test]
    fn plans_match_the_per_call_products_in_every_5d_signature() {
        check_every_signature::<u32>(40);
    }

    #[test]
    fn plans_match_the_per_call_products_in_every_6d_signature() {
        check_every_signature::<u64>(12);
    }

    /// The sandwich builder that works from two product plans lists the same terms, in the same
    /// order, as the bitset builder it replaced.
    fn check_sandwich_terms<W: WordSet>(cases: usize) {
        let mut rng = XorShift(0x2545_f491_4f6c_dd1d ^ u64::from(W::DIM));
        let dim = W::DIM;
        for p in 0..=dim {
            for q in 0..=dim - p {
                let signature = [p, q, dim - p - q];
                for case in 0..cases {
                    let (versor, operand): (W, W) = (rng.blades(), rng.blades());
                    let (blades, terms) = sandwich_terms(signature, versor, operand);
                    let built =
                        Sandwich::build(Grades::ALL, signature, &versor, &operand, usize::MAX)
                            .unwrap();
                    let Sandwich::Merged(plan) = built else {
                        panic!("no budget means merged terms");
                    };
                    let what = format!("{signature:?} case {case}");
                    assert_eq!(*plan.output(), blades, "{what}: output blades");
                    let built: Vec<Vec<TermOf<W>>> = plan.outputs().map(<[_]>::to_vec).collect();
                    assert_eq!(built, terms, "{what}: terms");
                }
            }
        }
    }

    #[test]
    fn sandwich_plans_list_the_bitset_builders_terms_in_every_3d_to_6d_signature() {
        check_sandwich_terms::<u8>(60);
        check_sandwich_terms::<u16>(30);
        check_sandwich_terms::<u32>(10);
        check_sandwich_terms::<u64>(3);
    }

    /// The products the plain reference covers.
    const OPS: [Op; 5] = [
        Op::Geometric,
        Op::Outer,
        Op::Inner,
        Op::LeftContraction,
        Op::RightContraction,
    ];

    impl XorShift {
        /// A random blade of grade at most `grade` among the first `dim` vectors.
        fn low_grade(&mut self, dim: u8, grade: u64) -> u32 {
            let mut bits = 0;
            for _ in 0..self.next() % (grade + 1) {
                bits |= 1 << (self.next() % u64::from(dim));
            }
            bits
        }

        /// A random sparse value: blades of low grade, a dense block of one leaf, random indices,
        /// or a scalar with a few vectors and bivectors.
        fn sparse<M: Metric>(&mut self, metric: M) -> Multivector<f64, M> {
            let (dim, blades) = (M::Bits::DIM, M::Bits::BLADES);
            let mut indices = BTreeSet::new();
            match self.next() % 4 {
                0 => {
                    for _ in 0..1 + self.next() % 12 {
                        indices.insert(self.low_grade(dim, 3));
                    }
                }
                1 => {
                    let upper = (self.next() as u32 % blades) & !63;
                    let word = self.next() & self.next();
                    for k in 0..64 {
                        if word >> k & 1 == 1 && (upper | k) < blades {
                            indices.insert(upper | k);
                        }
                    }
                }
                2 => {
                    for _ in 0..self.next() % 30 {
                        indices.insert(self.next() as u32 % blades);
                    }
                }
                _ => {
                    indices.insert(0);
                    for _ in 0..self.next() % 8 {
                        indices.insert(self.low_grade(dim, 2));
                    }
                }
            }
            let terms: Vec<(BladeIndex, f64)> = indices
                .into_iter()
                .map(|i| (BladeIndex::new(i), self.coefficient()))
                .collect();
            Multivector::from_blades(metric, terms).unwrap()
        }

        /// A random signature `[p, q, r]` of `dim` vectors.
        fn signature(&mut self, dim: u8) -> [u8; 3] {
            let p = (self.next() % (u64::from(dim) + 1)) as u8;
            let q = (self.next() % (u64::from(dim - p) + 1)) as u8;
            [p, q, dim - p - q]
        }
    }

    /// The same stored blades, and coefficients with the same bits.
    #[track_caller]
    fn assert_same_bits<M: Metric>(
        actual: &Multivector<f64, M>,
        expected: &Multivector<f64, M>,
        what: &str,
    ) {
        assert_eq!(actual.blades, expected.blades, "{what}: stored blades");
        for ((index, a), e) in actual.iter().zip(&expected.coefficients) {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{what}: blade {index}: {a} != {e}"
            );
        }
    }

    fn check_plain_products<W: WordSet>(cases: usize) {
        let mut rng = XorShift(0x6a09_e667_f3bc_c908 ^ u64::from(W::DIM));
        let dim = W::DIM;
        for p in 0..=dim {
            for q in 0..=dim - p {
                let metric = Dynamic::<W>::try_new(p, q, dim - p - q).unwrap();
                for case in 0..cases {
                    let (a, b) = (rng.multivector(metric), rng.multivector(metric));
                    for op in OPS {
                        let what = format!("{op:?} in ({p},{q},{}) case {case}", dim - p - q);
                        assert_same_bits(
                            &plain_product(op, &a, &b),
                            &a.planned_product(op, &b),
                            &what,
                        );
                    }
                }
            }
        }
    }

    /// The plain products, pair by pair on 32-bit indices, give the word engine's bits, before
    /// they are trusted above 6D.
    #[test]
    fn plain_products_match_the_word_engine_in_every_3d_to_6d_signature() {
        check_plain_products::<u8>(60);
        check_plain_products::<u16>(30);
        check_plain_products::<u32>(12);
        check_plain_products::<u64>(4);
    }

    /// Tree plans, in random signatures with null vectors among them, give the plain products'
    /// bits: the same pairs, signs and summation order. The scalar product and the norm too.
    fn check_trees<const N: u8>(cases: usize)
    where
        BladeTree<N>: BladeSet,
    {
        let mut rng = XorShift(0xbb67_ae85_84ca_a73b ^ u64::from(N));
        for case in 0..cases {
            let [p, q, r] = rng.signature(N);
            let metric = Dynamic::<BladeTree<N>>::try_new(p, q, r).unwrap();
            let (a, b) = (rng.sparse(metric), rng.sparse(metric));
            let what = |op: &str| format!("{op} in ({p},{q},{r}) case {case}");
            for op in OPS {
                let expected = plain_product(op, &a, &b);
                assert_same_bits(
                    &a.planned_product(op, &b),
                    &expected,
                    &what(&format!("{op:?}")),
                );
            }
            let scalar = plain_product(Op::Geometric, &a, &b).scalar();
            assert_eq!(
                a.scalar_product(&b).to_bits(),
                scalar.to_bits(),
                "{}",
                what("scalar product")
            );
            let norm = plain_product(Op::Geometric, &a, &a.reversed())
                .scalar()
                .abs()
                .sqrt();
            assert!(
                (a.norm() - norm).abs() <= 1e-12 * norm.max(1.0),
                "{}",
                what("norm")
            );
        }
    }

    #[test]
    fn tree_plans_match_the_plain_products_in_7d_to_12d() {
        check_trees::<7>(80);
        check_trees::<8>(60);
        check_trees::<9>(60);
        check_trees::<10>(60);
        check_trees::<11>(60);
        check_trees::<12>(60);
    }

    #[test]
    fn tree_plans_match_the_plain_products_in_13d_to_18d() {
        check_trees::<13>(60);
        check_trees::<14>(60);
        check_trees::<15>(60);
        check_trees::<16>(60);
        check_trees::<17>(60);
        check_trees::<18>(80);
    }

    /// A 6D value in vectors 1 to 6 of an 18D algebra whose first six vectors square the same way
    /// multiplies as it does in 6D, bit for bit.
    #[test]
    fn values_in_the_low_six_vectors_multiply_as_in_6d() {
        let mut rng = XorShift(0x3c6e_f372_fe94_f82b);
        for p in 0..=6 {
            for q in 0..=6 - p {
                let r = 6 - p - q;
                let six = Dynamic::<u64>::try_new(p, q, r).unwrap();
                let [hp, hq, hr] = match (q, r) {
                    (0, 0) => [18, 0, 0],
                    (_, 0) => [p, q + 12, 0],
                    _ => [p, q, r + 12],
                };
                let eighteen = Dynamic::<BladeTree<18>>::try_new(hp, hq, hr).unwrap();
                let embed = |v: &Multivector<f64, Dynamic<u64>>| {
                    Multivector::from_blades(eighteen, v.iter().map(|(i, c)| (i, *c))).unwrap()
                };
                for case in 0..12 {
                    let (a, b) = (rng.multivector(six), rng.multivector(six));
                    for op in OPS {
                        let what = format!("{op:?} in ({p},{q},{r}) case {case}");
                        let small = a.planned_product(op, &b);
                        let big = embed(&a).planned_product(op, &embed(&b));
                        assert_same_bits(&big, &embed(&small), &what);
                    }
                }
            }
        }
    }

    /// A 6D value moved into chunk 1 or chunk 2, of a signature where that chunk squares as the
    /// 6D algebra does, multiplies as in 6D with its blades moved: the upper levels' tricks agree
    /// with the leaf plans.
    #[test]
    fn values_moved_into_upper_chunks_multiply_as_in_6d() {
        let mut rng = XorShift(0xa54f_f53a_5f1d_36f1);
        for p in 0..=6 {
            for q in 0..=6 - p {
                let r = 6 - p - q;
                let six = Dynamic::<u64>::try_new(p, q, r).unwrap();
                let chunk1 = match (q, r) {
                    (0, 0) => [18, 0, 0],
                    (_, 0) => [6 + p, q + 6, 0],
                    _ => [6 + p, q, r + 6],
                };
                for (shift, [hp, hq, hr]) in [(6, chunk1), (12, [12 + p, q, r])] {
                    let eighteen = Dynamic::<BladeTree<18>>::try_new(hp, hq, hr).unwrap();
                    let moved = |v: &Multivector<f64, Dynamic<u64>>| {
                        let terms = v
                            .iter()
                            .map(|(i, c)| (BladeIndex::new(i.bits() << shift), *c));
                        Multivector::from_blades(eighteen, terms).unwrap()
                    };
                    for case in 0..12 {
                        let (a, b) = (rng.multivector(six), rng.multivector(six));
                        for op in OPS {
                            let what =
                                format!("{op:?} in ({p},{q},{r}) moved by {shift}, case {case}");
                            let small = a.planned_product(op, &b);
                            let big = moved(&a).planned_product(op, &moved(&b));
                            assert_same_bits(&big, &moved(&small), &what);
                        }
                    }
                }
            }
        }
    }

    /// Values agree blade by blade within `tol` times their largest coefficient; blades only one
    /// side stores must be within that of zero.
    #[track_caller]
    fn assert_near<M: Metric>(
        actual: &Multivector<f64, M>,
        expected: &Multivector<f64, M>,
        tol: f64,
        what: &str,
    ) {
        let scale = expected
            .coefficients
            .iter()
            .fold(1.0_f64, |m, c| m.max(c.abs()));
        for index in actual.blades.union(&expected.blades).iter() {
            let (a, e) = (actual.get(index), expected.get(index));
            assert!(
                (a - e).abs() <= tol * scale,
                "{what}: blade {index}: {a} != {e}"
            );
        }
    }

    impl XorShift {
        /// A scalar plus `count` random bivectors of `metric`.
        fn rotor<M: Metric>(&mut self, metric: M, count: usize) -> Multivector<f64, M> {
            let dim = u64::from(M::Bits::DIM);
            let mut terms = vec![(BladeIndex::SCALAR, self.coefficient())];
            for _ in 0..count {
                let (i, j) = (self.next() % dim, self.next() % dim);
                if i != j {
                    terms.push((BladeIndex::new(1 << i | 1 << j), self.coefficient()));
                }
            }
            Multivector::from_blades(metric, terms).unwrap()
        }

        /// Random blades of grade `grade`, `count` of them at most.
        fn of_grade<M: Metric>(
            &mut self,
            metric: M,
            grade: u32,
            count: usize,
        ) -> Multivector<f64, M> {
            let dim = u64::from(M::Bits::DIM);
            let mut terms = Vec::new();
            while terms.len() < count {
                let mut bits = 0_u32;
                while bits.count_ones() < grade {
                    bits |= 1 << (self.next() % dim);
                }
                terms.push((BladeIndex::new(bits), self.coefficient()));
            }
            Multivector::from_blades(metric, terms).unwrap()
        }
    }

    /// 18D rotors applied to vectors and bivectors agree with the two plain products
    /// `(M X) reverse(M)`; the merged plan multiplies in another order, hence the tolerance.
    #[test]
    fn tree_sandwiches_match_two_plain_products() {
        let mut rng = XorShift(0x510e_527f_ade6_82d1);
        for [p, q, r] in [[18, 0, 0], [17, 1, 0], [16, 0, 2], [9, 9, 0]] {
            let metric = Dynamic::<BladeTree<18>>::try_new(p, q, r).unwrap();
            for case in 0..6 {
                let rotor = rng.rotor(metric, 12);
                for grade in [1, 2] {
                    let x = rng.of_grade(metric, grade, 10);
                    let expected = plain_product(
                        Op::Geometric,
                        &plain_product(Op::Geometric, &rotor, &x),
                        &rotor.reversed(),
                    );
                    let what = format!("rotor on grade {grade} in ({p},{q},{r}) case {case}");
                    assert_near(&rotor.sandwich_product(&x), &expected, 1e-13, &what);
                }
            }
        }
    }

    /// A sandwich one triple above the budget runs as two products, with the reverse folded into
    /// the second, and agrees with its merged terms.
    #[test]
    fn sandwiches_above_the_budget_run_as_two_products() {
        let mut rng = XorShift(0x9b05_688c_2b3e_6c1f);
        let metric = Dynamic::<BladeTree<16>>::try_new(14, 1, 1).unwrap();
        let signature = [14, 1, 1];
        for case in 0..6 {
            let (m, x) = (rng.rotor(metric, 10), rng.of_grade(metric, 2, 6));
            let (versor, operand) = (&m.blades, &x.blades);
            let merged =
                Sandwich::build(Grades::ALL, signature, versor, operand, usize::MAX).unwrap();
            let first =
                plan::shared_product_plan(Op::Geometric, Grades::ALL, signature, versor, operand)
                    .unwrap();
            let second = plan::shared_product_plan(
                Op::Geometric,
                Grades::ALL,
                signature,
                first.output(),
                versor,
            )
            .unwrap();
            let budget = Sandwich::triples(&first, &second) - 1;
            let split = Sandwich::build(Grades::ALL, signature, versor, operand, budget).unwrap();
            assert!(
                matches!(split, Sandwich::Split { .. }),
                "case {case}: split"
            );
            assert!(matches!(merged, Sandwich::Merged(_)), "case {case}: merged");
            let run = |plan: &Sandwich<BladeTree<16>>| {
                Multivector::from_raw(
                    metric,
                    plan.output().clone(),
                    plan.run(&m.coefficients, &x.coefficients),
                )
            };
            let (split, merged) = (run(&split), run(&merged));
            // The merged plan drops output blades whose terms cancel; the split one keeps them.
            assert_near(&split, &merged, 1e-13, &format!("case {case}"));
        }
    }
}
