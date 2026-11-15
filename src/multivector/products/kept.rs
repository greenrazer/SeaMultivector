//! Products and sandwiches that compute only the blades of some grades.

use crate::batch::Product;
use crate::blade::Grades;
use crate::coefficient::Coefficient;
use crate::error::PlanError;
use crate::metric::Metric;
use crate::multivector::Multivector;
use crate::plan;

/// Products that keep only some grades of their result.
///
/// A kept-grade plan leaves out the output blades of the other grades, and with them every
/// multiply-add that lands there, so the grade-2 part of a product costs only that part: in 18D,
/// a bivector times a bivector keeping grade 2 runs 4,896 multiply-adds where the whole product
/// runs 23,409. The result equals the grade parts of the whole product, bit for bit.
impl<T: Coefficient, M: Metric> Multivector<T, M> {
    /// The product `op(self, rhs)`, keeping only the blades whose grade is in `grades`.
    ///
    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics, or with the entry count if the
    /// plan would pass the entry cap.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Euclid3, Grades, Multivector, Product};
    ///
    /// let a = Multivector::<f64, Euclid3>::from_str("e1 + 2e2").unwrap();
    /// let b = Multivector::<f64, Euclid3>::from_str("3e1 + e3").unwrap();
    /// // The scalar and bivector parts of the geometric product of two vectors.
    /// assert_eq!(a.product_kept(Product::Geometric, &b, Grades::only(0)).scalar(), 3.0);
    /// assert_eq!(a.product_kept(Product::Geometric, &b, Grades::only(2)), &a ^ &b);
    /// ```
    #[must_use]
    pub fn product_kept(&self, op: Product, rhs: &Self, grades: Grades) -> Self {
        self.try_product_kept(op, rhs, grades)
            .unwrap_or_else(|err| panic!("{err}"))
    }

    /// [`product_kept`](Self::product_kept), returning the planner's error instead of
    /// panicking. A product whose whole plan would pass the entry cap may keep few enough grades
    /// to fit.
    ///
    /// # Errors
    ///
    /// [`PlanError::TooLarge`] if the plan would pass the entry cap.
    ///
    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    pub fn try_product_kept(
        &self,
        op: Product,
        rhs: &Self,
        grades: Grades,
    ) -> Result<Self, PlanError> {
        self.assert_same_metric(rhs);
        plan::try_with_product_plan(
            op.op(),
            grades,
            &self.metric,
            &self.blades,
            &rhs.blades,
            |plan| {
                Self::from_raw(
                    self.metric,
                    plan.output().clone(),
                    plan.run(&self.coefficients, &rhs.coefficients),
                )
            },
        )
    }

    /// The sandwich `self * x * reverse(self)`, keeping only the blades whose grade is in
    /// `grades`: grade 1 for a rotor applied to a vector, whose whole plan also carries the
    /// terms of the grades that cancel.
    ///
    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics, or with the entry count if one of
    /// the sandwich's product plans would pass the entry cap.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::str::FromStr;
    ///
    /// use seagrass_math::{Euclid3, Grades, Multivector};
    ///
    /// let rotor = Multivector::<f64, Euclid3>::from_str("0.6 + 0.8e12").unwrap();
    /// let x = Multivector::<f64, Euclid3>::from_str("e1 + e3").unwrap();
    /// assert_eq!(rotor.sandwich_kept(&x, Grades::only(1)), rotor.sandwich(&x).grade(1));
    /// ```
    #[must_use]
    pub fn sandwich_kept(&self, x: &Self, grades: Grades) -> Self {
        self.try_sandwich_kept(x, grades)
            .unwrap_or_else(|err| panic!("{err}"))
    }

    /// [`sandwich_kept`](Self::sandwich_kept), returning the planner's error instead of
    /// panicking.
    ///
    /// # Errors
    ///
    /// [`PlanError::TooLarge`] if one of the sandwich's product plans would pass the entry cap.
    ///
    /// # Panics
    ///
    /// Panics if the operands have different runtime metrics.
    pub fn try_sandwich_kept(&self, x: &Self, grades: Grades) -> Result<Self, PlanError> {
        self.assert_same_metric(x);
        let mut out =
            plan::try_with_sandwich_plan(grades, &self.metric, &self.blades, &x.blades, |plan| {
                Self::from_raw(
                    self.metric,
                    plan.output().clone(),
                    plan.run(&self.coefficients, &x.coefficients),
                )
            })?;
        if out.coefficients.iter().any(|c| c.is_zero()) {
            out.remove_zeros();
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "simd")]
    use crate::backend::SimdBackend;
    use crate::backend::{Backend, CpuBackend};
    use crate::batch::Batch;
    use crate::blade::sealed::Sealed;
    use crate::blade::{BladeIndex, BladeSet, BladeTree};
    use crate::metric::Dynamic;
    use crate::plan::{Op, Sandwich};
    use crate::traits::ScalarProduct;

    /// A small deterministic generator, so failures reproduce.
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Every 18D blade whose grade is in `grades`.
    fn grades_18(grades: &[u32]) -> BladeTree<18> {
        BladeTree::from_sorted(
            (0..1_u32 << 18)
                .filter(|bits| grades.contains(&bits.count_ones()))
                .map(BladeIndex::new),
        )
    }

    /// The entry and output counts of `research.md` 8.5, in (17, 1, 0), with the rotor scalar
    /// plus bivector: what a kept-grade plan saves.
    #[test]
    fn kept_plans_reproduce_the_measured_counts() {
        let signature = [17, 1, 0];
        let (vector, bivector, rotor) = (grades_18(&[1]), grades_18(&[2]), grades_18(&[0, 2]));
        let product = |kept| {
            let plan =
                BladeTree::plan_product(Op::Geometric, kept, signature, &bivector, &bivector)
                    .unwrap();
            let entries: usize = plan.outputs().map(<[_]>::len).sum();
            (entries, plan.output().count_ones())
        };
        assert_eq!(product(Grades::ALL), (23_409, 3_214), "bivector × bivector");
        assert_eq!(product(Grades::only(2)), (4_896, 153), "its grade 2");
        let sandwich = |operand: &BladeTree<18>, kept| {
            let built = Sandwich::build(kept, signature, &rotor, operand, usize::MAX).unwrap();
            let Sandwich::Merged(plan) = built else {
                panic!("no budget means merged terms");
            };
            let terms: usize = plan.outputs().map(<[_]>::len).sum();
            (terms, plan.output().count_ones())
        };
        assert_eq!(
            sandwich(&vector, Grades::ALL),
            (136_494, 8_586),
            "rotor on a vector"
        );
        assert_eq!(
            sandwich(&vector, Grades::only(1)),
            (7_974, 18),
            "its grade 1"
        );
        assert_eq!(
            sandwich(&bivector, Grades::only(2)),
            (161_874, 153),
            "rotor on a bivector, grade 2"
        );
    }

    /// A random set of grades.
    fn random_grades(rng: &mut XorShift) -> Grades {
        let bits = rng.next();
        (0..=18)
            .filter(|k| bits >> k & 1 == 1)
            .fold(Grades::NONE, |set, k| set | Grades::only(k))
    }

    /// Kept results are the grade parts of whole results, bit for bit: on single values, on
    /// batches, and through the CPU and SIMD backends, for every product and the sandwich.
    fn check<B: BladeSet>(p: u8, q: u8, r: u8, cases: usize) {
        let metric = Dynamic::<B>::try_new(p, q, r).unwrap();
        let mut rng = XorShift(0x2c1b_3c6d_7a5e_9f41 ^ u64::from(B::DIM) << 8 ^ u64::from(p));
        let all = B::BLADES - 1;
        let ops = [
            Product::Geometric,
            Product::Outer,
            Product::Inner,
            Product::LeftContraction,
            Product::RightContraction,
        ];
        for case in 0..cases {
            let value = |rng: &mut XorShift| {
                let blades: Vec<_> = (0..10)
                    .map(|k| (BladeIndex::new(rng.next() as u32 & all), f64::from(k) - 4.5))
                    .collect();
                Multivector::from_blades(metric, blades).unwrap()
            };
            let (a, b) = (value(&mut rng), value(&mut rng));
            let kept = random_grades(&mut rng);
            let what = format!("({p},{q},{r}) case {case}, {kept:?}");
            let (xa, xb) = (
                Batch::from_values(metric, &[&a, &(&a * 2.0)]),
                Batch::from_values(metric, &[&b, &(&b - 1.0)]),
            );
            let same = |kept_batch: &Batch<f64, Dynamic<B>>, whole: &Batch<f64, Dynamic<B>>| {
                (0..2).all(|i| kept_batch.get(i) == whole.get(i).selected(kept))
            };
            for op in ops {
                let whole = a.product_kept(op, &b, Grades::ALL);
                assert_eq!(
                    a.product_kept(op, &b, kept),
                    whole.selected(kept),
                    "{what}: {op:?}"
                );
                let cpu = CpuBackend::default();
                let batch = cpu.product_kept(op, &xa, &xb, kept);
                assert!(same(&batch, &xa.product(op, &xb)), "{what}: batch {op:?}");
                assert_eq!(
                    batch,
                    xa.product_kept(op, &xb, kept),
                    "{what}: {op:?} on a batch"
                );
                #[cfg(feature = "simd")]
                {
                    let simd = SimdBackend::default();
                    let kept_batch = simd.product_kept(op, &xa, &xb, kept);
                    assert!(
                        same(&kept_batch, &simd.product(op, &xa, &xb)),
                        "{what}: SIMD {op:?}"
                    );
                }
            }
            assert_eq!(
                a.sandwich_kept(&b, kept),
                a.sandwich(&b).selected(kept),
                "{what}: sandwich"
            );
            let cpu = CpuBackend::default();
            let batch = cpu.sandwich_kept(&xa, &xb, kept);
            assert!(same(&batch, &xa.sandwich(&xb)), "{what}: batch sandwich");
            #[cfg(feature = "simd")]
            {
                let simd = SimdBackend::default();
                let kept_batch = simd.sandwich_kept(&xa, &xb, kept);
                assert!(
                    same(&kept_batch, &simd.sandwich(&xa, &xb)),
                    "{what}: SIMD sandwich"
                );
            }
        }
    }

    #[test]
    fn kept_results_are_grade_parts_of_whole_results_in_3d_to_6d() {
        check::<u8>(2, 0, 1, 20);
        check::<u16>(1, 3, 0, 20);
        check::<u32>(4, 1, 0, 20);
        check::<u64>(3, 2, 1, 20);
    }

    #[test]
    fn kept_results_are_grade_parts_of_whole_results_in_7d_to_18d() {
        check::<BladeTree<9>>(8, 1, 0, 12);
        check::<BladeTree<14>>(12, 1, 1, 12);
        check::<BladeTree<18>>(17, 1, 0, 12);
    }

    /// A product whose whole plan passes the entry cap fits when it keeps few enough grades.
    #[test]
    fn keeping_grades_brings_a_plan_under_the_cap() {
        let metric = Dynamic::<BladeTree<18>>::try_new(18, 0, 0).unwrap();
        // 65 full leaves, as in the cap's own test: 65² · 4,096 pairs in all.
        let blades = (0..65_u32)
            .flat_map(|leaf| (0..64).map(move |k| (BladeIndex::new(leaf << 6 | k), 1.0)));
        let a = Multivector::from_blades(metric, blades).unwrap();
        assert!(a.try_product(Product::Geometric, &a).is_err());
        let scalar = a
            .try_product_kept(Product::Geometric, &a, Grades::only(0))
            .unwrap();
        assert_eq!(scalar.blades().count_ones(), 1);
        assert_eq!(scalar.scalar(), a.scalar_product(&a));
    }
}
