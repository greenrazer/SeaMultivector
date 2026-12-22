# Architecture

How Seagrass works inside. The [readme](readme.md) covers using the library; this document follows a product from the bit patterns that name blades to the cached plan that computes it, then covers batches and their backends. [BENCHMARKS.md](BENCHMARKS.md) has the measurements.

* [Blades are bit patterns](#blades-are-bit-patterns)
* [A multivector is one integer and a short vector](#a-multivector-is-one-integer-and-a-short-vector)
* [The trick: multiply a whole set of blades at once](#the-trick-multiply-a-whole-set-of-blades-at-once)
* [Finding every pair with one AND](#finding-every-pair-with-one-and)
* [Outer products and contractions take one shift](#outer-products-and-contractions-take-one-shift)
* [Plans: the structure once, the numbers every time](#plans-the-structure-once-the-numbers-every-time)
* [One table of masks for every dimension](#one-table-of-masks-for-every-dimension)
* [Unary operations are word-sized](#unary-operations-are-word-sized)
* [Sandwiches and matrices](#sandwiches-and-matrices)
* [Beyond six dimensions: a tree of bitsets](#beyond-six-dimensions-a-tree-of-bitsets)
* [Batches and backends](#batches-and-backends)
* [Decision records](#decision-records)

## Blades are bit patterns

Each basis blade is indexed by a bitmask of its basis vectors, so the blade produced by multiplying two blades is the XOR of their indices.

```text
blade   1     e1    e2    e12   e3    e13   e23   e123
index   0     1     2     3     4     5     6     7
bits    000   001   010   011   100   101   110   111
```

## A multivector is one integer and a short vector

A second bitset with one bit per blade (8 bits in 3D, 64 in 6D) records which blades are present. Coefficients are packed in index order, and a blade's slot is the number of set bits below it, which is one `count_ones` call. Up to 16 coefficients live inline in the value, so no 3D or 4D value touches the heap.

```text
3 + 2e1 - e23                   3D, so the bitset is a u8

bitset         0b0100_0011      blades 0 (1), 1 (e1), and 6 (e23)
coefficients   [3.0, 2.0, -1.0]
```

## The trick: multiply a whole set of blades at once

Multiplying a blade by the basis vector eₖ flips bit k − 1 of its index. Applied to every blade in a bitset, that flip always reorders the bitset's bits the same way: neighbouring groups of 2ᵏ⁻¹ bits trade places. One mask, two shifts, and an OR do it inside a single machine word, however many blades the set holds.

```text
{1, e12, e3} × e2: neighbouring groups of 2 bits trade places

blade      1   e1     e2  e12      e3  e13    e23 e123
before    [x   .]    [.   x]      [x   .]    [.   .]      {1, e12, e3}
after     [.   x]    [x   .]      [.   .]    [x   .]      {e1, e2, e23}
```

```rust
// CONTAINS[k] marks the 3D blades that hold e_k, such as 0b1100_1100 for e2.
const CONTAINS: [u8; 4] = [0, 0b1010_1010, 0b1100_1100, 0b1111_0000];

// Multiply every blade in `set` by e_k. Blades that hold e_k move down and lose it;
// the rest move up and gain it.
fn times_basis_vector(set: u8, k: usize) -> u8 {
    let shift = 1 << (k - 1);
    ((set & !CONTAINS[k]) << shift) | ((set & CONTAINS[k]) >> shift)
}

// {1, e12, e3} × e2 = {e1, e2, e23}, as in the picture above.
assert_eq!(times_basis_vector(0b0001_1001, 2), 0b0100_0110);
```

The bitset records only which blades are present, so signs are tracked separately (below). Multiplying by a blade with several basis vectors applies one swap per vector, so any blade takes at most n swaps (6 in 6D). The real code is `WordSet::times_vector` in [`src/blade/word_set.rs`](src/blade/word_set.rs).

## Finding every pair with one AND

In a product A × B, a stored blade x of A lands on output blade o exactly when its partner x ⊕ o is stored in B. Multiplying B's bitset by o with the swaps above gives every such x at once, and ANDing the result with A's bitset leaves exactly the pairs that land on o.

```text
Rotor × vector in Euclidean 3D: the pairs that land on e1

blade          1   e1  e2  e12 e3  e13 e23 e123
vector B       .   x   x   .   x   .   .   .
B × e1         x   .   .   x   .   x   .   .     groups of 1 bit trade places
rotor A        x   .   .   x   .   x   x   .
AND            x   .   .   x   .   x   .   .     pairs (1, e1), (e12, e2), (e13, e3)
```

Two more masks complete the pair list:

* Null vectors. A pair whose blades share a null basis vector multiplies to zero. The pairs that survive are those whose left blade x uses only vectors in o or non-null vectors, so one more AND with the sub-blades of (o ∪ non-null vectors) removes the rest before any coefficient is read, which matters in PGA. That set of sub-blades is built by doubling: start from {1} and, for each vector, OR in a copy of the set shifted by that vector's index. Basis vectors are ordered positive, then negative, then null, so the non-null vectors are always the first p + q, and testing whether eₖ is null is the single comparison k > p + q.
* Signs. With o fixed, a pair is identified by its left blade x, so every sign fits in one mask laid out like the bitset. The reordering sign of x × (x ⊕ o) works out to the reversion sign of x, flipped once more for every pair of a vector in o and a higher vector in x. Both parts are precomputed masks, so the reordering signs for o are one constant XORed with one constant per basis vector in o. Each basis vector that squares to −1 and is not in o then flips the sign of every left blade that contains it, because both blades of such a pair contain it.

The outer product and the contractions use a cheaper variant, described next, and the regressive product is an outer product between duals.

## Outer products and contractions take one shift

When every vector of x is also in o, subtracting x from o never borrows, so o − x and o ⊕ x are the same number. In the outer product and the contractions, one blade of each pair always sits inside another, so every pair is the same numeric distance apart, and a single shift of B's bitset lines all of them up. No swaps are needed.

* Left contraction. x ⌋ y lands on o when y = x + o and x shares no vectors with o. Shifting B right by o moves every such y onto its partner x, and a mask keeps only blades without o's vectors.
* Right contraction. The same with a left shift, keeping only blades that contain all of o.
* Outer product. x ∧ y lands on o when y = o − x, which reflects positions instead of shifting them. Reversing B's bits first sends y to position MAX − y, where MAX = 2ⁿ − 1 is the pseudoscalar's index, and that turns the reflection into a right shift by MAX − o. A mask then keeps the sub-blades of o.

```text
Left contraction onto o = e2: shift B right by 2, keep blades without e2

blade          1   e1  e2  e12 e3  e13 e23 e123
B              .   .   .   x   .   x   x   x
B >> 2         .   x   .   x   x   x   .   .
without e2     x   x   .   .   x   x   .   .
result         .   x   .   .   x   x   .   .     pairs e1 ⌋ e12, e3 ⌋ e23, e13 ⌋ e123
```

e13 shifts onto e12 and is masked out, because e13 has no e2 to contribute. ANDing the result with A's bitset gives the pair mask, as before.

## Plans: the structure once, the numbers every time

A product runs in two phases.

1. Structure. The output bitset is the union of B's bitset multiplied by each stored blade of A, skipping pairs that share a null vector. Each output blade then gets its pair mask and sign mask as above.
2. Numbers. For each output blade, multiply the coefficients of its pairs, negate where the sign mask says so, and add.

The structure depends only on the operation, the signature, and which blades the two operands hold, not on their coefficients. So the first phase runs once per such combination and is recorded as a plan: the output bitset and, for each output blade, a list of (left slot, right slot, sign). The plan is cached per thread, and later products with the same structures skip straight to the second phase: one loop of multiply-adds over coefficient slots, with no popcounts or masks. A loop that repeats one product finds its plan with a four-word comparison. Each output coefficient is a fixed sum that no other output touches.

The sandwich M x M̃ gets its own plan. It is derived from the two products M x and (M x) M̃, with M̃'s signs folded in as described [below](#sandwiches-and-matrices), and then expanded into terms m_i x_j m_k. Terms (i, j, k) and (k, j, i) are equal because coefficients commute, so they merge, and terms that cancel disappear before the plan is stored. A PGA3D motor applied to a point needs 40 such terms where the two products have 68 pairs.

## One table of masks for every dimension

Every grade, sign, and "contains eₖ" mask is a single `u64` written for 6D. A blade's index means the same thing in every dimension, so the 3D mask is the low 8 bits of the 6D one, and `as u8` produces it. The odd-grade mask is the Thue–Morse sequence (bit i is the parity of i's bit count), and the even-grade mask, `0x9669_6996_6996_9669`, is its complement. The reordering-sign masks are XORs of the "contains eₖ" masks, and the dual and complement signs, which depend on the dimension's pseudoscalar, come from the reordering sign of each blade and its complement. Both are computed at compile time, and tests check every mask against its definition.

## Unary operations are word-sized

* Reversion, grade involution, and Clifford conjugation flip signs under one constant mask.
* The dual is a bit reversal. A blade's complement has index MAX − i, with every bit flipped, and because the bitset holds exactly 2ⁿ bits, `reverse_bits()` sends position i to MAX − i. Coefficients are stored in index order, so reversing them puts each one in its complement's slot, and a sign mask finishes the job. There is no multiplication by the pseudoscalar, which is why the dual also works in degenerate metrics such as PGA, where the pseudoscalar has no inverse.
* `exp()` uses a closed form (cosine and sine, hyperbolic cosine and sine, or 1 + x) when its argument squares to a scalar. Otherwise it halves the argument until the sum of its absolute coefficients is at most ½, which bounds every power of the argument, runs a 14-term Taylor series that is then exact to `f64` precision, and squares the result back. Each squaring about doubles the relative rounding error, so s squarings leave roughly 2ˢ ε: a PGA3D value whose coefficients sum to 91 halves 8 times, which in `f32` is a relative error near 3 × 10⁻⁵, while `f64` stays within 10⁻¹² after a handful of squarings. `log()` on PGA3D motors is closed form.

## Sandwiches and matrices

* The sandwich M x M̃ never builds M̃. In the second product, each blade z of M x pairs with z ⊕ o in M. Multiplying the reversion sign mask by o with the same swap moves the reverse sign of z ⊕ o onto position z, so one XOR folds M̃'s signs into the pair's sign mask.
* A motor's matrix and its inverse come from one expression. Reversing a motor negates its bivector coefficients and keeps its scalar and e1234 coefficients. Each matrix entry is a sum of terms that keep their sign under reversal (constants and products of two bivector coefficients) and terms that flip it (a scalar or e1234 coefficient times a bivector coefficient). Grouping the first kind as A and the second as B gives M = A + B, and because a unit motor's inverse is its reverse, M⁻¹ = A − B.

## Beyond six dimensions: a tree of bitsets

A 6D blade set is one 64-bit word. An 18D algebra has 2¹⁸ = 262,144 blades, so from 7 to 18 dimensions a set is a tree of such words, `BladeTree<N>`. The basis vectors are cut into chunks of six: e1 to e6 are the leaves, e7 to e12 the level above, and e13 to e18 the top. A blade's index splits the same way, six bits per chunk.

```text
18D: the low 6 bits of an index pick a bit in a leaf, the next 6 a bit in a middle word,
the top 6 a bit in the top word

top word      bit z set: some stored blade's e13–e18 part is z
middle words  one per set top bit: the e7–e12 parts stored under it
leaf words    one per set middle bit: the e1–e6 parts, a 6D bitset
```

The tree keeps only its non-empty words, in index order, with each leaf's offset into the coefficients, so a sparse 18D value costs a few words more than its coefficients, and every operation on a 6D word still works on each leaf.

Products split over the chunks. Write a blade as its parts in each chunk, x = x₀ x₁ x₂ with x₀ in the leaf chunk. In the product of x and y, moving y's lower parts past x's higher ones swaps vectors, and each swap is a sign that depends only on the parts' grades, so

```text
(x₀ x₁) (y₀ y₁) = (-1)^(grade(x₁) grade(y₀)) (x₀ y₀) (x₁ y₁)
```

and each chunk part multiplies in its own six-vector algebra, whose signature is the slice of (p, q, r) the chunk covers. The planner walks the levels from the top with the word tricks above: at each level, the output chunk blades of a pair of words and the pairs that land on each come from the same masks and shifts as in 6D. A part of odd grade on the left negates the odd blades of the right operand below it, which is a grade involution passed down the walk, and at the leaves the cached 6D plan of the two leaf words finishes each pair. A first pass collects these leaf-pair tasks, which give the output tree and the number of multiply-adds before any is copied; a second pass copies each task's 6D entries into the flat plan. The walk visits only nodes where both trees hold blades, so an 18D vector times a vector plans in about 20 µs.

* Grade masks become one mask per leaf: a leaf under upper parts of grade G holds blades of grade G + g, so the leaf mask for a set of grades is the 6D mask of that set shifted down by G.
* The dual reverses the tree, leaf order and the bits in each leaf, and the complement signs per leaf come from the chunk grades in the same way.
* The scalar product needs only each blade's square. With three chunks the reordering sign of x x is κ(x, x) = |x₀|(|x₁| + |x₂|) + |x₁||x₂| swaps, where |xᵢ| is the grade of chunk part i, times each chunk's own square sign (its reversion sign and its negative vectors). A null vector in an upper part makes every blade of the leaf square to zero, so the leaf is skipped.
* A plan lists every multiply-add, so the planner refuses plans of more than 2²⁴ entries (`PlanError::TooLarge`). An 18D trivector times a trivector has 665,856 per element; a dense value of 65 full leaves times itself has 17 million.
* Products that keep only some grades (`product_kept`) prune the walk: an output chunk blade of grade G passes the kept grades, shifted down by G, to the levels below, a node with none left is skipped, and each leaf plan keeps only its leaf blades of the remaining grades. An 18D bivector times a bivector keeping grade 2 has 4,896 entries and 153 outputs instead of 23,409 and 3,214.
* With one operand fixed for a whole batch, a product is a linear map of the other: summing the plan with the fixed value gives a matrix, one nonzero per plan entry for a product and the summed terms for a sandwich. An 18D rotor applied to vectors keeping grade 1 is an 18 × 18 matrix where its plan has 7,974 terms.

## Batches and backends

A `Batch` holds many values that store the same blades, kept as one array per blade ("structure of arrays"): the coefficient of blade slot k of element i sits at index `k * len + i`. An elementwise product looks up its plan once for the whole batch and runs it over the arrays, so there is no per-element plan lookup. Values that store fewer blades are padded with zeros.

* `CpuBackend` runs the plan in blocks of 256 elements, small enough that a block of every array stays in the CPU cache. With the `rayon` feature and `CpuBackend::parallel()`, the elements are split into a few chunks per core, each a whole number of blocks. Every element sums its pairs in plan order, as the single-value product does, so the results agree with single-value products bit for bit.
* `SimdBackend` runs the same plans with explicit SIMD instructions for `f32` and `f64`, on the widest instruction set that fearless_simd finds at run time. It takes elements a group of SIMD vectors at a time (8 vectors for products, 4 for sandwiches), keeps each output coefficient's sums for the group in registers, and sums each output's negative pairs before its positive ones so that no pair branches on its sign. Fused multiply-adds and that summation order change the last bits, so results agree with `CpuBackend` to within rounding. Other coefficient types run the `CpuBackend` loops.
* `GpuBackend` keeps batches in device memory and queues products into one command encoder. Only `download` and `finish` submit and wait, so a chain of products never leaves the GPU. Batches smaller than `GpuOptions::min_batch` (20,000 elements by default) stay on the CPU, where launching a dispatch would cost more than the work. A plan runs on one of three kernels.
  * Up to `GpuOptions::max_specialized_entries` (4,096) multiply-adds, by default (`ShaderMode::Specialized`), a plan becomes its own WGSL shader with every multiply-add written out, one thread per element, compiled the first time a pair of structures is seen and then cached.
  * The staged interpreter runs any plan from a buffer. A workgroup takes 32 elements, copies the input planes its outputs read into workgroup memory once, and its 8 rows of 32 threads sum their outputs from there. When a plan's inputs do not fit the workgroup memory, its outputs are cut into groups that do, one group per workgroup; an output whose inputs alone do not fit is cut into pieces that write partial sums, which a second pass adds. `ShaderMode::Interpreted` runs every plan this way and never compiles a shader per plan.
  * Above the cap, 7D to 18D plans run on the tree kernel. It compiles a signature's distinct 6D leaf plans, a few dozen for low-grade 18D products, instead of the plan, and reads each output leaf's leaf-pair tasks, one word each, with the inputs staged as above. When a product needs a leaf plan the shader lacks, the shader is rebuilt with every leaf plan seen so far, so later products of other shapes often need no new shader. Sandwiches above the cap run as two tree products, with the reverse folded into the second.

  Products by value run the matrix: a shader of its own for small matrices, reading the coefficients from a buffer, or the staged interpreter. A batch whose planes would pass the adapter's largest storage binding is kept in ranges of elements, a buffer each, and every product runs one dispatch per range.

## Decision records

The code carries no `//` comments (see `CODE_STANDARDS.md`, section 2). The reasons behind choices that a reader could not recover from the code, and that a well-meant change would break, are kept here, by the part of the crate they concern.

### Plans and caches

* Plan caches hold `Rc` plans rather than handing out borrows. Sandwiches, tree tasks and queued GPU work keep the plans they were built from after the cache's `RefCell` borrow ends, and after a full cache is cleared (`plan::cache::PlanCache`). The GPU backend's kernel and plan-buffer caches are `Rc` for the same reason: work queued on a kernel outlives the borrow of the cache.
* The panicking plan lookup (`plan::lookup::with_product_plan`) does not pass its plan through a `Result`. A product of small values takes a few dozen nanoseconds, and moving the value through a `Result` costs a measurable share of that; the error goes to a `#[cold]` function that panics.
* A single-value product creates its result first and the plan writes into it (`Multivector::zeros`, then `run_into`), rather than returning coefficients to wrap in a value. Returned coefficients are written one at a time to a temporary and copied out at once with wide loads, which the CPU cannot serve from stores still in flight, so it stalls. That stall was about a quarter of a PGA3D motor × motor (52 ns with it, 37 ns without).
* Sorts that order plan input are stable on purpose. `Multivector::from_blades` sums a repeated blade's values in the order they were given. The tree planner sorts tasks by output leaf alone, so each leaf's tasks stay in visiting order: ascending left blades, and the inner product's left contractions before its right ones.
* "One blade inside the other" does not split over chunks, so a tree's inner product is the left contraction's pairs followed by the right contraction's, with the scalar pairs counted once, by the left contraction. The flat plan does the same, so both sum in one order.
* A tree sandwich plan is cached under the sandwich's own two operands, which determine the middle and output sets, so the key needs nothing more.
* A merged sandwich term has coefficient −2, −1, 1 or 2: each ordered triple (i, j, k) lands on exactly one output blade, so merging (i, j, k) with (k, j, i) sums at most two. The plan stores it as an `i8`, and the SIMD kernel doubles a product instead of multiplying by 2, which is exact and adds no rounding.

### Exactness against the reference

The hand-written reference products in `multivector::reference` are compared bit for bit where the plan sums in the same order, and with a tolerance where it cannot:

* the inner product's plan sums left and right contraction pairs in one running sum, the reference sums them apart (1e-14);
* the flattened sandwich multiplies m x m in a different order and drops blades whose terms cancel symbolically (1e-13);
* the merged sandwich plan drops output blades whose terms cancel, the split one keeps them, so they are compared as values (1e-13).

### CPU and SIMD

* The CPU loops (`scale_start`, `multiply_add` and their siblings in `batch.rs`) take each array as a separate reference parameter. That tells the compiler the arrays do not overlap, which is what lets it vectorize them; folding them into one slice of planes loses that.
* Every SIMD function that takes a `Simd` token is `#[inline(always)]`, so it is compiled into the `dispatch!` call with that instruction set's target features enabled.
* `SimdBackend` runs products by value through the portable `Batch` matrix loops: a product by value is a matrix times a batch, with one coefficient per row entry rather than a plane, and the compiler vectorizes those loops.

### GPU

* Subgroups are used only when the adapter's subgroup size is fixed at 32 (`subgroup_min_size` = `subgroup_max_size` = the tile width). A row of 32 lanes then maps onto one subgroup: each lane loads one task and `subgroupShuffle` hands them out in turn. A leaf's task bounds are the same for every lane of a row, so every lane takes part in each shuffle. Adapters whose subgroup size varies or differs read tasks one at a time.
* The tree kernel's source has no `enable subgroups;` line because naga rejects it; the device feature turns the builtins on.
* Bindings are declared read-only wherever the kernel only reads: the specialized and matrix shaders write only their output, the staged and tree kernels write the output and the partial sums, and the reduction pass reads the partial sums and its plan. The matrix kernels read only the operand, so `run_chunked` binds the batch to both input slots.
* Workgroup memory is zero-initialized only on browser WebGPU, which requires it. Every staged kernel writes its workgroup memory before reading it, so native backends skip the zeroing.
* Sandwiches above the specialization cap run as two tree products rather than merged terms: merged terms grow as the square of the versor's blades, while the tree kernel runs each product at its own speed.

### Metrics

* `Dynamic<B>` implements `Clone`, `Copy`, `PartialEq` and the rest by hand. A derive would require the same of the blade-set type `B`, which is only a marker here, and `BladeTree` is not `Copy`.

### Tolerances in tests and examples

* `f32` exponentials in tests use a tolerance from the squaring count above: the value whose coefficients sum to 91 is checked to 1e-2 on coefficients as large as 66.
* `examples/relativity.rs` allows `1e-5 + 2e-6 γ²`: `f32` keeps about 7 digits, and a boost subtracts numbers of size γ to leave 1/γ.
* `examples/kaleidoscope.rs` allows a point's weight to drift by `1e-4` times its squared scale: reflections keep the weight, but single precision loses some of it where the weight is small next to the coordinates, at the edge of the hyperbolic disk.

### Measurements in examples

* The GPU benchmark makes the first, compiling call before its 250 ms warm-up: while kernels compile the GPU idles and drops its clocks, so a warm-up that started first would be spent on the compile.
* Timed loops in the examples run once untimed, since the first run builds the plan and, on a GPU, compiles the shader.
* The hand-written baselines re-slice their inputs to one known length before the loop, which lets the compiler drop bounds checks and vectorize.
* The 18D trivector × trivector row stops at 8,192 elements: 665,856 multiply-adds and 21,778 outputs per element fill about 713 MB at that size.
