# Rust Code Standards

Rules for writing, reviewing and maintaining Rust code in this project. They are written so that
a new contributor or an AI coding agent can follow them without further context. Rules are
imperative. *Must* rules are enforced by tooling or review; *prefer* rules are the default unless a
recorded reason (a lint's `reason = "..."` or a decision record in `ARCHITECTURE.md`) justifies
deviating.

The project follows the [Google Rust style guide](https://google.github.io/styleguide/rustguide.html)
wherever it applies; its section names are quoted below so a rule can be traced back to it. Its
codebase-specific rules (Chromium, Fuchsia, Android) do not apply. Where both are silent, follow,
in order: the [Rust Style Guide](https://doc.rust-lang.org/nightly/style-guide/) as rustfmt
applies it, the [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/), and the
conventions of the standard library.

seagrass-math is library code, so the guide's API design rules are binding for `src/`. `tests/`,
`benches/` and `examples/` are application code: the same rules apply, but simplicity wins over
reusability there.

Contents: 1 Scope · 2 Formatting, tooling and comments · 3 Layout · 4 Imports · 5 Naming ·
6 API design · 7 Errors and panics · 8 Documentation · 9 Testing · 10 Dependencies ·
11 Performance · 12 Checklist

---

## 1. Purpose and scope

- Applies to every Rust file in the project: library code, unit tests, integration tests,
  doctests, examples, benchmarks and build scripts.
- When adding to an existing module, mirror the structure of the nearest sibling that does the
  same kind of thing. If that sibling violates these standards, do not copy the violation; fix it
  as a separate change or leave it untouched.
- Prefer the simplest construct that is correct; optimise only with a measurement (§11).

## 2. Formatting, tooling and comments

### Formatting

- Format with `cargo +nightly fmt`, which reads `rustfmt.toml`: the guide's
  `max_width = 100`, `hex_literal_case = "Lower"`, `format_macro_matchers = true` and
  `imports_granularity = "Module"`, plus `group_imports = "StdExternalCrate"` for the import
  groups below. The last four are nightly-only; stable `cargo fmt --check` accepts the result and
  prints a warning per skipped option.
- Indent with 4 spaces, never tabs. Source files use LF line endings, end with exactly one
  newline, and have no trailing whitespace or runs of blank lines.
- Imports come in three groups separated by one blank line: `std`/`core`/`alloc`, external
  crates, then `crate::`/`super::`/`self::`. rustfmt sorts and merges within them.
- Let rustfmt lay out signatures, bound lists and calls. `#[rustfmt::skip]` only for manual
  alignment (a matrix literal) or generated code, never for personal taste ("Opting out of
  automatic formatting").
- Generated files say so in their `//!` header and name the script that writes them; edit the
  script, not the file.
- Keep formatting-only changes separate from behavioural changes, so each can be reviewed on its
  own.

### Lints

- `cargo clippy --all-targets --all-features -- -D warnings` must pass.
- Lints are configured once, in `Cargo.toml` under `[lints.rust]` and `[lints.clippy]`, with
  their settings in `clippy.toml`; no scattered crate attributes. Beyond Clippy's defaults the
  table enables the lints that check guide rules: `wildcard_imports`, `enum_glob_use`,
  `absolute_paths`, `ref_option`, `missing_panics_doc`, `missing_errors_doc`,
  `must_use_candidate`, `return_self_not_must_use`, `unwrap_used`, `missing_assert_message`,
  `needless_for_each`, `string_add` and `format_push_string`. Rust lints: `missing_docs`,
  `rust_2018_idioms`, `unreachable_pub`, and `unsafe_code = "forbid"`.
- Never silence a whole crate with `#![allow(...)]`. Remove the dead code or the unused import.
- Silence a lint on the smallest item, with `#[expect(lint, reason = "...")]` so the attribute
  goes stale loudly when the code changes:
  ```rust
  #[expect(
      clippy::missing_panics_doc,
      reason = "a motor stores only even blades, all of which the batch stores"
  )]
  ```
  Where `expect` would go unfulfilled in some builds (a test helper only some test binaries use),
  use `#[allow(lint, reason = "...")]`.

### Comments

- Rust code has no `//` or `/* */` comments, and the TOML files no `#` comments. Doc comments
  (`///`, `//!`) are not comments in this sense: they are documentation (§8).
- Say it in the code instead: a name, a type, an enum in place of a `bool` argument, a named
  constant, an assertion message (§7), or a `reason = "..."` on a lint attribute. A decision that
  no code can express, and that a well-meant change would break, goes in the decision records
  of `ARCHITECTURE.md`. Hacks are fixed or filed as issues, not explained.
- `tests/comments.rs` enforces this as a ratchet: a file may hold no more comments than
  `tests/fixtures/comment_baseline.txt` grandfathers, and the baseline must be lowered as soon
  as a comment is deleted. Never raise it. The `/delete-comment` skill in `.claude/skills/`
  works through the grandfathered ones.

### Toolchain

- Use the newest stable edition. Migrate editions as a dedicated change with
  `cargo fix --edition`.
- Declare `rust-version` (MSRV) in `Cargo.toml` and test both stable and the MSRV. Raising the
  MSRV is a minor-version change and is noted in the changelog.
- "Don't use unstable features." Nightly is used only to run rustfmt.

## 3. Project and module layout

- Standard Cargo layout: `src/lib.rs`, `tests/` for integration tests, `benches/` for
  benchmarks, `examples/` for runnable examples.
- "Don't implement APIs in non-leaf modules": a module with child modules contains only `mod`
  declarations and re-exports (a few lines of glue that ties the children together is the
  limit). Put the code in leaf modules.
- "Name source files and leaf modules after the primary user-defined item": `BladeIndex` lives in
  `blade/blade_index.rs`, `ProductPlan` in `plan/product_plan.rs`. When the item shares its
  parent's name, the leaf does too (`metric/metric.rs` holds the `Metric` trait);
  `clippy.toml` sets `allow-private-module-inception` for that. A leaf with no single primary
  item is named after what it does (`tables.rs`, `lookup.rs`).
- Directory modules use `name.rs` next to `name/`. Use `mod.rs` only for a directory that is a
  pure grouping of submodules. Never create both `name.rs` and `name/mod.rs`.
- Every source file is reachable through exactly one `mod` declaration. No orphan files.
- When a type has a large operation surface, split it: one operation per file, each file
  holding that operation's inherent methods, trait impls, operator impls and unit tests, grouped
  into directories by category (`products/`, `unary/`). Each file imports what it uses.
- Order inside a file: `//!` doc, imports, `mod` declarations, re-exports, type aliases and
  constants, the type definition, constructors and core inherent impl, trait impls,
  `#[cfg(test)] mod tests`.
- Modules are private; the crate root re-exports the public API, so internal files can move
  without breaking users. There is no prelude ("defining preludes should be avoided").
- Fields and items that sibling modules need are `pub(super)` (or `pub(crate)` when other parts
  of the crate need them), never `pub` for convenience.
- Error types live in `error.rs`.

## 4. Imports

- "Don't use glob imports." Allowed exceptions: `use super::*;` in an inline `mod tests`, and
  preludes of third-party crates built for them (`proptest::prelude::*`,
  `rayon::prelude::*`).
- "A `use` statement should import items from one module": no `::` inside the braces
  (`use foo::bar::{Bar, Baz};`, not `use foo::{Foo, bar::Bar};`). `{self, Name}` is fine.
- "Qualify calls to top-level functions with a module name": import the module and call
  `module::function()`, as in `use std::mem;` then `mem::swap(&mut a, &mut b)`, or
  `coefficient::constant(2.0)`, `plan::with_product_plan(..)`, `common::assert_close(..)`.
  Macros, methods, associated functions and constants are not affected.
- "Type names should be imported and used unqualified": `use std::collections::BTreeSet;` then
  `BTreeSet::new()`. Exceptions in this crate:
  - names that are ambiguous unqualified: `fmt::Result`, `slice::Iter`, the three `sealed::Sealed`
    traits, and the competitor crates' `Motor`/`Vec3` types in benches and examples
    (`ppga3d::Motor`, `glam::Vec3`);
  - wgpu, a large family of generically named types (`wgpu::Buffer`, `wgpu::Device`);
  - generated code and macro bodies.
- "Prefer locally-scoped trait imports": a trait whose methods one or two functions call is
  imported inside those functions. Traits named in `impl` headers or bounds, or used throughout
  the file (`std::fmt::Write` in the shader generators), are imported at the top.
- Imports used only by tests go in the `tests` module, not at the top of the file.

## 5. Naming

- Casing follows the API Guidelines (C-CASE): `UpperCamelCase` for types, traits and enum
  variants (acronyms are words: `HttpClient`, `Vec3d`); `snake_case` for functions, methods,
  modules, variables and files; `SCREAMING_SNAKE_CASE` for constants and statics.
- "Avoid abbreviations": no abbreviations an outsider would not know, and no deleting letters
  within a word. Domain terms from the geometric-algebra literature (`Pga`, `Cga`, `Qcga`, `Sta`)
  and Rust's own (`Dyn`) are fine, as are `lhs`, `rhs`, `len`, `idx` and `tmp` for locals in
  short functions.
- Do not prefix type names with the crate or project name; modules provide namespacing.
- Spell identifiers correctly. Check new public names before they ship: renaming a public item
  later is a breaking change.
- "Naming lifetimes": descriptive names, especially on types (`Iter<'multivector, ..>`,
  `TreeBlades<'tree>`). A single letter is fine on a function that only relates an input to its
  output (`fn block_of<'a>(planes: &'a [T]) -> &'a [T]`), up to two of them.
- Generic parameters: short names tied to their main bound (`M: Metric`, `K: Kind`,
  `B: BladeSet`); `T` for an unconstrained or coefficient type.
- "Naming initialization functions": constructors are `new()`, or `new_with_foo()` when there
  are several; a constructor that returns a `Result` is `try_new()` (`Dynamic::try_new`,
  `GpuBackend::try_new_with_options`). Value-to-value conversions are `from_foo()` paired with a
  `From` impl. Named constructors for well-known values (`zero`, `identity`, `basis`) are fine.
- Verb forms distinguish in-place from returning operations:

  | Kind | Form | Example |
  |---|---|---|
  | mutate in place | imperative verb, `&mut self`, returns `()` | `normalize()`, `negate()`, `sort()` |
  | return a transformed copy | past participle, `&self` | `normalized()`, `negated()`, `sorted()` |
  | predicate | `is_`, `has_`, `contains_` | `is_empty()`, `has_key()` |
  | getter | field name, no `get_` | `len()`, `metric()` |
  | mutable getter | `_mut` suffix | `coefficients_mut()`, `iter_mut()` |
  | setter | `set_foo(value)`; `replace_foo` returns the old value; `take_foo` clears it | `set_min_batch(n)` |
  | closure accessor | `with_foo(|foo| ..)`, `with_mut_foo` | `with_caches(..)` |
  | iteration | `iter()`, `iter_mut()`, `into_iter()`, `<subset>_iter()` | `grade_iter(k)` |
  | conversion (C-CONV) | `as_` free borrow, `to_` costly borrow, `into_` consuming | `as_multivector()`, `to_string()`, `into_inner()` |

- A trait of in-place variants takes the base trait's name plus `Mut`
  (`Normalize` / `NormalizeMut`). An extension trait on a foreign type ends in `Ext`.
- Error types are named `<Operation>Error` (`ParseError`); variants name the cause
  (`MissingSeparator`, `IndexOutOfRange`), not the operation.
- Test functions describe the behaviour: `parses_negative_numbers`,
  `rejects_mismatched_lengths`. No `test_` prefix, no `works` / `_works` names.

## 6. API design

### Inputs and outputs

- Non-consuming methods take `&self`; mutating methods take `&mut self`; take `self` only when
  ownership moves into the result.
- "Accept flexible references for immutable data": `&T` not `&Box<T>`, `&[T]` not `&Vec<T>`,
  `&str` not `&String`, `Option<&T>` not `&Option<T>`. `T` by value for `Copy` types.
- Return owned values from computations; return `&T` or `Option<&T>` for lookups into internal
  storage, and `&[T]` rather than `&Vec<T>`. Prefer returning an iterator to a `Vec` when callers
  may not need one; take `impl IntoIterator` when the function only iterates.
- `impl Into<T>` parameters only where call-site ergonomics clearly matter.
- "Prefer enum over bool in APIs" when a `bool`'s purpose is not obvious at the call. This holds
  inside the crate too: a call such as `product_with(op, kept, b, true)` takes a two-variant
  enum, not a `bool` and a comment naming it.
- "Prefer named fields over tuples": return a struct (`MultivectorParts`,
  `TransformationMatrices`), not a tuple, unless the tuple is destructured on the spot in a very
  local context.
- Prefer generics (`T: Trait`, `impl Trait`) to `dyn Trait` in parameters.

### Attributes

- "#[must_use] on functions": every public function or method whose result is the point of the
  call, which includes every pure one (accessors, constructors, products, conversions), and every
  trait method of that kind in the trait declaration. Not needed when the return type is already
  `#[must_use]` (`Result`, iterators); Clippy's `double_must_use` flags the duplicate.
- "#[must_use] on types": error types and lazy computations such as the crate's iterators
  (`#[must_use = "iterators are lazy and do nothing unless consumed"]`).
- `#[non_exhaustive]` on public enums (the error enums, `Product`, `ShaderMode`) and on public
  structs with public fields, except: enums that will never change (`MotorCreationOrder`, a
  two-state choice), structs describing a fixed ontology (`TransformationMatrices`), and option
  structs meant for `..Default::default()` (`GpuOptions`). Within the crate, matches list every
  variant; outside it, the ignored ones go in the wildcard arm (`Variant::A | _ => {}`).
- "Use const functions responsibly": a public `const fn` only when it will stay `const`.

### Traits, derives and conversions

- Derive whenever a derive can express the impl, in this order when present:
  `Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default`. Every public type derives
  or implements `Debug`. Derive `Copy` for small plain data, `Eq` when the type contains no
  floats, `Default` when the type has `new()` or another natural default.
- Write an impl by hand only when a derive would be wrong (a derive would bound a phantom
  parameter; `Clone` copies coefficients with one `memcpy`), and record why in `ARCHITECTURE.md`'s
  decision records.
- "Implement known standard library traits instead of custom methods": `FromStr`, not
  `fn from_str`. Having both for discoverability is fine.
- Implement `From<X> for Y`, never `Into<Y> for X`. Provide `From<&X>` beside `From<X>` when the
  borrowed form avoids a clone. "Pair important From impls with explicit constructor methods":
  `Motor::from_homogeneous_matrix` beside `From<Matrix4>`.
- Fallible conversions use `TryFrom` or `FromStr` with the crate's error type.
- Define a trait only for generic code, for `impl Trait`/`dyn Trait`, or as an extension trait;
  "don't use traits merely to organize code".
- Name a recurring bound set once with an alias trait and a blanket impl. Short bounds go inline;
  longer ones, higher-ranked ones or ones on associated types go in a `where` clause.
- Model operations as small single-purpose traits with one method and an associated `Output`
  type, composed into an umbrella trait when needed.
- `len()` comes with `is_empty()`.

### Operator overloading

- "Use operator overloads for their original mathematical/logical purpose, not just to make the
  code more concise." In this crate the products use the symbols geometric-algebra libraries
  give them: `*` geometric, `^` outer, `&` regressive, `|` inner, `<<` and `>>` the
  contractions, `!` the dual, `+`, `-`, and arithmetic with a scalar. Applying a versor is a
  method (`Typed::apply`), not an operator.
- Every operator impl forwards to a named method or operation trait method, which is the single
  source of truth; operator impls contain no logic.
- For a binary operator between `A` and `B`, implement all four combinations: `A op B`,
  `&A op B`, `A op &B`, `&A op &B`. Exactly one is the primitive, normally `&A op &B`, or
  `op_assign(&mut self, rhs: &B)` when updating in place avoids an allocation. Implement the
  matching `*Assign` trait whenever the operation can update in place.
- Write `type Output` explicitly. Never implement a trait method whose body is
  `unimplemented!()`, `todo!()` or `panic!()` for a particular type pair.

### In-place and returning variants

- Offer both forms when the operation is cheap to perform in place. Implement the returning form
  as clone-then-mutate unless a faster direct path exists.
- Keep in-place variants in the sibling `…Mut` trait so immutable types can omit them.

### Visibility and ownership

- Default to private. `pub(super)` for siblings, `pub(crate)` for the rest of the crate, `pub`
  only for the supported API.
- Struct fields are private unless the type is a plain data record with no invariants. Inner
  fields of newtypes are private.
- Do not implement `Deref` / `DerefMut` on a newtype to emulate inheritance (C-DEREF).
- "Avoid Rc and Arc": prefer unique ownership and borrows. Where shared ownership is genuinely
  simpler (a cache that hands out plans its users may outlive), say so in the field's `///` doc
  or a decision record.
- "Prefer borrows over deep copies": no `.clone()` to satisfy the borrow checker where a borrow
  works.

## 7. Error handling and panics

- "Choose the error reporting mechanism that fits your API contract": `Option` for simple
  failures with an obvious cause, `Result` for recoverable failures where the caller needs
  context, `panic!` for bugs and violated invariants.
- Fallible operations return `Result<T, E>` with a crate-defined error, one `enum` per operation
  family; wrap an inner cause as a variant. Error enums derive
  `Debug, Clone, Copy, PartialEq, Eq` (`Copy` whenever the fields allow), are `#[must_use]` and
  `#[non_exhaustive]`, and implement `Display` and `std::error::Error`.
- Propagate with `?`; implement `From<Inner> for Outer` so `?` converts.
- "Prefer expect over unwrap": no `unwrap()` outside tests. `expect("…")` only where an
  invariant the type system cannot express guarantees success, and the message states that
  invariant. Tests may `unwrap()` (`clippy.toml` allows it).
- "Prefer pattern matching over check-then-unwrap": `if let Some(v) = x`, not
  `if x.is_some() { x.unwrap() }`.
- Library code must not panic on valid input. Every remaining panic condition is listed in a
  `# Panics` doc section, and its message names the violated precondition.
- "Use context strings to clarify assertions": every `assert!`, `assert_eq!` and `debug_assert*`
  in library code and examples has a message saying why it holds or what the caller did wrong,
  not a restatement of the condition. Use `debug_assert!` for expensive checks in hot paths.
- `todo!()` and `unimplemented!()` never reach a release or `main`.
- No `panic::catch_unwind`, and no code that runs before `main`.
- `unsafe_code` is forbidden. If that ever changes: the safe form must be impossible or measured
  materially slower (§11), every `unsafe` block is as small as possible and sits in a function
  whose doc states why it is sound, and Miri runs on the crate.

## 8. Documentation

- Every public item has a `///` comment ("Add documentation comments to public APIs"): one
  summary sentence, then details. Add `# Examples` (as doctests) to every public type and
  principal function, and `# Errors`, `# Panics` and `# Safety` sections where they apply.
- "Comments should say something that the code does not already say." Do not write
  `/// Returns x` for `fn x()`, and do not explain the language.
- "Use capitalization and punctuation." Use Markdown. `///` before items, `//!` at the top of a
  file for its module. There are no `//` implementation comments (§2): a TODO is an issue, and a
  note about how an item works belongs in its `///` doc.
- Doc examples import exactly what they use from the crate root.
- Document what is not obvious from the signature: invariants, units, orientation and ordering
  conventions, numeric tolerances, complexity.
- Docs explain *why*. Do not leave timing logs in source; benchmark numbers belong in
  `BENCHMARKS.md`.
- The crate root has `//!` docs with the purpose, a minimal complete example, a map of the main
  types and the operator table (the readme, included as crate docs, so its examples compile).
- Maintain `CHANGELOG.md` (Keep a Changelog format). Record every user-visible change under its
  `Unreleased` section as part of the change that introduces it.

## 9. Testing

- Unit tests live in the file they test, in `#[cfg(test)] mod tests { use super::*; … }` at the
  end of the file. Each operation file tests its own operation. Integration tests of the public
  API go in `tests/`; documented examples are doctests.
- One behaviour per test, named for the behaviour. Several assertions are fine when they exercise
  the same behaviour on several inputs; prefer a table of `(input, expected)` pairs over
  copy-pasted blocks, and give the assertion in the loop a message naming the case.
- Shared integration-test helpers live in `tests/common/mod.rs` and are called through the module:
  `common::assert_close(..)`.
- Build fixtures with public constructors, or with `FromStr` when a parser exists and is itself
  tested. Keep fixture strings short and readable.
- Never compare computed floating-point results with `assert_eq!`. Use the shared
  approximate-equality helper with an explicit, tight tolerance (guideline: `1e-6` for `f32`,
  `1e-12` for `f64`); a looser one says why in the assertion message, the doc of the test or of
  a named constant, or a decision record.
- Test panics with `#[should_panic(expected = "...")]`. Test errors by asserting the exact
  variant: `assert_eq!(parse("x").unwrap_err(), ParseError::InvalidDigit)`.
- Tests are warning-free: no unused imports, no `println!` or `dbg!`, no timing code, no
  `#[ignore]` without a reason string.
- Every bug fix adds a regression test. Every public function has at least one unit test or
  doctest. Consider property-based tests for algebraic laws (identities, inverses, round trips).

## 10. Dependencies

- Keep dependencies minimal and justify each new one in writing when it is introduced. Prefer
  the standard library: `std::sync::LazyLock` / `OnceLock` instead of `lazy_static` or
  `once_cell`.
- Specify versions as `"1.4.0"` (caret semantics with explicit minor and patch). No wildcards.
  Disable default features you do not use (`default-features = false`).
- Keep `Cargo.lock` in the project. Update dependencies (`cargo update`) as a separate change
  from code changes.
- Put heavy optional integrations behind a Cargo feature named after the crate. Targets that need
  a feature declare it with `required-features`.
- Test-only and benchmark-only crates go in `[dev-dependencies]`.
- `Cargo.toml` carries `description`, `license`, `readme`, `keywords`, `categories`, `edition`
  and `rust-version`.
- Version the crate with semver. Before 1.0, breaking changes bump the minor version.

## 11. Performance-sensitive code

- Measure first. Benchmarks live in `benches/` (criterion); report results in `BENCHMARKS.md`,
  never in source comments.
- In hot loops: no allocation (preallocate with `with_capacity`, reuse buffers), no `clone()` of
  `Copy` values, no intermediate `collect()`, slices instead of `Vec` parameters, constants
  converted once outside the loop.
- Prefer a `for` loop to `Iterator::for_each` ("Avoid Iterator::for_each unless you're
  convinced you have a good reason"); rayon's parallel iterators, which have no `for`, are the
  usual good reason. Bind a combinator chain to a named variable rather than building it in a
  `for` header. A style change in a hot loop is measured before and after.
- Keep small plain-data types `Copy` and operate on them by value.
- Bit-level tricks are welcome when the invariants are documented, with a worked example, in the
  item's doc or in `ARCHITECTURE.md`.
- Add `#[inline]` only to small, non-generic public functions where a benchmark showed
  cross-crate inlining matters. Generic functions are already inlined across crates.
- Document numerical algorithms with their accuracy bounds and the input range over which they
  were validated.

## 12. Checklist for AI agents and reviewers

Before writing code:
- Read this file and the nearest sibling file that does the same kind of thing; copy its
  structure.
- Decide where the code lives (§3): a leaf named after its primary item, declared with `mod` in
  a parent that holds nothing else, tests at the bottom of the same file.

While writing:
- Public item: doc comment with example, at least one test, correct verb form (§5),
  `#[must_use]` when its result is the point (§6).
- Imports: explicit, one module per `use`, functions called through their module, types
  unqualified (§4).
- Fallible path: `Result` with an error variant; no `unwrap()` outside tests; `expect` states
  its invariant.
- Operator: four ownership combinations delegating to one primitive, matching `*Assign`, a
  mathematical meaning.
- Every `assert!` has a message; every public panic has a `# Panics` section.
- No `//` or `/* */` comments (§2); a decision the code cannot show goes in `ARCHITECTURE.md`.

Before handing code over for review:
- `cargo +nightly fmt`
- `cargo clippy --all-targets --all-features -- -D warnings`
- `cargo test --all-targets --all-features` (which includes the comment ratchet,
  `tests/comments.rs`), and `cargo test --doc --all-features`
- `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`

Reviewers additionally check: naming and spelling of new public items, growth of the public API
surface, documented panics, `#[must_use]` and `#[non_exhaustive]`, justification for new
dependencies, and the changelog entry.
