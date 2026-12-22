//! The comment ban, as a ratchet. Rust files under `src/`, `tests/`, `benches/` and `examples/`
//! may hold no `//` or `/* */` comments, and the TOML files at the root no `#` comments, beyond
//! the counts grandfathered in `tests/fixtures/comment_baseline.txt`.
//!
//! Doc comments (`///`, `//!`, `/** */`, `/*! */`) are documentation, not comments: the
//! `missing_docs` lint requires them and they hold the doctests.
//!
//! The baseline only goes down. A file over its count fails, and so does a file under it, so
//! that the baseline is lowered as soon as a comment is deleted. `/delete-comment` (in
//! `.claude/skills/`) works through the grandfathered ones.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const BASELINE: &str = "tests/fixtures/comment_baseline.txt";
const RUST_ROOTS: [&str; 4] = ["src", "tests", "benches", "examples"];
const TOML_FILES: [&str; 3] = ["Cargo.toml", "clippy.toml", "rustfmt.toml"];

/// The number of non-doc comments in Rust source: one per `//` line and one per `/* */` block.
fn rust_comments(source: &str) -> usize {
    let bytes = source.as_bytes();
    let mut count = 0;
    let mut i = 0;
    while i < bytes.len() {
        let rest = &source[i..];
        if rest.starts_with("//") {
            let end = rest.find('\n').map_or(bytes.len(), |n| i + n);
            let doc = (rest.starts_with("///") && !rest.starts_with("////")) || rest.starts_with("//!");
            count += usize::from(!doc);
            i = end;
        } else if rest.starts_with("/*") {
            let (mut depth, mut j) = (1, i + 2);
            while j < bytes.len() && depth > 0 {
                if source[j..].starts_with("/*") {
                    depth += 1;
                    j += 2;
                } else if source[j..].starts_with("*/") {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            let text = &source[i..j];
            let doc = (text.starts_with("/**") && !text.starts_with("/***") && text != "/**/")
                || text.starts_with("/*!");
            count += usize::from(!doc);
            i = j;
        } else if let Some(end) = raw_string_end(source, i) {
            i = end;
        } else if bytes[i] == b'"' {
            i = quoted_end(bytes, i + 1, b'"');
        } else if bytes[i] == b'\'' {
            i = char_literal_end(bytes, i);
        } else {
            i += source[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    count
}

/// Where a raw string (`r"…"`, `r#"…"#`, `br"…"`, `cr"…"`) starting at `i` ends, if one does.
fn raw_string_end(source: &str, i: usize) -> Option<usize> {
    let bytes = source.as_bytes();
    let preceded = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
    if preceded {
        return None;
    }
    let mut k = i;
    if matches!(bytes[k], b'b' | b'c') && bytes.get(k + 1) == Some(&b'r') {
        k += 1;
    }
    if bytes[k] != b'r' {
        return None;
    }
    let hashes = bytes[k + 1..].iter().take_while(|&&b| b == b'#').count();
    let quote = k + 1 + hashes;
    if bytes.get(quote) != Some(&b'"') {
        return None;
    }
    let close = format!("\"{}", "#".repeat(hashes));
    let end = source[quote + 1..]
        .find(&close)
        .expect("every raw string is closed");
    Some(quote + 1 + end + close.len())
}

/// The index after the closing `quote` of a literal whose body starts at `i`.
fn quoted_end(bytes: &[u8], mut i: usize, quote: u8) -> usize {
    while i < bytes.len() && bytes[i] != quote {
        i += if bytes[i] == b'\\' { 2 } else { 1 };
    }
    i + 1
}

/// The index after a character literal at `i`, or after the quote of a lifetime or label.
fn char_literal_end(bytes: &[u8], i: usize) -> usize {
    if bytes.get(i + 1) == Some(&b'\\') {
        return quoted_end(bytes, i + 3, b'\'');
    }
    let width = bytes.get(i + 1).map_or(1, |&b| match b {
        0xf0.. => 4,
        0xe0.. => 3,
        0xc0.. => 2,
        _ => 1,
    });
    if bytes.get(i + 1 + width) == Some(&b'\'') {
        i + 2 + width
    } else {
        i + 1
    }
}

/// The number of TOML lines holding a `#` comment outside a string.
fn toml_comments(source: &str) -> usize {
    source
        .lines()
        .filter(|line| {
            let mut quote = None;
            for c in line.chars() {
                match (quote, c) {
                    (None, '#') => return true,
                    (None, '"' | '\'') => quote = Some(c),
                    (Some(q), c) if c == q => quote = None,
                    _ => {}
                }
            }
            false
        })
        .count()
}

/// Every Rust file under `dir`, as paths relative to `root` with forward slashes.
fn rust_files(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .expect("the source directories are readable")
        .map(|entry| entry.expect("a readable directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            rust_files(root, &path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let relative = path.strip_prefix(root).expect("files lie under the root");
            out.push(relative.to_string_lossy().replace('\\', "/"));
        }
    }
}

/// The comment count of every scanned file that has any.
fn counts(root: &Path) -> BTreeMap<String, usize> {
    let mut files = Vec::new();
    for dir in RUST_ROOTS {
        rust_files(root, &root.join(dir), &mut files);
    }
    let mut counts = BTreeMap::new();
    for file in files.iter().map(String::as_str).chain(TOML_FILES) {
        let source = fs::read_to_string(root.join(file)).expect("scanned files are UTF-8");
        let count = if file.ends_with(".toml") {
            toml_comments(&source)
        } else {
            rust_comments(&source)
        };
        if count > 0 {
            counts.insert(file.to_owned(), count);
        }
    }
    counts
}

/// The grandfathered counts: one `path count` pair per line.
fn baseline(root: &Path) -> BTreeMap<String, usize> {
    fs::read_to_string(root.join(BASELINE))
        .expect("the baseline file exists")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let (path, count) = line
                .rsplit_once(' ')
                .expect("baseline lines are `path count`");
            let count = count.parse().expect("baseline counts are integers");
            (path.to_owned(), count)
        })
        .collect()
}

#[test]
fn no_file_has_more_comments_than_its_baseline() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (counts, baseline) = (counts(root), baseline(root));
    let over: Vec<String> = counts
        .iter()
        .filter(|&(file, &count)| count > baseline.get(file).copied().unwrap_or(0))
        .map(|(file, count)| {
            let allowed = baseline.get(file).copied().unwrap_or(0);
            format!("  {file}: {count} comments, {allowed} allowed")
        })
        .collect();
    assert!(
        over.is_empty(),
        "comments are banned (CODE_STANDARDS.md, section 2): put documentation in `///` or \
         `//!`, a lint's reason in `reason = \"…\"`, and a design decision in ARCHITECTURE.md's \
         decision records.\n{}",
        over.join("\n")
    );
}

#[test]
fn the_baseline_shrinks_with_every_deleted_comment() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (counts, baseline) = (counts(root), baseline(root));
    let stale: Vec<String> = baseline
        .iter()
        .filter(|&(file, &allowed)| counts.get(file).copied().unwrap_or(0) < allowed)
        .map(|(file, allowed)| {
            let count = counts.get(file).copied().unwrap_or(0);
            format!("  {file}: lower {allowed} to {count}")
        })
        .collect();
    assert!(
        stale.is_empty(),
        "{BASELINE} allows more comments than remain; lower it so they cannot come back:\n{}",
        stale.join("\n")
    );
}

#[test]
fn the_lexer_tells_comments_from_docs_and_strings() {
    let source = concat!(
        "//! module doc\n",
        "/// item doc\n",
        "fn f<'a>(x: &'a str) -> char {\n",
        "    let url = \"http://example.com /* not a comment */\";\n",
        "    let raw = r#\"// \"still\" a string\"#;\n",
        "    let quote = '\\'';\n",
        "    let slash = '/';\n",
        "    g(/* inline */ 1); // trailing\n",
        "    //// four slashes\n",
        "    /* outer /* nested */ still outer */\n",
        "    /** block doc */\n",
        "    'x'\n",
        "}\n",
    );
    assert_eq!(
        rust_comments(source),
        4,
        "an inline, a trailing, a four-slash and a nested block comment"
    );
    assert_eq!(
        toml_comments("a = \"#not\" # yes\n# yes\nb = 'x#'\n"),
        2,
        "two TOML comments outside strings"
    );
}
