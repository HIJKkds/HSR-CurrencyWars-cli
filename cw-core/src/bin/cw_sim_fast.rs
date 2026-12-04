//! Native CLI & persistent NDJSON worker for `cw_core::sim` (100x+ offline simulation engine).
//!
//! Modes:
//! - Default (one-shot): reads a single `BatchRequest` JSON from stdin (or `--request <path>`)
//!   and prints `BatchResponse` JSON to stdout.
//! - `--serve` (persistent worker): reads line 1 as `CompiledBundle` JSON (kept in RAM), then
//!   reads each subsequent line as a lightweight `BatchJob` JSON and writes a single-line
//!   `BatchResponse` JSON to stdout (eliminating subprocess & bundle-parse overhead per batch).

use cw_core::sim::types::{BatchJob, BatchRequest, CompiledBundle};
use cw_core::sim::{run_batch, run_batch_with_bundle};
use std::io::{self, BufRead, BufWriter, Read, Write};

fn run_serve() {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let Some(first_line) = lines.next() else {
        return;
    };
    let bundle_raw = first_line.unwrap_or_else(|e| {
        eprintln!("cw_sim_fast --serve: failed to read CompiledBundle line: {e}");
        std::process::exit(2);
    });
    let bundle: CompiledBundle = serde_json::from_str(&bundle_raw).unwrap_or_else(|e| {
        eprintln!("cw_sim_fast --serve: invalid CompiledBundle JSON: {e}");
        std::process::exit(2);
    });

    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for line_res in lines {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("cw_sim_fast --serve: stdin read error: {e}");
                break;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let job: BatchJob = match serde_json::from_str(trimmed) {
            Ok(j) => j,
            Err(e) => {
                eprintln!("cw_sim_fast --serve: invalid BatchJob JSON: {e}");
                std::process::exit(2);
            }
        };
        let resp = run_batch_with_bundle(&bundle, &job);
        if let Err(e) = serde_json::to_writer(&mut out, &resp) {
            eprintln!("cw_sim_fast --serve: serialize error: {e}");
            std::process::exit(3);
        }
        let _ = out.write_all(b"\n");
        let _ = out.flush();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut req_path: Option<String> = None;
    let mut serve = false;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--serve" {
            serve = true;
            i += 1;
        } else if args[i] == "--request" && i + 1 < args.len() {
            req_path = Some(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }

    if serve {
        run_serve();
        return;
    }

    let raw = match req_path {
        Some(p) => std::fs::read_to_string(&p).unwrap_or_else(|e| {
            eprintln!("cw_sim_fast: failed to read {p}: {e}");
            std::process::exit(2);
        }),
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf).unwrap_or_else(|e| {
                eprintln!("cw_sim_fast: failed to read stdin: {e}");
                std::process::exit(2);
            });
            buf
        }
    };

    let req: BatchRequest = serde_json::from_str(&raw).unwrap_or_else(|e| {
        eprintln!("cw_sim_fast: invalid BatchRequest JSON: {e}");
        std::process::exit(2);
    });

    let resp = run_batch(&req);
    let out = serde_json::to_string(&resp).unwrap_or_else(|e| {
        eprintln!("cw_sim_fast: failed to serialize response: {e}");
        std::process::exit(3);
    });
    let mut stdout = io::stdout().lock();
    let _ = stdout.write_all(out.as_bytes());
    let _ = stdout.write_all(b"\n");
}
