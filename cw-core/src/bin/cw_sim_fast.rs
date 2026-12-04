//! Native CLI runner for `cw_core::sim` (100x+ offline simulation engine).
//!
//! Reads a JSON `BatchRequest` from stdin (or `--request <path>`) and prints a JSON
//! `BatchResponse` to stdout.

use cw_core::sim::run_batch;
use cw_core::sim::types::BatchRequest;
use std::io::{self, Read, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut req_path: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--request" && i + 1 < args.len() {
            req_path = Some(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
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
