//! Native CLI & persistent NDJSON worker for `cw_core::sim` (100x+ offline simulation engine).
//!
//! Modes:
//! - Default (one-shot): reads a single `BatchRequest` JSON from stdin (or `--request <path>`)
//!   and prints `BatchResponse` JSON to stdout.
//! - `--serve` (persistent worker): reads line 1 as `CompiledBundle` JSON (kept in RAM), then
//!   reads each subsequent line as a lightweight `BatchJob` JSON and writes a single-line
//!   `BatchResponse` JSON to stdout (eliminating subprocess & bundle-parse overhead per batch).
//!
//! Fault tolerance: one malformed job (or a panic inside the engine) is reported as a single-line
//! JSON frame carrying an `error` field. The resident worker keeps serving subsequent jobs; only
//! EOF (or an unreadable bundle line) ends the process.

use cw_core::sim::types::{BatchJob, BatchRequest, BatchResponse, CompiledBundle};
use cw_core::sim::{run_request_checked, validate_bundle, validate_job};
use serde_json::json;
use std::io::{self, BufRead, BufWriter, Read, Write};

/// Parse + validate the first (`CompiledBundle`) line; failures are reported to the caller.
fn parse_bundle(raw: &str) -> Result<CompiledBundle, String> {
    let bundle: CompiledBundle =
        serde_json::from_str(raw).map_err(|e| format!("bundle_parse_failed: {e}"))?;
    validate_for_serve(&bundle)?;
    Ok(bundle)
}

/// Reject a structurally un-simulatable bundle once, instead of panicking inside the hot loop.
fn validate_for_serve(bundle: &CompiledBundle) -> Result<(), String> {
    validate_bundle(bundle).map_err(|message| format!("bundle_invalid: {message}"))
}

/// Best-effort text of a caught panic payload (`&str` / `String` / opaque).
fn panic_detail(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| (*text).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "未知 panic payload".to_string())
}

/// Run one job defensively: a validation failure or an engine panic becomes a single error
/// message, so the resident worker survives it and keeps serving (only EOF ends the loop).
fn run_job_defensively<F>(job: &BatchJob, run: F) -> Result<BatchResponse, String>
where
    F: FnOnce(&BatchJob) -> Result<BatchResponse, String>,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(job))) {
        Ok(Ok(response)) => Ok(response),
        Ok(Err(message)) => Err(format!("job_invalid: {message}")),
        Err(payload) => {
            let detail = panic_detail(payload.as_ref());
            Err(format!("job_panicked: 批次执行 panic 已被捕获（{detail}）"))
        }
    }
}

/// One single-line JSON error frame (`{"error": "..."}`) followed by a newline.
fn error_line(message: &str) -> Vec<u8> {
    let mut bytes = serde_json::to_vec(&json!({ "error": message }))
        .unwrap_or_else(|_| b"{\"error\":\"serialize_error\"}".to_vec());
    bytes.push(b'\n');
    bytes
}

/// Write one complete frame and flush immediately (the Python bridge blocks on readline).
fn write_frame(out: &mut impl Write, bytes: &[u8]) {
    let _ = out.write_all(bytes);
    let _ = out.flush();
}

fn run_serve() {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let Some(first_line) = lines.next() else {
        return;
    };
    let bundle_raw = match first_line {
        Ok(line) => line,
        Err(e) => {
            eprintln!("cw_sim_fast --serve: 读取 CompiledBundle 行失败: {e}");
            write_frame(&mut out, &error_line(&format!("bundle_read_failed: {e}")));
            return;
        }
    };
    let bundle = match parse_bundle(&bundle_raw) {
        Ok(bundle) => bundle,
        Err(message) => {
            eprintln!("cw_sim_fast --serve: {message}");
            write_frame(&mut out, &error_line(&message));
            return;
        }
    };

    for line_res in lines {
        let line = match line_res {
            Ok(line) => line,
            Err(e) => {
                eprintln!("cw_sim_fast --serve: stdin 读取错误: {e}");
                break;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let job: BatchJob = match serde_json::from_str(trimmed) {
            Ok(job) => job,
            Err(e) => {
                eprintln!("cw_sim_fast --serve: BatchJob JSON 非法: {e}");
                write_frame(&mut out, &error_line(&format!("job_parse_failed: {e}")));
                continue;
            }
        };
        // A panic inside one batch must never kill the resident worker.
        let outcome = run_job_defensively(&job, |job| {
            validate_job(&bundle, job).map(|()| cw_core::sim::run_batch_with_bundle(&bundle, job))
        });
        match outcome {
            Ok(response) => match serde_json::to_vec(&response) {
                Ok(mut bytes) => {
                    bytes.push(b'\n');
                    write_frame(&mut out, &bytes);
                }
                Err(e) => {
                    eprintln!("cw_sim_fast --serve: 批次响应序列化失败: {e}");
                    write_frame(&mut out, &error_line(&format!("serialize_failed: {e}")));
                }
            },
            Err(message) => {
                eprintln!("cw_sim_fast --serve: {message}");
                write_frame(&mut out, &error_line(&message));
            }
        }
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

    let req: BatchRequest = match serde_json::from_str(&raw) {
        Ok(req) => req,
        Err(e) => {
            eprintln!("cw_sim_fast: invalid BatchRequest JSON: {e}");
            let mut stdout = io::stdout().lock();
            write_frame(&mut stdout, &error_line(&format!("request_parse_failed: {e}")));
            std::process::exit(2);
        }
    };

    // Machine-readable failure instead of a bare stack of panic text: validation runs first.
    let response = match run_request_checked(&req) {
        Ok(response) => response,
        Err(message) => {
            eprintln!("cw_sim_fast: 请求校验失败: {message}");
            let mut stdout = io::stdout().lock();
            write_frame(&mut stdout, &error_line(&format!("request_invalid: {message}")));
            std::process::exit(2);
        }
    };

    let out = match serde_json::to_string(&response) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("cw_sim_fast: failed to serialize response: {e}");
            std::process::exit(3);
        }
    };
    let mut stdout = io::stdout().lock();
    let _ = stdout.write_all(out.as_bytes());
    let _ = stdout.write_all(b"\n");
    let _ = stdout.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_frames_are_single_line_json_with_an_error_field() {
        let bytes = error_line("job_parse_failed: boom");
        assert_eq!(bytes.iter().filter(|b| **b == b'\n').count(), 1, "错误帧必须单行");
        assert_eq!(bytes.last(), Some(&b'\n'));
        let value: serde_json::Value = serde_json::from_slice(&bytes[..bytes.len() - 1]).expect("必须是合法 JSON");
        assert!(value["error"].as_str().unwrap().contains("boom"));
    }

    #[test]
    fn write_frame_flushes_every_line() {
        let mut sink: Vec<u8> = Vec::new();
        write_frame(&mut sink, &error_line("a"));
        write_frame(&mut sink, &error_line("b"));
        assert_eq!(sink.iter().filter(|b| **b == b'\n').count(), 2);
    }

    /// The resident worker's contract: an engine panic is caught, reported and never escapes.
    #[test]
    fn engine_panics_become_error_frames_instead_of_killing_the_worker() {
        let job = BatchJob::default();
        let err = run_job_defensively(&job, |_| panic!("模拟引擎内部 panic")).unwrap_err();
        assert!(err.starts_with("job_panicked"), "实际: {err}");
        assert!(err.contains("模拟引擎内部 panic"), "panic 详情必须保留: {err}");

        // A validation failure is reported as a normal error, not as a panic.
        let err = run_job_defensively(&job, |_| Err("seeds 不能为空".to_string())).unwrap_err();
        assert!(err.starts_with("job_invalid"), "实际: {err}");
    }

    /// A malformed bundle is rejected up front (one error frame) rather than panicking per job.
    #[test]
    fn malformed_bundles_are_rejected_up_front() {
        assert!(parse_bundle("{not json").unwrap_err().starts_with("bundle_parse_failed"));
        // Structurally incomplete JSON never even parses into a bundle.
        assert!(parse_bundle(r#"{"chars":[]}"#).is_err());
        // A parseable but un-simulatable bundle (no difficulties) is rejected by validation.
        let empty = CompiledBundle::default();
        assert!(validate_for_serve(&empty).unwrap_err().starts_with("bundle_invalid"));
    }
}
