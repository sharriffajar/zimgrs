//! Differential parity harness comparing `zimgrs` (`libzimg.so.2` via `LD_PRELOAD`)
//! against the system `/lib/x86_64-linux-gnu/libzimg.so.2` through FFmpeg `zscale`.
//!
//! Writes `report.json` and a self-contained `report.html` summary.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct TestCase {
    name: &'static str,
    input: &'static str,
    vf: &'static str,
    frames: u32,
    bit_depth: u32,
}

struct CaseResult {
    name: String,
    vf: String,
    bit_depth: u32,
    bytes: usize,
    psnr_db: f64,
    mse: f64,
    max_diff: u32,
    exact_pct: f64,
}

const CORPUS: &[TestCase] = &[
    TestCase {
        name: "Identity 320x180 point",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=w=320:h=180:f=point:min=709:m=709",
        frames: 4,
        bit_depth: 8,
    },
    TestCase {
        name: "Bilinear 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=w=640:h=360:f=bilinear:min=709:m=709",
        frames: 4,
        bit_depth: 8,
    },
    TestCase {
        name: "Bicubic 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=w=640:h=360:f=bicubic:min=709:m=709",
        frames: 4,
        bit_depth: 8,
    },
    TestCase {
        name: "Spline16 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=w=640:h=360:f=spline16:min=709:m=709",
        frames: 4,
        bit_depth: 8,
    },
    TestCase {
        name: "Spline36 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=w=640:h=360:f=spline36:min=709:m=709",
        frames: 4,
        bit_depth: 8,
    },
    TestCase {
        name: "Lanczos 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=w=640:h=360:f=lanczos:min=709:m=709",
        frames: 4,
        bit_depth: 8,
    },
    TestCase {
        name: "Downscale Lanczos 320x180->160x90",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=w=160:h=90:f=lanczos:min=709:m=709",
        frames: 4,
        bit_depth: 8,
    },
    TestCase {
        name: "10-bit YUV420P10 Lanczos 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p10le,zscale=w=640:h=360:f=lanczos:min=709:m=709",
        frames: 2,
        bit_depth: 10,
    },
    TestCase {
        name: "YUV422P Lanczos 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv422p,zscale=w=640:h=360:f=lanczos:min=709:m=709",
        frames: 2,
        bit_depth: 8,
    },
    TestCase {
        name: "YUV444P Spline36 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv444p,zscale=w=640:h=360:f=spline36:min=709:m=709",
        frames: 2,
        bit_depth: 8,
    },
    TestCase {
        name: "Chroma Center Bilinear 320x180->640x360",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=w=640:h=360:f=bilinear:min=709:m=709:cin=center:c=center",
        frames: 2,
        bit_depth: 8,
    },
    TestCase {
        name: "Matrix BT.709->BT.2020 NCL 8-bit",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=min=709:m=2020_ncl:tin=709:t=709:pin=709:p=709",
        frames: 2,
        bit_depth: 8,
    },
    TestCase {
        name: "HDR BT.709->PQ BT.2020 10-bit",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p10le,zscale=min=709:tin=709:pin=709:m=2020_ncl:t=smpte2084:p=2020",
        frames: 2,
        bit_depth: 10,
    },
    TestCase {
        name: "HDR BT.709->HLG BT.2020 10-bit",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p10le,zscale=min=709:tin=709:pin=709:m=2020_ncl:t=arib-std-b67:p=2020",
        frames: 2,
        bit_depth: 10,
    },
    TestCase {
        name: "YUV420P->RGB24 BT.709",
        input: "testsrc2=size=320x180:rate=24",
        vf: "format=yuv420p,zscale=min=709:tin=709:pin=709:m=gbr:t=709:p=709,format=gbrp",
        frames: 2,
        bit_depth: 8,
    },
];

fn run_ffmpeg(input: &str, vf: &str, frames: u32, out: &Path, preload: Option<&Path>) {
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        input,
        "-frames:v",
        &frames.to_string(),
        "-vf",
        vf,
        "-f",
        "rawvideo",
    ])
    .arg(out);
    cmd.env_remove("LD_LIBRARY_PATH");
    if let Some(so) = preload {
        cmd.env("LD_PRELOAD", so);
    } else {
        cmd.env_remove("LD_PRELOAD");
    }
    let status = cmd.status().expect("failed to execute ffmpeg");
    assert!(status.success(), "ffmpeg failed for vf={vf} preload={preload:?}");
}

fn compute_metrics(sys_bytes: &[u8], rs_bytes: &[u8], bit_depth: u32) -> (f64, f64, u32, f64) {
    assert_eq!(sys_bytes.len(), rs_bytes.len(), "output byte lengths differ");
    let peak = ((1u32 << bit_depth) - 1) as f64;
    let mut sum_sq = 0.0f64;
    let mut max_diff = 0u32;
    let mut exact = 0usize;
    let count: usize;

    if bit_depth <= 8 {
        count = sys_bytes.len();
        for (&a, &b) in sys_bytes.iter().zip(rs_bytes.iter()) {
            let d = a.abs_diff(b) as u32;
            if d == 0 {
                exact += 1;
            }
            if d > max_diff {
                max_diff = d;
            }
            sum_sq += (d as f64) * (d as f64);
        }
    } else {
        count = sys_bytes.len() / 2;
        for (ca, cb) in sys_bytes.chunks_exact(2).zip(rs_bytes.chunks_exact(2)) {
            let a = u16::from_le_bytes([ca[0], ca[1]]);
            let b = u16::from_le_bytes([cb[0], cb[1]]);
            let d = a.abs_diff(b) as u32;
            if d == 0 {
                exact += 1;
            }
            if d > max_diff {
                max_diff = d;
            }
            sum_sq += (d as f64) * (d as f64);
        }
    }

    let mse = sum_sq / count as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((peak * peak) / mse).log10()
    };
    let exact_pct = (exact as f64 / count as f64) * 100.0;
    (psnr, mse, max_diff, exact_pct)
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn write_json(out_path: &Path, lib_path: &Path, results: &[CaseResult]) {
    let mut json = String::from("{\n");
    json.push_str(&format!(
        "  \"zimgrs_version\": \"{}\",\n  \"library\": \"{}\",\n  \"cases\": [\n",
        zimgrs_core::VERSION,
        json_escape(&lib_path.display().to_string())
    ));
    for (i, r) in results.iter().enumerate() {
        let psnr_str = if r.psnr_db.is_infinite() {
            "null".to_string()
        } else {
            format!("{:.4}", r.psnr_db)
        };
        let comma = if i + 1 < results.len() { "," } else { "" };
        json.push_str(&format!(
            "    {{\"name\": \"{}\", \"vf\": \"{}\", \"bit_depth\": {}, \"bytes\": {}, \"psnr_db\": {}, \"psnr_inf\": {}, \"mse\": {:.6}, \"max_diff\": {}, \"exact_pct\": {:.4}}}{}\n",
            json_escape(&r.name),
            json_escape(&r.vf),
            r.bit_depth,
            r.bytes,
            psnr_str,
            r.psnr_db.is_infinite(),
            r.mse,
            r.max_diff,
            r.exact_pct,
            comma
        ));
    }
    json.push_str("  ]\n}\n");
    fs::write(out_path, json).expect("failed to write report.json");
}

fn write_html(out_path: &Path, lib_path: &Path, results: &[CaseResult]) {
    let mut rows = String::new();
    for r in results {
        let psnr_label = if r.psnr_db.is_infinite() {
            "inf".to_string()
        } else {
            format!("{:.2} dB", r.psnr_db)
        };
        let bar_pct = if r.psnr_db.is_infinite() {
            100.0
        } else {
            (r.psnr_db / 60.0 * 100.0).clamp(0.0, 100.0)
        };
        let badge = if r.psnr_db.is_infinite() || r.psnr_db >= 40.0 {
            "<span class=\"badge ok\">PASS</span>"
        } else {
            "<span class=\"badge warn\">WARN</span>"
        };
        rows.push_str(&format!(
            "<tr><td>{}</td><td>{}-bit</td><td>{}</td><td><div class=\"bar\"><span style=\"width:{:.1}%\"></span></div></td><td>{:.2}%</td><td>{}</td><td>{}</td></tr>\n",
            r.name, r.bit_depth, psnr_label, bar_pct, r.exact_pct, r.max_diff, badge
        ));
    }

    let html = format!(
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>zimgrs Parity Report v{version}</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 2rem; }}
  h1 {{ margin-bottom: 0.25rem; font-size: 1.5rem; }}
  .sub {{ color: #94a3b8; font-size: 0.9rem; margin-bottom: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 0.7rem 0.9rem; text-align: left; border-bottom: 1px solid #334155; font-size: 0.9rem; }}
  th {{ background: #0b1220; color: #94a3b8; font-weight: 600; }}
  tr:last-child td {{ border-bottom: none; }}
  .bar {{ width: 120px; height: 8px; background: #334155; border-radius: 4px; overflow: hidden; }}
  .bar span {{ display: block; height: 100%; background: #38bdf8; }}
  .badge {{ padding: 0.2rem 0.5rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }}
  .ok {{ background: #064e3b; color: #6ee7b7; }}
  .warn {{ background: #78350f; color: #fcd34d; }}
</style>
</head>
<body>
  <h1>zimgrs Parity Report v{version}</h1>
  <div class="sub">Oracle: <code>/lib/x86_64-linux-gnu/libzimg.so.2</code> vs <code>{lib}</code></div>
  <table>
    <thead>
      <tr><th>Case</th><th>Depth</th><th>PSNR</th><th>Quality</th><th>Exact Match</th><th>Max Diff</th><th>Status</th></tr>
    </thead>
    <tbody>
      {rows}
    </tbody>
  </table>
</body>
</html>
"#,
        version = zimgrs_core::VERSION,
        lib = lib_path.display(),
        rows = rows
    );
    fs::write(out_path, html).expect("failed to write report.html");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut lib_path = PathBuf::from("./target/release/libzimg.so.2");
    let mut out_dir = PathBuf::from("./target/diff-report");

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--lib" if i + 1 < args.len() => {
                lib_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => {
                eprintln!("Usage: zimgrs-diff-test [--lib PATH] [--out DIR]");
                std::process::exit(2);
            }
        }
    }

    if !lib_path.exists() {
        eprintln!("Library not found: {} (build with `cargo build --release -p zimgrs-capi`)", lib_path.display());
        std::process::exit(1);
    }
    let lib_path = fs::canonicalize(&lib_path).expect("failed to canonicalize library path");

    fs::create_dir_all(&out_dir).expect("failed to create output dir");
    let sys_tmp = out_dir.join("_sys.raw");
    let rs_tmp = out_dir.join("_zimgrs.raw");

    let mut results = Vec::with_capacity(CORPUS.len());
    for case in CORPUS {
        run_ffmpeg(case.input, case.vf, case.frames, &sys_tmp, None);
        run_ffmpeg(case.input, case.vf, case.frames, &rs_tmp, Some(&lib_path));
        let sys_bytes = fs::read(&sys_tmp).expect("read sys raw");
        let rs_bytes = fs::read(&rs_tmp).expect("read zimgrs raw");
        let (psnr_db, mse, max_diff, exact_pct) =
            compute_metrics(&sys_bytes, &rs_bytes, case.bit_depth);
        let psnr_str = if psnr_db.is_infinite() {
            "   inf dB".to_string()
        } else {
            format!("{psnr_db:6.2} dB")
        };
        println!(
            "{:42}  PSNR={}  max_diff={:4}  exact={:6.2}%",
            case.name, psnr_str, max_diff, exact_pct
        );
        results.push(CaseResult {
            name: case.name.to_string(),
            vf: case.vf.to_string(),
            bit_depth: case.bit_depth,
            bytes: sys_bytes.len(),
            psnr_db,
            mse,
            max_diff,
            exact_pct,
        });
    }

    let _ = fs::remove_file(&sys_tmp);
    let _ = fs::remove_file(&rs_tmp);

    let json_path = out_dir.join("report.json");
    let html_path = out_dir.join("report.html");
    write_json(&json_path, &lib_path, &results);
    write_html(&html_path, &lib_path, &results);
    println!("Wrote {} and {}", json_path.display(), html_path.display());
}
