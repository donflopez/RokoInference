mod api;
mod assets;
mod cache;
mod config;
mod pool;
mod scheduler;
mod vllm;
use config::Config;
use serde_json::Value;
use std::{env, process::ExitCode, sync::Arc, time::Duration};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
fn status(state: &Value) {
    let current = state["model"].as_str().unwrap_or("unloaded");
    println!(
        "Current {current} • {} active • {} queued • {}",
        state["busy"],
        state["queued"],
        if state["switching"] == true {
            "switching".into()
        } else if state["warmModels"].is_array() {
            "warm pair configured".into()
        } else {
            format!("idle timeout {} s", state["idleSeconds"])
        }
    );
    if let Some(ctx) = state["context"].as_u64() {
        println!("Loaded window {ctx} tokens")
    }
    if let Some(p) = state["parked"].as_str() {
        println!("Model in RAM {p} • {} tokens", state["parkedContext"])
    }
    if let Some(pair) = state["warmModels"].as_array() {
        let names = pair
            .iter()
            .filter_map(|n| n.as_str())
            .collect::<Vec<_>>()
            .join(" + ");
        if state["warmingEnabled"] == true {
            println!(
                "Keep warm {names} • restore after {} s idle",
                state["restoreSeconds"]
            );
        } else {
            println!("Warmup paused for {names} until the next load");
        }
    }
    if let Some(rows) = state["profiles"].as_object() {
        for (name, p) in rows {
            println!(
                "{name:<10} {:<10} {} tokens",
                p["id"].as_str().unwrap_or("?"),
                p["context"]
            )
        }
    }
}
const USAGE: &str = concat!(
    "roko-llm [status | load MODEL [full] | unload | cache | clear-cache | logs | ",
    "check | init | image | fetch MODEL | fetch image | serve]"
);
async fn run() -> Result<()> {
    let cfg = Arc::new(Config::read()?);
    let args = env::args().skip(1).collect::<Vec<_>>();
    let words = args.iter().map(String::as_str).collect::<Vec<_>>();
    let path = match words.as_slice() {
        ["serve"] => return api::serve(cfg).await,
        ["init"] => return cfg.init(),
        ["image"] => {
            println!("{}", cfg.image.source);
            return Ok(());
        }
        ["check"] => return assets::check(&cfg).await,
        ["fetch", name] => return assets::fetch(&cfg, name).await,
        ["--help"] | ["-h"] => {
            println!("{USAGE}");
            return Ok(());
        }
        ["logs"] => {
            let status = tokio::process::Command::new("journalctl")
                .args([
                    "--user",
                    "-u",
                    "roko-llm.service",
                    "-n",
                    "25",
                    "--no-pager",
                    "-o",
                    "short-iso",
                ])
                .status()
                .await?;
            return if status.success() {
                Ok(())
            } else {
                Err("journal unavailable".into())
            };
        }
        [] | ["status"] | ["cache"] => "status".into(),
        ["unload"] | ["clear-cache"] => args[0].clone(),
        ["load", m] | ["load", m, "full"] if cfg.profiles.contains_key(*m) => args.join("/"),
        _ => return Err(USAGE.into()),
    };
    let client = vllm::client(&cfg.control())?;
    let url = format!("http://localhost/{path}");
    let req = if path == "status" {
        client.get(url)
    } else {
        client.post(url)
    };
    let reply = req
        .timeout(Duration::from_secs(760))
        .send()
        .await
        .map_err(|_| "local model switcher unavailable")?;
    let success = reply.status().is_success();
    let state = reply.json::<Value>().await?;
    if !success {
        return Err(state["error"]
            .as_str()
            .unwrap_or("control failed")
            .to_string()
            .into());
    }
    match words.as_slice() {
        ["cache"] => return cache::show(&cfg, &state).await,
        ["clear-cache"] => println!(
            "Removed {:.3} GiB of KV blocks. Saved conversations are unchanged.",
            cache::gib(&state["bytes"])
        ),
        ["unload"] => println!("GPU and saved model memory released."),
        _ => status(&state),
    }
    if let Ok(mib) = vllm::free_gpu().await {
        println!("GPU free {mib} MiB")
    }
    Ok(())
}
#[tokio::main(worker_threads = 4)]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
