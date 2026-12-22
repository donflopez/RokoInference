use crate::{
    Result,
    config::Config,
    vllm::{Engine, available, free_gpu},
};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Default)]
pub struct Pool {
    pub engine: Option<Engine>,
    pub parked: Option<Engine>,
}

async fn release(slot: &mut Option<Engine>) -> Result<()> {
    if let Some(engine) = slot.take() {
        engine.stop().await?
    }
    Ok(())
}
impl Pool {
    pub fn prune(&mut self) {
        for slot in [&mut self.engine, &mut self.parked] {
            if slot.as_mut().is_some_and(|e| !e.alive()) {
                eprintln!("Engine exited {}", slot.take().unwrap().name)
            }
        }
    }
    pub async fn unload(&mut self) -> Result<()> {
        let (a, b) = tokio::join!(release(&mut self.engine), release(&mut self.parked));
        a.and(b)
    }
    pub async fn trim(&mut self) -> Result<()> {
        release(&mut self.parked).await
    }
    pub async fn park(&mut self) -> Result<()> {
        self.trim().await?;
        let Some(mut old) = self.engine.take() else {
            return Ok(());
        };
        if old.can_sleep
            && available() >= if old.need == 0 { 23 } else { 6 }
            && old.park().await.is_ok()
        {
            self.parked = Some(old);
            Ok(())
        } else {
            old.stop().await
        }
    }
    pub fn matches(&self, c: &Config, name: &str, full: bool) -> bool {
        self.engine.as_ref().is_some_and(|e| {
            e.name == name && (!full || e.context >= c.profiles[name].full.context)
        })
    }
    pub async fn ensure(&mut self, c: &Config, name: &str, full: bool) -> Result<()> {
        self.prune();
        if self.matches(c, name, full) {
            return Ok(());
        }
        if self.engine.as_ref().is_some_and(|e| e.name == name) {
            release(&mut self.engine).await?
        }
        let m = &c.profiles[name];
        let target = if self
            .parked
            .as_ref()
            .is_some_and(|e| e.name == name && (!full || e.context >= m.full.context))
        {
            self.parked.take()
        } else {
            None
        };
        self.park().await?;
        if let Some(target) = target {
            if free_gpu().await? < target.need {
                self.trim().await?
            }
            if free_gpu().await? >= target.need && target.wake().await.is_ok() {
                self.engine = Some(target);
                return Ok(());
            }
            target.stop().await?;
        }
        if self.parked.is_some() && free_gpu().await? < m.gpu_min_mib {
            self.trim().await?
        }
        for _ in 0..2 {
            let sharing = self.parked.is_some();
            let oom = AtomicBool::new(false);
            match Engine::launch(c, name, full, true, sharing, &oom).await {
                Ok(e) => {
                    self.engine = Some(e);
                    return Ok(());
                }
                Err(err) => {
                    eprintln!("Startup {name} failed ({err})");
                    self.trim().await?;
                    if !sharing && !oom.load(Ordering::Relaxed) {
                        break;
                    }
                }
            }
        }
        eprintln!("Cold fallback {name}");
        self.engine =
            Some(Engine::launch(c, name, full, false, false, &AtomicBool::new(false)).await?);
        Ok(())
    }
}
