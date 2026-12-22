use crate::{
    Result,
    config::Config,
    vllm::{Engine, available, free_gpu},
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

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
fn can_park(e: &Engine) -> bool {
    e.can_sleep && available() >= if e.need == 0 { e.first_sleep_gib } else { 6 }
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
    pub async fn park(&mut self, c: &Config) -> Result<()> {
        if self.engine.is_some() {
            self.trim().await?;
        }
        let Some(mut old) = self.engine.take() else {
            return Ok(());
        };
        let profile = &c.profiles[&old.name];
        let measure_steady_use = old.need == 0
            && c.preferred(&old.name)
            && profile.fast.is_some()
            && old.context >= profile.full.context;
        if can_park(&old)
            && old.park().await.is_ok()
            && (!measure_steady_use || (old.wake().await.is_ok() && old.park().await.is_ok()))
        {
            self.parked = Some(old);
            Ok(())
        } else {
            eprintln!(
                "Releasing {} instead of parking with {} GiB available",
                old.name,
                available()
            );
            old.stop().await
        }
    }
    pub fn warm_target<'a>(&self, c: &'a Config) -> Option<&'a str> {
        let [primary, secondary] = c.warm.as_ref()?;
        let Some(active) = &self.engine else {
            return Some(primary);
        };
        if !c.preferred(&active.name) {
            return Some(
                if self.parked.as_ref().is_some_and(|e| e.name == *secondary) {
                    secondary
                } else {
                    primary
                },
            );
        }
        let other = if active.name == *primary {
            secondary
        } else {
            primary
        };
        if self.parked.as_ref().is_some_and(|e| e.name == *other) {
            return (other == primary && active.need == 0 && can_park(active)).then_some(primary);
        }
        let profile = &c.profiles[&active.name];
        if active.can_sleep
            && profile
                .fast
                .as_ref()
                .is_some_and(|w| w.context < profile.full.context)
            && active.context >= profile.full.context
            && available() < profile.full.floor_gib
        {
            return Some(if active.name == *primary {
                primary
            } else {
                secondary
            });
        }
        can_park(active).then_some(other)
    }
    pub async fn warm(&mut self, c: &Config, name: &str) -> Result<()> {
        let ordinary = self.engine.as_ref().is_some_and(|e| e.name == name);
        if ordinary {
            eprintln!("Returning idle {name} to its ordinary window for the warm pair");
            release(&mut self.engine).await?;
        }
        if !self.engine.as_ref().is_some_and(|e| c.preferred(&e.name))
            || self.parked.as_ref().is_some_and(|e| e.name == name)
        {
            let full = c.warm_full
                && !ordinary
                && self.parked.is_none()
                && available() >= c.profiles[name].full.floor_gib;
            return self.ensure(c, name, full).await;
        }
        self.prune();
        if !self.engine.as_ref().is_some_and(can_park) {
            return Err("insufficient RAM for warmup".into());
        }
        self.park(c).await?;
        let Some(previous) = self.parked.as_ref() else {
            return Err("could not park active model".into());
        };
        if c.primary(name) && free_gpu().await? < c.profiles[name].gpu_min_mib {
            eprintln!("Restoring primary {name} first for GPU startup headroom");
            self.trim().await?;
            return self
                .ensure(
                    c,
                    name,
                    c.warm_full && available() >= c.profiles[name].full.floor_gib,
                )
                .await;
        }
        let restore = previous.name.clone();
        let full = c.warm_full && available() >= c.profiles[name].full.floor_gib;
        match Engine::launch(c, name, full, true, true, &AtomicBool::new(false)).await {
            Ok(e) => {
                self.engine = Some(e);
                Ok(())
            }
            Err(err) => {
                self.ensure(c, &restore, false).await?;
                Err(err)
            }
        }
    }
    pub fn matches(&self, c: &Config, name: &str, full: bool) -> bool {
        self.engine.as_ref().is_some_and(|e| {
            e.name == name && (!full || e.context >= c.profiles[name].full.context)
        })
    }
    pub async fn ensure(&mut self, c: &Config, name: &str, full: bool) -> Result<()> {
        let started = Instant::now();
        self.prune();
        if self.matches(c, name, full) {
            return Ok(());
        }
        let keep_primary =
            !c.preferred(name) && self.parked.as_ref().is_some_and(|p| c.primary(&p.name));
        if self.engine.as_ref().is_some_and(|e| {
            keep_primary || e.name == name || (c.preferred(name) && !c.preferred(&e.name))
        }) {
            release(&mut self.engine).await?
        }
        if self
            .parked
            .as_ref()
            .is_some_and(|e| e.name == name && full && e.context < c.profiles[name].full.context)
        {
            self.trim().await?;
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
        self.park(c).await?;
        if let Some(target) = target {
            let mut free = free_gpu().await?;
            if free < target.need && self.parked.is_some() {
                self.trim().await?;
                free = free_gpu().await?;
            }
            if free >= target.need && target.wake().await.is_ok() {
                self.engine = Some(target);
                eprintln!(
                    "Warm switch to {name} in {} ms",
                    started.elapsed().as_millis()
                );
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
                    eprintln!(
                        "Cold switch to {name} in {} ms",
                        started.elapsed().as_millis()
                    );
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
