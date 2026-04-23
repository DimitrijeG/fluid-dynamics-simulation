use std::time::Duration;

#[derive(Debug, Clone, Default)]
pub struct PhaseStats {
    pub macro_collision_parallel: Duration,
    pub stream_bounce_parallel: Duration,
    pub boundary_sequential: Duration,
    pub swap_sequential: Duration,
    pub steps: usize,
}

impl PhaseStats {
    pub fn total(&self) -> Duration {
        self.macro_collision_parallel
            + self.stream_bounce_parallel
            + self.boundary_sequential
            + self.swap_sequential
    }

    pub fn sequential(&self) -> Duration {
        self.boundary_sequential + self.swap_sequential
    }

    pub fn parallel(&self) -> Duration {
        self.macro_collision_parallel + self.stream_bounce_parallel
    }

    pub fn sequential_fraction(&self) -> f64 {
        let total = self.total().as_secs_f64();
        if total > 0.0 {
            self.sequential().as_secs_f64() / total
        } else {
            0.0
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}