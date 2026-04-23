from dataclasses import dataclass

@dataclass
class PhaseStats:
    """Accumulated wall-clock time (seconds) for each phase of ParallelLBM.step()."""
    collision_parallel: float = 0.0   # starmap(_worker_macro_collision) — parallelisable
    concat:             float = 0.0   # np.concatenate rho/ux/uy         — sequential
    stream_parallel:    float = 0.0   # starmap(_worker_stream)          — parallelisable
    copy:               float = 0.0   # np.copyto(f, f_next)             — sequential
    steps:              int   = 0

    @property
    def total(self) -> float:
        return self.collision_parallel + self.concat + self.stream_parallel + self.copy

    @property
    def sequential(self) -> float:
        return self.concat + self.copy

    @property
    def parallel(self) -> float:
        return self.collision_parallel + self.stream_parallel

    @property
    def sequential_fraction(self) -> float:
        return self.sequential / self.total if self.total > 0 else 0.0
    
    def reset(self) -> None:
        self.collision_parallel = 0.0
        self.concat             = 0.0
        self.stream_parallel    = 0.0
        self.copy               = 0.0
        self.steps              = 0
