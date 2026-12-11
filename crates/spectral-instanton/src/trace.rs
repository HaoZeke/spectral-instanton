/// A diagnostic emitted by the cold Newton solve.
///
/// Newton-step and GMRES-sweep indices are zero-based. A Newton step can have
/// no GMRES events when it uses the fixed-beta MINRES path. Tracing reads
/// values the solver has already computed. Convergence decisions stay with
/// the solver.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum SolverEvent {
    /// The nonlinear residual tested at the start of a Newton iteration.
    NonlinearResidual {
        newton_step: usize,
        residual_norm: f64,
        tolerance: f64,
    },
    /// The rotated residual estimate after one bordered-GMRES Arnoldi sweep.
    ///
    /// `relative_residual` divides by the norm of the residual right-hand side
    /// passed to GMRES after one-vector recycling, not by the norm of the
    /// original bordered right-hand side.
    GmresSweep {
        newton_step: usize,
        sweep: usize,
        relative_residual: f64,
        absolute_residual: f64,
        krylov_dimension: usize,
    },
    /// Merit and radius after a trust-region decision.
    TrustRegionDecision {
        newton_step: usize,
        rho: f64,
        actual_reduction: f64,
        predicted_reduction: f64,
        accepted: bool,
        trust_radius_old: f64,
        trust_radius_new: f64,
    },
}

/// Receives optional cold-solver diagnostics.
///
/// The solver calls the sink synchronously and propagates no sink errors.
pub trait SolverTraceSink {
    fn record(&mut self, event: &SolverEvent);
}

impl<F> SolverTraceSink for F
where
    F: FnMut(&SolverEvent),
{
    fn record(&mut self, event: &SolverEvent) {
        self(event);
    }
}
