//! Device batch timing, shaped like an rsx launch.
//!
//! A CUDA batch would add host-to-device, kernel, device-to-host, and the
//! synchronize. The serial CPU path records zeros for those four phases so
//! a later device result can be compared with the same host contraction.
//! Tiles are sized by bytes, not by a fixed row count.

/// Seconds in one batch. The serial host leaves every field at zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchMetrics {
    pub h2d_s: f64,
    pub kernel_s: f64,
    pub d2h_s: f64,
    pub sync_s: f64,
}

impl BatchMetrics {
    /// CPU serial match: no device copy and no kernel.
    pub fn serial_host() -> Self {
        Self {
            h2d_s: 0.0,
            kernel_s: 0.0,
            d2h_s: 0.0,
            sync_s: 0.0,
        }
    }

    /// Sum of the four device phases.
    pub fn device_total(&self) -> f64 {
        self.h2d_s + self.kernel_s + self.d2h_s + self.sync_s
    }
}

/// How many rows fit in `budget` bytes. At least one row is returned.
pub fn rows_for_budget(row_bytes: usize, budget: usize) -> usize {
    if row_bytes == 0 {
        return 1;
    }
    (budget / row_bytes).max(1)
}
