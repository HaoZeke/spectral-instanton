use std::cell::Cell;

type Phase = Option<(f64, f64)>;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static VISIBLE: Cell<Phase> = const { Cell::new(None) };
}

pub(crate) fn observed() -> Phase {
    VISIBLE.get()
}

/// Each solve owns its measurement. Nested solves restore the caller's view.
pub(crate) struct PhaseCall {
    parent: Option<Phase>,
    measured: Cell<Phase>,
    accepted: Phase,
}

impl PhaseCall {
    pub(crate) fn begin() -> Self {
        let previous = VISIBLE.replace(None);
        Self {
            parent: ACTIVE.replace(true).then_some(previous),
            measured: Cell::new(None),
            accepted: None,
        }
    }

    pub(crate) fn observe<T>(&self, phase: Phase, callback: impl FnOnce() -> T) -> T {
        self.measured.set(phase);
        VISIBLE.set(phase);
        let result = callback();
        VISIBLE.set(None);
        result
    }

    pub(crate) fn finish(mut self, successful_rate: bool) {
        if successful_rate {
            self.accepted = self.measured.get();
        }
    }
}

impl Drop for PhaseCall {
    fn drop(&mut self) {
        VISIBLE.set(self.parent.unwrap_or(self.accepted));
        ACTIVE.set(self.parent.is_some());
    }
}

#[cfg(test)]
mod tests {
    use super::{observed, PhaseCall};

    #[test]
    fn phase_is_visible_in_callback_and_after_success_only() {
        let map = Some((0.9, 0.4));
        let call = PhaseCall::begin();
        call.observe(map, || assert_eq!(observed(), map));
        assert_eq!(observed(), None);
        call.finish(true);
        assert_eq!(observed(), map);
        let refused = PhaseCall::begin();
        assert_eq!(observed(), None);
        refused.observe(map, || assert_eq!(observed(), map));
        refused.finish(false);
        assert_eq!(observed(), None);
    }

    #[test]
    fn nested_uniform_call_preserves_the_outer_callback() {
        let map = Some((1.2, 0.6));
        let outer = PhaseCall::begin();
        outer.observe(map, || {
            let inner = PhaseCall::begin();
            assert_eq!(observed(), None);
            inner.observe(None, || assert_eq!(observed(), None));
            inner.finish(true);
            assert_eq!(observed(), map);
        });
        drop(outer);
        assert_eq!(observed(), None);
    }
}
