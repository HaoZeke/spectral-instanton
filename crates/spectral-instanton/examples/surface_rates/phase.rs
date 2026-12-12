use std::cell::Cell;

type Phase = Option<(f64, f64)>;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static MEASURED: Cell<Phase> = const { Cell::new(None) };
    static VISIBLE: Cell<Phase> = const { Cell::new(None) };
}

pub(crate) fn observed() -> Phase {
    VISIBLE.get()
}

/// Each solve owns its measurement. Nested solves restore the caller's view.
pub(crate) struct PhaseCall {
    parent: Option<(Phase, Phase)>,
    accepted: Phase,
    thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl PhaseCall {
    pub(crate) fn begin() -> Self {
        let previous = (VISIBLE.replace(None), MEASURED.replace(None));
        Self {
            parent: ACTIVE.replace(true).then_some(previous),
            accepted: None,
            thread: std::marker::PhantomData,
        }
    }

    pub(crate) fn observe<T>(&self, phase: Phase, callback: impl FnOnce() -> T) -> T {
        MEASURED.set(phase);
        VISIBLE.set(phase);
        let result = callback();
        VISIBLE.set(None);
        result
    }

    pub(crate) fn finish(mut self, successful_rate: bool) {
        if successful_rate {
            self.accepted = MEASURED.get();
        }
    }
}

impl Drop for PhaseCall {
    fn drop(&mut self) {
        let (visible, measured) = self.parent.unwrap_or((self.accepted, None));
        VISIBLE.set(visible);
        MEASURED.set(measured);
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
    fn panic_during_rate_evaluation_discards_the_measured_phase() {
        let call = PhaseCall::begin();
        let outcome = std::panic::catch_unwind(|| {
            call.observe(Some((0.7, 0.3)), || panic!("rate evaluation failed"));
        });
        assert!(outcome.is_err());
        call.finish(false);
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
