//! Argument checking for the binaries that parse their own command line.
//!
//! Those binaries look a flag up by name and ignore everything else, so a
//! misspelt flag used to run the default instead. Each of them now declares
//! the flags it reads and calls [`check_or_exit`] first; anything else on
//! the command line is an error with exit status 2.

/// What a binary accepts.
#[derive(Clone, Copy, Debug)]
pub struct Accepted<'a> {
    /// Flags followed by one value, such as `--temperature 300`.
    pub valued: &'a [&'a str],
    /// Flags that stand alone, such as `--direct`.
    pub switches: &'a [&'a str],
    /// Whether arguments that are not flags are allowed.
    pub positional: bool,
}

/// Check `args` (without the program name) against what is accepted.
///
/// # Errors
///
/// A message naming the first unknown flag, a valued flag with no value, or
/// a positional argument where none is accepted.
pub fn check(args: &[String], accepted: Accepted<'_>) -> Result<(), String> {
    let mut index = 0usize;
    while index < args.len() {
        let token = args[index].as_str();
        if accepted.valued.contains(&token) {
            if index + 1 >= args.len() {
                return Err(format!("{token} needs a value"));
            }
            index += 2;
            continue;
        }
        if accepted.switches.contains(&token) {
            index += 1;
            continue;
        }
        if token.starts_with("--") {
            let mut known: Vec<&str> = accepted
                .valued
                .iter()
                .chain(accepted.switches)
                .copied()
                .collect();
            known.sort_unstable();
            return Err(if known.is_empty() {
                format!("unknown flag {token}; this program takes no flags")
            } else {
                format!("unknown flag {token}; known flags: {}", known.join(" "))
            });
        }
        if !accepted.positional {
            return Err(format!("unexpected argument {token}"));
        }
        index += 1;
    }
    Ok(())
}

/// [`check`] on the process arguments; on error print it and exit 2.
pub fn check_or_exit(accepted: Accepted<'_>) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(message) = check(&args, accepted) {
        let program = std::env::args()
            .next()
            .unwrap_or_else(|| "spectral-instanton".to_string());
        eprintln!("{program}: {message}");
        std::process::exit(2);
    }
}

/// Refuse a flag that an earlier version read and no longer acts on.
///
/// # Errors
///
/// A message carrying `reason` when any of `flags` is present in `args`.
pub fn refuse_retired(args: &[String], flags: &[&str], reason: &str) -> Result<(), String> {
    match args.iter().find(|token| flags.contains(&token.as_str())) {
        Some(token) => Err(format!("{token} is not accepted: {reason}")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ACCEPTED: Accepted<'static> = Accepted {
        valued: &["--temperature", "--saddle"],
        switches: &["--direct"],
        positional: false,
    };

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| item.to_string()).collect()
    }

    #[test]
    fn known_flags_pass() {
        check(
            &args(&["--temperature", "300", "--direct", "--saddle", "x.f64"]),
            ACCEPTED,
        )
        .expect("known flags");
    }

    #[test]
    fn a_misspelt_flag_is_an_error_not_a_default() {
        let error = check(&args(&["--temp", "200"]), ACCEPTED).expect_err("unknown flag");
        assert!(error.contains("unknown flag --temp"), "{error}");
        assert!(error.contains("--temperature"), "{error}");
    }

    #[test]
    fn a_valued_flag_at_the_end_needs_its_value() {
        let error = check(&args(&["--temperature"]), ACCEPTED).expect_err("no value");
        assert_eq!(error, "--temperature needs a value");
    }

    #[test]
    fn a_negative_number_is_a_value_not_a_flag() {
        check(&args(&["--temperature", "-1.5"]), ACCEPTED).expect("negative value");
    }

    #[test]
    fn positional_arguments_follow_the_declaration() {
        assert!(check(&args(&["cbe"]), ACCEPTED).is_err());
        let open = Accepted {
            positional: true,
            ..ACCEPTED
        };
        check(&args(&["cbe", "150", "--direct"]), open).expect("positional accepted");
        assert!(check(&args(&["cbe", "--bogus"]), open).is_err());
    }

    #[test]
    fn a_retired_flag_is_refused_with_its_reason() {
        let error = refuse_retired(
            &args(&["--out", "run", "--hill-modes", "12"]),
            &["--hill-modes", "--nq-max"],
            "the node count is adaptive",
        )
        .expect_err("retired flag");
        assert!(error.contains("--hill-modes"), "{error}");
        assert!(error.contains("adaptive"), "{error}");
        refuse_retired(&args(&["--out", "run"]), &["--hill-modes"], "x").expect("absent");
    }
}
