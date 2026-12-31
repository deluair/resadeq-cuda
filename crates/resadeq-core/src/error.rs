//! Error and result types for `resadeq-core`.

use std::fmt;

/// Result alias for `resadeq-core`.
pub type ResadeqResult<T> = Result<T, ResadeqError>;

/// Errors returned by `resadeq-core` validation, simulation, network dispatch, and ELCC solvers.
#[derive(Debug, Clone, PartialEq)]
pub enum ResadeqError {
    /// Invalid model configuration, dimension mismatch, or out-of-range parameter.
    InvalidInput(String),
    /// Numerical solver failure (non-convergence, infeasible network, bracketing failure).
    NumericalError(String),
    /// JSON parsing or file I/O error.
    IoError(String),
}

impl fmt::Display for ResadeqError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NumericalError(msg) => write!(f, "numerical error: {msg}"),
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for ResadeqError {}
