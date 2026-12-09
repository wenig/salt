//! Architecture-independent building blocks: weight loading, quantized layers,
//! norms, caches and custom Metal kernels.

pub mod cache;
pub mod kernels;
pub mod layers;
pub mod weights;

#[cfg(test)]
pub(crate) mod tests;
