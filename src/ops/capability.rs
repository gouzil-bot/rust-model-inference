//! Runtime CPU capability probes.
//!
//! Why not `std::arch::is_aarch64_feature_detected!`: that macro expands to
//! `true` when the feature is already enabled at compile time (the std docs
//! say so), and the two half-precision assembly blocks in [`crate::ops::dot`]
//! can only be *assembled* with those features turned on:
//!
//! | assembly | compile-time flag | hardware it needs |
//! |---|---|---|
//! | `fmla v.8h` (`dot_f16_half_neon`) | `+fp16` (LLVM `fullfp16`) | FEAT_ASIMDHP |
//! | `fmlal v.4s, v.4h` (`dot_f16_neon`) | `+fhm` (LLVM `fp16fml`) | FEAT_ASIMDFHM |
//!
//! A consumer that wants the crate to build therefore has to pass
//! `-C target-feature=+fp16`, and that turns the runtime probe into a
//! constant `true`. On a CPU without half-precision arithmetic -- a Kirin
//! 970's Cortex-A53/A72, for instance -- the first `fmla` is then a SIGILL.
//! The guard that was supposed to prevent exactly that was short-circuited
//! by the very flag the consumer had to pass to make the crate compile.
//!
//! So this module asks the hardware instead: `AT_HWCAP` (Linux, Android),
//! `sysctlbyname` (macOS) and `std`'s own probe (the rest) say what the CPU
//! actually has, and no compile-time option can change that.
//!
//! The conversions are *not* in this list: `vcvt` (`fcvt`/`fcvtl` between f16
//! and f32) is ARMv8-A baseline -- A64's floating-point conversion set covers
//! half precision, and stdarch's aarch64 `vcvt_f32_f16` only claims `neon`.
//! The paths that use them ([`crate::ops::float`],
//! [`crate::ops::activation::gelu`], [`crate::ops::kernel::f16`]) therefore
//! need no FP16 gate.

use std::sync::OnceLock;

/// `AT_HWCAP`'s `fphp` bit: FEAT_FP16 (half precision).
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
const HWCAP_FPHP: u64 = 1 << 9;
/// `AT_HWCAP`'s `asimdhp` bit: FEAT_ASIMDHP (vector half-precision arithmetic).
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
const HWCAP_ASIMDHP: u64 = 1 << 10;
/// `AT_HWCAP`'s `asimdfhm` bit: FEAT_ASIMDFHM (half-precision multiply-add).
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
const HWCAP_ASIMDFHM: u64 = 1 << 23;

/// What this machine can do with half precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fp16Caps {
    /// FEAT_FP16: half-precision conversion and scalar arithmetic.
    pub fp16: bool,
    /// FEAT_ASIMDHP: vector half-precision arithmetic (`fmla .8h`).
    pub simd: bool,
    /// FEAT_ASIMDFHM: half-precision multiply-add (`fmlal`).
    pub fml: bool,
}

impl Fp16Caps {
    /// The answer when the hardware cannot be asked.
    const NONE: Fp16Caps = Fp16Caps {
        fp16: false,
        simd: false,
        fml: false,
    };

    /// Read the capabilities out of an `AT_HWCAP` word.
    #[cfg(any(
        all(
            target_arch = "aarch64",
            any(target_os = "linux", target_os = "android")
        ),
        test
    ))]
    fn from_hwcap(hwcap: u64) -> Fp16Caps {
        let fp16 = hwcap & HWCAP_FPHP != 0;
        // FEAT_FHM implies FEAT_FP16, so the multiply-add needs both.
        let fml = fp16 && hwcap & HWCAP_ASIMDFHM != 0;
        Fp16Caps {
            fp16,
            simd: hwcap & HWCAP_ASIMDHP != 0,
            fml,
        }
    }
}

/// Does this machine have hardware support for half precision?
///
/// On aarch64 that is FEAT_FP16, on x86_64 it is F16C; every other
/// architecture answers `false`.
///
/// This is a *performance* hint, not a safety gate: the F16 paths fall back
/// to scalar code when the hardware cannot run them, so an F16 KV cache is
/// always safe -- just not always fast. It used to be a safety gate as well,
/// and a wrong one: with `-C target-feature=+fp16` the probe it leaned on
/// answered `true` on hardware that has no half-precision arithmetic at all
/// (see the module docs).
///
/// ```
/// let has_fp16 = rust_model_inference::cpu_has_fp16();
/// println!("this machine has half precision: {has_fp16}");
/// ```
pub fn cpu_has_fp16() -> bool {
    caps().fp16
}

/// The instruction set family that determines which F16 KV path is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvCpuArchitecture {
    Aarch64,
    X86,
    Other,
}

/// Hardware facts that affect the *actual* F16 KV cache path.
///
/// Half-precision support alone is not enough to make F16 KV the automatic
/// choice:
///
/// * On aarch64, f16<->f32 conversion is part of the AArch64 baseline, while
///   the F16 dot reduction needs FEAT_ASIMDHP (`ggml-f16-dot-parity`) or
///   FEAT_ASIMDFHM (the default `fmlal` path).
/// * On x86_64, F16C is the hardware half-precision conversion capability.
///   The conversion kernels additionally need AVX (VEX encoding), and the F16
///   dot kernels need AVX2 + FMA as well.
///
/// `KvFormat::for_this_cpu()` therefore chooses F16 only when both conversion
/// and the compiled dot path are vectorized. Otherwise it keeps F32, avoiding
/// a slower scalar F16 path. The fields are injectable so the selection table
/// can be tested for every architecture on one host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvFormatCapabilities {
    pub architecture: KvCpuArchitecture,
    /// The AArch64 NEON baseline is available.
    pub neon: bool,
    /// The accelerated F16 dot assembly is compiled for little-endian aarch64.
    pub little_endian: bool,
    /// FEAT_FP16 on aarch64; F16C on x86_64.
    pub half_precision: bool,
    /// FEAT_ASIMDHP: vector half-precision arithmetic.
    pub vector_half_precision: bool,
    /// FEAT_ASIMDFHM: half-to-f32 fused multiply-add (`fmlal`).
    pub half_precision_fma: bool,
    /// AVX: required by the VEX-encoded F16C conversion instructions.
    pub avx: bool,
    /// AVX2 + FMA: required by the x86_64 F16 dot kernels.
    pub avx2_fma: bool,
    /// The compiled crate uses `fmla .8h` instead of `fmlal`.
    pub ggml_f16_dot_parity: bool,
}

impl KvFormatCapabilities {
    pub(crate) fn select_kv_format(self) -> crate::core::scratchpad::KvFormat {
        use crate::core::scratchpad::KvFormat;

        let use_f16 = match self.architecture {
            KvCpuArchitecture::Aarch64 => {
                let dot_accelerated = if self.ggml_f16_dot_parity {
                    self.vector_half_precision
                } else {
                    self.half_precision_fma
                };
                self.neon && self.little_endian && self.half_precision && dot_accelerated
            }
            KvCpuArchitecture::X86 => self.half_precision && self.avx && self.avx2_fma,
            KvCpuArchitecture::Other => false,
        };
        if use_f16 {
            KvFormat::F16
        } else {
            KvFormat::F32
        }
    }
}

fn current_kv_format_capabilities() -> KvFormatCapabilities {
    let fp16 = caps();
    let architecture = if cfg!(target_arch = "aarch64") {
        KvCpuArchitecture::Aarch64
    } else if cfg!(target_arch = "x86_64") {
        KvCpuArchitecture::X86
    } else {
        KvCpuArchitecture::Other
    };
    KvFormatCapabilities {
        architecture,
        neon: architecture == KvCpuArchitecture::Aarch64,
        little_endian: cfg!(target_endian = "little"),
        half_precision: fp16.fp16,
        vector_half_precision: fp16.simd,
        half_precision_fma: fp16.fml,
        avx: crate::ops::float::has_avx(),
        avx2_fma: crate::ops::float::has_avx2_fma_hardware(),
        ggml_f16_dot_parity: cfg!(feature = "ggml-f16-dot-parity"),
    }
}

/// Resolve the CPU-specific KV format once per process.
///
/// This is called while constructing options, never from token or layer loops.
/// The cached answer is always a concrete `F32` or `F16`, so the inference hot
/// path does not probe hardware or re-run the policy.
pub(crate) fn kv_format_for_this_cpu() -> crate::core::scratchpad::KvFormat {
    static FORMAT: OnceLock<crate::core::scratchpad::KvFormat> = OnceLock::new();
    *FORMAT.get_or_init(|| current_kv_format_capabilities().select_kv_format())
}

/// Can the vector half-precision arithmetic (`fmla .8h`) run here?
#[cfg(target_arch = "aarch64")]
pub(crate) fn has_fp16_simd() -> bool {
    caps().simd
}

/// Can the half-precision multiply-add (`fmlal`) run here?
#[cfg(target_arch = "aarch64")]
pub(crate) fn has_fp16_fml() -> bool {
    caps().fml
}

#[cfg(target_arch = "aarch64")]
fn caps() -> Fp16Caps {
    static CAPS: OnceLock<Fp16Caps> = OnceLock::new();
    *CAPS.get_or_init(platform_caps)
}

/// The kernel's answer: `AT_HWCAP`, which no compile-time option can change.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn platform_caps() -> Fp16Caps {
    // SAFETY: `getauxval` takes an auxiliary-vector selector and returns the
    // value the kernel put there. `AT_HWCAP` is a valid selector, and the
    // function has no other preconditions.
    let hwcap = unsafe { getauxval(AT_HWCAP) };
    if hwcap != 0 {
        return Fp16Caps::from_hwcap(hwcap);
    }
    // `getauxval` can come back empty (an old libc, or a sandbox that hides
    // the auxiliary vector). `/proc/cpuinfo` names the same capabilities, so
    // read that instead -- and if that fails too, answer "no": the scalar
    // path is always correct.
    cpuinfo_caps().unwrap_or(Fp16Caps::NONE)
}

/// Apple's own answers: macOS has no auxiliary vector, so `sysctlbyname` is
/// the way to ask about the half-precision extensions. These are the same two
/// names `std` reads, so the answer matches what `std`'s macro would say --
/// except that `std`'s macro is a constant `true` once `+fp16` is on the
/// command line.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn platform_caps() -> Fp16Caps {
    let mut caps = Fp16Caps::NONE;
    caps.fp16 = sysctl_flag(c"hw.optional.arm.FEAT_FP16");
    // std has no separate probe for FEAT_ASIMDHP, and FEAT_FP16 implies it:
    // std's own rule is "if half-floats are supported, [AdvSIMD] also
    // requires half-float support".
    caps.simd = caps.fp16;
    caps.fml = sysctl_flag(c"hw.optional.arm.FEAT_FHM");
    caps
}

/// The platforms that are left: FreeBSD, OpenBSD, Windows.
///
/// `std`'s probe knows the answer there (FreeBSD and OpenBSD read the
/// auxiliary vector, Windows has no half-precision feature at all), but only
/// as long as the compile-time flags stay off -- with `+fp16` or `+fhm` the
/// macro is a constant `true` and cannot serve as evidence. So the
/// compile-time-poisoned case answers "no" and takes the scalar path.
#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "linux", target_os = "android", target_os = "macos"))
))]
fn platform_caps() -> Fp16Caps {
    if cfg!(target_feature = "fp16") || cfg!(target_feature = "fhm") {
        return Fp16Caps::NONE;
    }
    let fp16 = std::arch::is_aarch64_feature_detected!("fp16");
    Fp16Caps {
        fp16,
        // std has no separate probe for FEAT_ASIMDHP, and FEAT_FP16 implies
        // it: std's own rule is "if half-floats are supported, [AdvSIMD] also
        // requires half-float support".
        simd: fp16,
        fml: std::arch::is_aarch64_feature_detected!("fhm"),
    }
}

/// `AT_HWCAP` is entry 16 of the ELF auxiliary vector.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
const AT_HWCAP: u64 = 16;

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
unsafe extern "C" {
    /// The kernel's own answer about the CPU's capabilities.
    fn getauxval(kind: u64) -> u64;
}

/// The half-precision capabilities named by `/proc/cpuinfo`.
#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn cpuinfo_caps() -> Option<Fp16Caps> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    Some(caps_from_features(features_line(&text)?))
}

/// The `Features` line of a `/proc/cpuinfo` dump.
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
fn features_line(cpuinfo: &str) -> Option<&str> {
    cpuinfo.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if name.trim().eq_ignore_ascii_case("features") {
            Some(value.trim())
        } else {
            None
        }
    })
}

/// Read the half-precision capabilities out of a `Features` list.
#[cfg(any(
    all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ),
    test
))]
fn caps_from_features(features: &str) -> Fp16Caps {
    let has = |name: &str| features.split_whitespace().any(|f| f == name);
    let fp16 = has("fphp");
    Fp16Caps {
        fp16,
        simd: has("asimdhp"),
        // The kernel prints the multiply-add as `asimdfhm`.
        fml: fp16 && (has("asimdfhm") || has("fhm")),
    }
}

/// Read a boolean `sysctlbyname` flag, the way `std` does.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn sysctl_flag(name: &std::ffi::CStr) -> bool {
    use std::ffi::{c_int, c_void};

    extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> c_int;
    }

    let mut enabled: c_int = 0;
    let mut enabled_len: usize = std::mem::size_of::<c_int>();
    let enabled_ptr = &mut enabled as *mut c_int as *mut c_void;
    // SAFETY: `sysctlbyname` writes at most `enabled_len` bytes into
    // `enabled_ptr`, which is a valid `c_int` of exactly that size, and
    // `newp` is null with a zero length, so it writes nothing.
    let ret = unsafe {
        sysctlbyname(
            name.as_ptr(),
            enabled_ptr,
            &mut enabled_len,
            std::ptr::null_mut(),
            0,
        )
    };
    ret == 0 && enabled != 0
}

/// On x86_64 the half-precision story is F16C (`vcvtph2ps`), and there is no
/// vector half-precision arithmetic to gate.
#[cfg(target_arch = "x86_64")]
fn caps() -> Fp16Caps {
    static CAPS: OnceLock<Fp16Caps> = OnceLock::new();
    *CAPS.get_or_init(|| Fp16Caps {
        fp16: crate::ops::float::has_f16c(),
        ..Fp16Caps::NONE
    })
}

/// No other architecture has half-precision support in this crate.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn caps() -> Fp16Caps {
    Fp16Caps::NONE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hwcap_bits_map_to_the_documented_capabilities() {
        // FEAT_FP16 alone.
        let caps = Fp16Caps::from_hwcap(HWCAP_FPHP);
        assert!(caps.fp16);
        assert!(!caps.simd);
        assert!(!caps.fml);

        // FEAT_ASIMDHP alone: the vector arithmetic, but not the scalar half
        // precision.
        let caps = Fp16Caps::from_hwcap(HWCAP_ASIMDHP);
        assert!(!caps.fp16);
        assert!(caps.simd);
        assert!(!caps.fml);

        // FEAT_ASIMDFHM without FEAT_FP16: the multiply-add is not usable,
        // because FEAT_FHM implies FEAT_FP16.
        let caps = Fp16Caps::from_hwcap(HWCAP_ASIMDFHM);
        assert!(!caps.fml);

        // All three.
        let caps = Fp16Caps::from_hwcap(HWCAP_FPHP | HWCAP_ASIMDHP | HWCAP_ASIMDFHM);
        assert!(caps.fp16 && caps.simd && caps.fml);

        // Nothing: an ARMv8.0 CPU.
        let caps = Fp16Caps::from_hwcap(0);
        assert!(!caps.fp16 && !caps.simd && !caps.fml);
    }

    #[test]
    fn the_features_line_is_the_one_with_the_capability_names() {
        let cpuinfo = "processor\t: 0\nBogoMIPS\t: 38.40\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32\n\nprocessor\t: 1\n";
        let features = features_line(cpuinfo).expect("the Features line");
        assert!(features.starts_with("fp asimd"));
    }

    #[test]
    fn a_cpu_without_half_precision_has_none_of_it() {
        // The Features line of a Kirin 970.
        let features = "fp asimd evtstrm aes pmull sha1 sha2 crc32";
        let caps = caps_from_features(features);
        assert!(!caps.fp16);
        assert!(!caps.simd);
        assert!(!caps.fml);
    }

    #[test]
    fn a_cpu_with_half_precision_has_all_of_it() {
        let features =
            "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp asimddp asimdfhm";
        let caps = caps_from_features(features);
        assert!(caps.fp16);
        assert!(caps.simd);
        assert!(caps.fml);
    }

    #[test]
    fn the_multiply_add_needs_the_scalar_half_precision_too() {
        let features = "fp asimd asimdhp asimdfhm";
        let caps = caps_from_features(features);
        assert!(!caps.fp16);
        assert!(caps.simd);
        assert!(!caps.fml);
    }

    fn kv_caps(architecture: KvCpuArchitecture) -> KvFormatCapabilities {
        KvFormatCapabilities {
            architecture,
            neon: false,
            little_endian: true,
            half_precision: false,
            vector_half_precision: false,
            half_precision_fma: false,
            avx: false,
            avx2_fma: false,
            ggml_f16_dot_parity: false,
        }
    }

    #[test]
    fn arm_selects_f16_only_with_half_precision_and_an_accelerated_dot_path() {
        use crate::core::scratchpad::KvFormat;

        let mut caps = kv_caps(KvCpuArchitecture::Aarch64);
        caps.neon = true;
        caps.half_precision = true;
        caps.half_precision_fma = true;
        assert_eq!(caps.select_kv_format(), KvFormat::F16);

        caps.little_endian = false;
        assert_eq!(caps.select_kv_format(), KvFormat::F32);

        caps.little_endian = true;
        caps.half_precision = false;
        assert_eq!(caps.select_kv_format(), KvFormat::F32);

        caps.half_precision = true;
        caps.half_precision_fma = false;
        assert_eq!(caps.select_kv_format(), KvFormat::F32);

        caps.neon = false;
        caps.half_precision_fma = true;
        assert_eq!(caps.select_kv_format(), KvFormat::F32);
    }

    #[test]
    fn arm_parity_build_selects_the_dot_path_it_actually_compiles() {
        use crate::core::scratchpad::KvFormat;

        let mut caps = kv_caps(KvCpuArchitecture::Aarch64);
        caps.neon = true;
        caps.half_precision = true;
        caps.half_precision_fma = true;
        caps.ggml_f16_dot_parity = true;
        assert_eq!(
            caps.select_kv_format(),
            KvFormat::F32,
            "the parity build uses fmla .8h, not the available fmlal"
        );

        caps.half_precision_fma = false;
        caps.vector_half_precision = true;
        assert_eq!(caps.select_kv_format(), KvFormat::F16);
    }

    #[test]
    fn x86_selects_f16_only_when_conversion_and_dot_are_both_vectorized() {
        use crate::core::scratchpad::KvFormat;

        let mut caps = kv_caps(KvCpuArchitecture::X86);
        caps.half_precision = true;
        caps.avx = true;
        caps.avx2_fma = true;
        assert_eq!(caps.select_kv_format(), KvFormat::F16);

        caps.avx = false;
        assert_eq!(
            caps.select_kv_format(),
            KvFormat::F32,
            "F16C conversion needs AVX"
        );

        caps.avx = true;
        caps.avx2_fma = false;
        assert_eq!(
            caps.select_kv_format(),
            KvFormat::F32,
            "the F16 dot needs AVX2 + FMA"
        );

        caps.avx2_fma = true;
        caps.half_precision = false;
        assert_eq!(caps.select_kv_format(), KvFormat::F32);
    }

    #[test]
    fn unknown_architectures_stay_on_f32_even_when_every_flag_is_set() {
        use crate::core::scratchpad::KvFormat;

        let caps = KvFormatCapabilities {
            architecture: KvCpuArchitecture::Other,
            neon: true,
            little_endian: true,
            half_precision: true,
            vector_half_precision: true,
            half_precision_fma: true,
            avx: true,
            avx2_fma: true,
            ggml_f16_dot_parity: false,
        };
        assert_eq!(caps.select_kv_format(), KvFormat::F32);
    }

    #[test]
    fn the_public_cpu_choice_is_always_concrete() {
        use crate::core::scratchpad::KvFormat;

        assert!(matches!(
            kv_format_for_this_cpu(),
            KvFormat::F32 | KvFormat::F16
        ));
    }

    /// The gate has to stay a runtime gate.
    ///
    /// `is_aarch64_feature_detected!("fp16")` is a constant `true` as soon as
    /// `+fp16` is on the command line, and `+fp16` is what the `fmla .8h`
    /// assembly needs to be assembled at all -- so using it here is exactly
    /// the bug this module exists to fix. It is a cheap thing to write
    /// again, so it is pinned by reading the source.
    #[test]
    fn the_half_precision_dispatch_does_not_use_a_compile_time_probe() {
        let dot = code_only(include_str!("dot.rs"));
        for probe in [
            "is_aarch64_feature_detected!(\"fp16\")",
            "is_aarch64_feature_detected!(\"fhm\")",
        ] {
            assert!(
                !dot.contains(probe),
                "`dot.rs` uses {probe}: that macro is a constant `true` when the \
                 feature is enabled at compile time, so it cannot guard the \
                 half-precision assembly"
            );
        }
    }
}

/// The source without its comments: a comment may *mention* the macro to
/// explain why it is not used.
#[cfg(test)]
fn code_only(source: &str) -> String {
    let mut code = String::with_capacity(source.len());
    for line in source.lines() {
        let text = match line.find("//") {
            Some(at) => &line[..at],
            None => line,
        };
        code.push_str(text);
        code.push('\n');
    }
    code
}

/// The probe and `std`'s macro have to answer the same question -- except
/// when `std`'s macro is short-circuited by a compile-time feature, which is
/// the whole reason [`crate::ops::capability`] exists.
#[cfg(all(test, target_arch = "aarch64"))]
mod arm_tests {
    use super::*;

    #[test]
    fn the_probe_agrees_with_the_std_macro_when_the_macro_is_honest() {
        if cfg!(target_feature = "fp16") || cfg!(target_feature = "fhm") {
            // `is_aarch64_feature_detected!` is a constant `true` here, so it
            // says nothing about the hardware.
            return;
        }
        assert_eq!(
            cpu_has_fp16(),
            std::arch::is_aarch64_feature_detected!("fp16"),
            "the runtime probe and std's macro disagree about FEAT_FP16"
        );
    }
}
