//! C ABI for u-numflow — JSON in, JSON out.
//!
//! Every entry point takes one NUL-terminated JSON request and writes one JSON
//! body to `*result_ptr`, which the caller releases with
//! [`unumflow_free_string`]. The returned status is:
//!
//! | Status | Meaning |
//! |---|---|
//! | `0` | success — the body is the result |
//! | `-1` | a null pointer argument (no body) |
//! | `-2` | the request is not JSON of the expected shape |
//! | `-3` | the request was refused (a parameter out of range, an unknown distribution, a reversed interval, …) |
//! | `-4` | internal panic |
//!
//! A non-zero status other than `-1` comes with an error body
//! `{"error": "<readable text>", "code": "<stable reason>", ...}`; `code` and
//! the fields beside it (`parameter`, `index`, `min`, `max`, `got`,
//! `expected`) are the same the WebAssembly binding puts on its thrown
//! `Error` — both are built by `crate::wire`.
//!
//! Requests and results:
//!
//! | Function | Request | Result |
//! |---|---|---|
//! | `unumflow_distribution_moments` | `{distribution}` | `{"mean", "variance"}` |
//! | `unumflow_distribution_cdf` | `{distribution, x}` | `{"value"}` |
//! | `unumflow_distribution_quantile` | `{distribution, p}` | `{"value"}` |
//! | `unumflow_distribution_sample` | `{distribution, n, seed}` | `{"values": [...]}` |
//! | `unumflow_median` | `{data}` | `{"value"}` |
//! | `unumflow_quantiles` | `{data, probabilities}` | `{"values": [...]}` (R-7) |
//! | `unumflow_interval_normalize` | `{intervals}` | `{"intervals": [[s, e], ...]}` |
//! | `unumflow_interval_measure` | `{intervals}` | `{"value"}` |
//! | `unumflow_interval_contains` | `{intervals, t}` | `{"value": bool}` |
//! | `unumflow_interval_union` / `_intersection` / `_difference` | `{a, b}` | `{"intervals": ...}` |
//! | `unumflow_unit_convert` / `_convert_difference` | `{value, from, to, definitions?}` | `{"value"}` |
//! | `unumflow_unit_info` | `{unit, definitions?}` | `{"dimension", "exponents", "scale", "offset"}` |
//!
//! `distribution` is `{"kind": "weibull", "shape": 2, "scale": 10}` — the
//! same specification as the WebAssembly `DistributionSpec`. `definitions` is
//! `[{"symbol": "cal_IT", "unit": "J", "factor": 4.1868}, ...]` — units the
//! caller adds to the SI for that request (`factor` default 1, `offset` 0).

use std::ffi::{CStr, CString};
use std::panic;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::collections::IntervalSet;
use crate::wire::{
    all_within_range, check_finite, check_kind, check_probability, convert_units,
    distribution_refusal, interval_set_from, sample_median, sample_quantiles, unit_at, units_from,
    whole, within_range, Code, Distribution, DistributionSpec, Field, Refusal, UnitDefinitionSpec,
    UnitInfo,
};

const ERR_NULL: i32 = -1;
const ERR_PARSE: i32 = -2;
const ERR_REFUSED: i32 = -3;
const ERR_PANIC: i32 = -4;

// ── Transport ─────────────────────────────────────────────────────────────

/// A request that could not be answered: the status and the refusal to write.
struct Failure(i32, Refusal);

fn malformed(parameter: &'static str, message: String) -> Failure {
    Failure(
        ERR_PARSE,
        Refusal {
            code: Code::MalformedInput,
            message,
            fields: vec![("parameter", Field::Str(parameter))],
        },
    )
}

fn refused(r: Refusal) -> Failure {
    Failure(ERR_REFUSED, r)
}

fn field_json(f: Field) -> Value {
    match f {
        Field::Num(n) => json!(n),
        Field::Str(s) => json!(s),
        Field::Path(s) => json!(s),
        Field::List(names) => json!(names),
        Field::Null => Value::Null,
    }
}

// ── Responses ─────────────────────────────────────────────────────────────
//
// Each answer is a typed value, made JSON by `out` -- never assembled with
// `json!`: a non-finite number there turns into `null` before anything can
// look at it, in a field the caller reads as a number. In a test build `out`
// fails on one instead, so every test that reaches a response checks it.

#[derive(Serialize)]
struct Moments {
    mean: f64,
    variance: f64,
}

#[derive(Serialize)]
struct Number {
    value: f64,
}

#[derive(Serialize)]
struct Numbers {
    values: Vec<f64>,
}

#[derive(Serialize)]
struct Flag {
    value: bool,
}

#[derive(Serialize)]
struct Pieces {
    intervals: Vec<[f64; 2]>,
}

fn out<T: Serialize>(value: &T) -> Result<Value, Failure> {
    #[cfg(test)]
    crate::finite_out::assert_finite(value);
    Ok(serde_json::to_value(value).expect("a response serializes"))
}

/// Writes `value` as JSON to `*result_ptr`; `-1` if `result_ptr` is null.
fn write_json(result_ptr: *mut *mut libc::c_char, value: &Value) -> i32 {
    if result_ptr.is_null() {
        return ERR_NULL;
    }
    // serde_json never writes an interior NUL: it escapes U+0000 as \u0000.
    let text = CString::new(value.to_string()).expect("JSON text has no interior NUL");
    unsafe { *result_ptr = text.into_raw() };
    0
}

/// Runs `body` on the request text, writing its result or its refusal.
fn handle(
    request_json: *const libc::c_char,
    result_ptr: *mut *mut libc::c_char,
    body: impl FnOnce(&str) -> Result<Value, Failure> + panic::UnwindSafe,
) -> i32 {
    if !result_ptr.is_null() {
        unsafe { *result_ptr = std::ptr::null_mut() };
    }
    if request_json.is_null() || result_ptr.is_null() {
        return ERR_NULL;
    }
    let outcome = panic::catch_unwind(|| {
        let text = unsafe { CStr::from_ptr(request_json) }
            .to_str()
            .map_err(|_| malformed("request", "request: not valid UTF-8".to_string()))?;
        body(text)
    });
    let (status, value) = match outcome {
        Ok(Ok(value)) => (0, value),
        Ok(Err(Failure(status, r))) => (status, error_body(r)),
        Err(_) => (
            ERR_PANIC,
            json!({ "error": "internal panic", "code": "internal" }),
        ),
    };
    match write_json(result_ptr, &value) {
        0 => status,
        write_failure => write_failure,
    }
}

fn error_body(r: Refusal) -> Value {
    debug_assert!(
        r.fields_declared(),
        "{} refusal with an undeclared field",
        r.code.name()
    );
    let mut body = serde_json::Map::new();
    body.insert("error".into(), json!(r.message));
    body.insert("code".into(), json!(r.code.name()));
    for (k, v) in r.fields {
        body.insert(k.into(), field_json(v));
    }
    Value::Object(body)
}

/// Parses the request into `T`, refusing unknown or missing fields.
fn parse<T: DeserializeOwned>(text: &str) -> Result<T, Failure> {
    let refuse = |e: serde_json::Error| malformed("request", format!("request: {e}"));
    let mut de = serde_json::Deserializer::from_str(text);
    let request = T::deserialize(crate::objects_only::ObjectsOnly(&mut de)).map_err(refuse)?;
    de.end().map_err(refuse)?;
    Ok(request)
}

// ── Requests ──────────────────────────────────────────────────────────────

/// Reads `distribution` (checking `kind` before serde, so an unknown name is
/// `unknown_option` with the list) and builds it.
fn distribution(value: Value) -> Result<Distribution, Failure> {
    let kind = value.get("kind").and_then(Value::as_str).ok_or_else(|| {
        malformed(
            "distribution.kind",
            "distribution.kind: expected a string naming the distribution".to_string(),
        )
    })?;
    check_kind(kind).map_err(refused)?;
    let spec: DistributionSpec = serde_json::from_value(value)
        .map_err(|e| malformed("distribution", format!("distribution: {e}")))?;
    spec.build().map_err(|e| refused(distribution_refusal(e)))
}

fn intervals(parameter: &'static str, rows: Vec<Vec<f64>>) -> Result<IntervalSet<f64>, Failure> {
    interval_set_from(parameter, rows).map_err(refused)
}

fn pieces(set: &IntervalSet<f64>) -> Result<Value, Failure> {
    out(&Pieces {
        intervals: set.iter().map(|(s, e)| [s, e]).collect(),
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DistOnly {
    distribution: Value,
}

/// `{distribution, x}`. Each call's request has exactly the keys it reads, so
/// a `p` sent to the CDF is refused as unknown rather than ignored.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DistAtX {
    distribution: Value,
    #[serde(default)]
    x: Option<f64>,
}

/// `{distribution, p}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DistAtP {
    distribution: Value,
    #[serde(default)]
    p: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DistSample {
    distribution: Value,
    n: f64,
    seed: f64,
}

/// `{intervals}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct One {
    intervals: Vec<Vec<f64>>,
}

/// `{intervals, t}`: only `unumflow_interval_contains` reads a point, so
/// only its request has one.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OneAt {
    intervals: Vec<Vec<f64>>,
    #[serde(default)]
    t: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Two {
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
}

/// `{value, from, to, definitions?}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Convert {
    value: f64,
    from: String,
    to: String,
    #[serde(default)]
    definitions: Vec<UnitDefinitionSpec>,
}

/// `{data}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    data: Vec<f64>,
}

/// `{data, probabilities}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SampleAt {
    data: Vec<f64>,
    probabilities: Vec<f64>,
}

/// `{unit, definitions?}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Info {
    unit: String,
    #[serde(default)]
    definitions: Vec<UnitDefinitionSpec>,
}

fn required(name: &'static str, v: Option<f64>) -> Result<f64, Failure> {
    v.ok_or_else(|| malformed(name, format!("request: missing field `{name}`")))
}

// ── Exports ───────────────────────────────────────────────────────────────

macro_rules! export {
    ($(#[$doc:meta])* $name:ident, |$text:ident| $body:expr) => {
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// `request_json` must be null or point to a NUL-terminated string, and
        /// `result_ptr` must be null or valid for writing one pointer. A string
        /// written there is owned by the caller and must be released with
        /// [`unumflow_free_string`].
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            request_json: *const libc::c_char,
            result_ptr: *mut *mut libc::c_char,
        ) -> i32 {
            handle(request_json, result_ptr, |$text: &str| $body)
        }
    };
}

export!(
    /// Mean and variance of `distribution` — also the way to validate one.
    unumflow_distribution_moments,
    |text| {
        let r: DistOnly = parse(text)?;
        let d = distribution(r.distribution)?;
        out(&Moments {
            mean: within_range("mean", d.mean()).map_err(refused)?,
            variance: within_range("variance", d.variance()).map_err(refused)?,
        })
    }
);

export!(
    /// `P(X ≤ x)`.
    unumflow_distribution_cdf,
    |text| {
        let r: DistAtX = parse(text)?;
        let d = distribution(r.distribution)?;
        let x = required("x", r.x)?;
        check_finite("x", x).map_err(refused)?;
        out(&Number { value: d.cdf(x) })
    }
);

export!(
    /// `P(X > x)`, the upper tail formed directly: `1 − cdf` is 0 where the CDF
    /// is within 1e-16 of 1, and this is still a number to relative precision.
    unumflow_distribution_survival,
    |text| {
        let r: DistAtX = parse(text)?;
        let d = distribution(r.distribution)?;
        let x = required("x", r.x)?;
        check_finite("x", x).map_err(refused)?;
        out(&Number {
            value: d.survival(x),
        })
    }
);

export!(
    /// The `x` with `P(X ≤ x) = p`, for `p` strictly inside (0, 1).
    unumflow_distribution_quantile,
    |text| {
        let r: DistAtP = parse(text)?;
        let d = distribution(r.distribution)?;
        let p = required("p", r.p)?;
        check_probability(p).map_err(refused)?;
        out(&Number {
            value: within_range("quantile", d.quantile(p)).map_err(refused)?,
        })
    }
);

export!(
    /// `n` variates, reproducible from `seed` (a whole number in `[0, 2⁵³]`).
    /// A fraction is `malformed_input`, a whole number out of range (a
    /// negative one included) `parameter_out_of_range`.
    unumflow_distribution_sample,
    |text| {
        let r: DistSample = parse(text)?;
        let d = distribution(r.distribution)?;
        let n = whole("n", r.n, u32::MAX as f64).map_err(refused)? as usize;
        let seed = whole("seed", r.seed, 9_007_199_254_740_992.0).map_err(refused)? as u64;
        out(&Numbers {
            values: all_within_range("values", d.sample_n(n, seed)).map_err(refused)?,
        })
    }
);

export!(
    /// The median of the sample `data` (even length: the mean of the middle
    /// two).
    unumflow_median,
    |text| {
        let r: Sample = parse(text)?;
        out(&Number {
            value: sample_median(r.data).map_err(refused)?,
        })
    }
);

export!(
    /// The sample quantiles of `data` at each of `probabilities` (R-7, the
    /// default of R, NumPy and Excel), in the order asked.
    unumflow_quantiles,
    |text| {
        let r: SampleAt = parse(text)?;
        out(&Numbers {
            values: sample_quantiles(r.data, &r.probabilities).map_err(refused)?,
        })
    }
);

export!(
    /// The union of `intervals` in normal form.
    unumflow_interval_normalize,
    |text| {
        let r: One = parse(text)?;
        pieces(&intervals("intervals", r.intervals)?)
    }
);

export!(
    /// Total length of the union of `intervals`.
    unumflow_interval_measure,
    |text| {
        let r: One = parse(text)?;
        out(&Number {
            value: intervals("intervals", r.intervals)?.measure(),
        })
    }
);

export!(
    /// Whether `t` lies in the union of `intervals` (half-open).
    unumflow_interval_contains,
    |text| {
        let r: OneAt = parse(text)?;
        let t = required("t", r.t)?;
        out(&Flag {
            value: intervals("intervals", r.intervals)?.contains(t),
        })
    }
);

export!(
    /// Points in `a` or `b`.
    unumflow_interval_union,
    |text| {
        let r: Two = parse(text)?;
        pieces(&intervals("a", r.a)?.union(&intervals("b", r.b)?))
    }
);

export!(
    /// Points in both `a` and `b`.
    unumflow_interval_intersection,
    |text| {
        let r: Two = parse(text)?;
        pieces(&intervals("a", r.a)?.intersection(&intervals("b", r.b)?))
    }
);

export!(
    /// Points in `a` but not in `b`.
    unumflow_interval_difference,
    |text| {
        let r: Two = parse(text)?;
        pieces(&intervals("a", r.a)?.difference(&intervals("b", r.b)?))
    }
);

export!(
    /// A reading `value` in `from`, in `to` (20 `Cel` is 293.15 `K`).
    unumflow_unit_convert,
    |text| {
        let r: Convert = parse(text)?;
        let value =
            convert_units(r.value, &r.from, &r.to, &r.definitions, false).map_err(refused)?;
        out(&Number { value })
    }
);

export!(
    /// An amount of change `value` in `from`, in `to` (a rise of 20 `Cel` is
    /// a rise of 20 `K`).
    unumflow_unit_convert_difference,
    |text| {
        let r: Convert = parse(text)?;
        let value =
            convert_units(r.value, &r.from, &r.to, &r.definitions, true).map_err(refused)?;
        out(&Number { value })
    }
);

export!(
    /// What the unit expression `unit` stands for.
    unumflow_unit_info,
    |text| {
        let r: Info = parse(text)?;
        let units = units_from(&r.definitions).map_err(refused)?;
        let info = UnitInfo::from(unit_at(&units, &r.unit, "unit").map_err(refused)?);
        out(&info)
    }
);

/// Releases a string this library wrote.
///
/// # Safety
///
/// `ptr` must be null or a string returned by this library that has not
/// already been released.
#[no_mangle]
pub unsafe extern "C" fn unumflow_free_string(ptr: *mut libc::c_char) {
    if !ptr.is_null() {
        unsafe { drop(CString::from_raw(ptr)) };
    }
}

/// Every refusal `code` this library answers with, and the fields beside
/// each, as JSON: `{"refusals": [{"code", "fields"}], "violations": []}` --
/// built from the table the refusals are made from, so a caller that
/// translates codes can check its list against the library's. Release it with
/// [`unumflow_free_string`].
#[no_mangle]
pub extern "C" fn unumflow_codes() -> *mut libc::c_char {
    let json = serde_json::to_string(&crate::wire::code_catalog()).expect("codes serialize");
    CString::new(json)
        .expect("JSON has no interior NUL")
        .into_raw()
}

/// The library version; release it with [`unumflow_free_string`].
#[no_mangle]
pub extern "C" fn unumflow_version() -> *mut libc::c_char {
    CString::new(env!("CARGO_PKG_VERSION"))
        .expect("version string has no interior NUL")
        .into_raw()
}

// ── Tests ─────────────────────────────────────────────────────────────────
//
// These call the exported symbols as a C caller does, so they pin the wire
// contract: a C string in, a status and a JSON body out.

#[cfg(test)]
mod tests {
    use super::*;

    type Export = unsafe extern "C" fn(*const libc::c_char, *mut *mut libc::c_char) -> i32;

    fn call(f: Export, request: &str) -> (i32, Value) {
        let request = CString::new(request).expect("no interior NUL");
        let mut out: *mut libc::c_char = std::ptr::null_mut();
        let status = unsafe { f(request.as_ptr(), &mut out) };
        assert!(!out.is_null(), "every status but -1 comes with a body");
        let body = unsafe { CStr::from_ptr(out) }.to_str().unwrap().to_owned();
        unsafe { unumflow_free_string(out) };
        (status, serde_json::from_str(&body).expect("body is JSON"))
    }

    #[test]
    fn a_request_is_an_object() {
        let fields_in_order = r#"[{"kind": "chi_squared", "k": 4}, 0.95]"#;
        let (s, b) = call(unumflow_distribution_quantile, fields_in_order);
        assert_eq!(s, ERR_PARSE, "{b}");
        assert_eq!(b["code"], "malformed_input", "{b}");
    }

    #[test]
    fn distribution_round_trip() {
        let chi = r#"{"distribution": {"kind": "chi_squared", "k": 4}, "p": 0.95}"#;
        let (s, b) = call(unumflow_distribution_quantile, chi);
        assert_eq!(s, 0, "{b}");
        let q = b["value"].as_f64().unwrap();
        assert!((q - 9.487_729).abs() < 1e-5);

        let (s, b) = call(
            unumflow_distribution_cdf,
            &format!(r#"{{"distribution": {{"kind": "chi_squared", "k": 4}}, "x": {q}}}"#),
        );
        assert_eq!(s, 0, "{b}");
        assert!((b["value"].as_f64().unwrap() - 0.95).abs() < 1e-9);

        // The upper tail is a number where `1 − cdf` is 0: Φ(−10) = 7.62e-24.
        let (s, b) = call(
            unumflow_distribution_survival,
            r#"{"distribution": {"kind": "normal", "mu": 0, "sigma": 1}, "x": 10}"#,
        );
        assert_eq!(s, 0, "{b}");
        assert!((b["value"].as_f64().unwrap() / 7.619_853_024_160_527e-24 - 1.0).abs() < 1e-12);

        let (s, b) = call(
            unumflow_distribution_moments,
            r#"{"distribution": {"kind": "gamma", "shape": 3, "rate": 2}}"#,
        );
        assert_eq!(
            (s, b["mean"].as_f64(), b["variance"].as_f64()),
            (0, Some(1.5), Some(0.75))
        );

        let req = r#"{"distribution": {"kind": "weibull", "shape": 2, "scale": 100}, "n": 4, "seed": 42}"#;
        let (s, a) = call(unumflow_distribution_sample, req);
        let (_, b) = call(unumflow_distribution_sample, req);
        assert_eq!(s, 0);
        assert_eq!(a["values"].as_array().unwrap().len(), 4);
        assert_eq!(a, b, "same seed, same values");
    }

    #[test]
    fn sample_statistics() {
        let (s, b) = call(unumflow_median, r#"{"data": [4, 1, 3, 2]}"#);
        assert_eq!((s, b["value"].as_f64()), (0, Some(2.5)), "{b}");
        let (s, b) = call(unumflow_median, r#"{"data": [5, 1, 9]}"#);
        assert_eq!((s, b["value"].as_f64()), (0, Some(5.0)), "{b}");

        // R-7 on 1..=10: h = 9p. NumPy np.quantile([1..10], [0, .1, .25, .5, .9, 1])
        // = [1, 1.9, 3.25, 5.5, 9.1, 10].
        let (s, b) = call(
            unumflow_quantiles,
            r#"{"data": [10, 1, 9, 2, 8, 3, 7, 4, 6, 5], "probabilities": [0, 0.1, 0.25, 0.5, 0.9, 1]}"#,
        );
        assert_eq!(s, 0, "{b}");
        let got: Vec<f64> = b["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        for (g, want) in got.iter().zip([1.0, 1.9, 3.25, 5.5, 9.1, 10.0]) {
            assert!((g - want).abs() < 1e-12, "{got:?}");
        }
        let (s, b) = call(unumflow_quantiles, r#"{"data": [1], "probabilities": []}"#);
        assert_eq!((s, &b["values"]), (0, &json!([])));
    }

    #[test]
    fn sample_statistics_refusals() {
        let (s, b) = call(unumflow_median, r#"{"data": []}"#);
        assert_eq!(s, ERR_REFUSED);
        assert_eq!(
            (&b["code"], &b["parameter"]),
            (&json!("empty_input"), &json!("data"))
        );

        let (s, b) = call(
            unumflow_quantiles,
            r#"{"data": [1, 2], "probabilities": [0.5, 1.5]}"#,
        );
        assert_eq!(s, ERR_REFUSED);
        assert_eq!(b["code"], json!("parameter_out_of_range"));
        assert_eq!(b["parameter"], json!("probabilities[1]"));
        assert_eq!(
            (&b["min"], &b["max"], &b["got"]),
            (&json!(0.0), &json!(1.0), &json!(1.5))
        );

        let (s, b) = call(
            unumflow_quantiles,
            r#"{"data": [], "probabilities": [0.5]}"#,
        );
        assert_eq!((s, &b["code"]), (ERR_REFUSED, &json!("empty_input")));

        let (s, b) = call(unumflow_median, r#"{"data": [1, null]}"#);
        assert_eq!((s, &b["code"]), (ERR_PARSE, &json!("malformed_input")));
    }

    #[test]
    fn unit_round_trip() {
        let energy = r#""definitions": [
            {"symbol": "cal_IT", "unit": "J", "factor": 4.1868},
            {"symbol": "toe", "unit": "kcal_IT", "factor": 1e7},
            {"symbol": "Nm3", "unit": "m3"}
        ]"#;
        let (s, b) = call(
            unumflow_unit_convert,
            &format!(r#"{{"value": 1, "from": "Gcal_IT", "to": "GJ", {energy}}}"#),
        );
        assert_eq!(s, 0, "{b}");
        assert!((b["value"].as_f64().unwrap() - 4.1868).abs() < 1e-12);
        let (_, b) = call(
            unumflow_unit_convert,
            r#"{"value": 20, "from": "Cel", "to": "K"}"#,
        );
        assert!((b["value"].as_f64().unwrap() - 293.15).abs() < 1e-9);
        let (_, b) = call(
            unumflow_unit_convert_difference,
            r#"{"value": 20, "from": "Cel", "to": "K"}"#,
        );
        assert_eq!(b["value"], json!(20.0));
        let (s, b) = call(
            unumflow_unit_info,
            &format!(r#"{{"unit": "toe", {energy}}}"#),
        );
        assert_eq!(s, 0, "{b}");
        assert_eq!(b["dimension"], json!("kg.m2.s-2"));
        assert_eq!(b["exponents"], json!([2, 1, -2, 0, 0, 0, 0]));
        assert!((b["scale"].as_f64().unwrap() - 4.1868e10).abs() < 1.0);
        assert_eq!(b["offset"], json!(0.0));
    }

    #[test]
    fn unit_refusals_name_their_place() {
        let (s, b) = call(
            unumflow_unit_convert,
            r#"{"value": 1, "from": "m3", "to": "kg"}"#,
        );
        assert_eq!(s, ERR_REFUSED);
        assert_eq!(
            (&b["code"], &b["parameter"], &b["expected"], &b["got"]),
            (
                &json!("dimension_mismatch"),
                &json!("to"),
                &json!("m3"),
                &json!("kg")
            )
        );
        let (_, b) = call(
            unumflow_unit_convert,
            r#"{"value": 1, "from": "kW.hr", "to": "J"}"#,
        );
        assert_eq!(
            (&b["code"], &b["parameter"], &b["got"]),
            (&json!("unknown_unit"), &json!("from"), &json!("hr"))
        );
        let (_, b) = call(
            unumflow_unit_convert,
            r#"{"value": 1, "from": "kCel", "to": "K"}"#,
        );
        assert_eq!(
            (&b["code"], &b["parameter"]),
            (&json!("invalid_option"), &json!("from"))
        );
        let (_, b) = call(
            unumflow_unit_convert,
            r#"{"value": 1, "from": "m", "to": "m//s"}"#,
        );
        assert_eq!(
            (&b["code"], &b["parameter"]),
            (&json!("malformed_input"), &json!("to"))
        );
        let (_, b) = call(
            unumflow_unit_convert,
            r#"{"value": 1, "from": "m", "to": "m",
                "definitions": [{"symbol": "x", "unit": "m"}, {"symbol": "x", "unit": "s"}]}"#,
        );
        assert_eq!(
            (&b["code"], &b["parameter"], &b["id"], &b["index"]),
            (
                &json!("duplicate_id"),
                &json!("definitions[1].symbol"),
                &json!("x"),
                &json!(1.0)
            )
        );
        let (_, b) = call(
            unumflow_unit_info,
            r#"{"unit": "m", "definitions": [{"symbol": "x", "unit": "m", "factor": 0}]}"#,
        );
        assert_eq!(
            (&b["code"], &b["parameter"], &b["exclusive_min"], &b["got"]),
            (
                &json!("parameter_out_of_range"),
                &json!("definitions[0].factor"),
                &json!(0.0),
                &json!(0.0)
            )
        );
        let (_, b) = call(
            unumflow_unit_info,
            r#"{"unit": "m", "definitions": [{"symbol": "x", "unit": "later"}]}"#,
        );
        assert_eq!(
            (&b["code"], &b["parameter"], &b["got"]),
            (
                &json!("unknown_unit"),
                &json!("definitions[0].unit"),
                &json!("later")
            )
        );
        let (s, b) = call(
            unumflow_unit_convert,
            r#"{"value": 1, "from": "m", "to": "m", "definitions": [{"symbol": "x"}]}"#,
        );
        assert_eq!(
            (s, &b["code"], &b["parameter"]),
            (
                ERR_REFUSED,
                &json!("malformed_input"),
                &json!("definitions[0].unit")
            )
        );
        for (given, place) in [
            (r#""unit": "m""#, "unit"),
            (r#""factor": 2"#, "factor"),
            (r#""offset": 2"#, "offset"),
        ] {
            let (_, b) = call(
                unumflow_unit_info,
                &format!(
                    r#"{{"unit": "m", "definitions": [{{"symbol": "x", "independent": true, {given}}}]}}"#
                ),
            );
            assert_eq!(
                (&b["code"], &b["parameter"]),
                (
                    &json!("malformed_input"),
                    &json!(format!("definitions[0].{place}"))
                )
            );
        }
    }

    #[test]
    fn an_independent_unit_is_told_by_its_symbol() {
        let (s, b) = call(
            unumflow_unit_info,
            r#"{"unit": "m[iU]/L", "definitions": [{"symbol": "[iU]", "independent": true}]}"#,
        );
        assert_eq!(
            (s, &b["dimension"], &b["independent"]),
            (
                0,
                &json!("m-3.[iU]"),
                &json!([{ "symbol": "[iU]", "exponent": 1 }])
            )
        );
    }

    #[test]
    fn interval_round_trip() {
        let (s, b) = call(
            unumflow_interval_union,
            r#"{"a": [[0, 24]], "b": [[10, 30]]}"#,
        );
        assert_eq!((s, &b["intervals"]), (0, &json!([[0.0, 30.0]])));
        let (_, b) = call(
            unumflow_interval_difference,
            r#"{"a": [[0, 168]], "b": [[0, 30]]}"#,
        );
        assert_eq!(b["intervals"], json!([[30.0, 168.0]]));
        let (_, b) = call(
            unumflow_interval_measure,
            r#"{"intervals": [[0, 24], [10, 30]]}"#,
        );
        assert_eq!(b["value"], json!(30.0));
        let (_, b) = call(
            unumflow_interval_contains,
            r#"{"intervals": [[0, 1]], "t": 1}"#,
        );
        assert_eq!(b["value"], json!(false));
        let (_, b) = call(
            unumflow_interval_intersection,
            r#"{"a": [[0, 10]], "b": [[5, 20]]}"#,
        );
        assert_eq!(b["intervals"], json!([[5.0, 10.0]]));
        let (_, b) = call(
            unumflow_interval_normalize,
            r#"{"intervals": [[3, 4], [1, 3]]}"#,
        );
        assert_eq!(b["intervals"], json!([[1.0, 4.0]]));
    }

    #[test]
    fn refusals_carry_the_same_code_and_fields_as_webassembly() {
        let (s, b) = call(
            unumflow_distribution_cdf,
            r#"{"distribution": {"kind": "weibul", "shape": 1, "scale": 1}, "x": 1}"#,
        );
        assert_eq!((s, b["code"].as_str()), (-3, Some("unknown_option")), "{b}");
        assert_eq!(b["parameter"], "distribution.kind");
        assert_eq!(b["got"], "weibul");
        assert_eq!(b["expected"][0], "uniform", "the names, as a list: {b}");

        let (s, b) = call(
            unumflow_distribution_cdf,
            r#"{"distribution": {"kind": "normal", "mu": 0, "sigma": -1}, "x": 1}"#,
        );
        assert_eq!(
            (s, b["code"].as_str()),
            (-3, Some("parameter_out_of_range"))
        );
        // `sigma > 0`: the open end is `exclusive_min`, `min` and `max` are null.
        assert_eq!(
            b,
            json!({
                "error": b["error"],
                "code": "parameter_out_of_range",
                "parameter": "distribution.sigma",
                "min": null,
                "exclusive_min": 0.0,
                "max": null,
                "got": -1.0,
            })
        );

        let (s, b) = call(
            unumflow_distribution_cdf,
            r#"{"distribution": {"kind": "uniform", "min": 3, "max": 1}, "x": 1}"#,
        );
        // `max` must lie above `min`: a range whose open end is `min`.
        assert_eq!(s, -3);
        assert_eq!(
            b,
            serde_json::json!({
                "error": b["error"],
                "code": "parameter_out_of_range",
                "parameter": "distribution.max",
                "min": null,
                "exclusive_min": 3.0,
                "max": null,
                "got": 1.0,
            })
        );
        let (s, b) = call(
            unumflow_distribution_cdf,
            r#"{"distribution": {"kind": "triangular", "min": 0, "mode": 5, "max": 4}, "x": 1}"#,
        );
        assert_eq!(s, -3);
        assert_eq!(
            b,
            serde_json::json!({
                "error": b["error"],
                "code": "parameter_out_of_range",
                "parameter": "distribution.mode",
                "min": 0.0,
                "max": 4.0,
                "got": 5.0,
            })
        );

        let (s, b) = call(unumflow_interval_union, r#"{"a": [[0, 1]], "b": [[5, 3]]}"#);
        assert_eq!(
            (
                s,
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["index"].as_f64()
            ),
            (-3, Some("reversed_interval"), Some("b"), Some(0.0))
        );

        let (s, b) = call(unumflow_interval_measure, r#"{"intervals": [[0, 1], [2]]}"#);
        assert_eq!(
            (s, b["code"].as_str(), b["parameter"].as_str()),
            (-3, Some("malformed_input"), Some("intervals[1]"))
        );

        let (s, b) = call(
            unumflow_distribution_quantile,
            r#"{"distribution": {"kind": "normal", "mu": 0, "sigma": 1}, "p": 1}"#,
        );
        assert_eq!(
            (s, b["code"].as_str(), b["parameter"].as_str()),
            (-3, Some("parameter_out_of_range"), Some("p"))
        );
        // `0 < p < 1`: both ends open.
        assert_eq!(
            (
                b["min"].is_null(),
                b["exclusive_min"].as_f64(),
                b["max"].is_null(),
                b["exclusive_max"].as_f64(),
                b["got"].as_f64()
            ),
            (true, Some(0.0), true, Some(1.0), Some(1.0))
        );

        // A negative count is a range refusal, not a shape one; a closed range
        // keeps its shape: no `exclusive_*` keys.
        let (s, b) = call(
            unumflow_distribution_sample,
            r#"{"distribution": {"kind": "normal", "mu": 0, "sigma": 1}, "n": -1, "seed": 1}"#,
        );
        assert_eq!(s, -3, "{b}");
        assert_eq!(
            b,
            json!({
                "error": b["error"],
                "code": "parameter_out_of_range",
                "parameter": "n",
                "min": 0.0,
                "max": u32::MAX as f64,
                "got": -1.0,
            })
        );
        let (s, b) = call(
            unumflow_distribution_sample,
            r#"{"distribution": {"kind": "normal", "mu": 0, "sigma": 1}, "n": 2, "seed": -1}"#,
        );
        assert_eq!(
            (
                s,
                b["code"].as_str(),
                b["parameter"].as_str(),
                b["got"].as_f64()
            ),
            (-3, Some("parameter_out_of_range"), Some("seed"), Some(-1.0))
        );
        // A fraction is not a whole number: a shape refusal at its name.
        let (s, b) = call(
            unumflow_distribution_sample,
            r#"{"distribution": {"kind": "normal", "mu": 0, "sigma": 1}, "n": 2.5, "seed": 1}"#,
        );
        assert_eq!(
            b,
            json!({
                "error": "n must be a whole number, got 2.5",
                "code": "malformed_input",
                "parameter": "n",
            })
        );
        assert_eq!(s, -3);

        let (s, b) = call(unumflow_distribution_cdf, "not json");
        assert_eq!((s, b["code"].as_str()), (-2, Some("malformed_input")));
        let (s, b) = call(
            unumflow_distribution_cdf,
            r#"{"distribution": {"kind": "normal", "mu": 0, "sigma": 1}}"#,
        );
        assert_eq!((s, b["parameter"].as_str()), (-2, Some("x")));
        let (s, b) = call(
            unumflow_distribution_cdf,
            r#"{"distribution": {"kind": "normal", "mu": 0, "sigma": 1, "sd": 2}, "x": 0}"#,
        );
        assert_eq!((s, b["parameter"].as_str()), (-2, Some("distribution")));
    }

    #[test]
    fn null_pointers_are_refused_without_a_body() {
        let mut out: *mut libc::c_char = std::ptr::null_mut();
        assert_eq!(
            unsafe { unumflow_interval_measure(std::ptr::null(), &mut out) },
            -1
        );
        assert!(out.is_null());
        let req = CString::new("{}").unwrap();
        assert_eq!(
            unsafe { unumflow_interval_measure(req.as_ptr(), std::ptr::null_mut()) },
            -1
        );
    }

    #[test]
    fn a_call_refuses_the_key_of_another_call() {
        // The CDF reads `x` and the quantile `p`; neither takes the other's.
        // A key a call does not read is refused, not ignored.
        for (f, request, key) in [
            (
                unumflow_distribution_cdf as Export,
                r#"{"distribution": {"kind": "exponential", "rate": 1}, "x": 1, "p": 0.5}"#,
                "p",
            ),
            (
                unumflow_distribution_quantile,
                r#"{"distribution": {"kind": "exponential", "rate": 1}, "p": 0.5, "x": 1}"#,
                "x",
            ),
            // Only `contains` reads a point.
            (
                unumflow_interval_measure,
                r#"{"intervals": [[0, 1]], "t": 0.5}"#,
                "t",
            ),
            (
                unumflow_interval_normalize,
                r#"{"intervals": [[0, 1]], "t": 0.5}"#,
                "t",
            ),
        ] {
            let (s, b) = call(f, request);
            assert_eq!(
                (s, b["code"].as_str()),
                (-2, Some("malformed_input")),
                "{b}"
            );
            assert!(
                b["error"]
                    .as_str()
                    .unwrap()
                    .contains(&format!("unknown field `{key}`")),
                "{b}"
            );
        }
    }

    #[test]
    fn the_codes_are_the_wire_catalog() {
        let ptr = unumflow_codes();
        let json = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .expect("UTF-8")
            .to_owned();
        unsafe { unumflow_free_string(ptr) };
        let codes: crate::wire::Codes = serde_json::from_str(&json).expect("a catalog");
        assert_eq!(codes, crate::wire::code_catalog());
        assert!(codes.refusals.iter().any(|r| r.code == "value_not_finite"));
        assert!(codes.violations.is_empty());
    }

    #[test]
    fn version_is_the_crate_version() {
        let v = unumflow_version();
        let s = unsafe { CStr::from_ptr(v) }.to_str().unwrap().to_owned();
        unsafe { unumflow_free_string(v) };
        assert_eq!(s, env!("CARGO_PKG_VERSION"));
    }
}

#[cfg(test)]
mod request_keys;

#[cfg(test)]
mod degenerate_inputs;

#[cfg(test)]
mod distribution_extremes;
