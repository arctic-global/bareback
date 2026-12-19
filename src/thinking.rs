use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

#[derive(Debug, PartialEq)]
pub struct Thinking {
    pub effort: &'static str,
    pub preserve: bool,
    // Whether the request named a reasoning_effort.
    pub given: bool,
}

impl Thinking {
    pub fn enabled(&self) -> bool {
        self.effort != "off"
    }
    pub fn parse(j: &Value) -> Result<Self> {
        let nested = &j["chat_template_kwargs"];
        ensure!(
            nested.is_null() || nested.is_object(),
            "chat_template_kwargs must be an object"
        );
        let setting = |key: &str| -> Result<&Value> {
            let (a, b) = (&j[key], &nested[key]);
            ensure!(
                a.is_null() || b.is_null() || a == b,
                "conflicting {key} values"
            );
            Ok(if a.is_null() { b } else { a })
        };
        let flag = |key: &str| -> Result<Option<bool>> {
            let v = setting(key)?;
            if v.is_null() {
                Ok(None)
            } else {
                Ok(Some(
                    v.as_bool()
                        .with_context(|| format!("{key} must be a boolean"))?,
                ))
            }
        };
        let enable = flag("enable_thinking")?;
        let level = setting("reasoning_effort")?;
        let effort = match level.as_str() {
            None if level.is_null() => {
                if enable == Some(true) {
                    "high"
                } else {
                    "off"
                }
            }
            Some("off" | "none") => "off",
            Some("low") => "low",
            Some("medium") => "medium",
            Some("high") => "high",
            Some("xhigh" | "max") => "xhigh",
            _ => bail!("reasoning_effort must be none, off, low, medium, high, xhigh or max"),
        };
        ensure!(
            enable.is_none_or(|b| b == (effort != "off")),
            "enable_thinking conflicts with reasoning_effort"
        );
        Ok(Self {
            effort,
            given: !level.is_null(),
            preserve: flag("preserve_thinking")?.unwrap_or(true),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn opt_in() {
        for j in [
            json!({}),
            json!({"reasoning_effort":"none"}),
            json!({"enable_thinking":false}),
        ] {
            assert!(!Thinking::parse(&j).unwrap().enabled());
        }
        for mode in ["low", "high", "xhigh"] {
            assert_eq!(
                Thinking::parse(&json!({"reasoning_effort":mode}))
                    .unwrap()
                    .effort,
                mode
            );
        }
        assert_eq!(
            Thinking::parse(
                &json!({"chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":false}})
            )
            .unwrap(),
            Thinking {
                effort: "high",
                preserve: false,
                given: false
            }
        );
        assert!(
            Thinking::parse(&json!({"enable_thinking":false,"reasoning_effort":"high"})).is_err()
        );
    }
}
