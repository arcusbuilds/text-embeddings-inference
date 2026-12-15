use candle::{DType, Device, Result, Tensor, D};
use serde::Deserialize;

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f32,
    pub rope_type: String,
    #[serde(default)]
    pub factor: Option<f32>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub beta_fast: Option<f32>,
    #[serde(default)]
    pub beta_slow: Option<f32>,
    #[serde(default)]
    pub mscale: Option<f32>,
    #[serde(default)]
    pub mscale_all_dim: Option<f32>,
    #[serde(default)]
    pub attention_factor: Option<f32>,
    #[serde(default)]
    pub llama_4_scaling_beta: Option<f32>,
}

fn get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

impl RopeParameters {
    #[allow(dead_code)] // NOTE: As it's only used when `cuda` feature is enabled
    pub fn rope_scaling(&self) -> Result<Option<RopeScaling>> {
        if self.rope_type != "yarn" {
            return Ok(None);
        }
        let factor = self
            .factor
            .ok_or_else(|| candle::Error::Msg("YaRN rope_parameters requires `factor`".into()))?;
        let original_max_position_embeddings =
            self.original_max_position_embeddings.ok_or_else(|| {
                candle::Error::Msg(
                    "YaRN rope_parameters requires `original_max_position_embeddings`".into(),
                )
            })?;

        let attention_factor = match (self.attention_factor, self.mscale, self.mscale_all_dim) {
            (Some(af), _, _) => af,
            (None, Some(m), Some(m_all)) => get_mscale(factor, m) / get_mscale(factor, m_all),
            _ => get_mscale(factor, 1.0),
        };
        if (attention_factor - 1.0).abs() > 1e-6 {
            candle::bail!("YaRN attention_factor {attention_factor} != 1.0 is not supported");
        }

        Ok(Some(RopeScaling::Yarn {
            factor,
            original_max_position_embeddings,
            beta_fast: self.beta_fast.unwrap_or(32.0),
            beta_slow: self.beta_slow.unwrap_or(1.0),
        }))
    }
}

#[allow(dead_code)] // NOTE: As it's only used when `cuda` feature is enabled
pub fn llama_4_attn_scale(
    position: u32,
    beta: f32,
    original_max_position_embeddings: usize,
) -> f32 {
    1.0 + beta * (1.0 + (position as usize / original_max_position_embeddings) as f32).ln()
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum RopeScaling {
    Llama3 {
        #[serde(alias = "type")]
        rope_type: String,
        factor: f32,
        high_freq_factor: f32,
        low_freq_factor: f32,
        original_max_position_embeddings: usize,
    },
    Ntk {
        #[serde(alias = "type")]
        rope_type: String,
        factor: f32,
    },
    #[serde(skip_deserializing)]
    Yarn {
        factor: f32,
        original_max_position_embeddings: usize,
        beta_fast: f32,
        beta_slow: f32,
    },
}

pub fn get_inv_freqs(
    dim: usize,
    base: f32,
    device: &Device,
    rope_scaling: Option<&RopeScaling>,
) -> Result<Tensor> {
    let get_inv_freqs_inner = |dim: usize, base: f32, device: &Device| {
        let inv_freq: Vec<_> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        Tensor::from_vec(inv_freq, (1, inv_freq_len), device)
    };

    if let Some(rope_scaling) = rope_scaling {
        match rope_scaling {
            RopeScaling::Llama3 {
                rope_type: _,
                factor,
                high_freq_factor,
                low_freq_factor,
                original_max_position_embeddings,
            } => {
                let old_context_len = *original_max_position_embeddings as f32;
                let low_freq_wavelen = old_context_len / low_freq_factor;
                let high_freq_wavelen = old_context_len / high_freq_factor;

                let inv_freq: Vec<_> = (0..dim)
                    .step_by(2)
                    .map(|i| {
                        let freq_idx = i as f32 / dim as f32;
                        // Compute base inverse frequency
                        let inv_freq_base = 1.0 / base.powf(freq_idx);

                        // Compute wavelength from inverse frequency
                        let wavelen = 2.0 * std::f32::consts::PI / inv_freq_base;

                        // Apply Llama3 scaling logic
                        if wavelen < high_freq_wavelen {
                            // High frequency: no scaling
                            inv_freq_base
                        } else if wavelen > low_freq_wavelen {
                            // Low frequency: scale by factor
                            inv_freq_base / factor
                        } else {
                            // Medium frequency: smooth interpolation
                            let smooth_factor = (old_context_len / wavelen - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            let inv_freq_llama = inv_freq_base / factor;
                            (1.0 - smooth_factor) * inv_freq_llama + smooth_factor * inv_freq_base
                        }
                    })
                    .collect();
                let inv_freq_len = inv_freq.len();
                return Tensor::from_vec(inv_freq, (1, inv_freq_len), device);
            }
            RopeScaling::Ntk {
                rope_type: _,
                factor,
            } => {
                let inv_freqs = get_inv_freqs_inner(dim, base * factor, device)?;
                let s = factor.powf(2.0 / dim as f32) as f64;
                return inv_freqs / s;
            }
            RopeScaling::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
            } => {
                let (dim_f, base, factor) = (dim as f64, base as f64, *factor as f64);
                let orig = *original_max_position_embeddings as f64;
                let corr_dim = |rot: f64| {
                    dim_f * (orig / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln())
                };
                let low = corr_dim(*beta_fast as f64).floor().max(0.0);
                let mut high = corr_dim(*beta_slow as f64).ceil().min(dim_f - 1.0);
                if low == high {
                    high += 0.001;
                }

                let inv_freq: Vec<f32> = (0..dim / 2)
                    .map(|j| {
                        let pos_freq = base.powf(2.0 * j as f64 / dim_f);
                        let ramp = ((j as f64 - low) / (high - low)).clamp(0.0, 1.0);
                        ((1.0 / (factor * pos_freq)) * ramp + (1.0 / pos_freq) * (1.0 - ramp))
                            as f32
                    })
                    .collect();
                let inv_freq_len = inv_freq.len();
                return Tensor::from_vec(inv_freq, (1, inv_freq_len), device);
            }
        }
    }
    get_inv_freqs_inner(dim, base, device)
}

pub fn get_cos_sin(
    length: usize,
    inv_freqs: &Tensor,
    dtype: DType,
    repeat_freqs: bool,
) -> Result<(Tensor, Tensor)> {
    let t = Tensor::arange(0u32, length as u32, inv_freqs.device())?
        .to_dtype(DType::F32)?
        .reshape((length, 1))?;
    let mut freqs = t.matmul(inv_freqs)?;
    if repeat_freqs {
        freqs = Tensor::cat(&[&freqs, &freqs], 1)?;
    }

    let cos = freqs.cos()?.to_dtype(dtype)?;
    let sin = freqs.sin()?.to_dtype(dtype)?;
    Ok((cos, sin))
}

pub fn apply_rotary(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    attention_head_size: usize,
) -> Result<Tensor> {
    let dim = attention_head_size / 2;
    let x1 = x.narrow(D::Minus1, 0, dim)?;
    let x2 = x.narrow(D::Minus1, dim, dim)?;
    let rotate_x = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
    let rope = (x.broadcast_mul(cos)? + rotate_x.broadcast_mul(sin)?)?;
    Ok(rope)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINISTRAL3_ROPE: &str = r#"{"apply_yarn_scaling": false, "beta_fast": 32.0, "beta_slow": 1.0,
        "factor": 16.0, "llama_4_scaling_beta": 0.1, "mscale": 1.0, "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 16384, "rope_theta": 1000000.0, "rope_type": "yarn", "type": "yarn"}"#;

    #[test]
    fn yarn_inv_freqs_match_hf() {
        let s = RopeScaling::Yarn {
            factor: 16.0,
            original_max_position_embeddings: 16384,
            beta_fast: 32.0,
            beta_slow: 1.0,
        };
        let f: Vec<f32> = get_inv_freqs(128, 1e6, &Device::Cpu, Some(&s))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_eq!(f.len(), 64);
        // values from HF _compute_yarn_parameters (float64)
        for (i, want) in [
            (0, 1.0),
            (20, 0.01333521432163324),
            (21, 0.010153463672006566),
            (28, 0.0013251794237521014),
            (37, 2.1238802055890994e-05),
            (63, 7.755861004698247e-08),
        ] {
            assert!(
                ((f[i] as f64 - want) / want).abs() < 1e-5,
                "idx {i}: {} vs {want}",
                f[i]
            );
        }
    }

    #[test]
    fn rope_parameters_yarn_from_ministral3() {
        let p: RopeParameters = serde_json::from_str(MINISTRAL3_ROPE).unwrap();
        assert_eq!(
            p.rope_scaling().unwrap(),
            Some(RopeScaling::Yarn {
                factor: 16.0,
                original_max_position_embeddings: 16384,
                beta_fast: 32.0,
                beta_slow: 1.0
            })
        );
        assert_eq!(p.llama_4_scaling_beta, Some(0.1));
        let d: RopeParameters =
            serde_json::from_str(r#"{"rope_theta": 10000.0, "rope_type": "default"}"#).unwrap();
        assert_eq!(d.rope_scaling().unwrap(), None);
    }

    #[test]
    fn yarn_attention_factor_not_one_is_rejected() {
        // without mscale/mscale_all_dim, HF uses get_mscale(16) = 1.277
        let p: RopeParameters = serde_json::from_str(r#"{"rope_theta": 1e6, "rope_type": "yarn", "factor": 16.0, "original_max_position_embeddings": 16384}"#).unwrap();
        assert!(p.rope_scaling().is_err());
    }

    #[test]
    fn legacy_rope_scaling_variants_unchanged() {
        let l: RopeScaling = serde_json::from_str(r#"{"rope_type": "llama3", "factor": 8.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0, "original_max_position_embeddings": 8192}"#).unwrap();
        assert!(matches!(l, RopeScaling::Llama3 { .. }));
        let n: RopeScaling = serde_json::from_str(
            r#"{"type": "dynamic", "factor": 2.0, "original_max_position_embeddings": 4096}"#,
        )
        .unwrap();
        assert!(matches!(n, RopeScaling::Ntk { .. }));
    }

    #[test]
    fn llama_4_attn_scale_matches_hf() {
        assert_eq!(llama_4_attn_scale(0, 0.1, 16384), 1.0);
        assert_eq!(llama_4_attn_scale(16383, 0.1, 16384), 1.0);
        assert!((llama_4_attn_scale(16384, 0.1, 16384) - 1.0693147).abs() < 1e-6);
        assert!((llama_4_attn_scale(32767, 0.1, 16384) - 1.0693147).abs() < 1e-6);
        assert!((llama_4_attn_scale(49152, 0.1, 16384) - 1.1386294).abs() < 1e-6);
    }
}
